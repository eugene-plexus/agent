"""vLLM installed by Eugene, in a private Python environment (row 73).

`specs/docs/design/rows/row-73.md`. On Linux, `POST /v1/engines/vllm/install`
(variant `managed`, the default there) does this, in the background:

1. **uv, pinned and checked.** The agent fetches the `uv` release this
   release pins (`vllm_managed.json`, equal to specs `release/manifest.json`
   `uvVersion`) and checks the archive against the SHA-256 pinned beside it,
   never against a digest read at download time. It lives in
   `<engine root>/uv/<version>/uv`.
2. **A private environment, built where it will run.** In
   `<engine root>/vllm/<version>/`: `uv venv` with uv's own Python (its
   headers come with it), then `uv pip install vllm==<pinned>`. A virtual
   environment cannot be moved after it is made, so the folder is committed
   by its `install.json`, not by a rename (the rule `apps.py` uses): a
   folder without one is invisible to the store, and the next install of
   that version clears it.
3. **Recorded like a build:** the vLLM, PyTorch and Python versions, read
   from the environment's own package records (nothing in it runs), the
   recipe, the size and `installedAt`. The runtime's program is the
   environment's `vllm`; everything after that is the adapter.

**What Python cannot bring.** vLLM needs a C compiler at run time (Triton
compiles at first use). Eugene installs none and names no package (Troy,
2026-12-11, call 73-C1): the person installs one and points Eugene at it.
`vllmCCompiler` holds it; unset, the first of `cc`, `gcc` and `clang` on
PATH is offered and recorded at install. An install does not start without
one, and each native vLLM runtime gets it as `CC`.

**Which build.** NVIDIA: PyPI's wheel and PyPI's PyTorch, which carry the
CUDA 13.0 runtime, so the driver must support CUDA 13.0 (measured
2026-12-11 with uv 0.13.14: `--torch-backend=auto` picks `cu130` on such a
driver, where vLLM 0.35.0 does not resolve, so it is not used). AMD: AMD's
build on wheels.vllm.ai, Python 3.14 and glibc 2.35 or newer, untested.
An owner's package index (`vllmPackageIndex`) is used for anything,
untested: Eugene installs what it offers.

**Two kept.** vLLM is 10 to 15 GB a copy, so the store keeps the version in
use and one other: the previous version, or a new one waiting for its
update. A new install removes the previous version first, which also
frees the room it needs. With `vllmKeepPrevious` off, the previous version
goes as soon as an update moves away from it.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import re
import shutil
import signal
import sys
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .._generated.models import (
    Accelerator,
    Arch,
    EngineInstall,
    EngineKind,
    HostAccelerator,
    PythonEngine,
    State,
)
from ..child_env import child_environment
from .acquisition import (
    AcquisitionError,
    EngineInstaller,
    ManagedStore,
    ReleaseAsset,
    Unavailable,
    _directory_size,
    _download,
    _extract,
    _Progress,
    _remove_quietly,
    _verify,
)

log = logging.getLogger(__name__)

#: `EngineInstallRequest.variant` for this install.
VARIANT = "managed"
#: Agent config keys (`state.py`).
CONFIG_COMPILER = "vllmCCompiler"
CONFIG_INDEX = "vllmPackageIndex"
CONFIG_KEEP_PREVIOUS = "vllmKeepPrevious"

#: The words for a machine with no compiler set or found (call 73-C1).
COMPILER_MISSING = (
    "vLLM needs a C compiler. Point Eugene at yours, or cancel the install until you have one."
)
#: Looked for on PATH, in this order, when `vllmCCompiler` is unset.
COMPILER_NAMES = ("cc", "gcc", "clang")

#: Free space an install needs before it starts: vLLM, PyTorch and the CUDA
#: libraries are 10 to 15 GB, and uv's cache holds the downloads meanwhile.
GPU_INSTALL_BYTES = 25 * 1024**3
#: An owner's index: its size is not known here, so only a floor.
INDEX_INSTALL_BYTES = 2 * 1024**3

#: A version a person may ask for: a plain release, never a path, a URL, an
#: operator or a local tag. It becomes a requirement and a folder name.
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?")

_OUTPUT_TAIL_LINES = 40
UV_DIR = "uv"
_VERIFIED = ".verified"
#: Where the environment keeps the person's choices about it, beside the build.
INSTALL_RECORD = ManagedStore.METADATA_NAME


@dataclass(frozen=True)
class UvPin:
    version: str
    assets: dict[str, tuple[str, str]]


@dataclass(frozen=True)
class Pins:
    vllm: str
    uv: UvPin
    rocm_variant: str
    rocm_python: str


@functools.cache
def pins() -> Pins:
    raw = json.loads(Path(__file__).with_name("vllm_managed.json").read_text(encoding="utf-8"))
    uv = raw["uv"]
    return Pins(
        vllm=str(raw["vllm"]),
        uv=UvPin(
            version=str(uv["version"]),
            assets={
                machine: (str(entry["name"]), str(entry["sha256"]))
                for machine, entry in uv["assets"].items()
            },
        ),
        rocm_variant=str(raw["rocm"]["variant"]),
        rocm_python=str(raw["rocm"]["python"]),
    )


def _on_linux() -> bool:
    return sys.platform.startswith("linux")


def offered_here() -> bool:
    """Whether this machine gets the managed install: Linux, and not Eugene
    inside a container. vLLM has no Windows build (the container is the way
    there, row 42), Apple silicon is a separate project, and an Eugene in a
    container has no compiler and no GPU libraries of its own."""
    from .. import container_runtime

    return _on_linux() and not container_runtime._inside_a_container()


# --------------------------------------------------------------------------- #
# What to install here
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Recipe:
    """How one machine's vLLM is installed."""

    variant: str
    python: str
    requirement: str
    index: str | None
    need_bytes: int
    untested: bool = False


@dataclass(frozen=True)
class VllmPlan:
    """A managed vLLM install, as the install route starts it."""

    version: str
    recipe: Recipe
    #: The C compiler recorded for this install, or None when the plan only
    #: describes the offer (`EngineAcquisition`).
    compiler: str | None

    @property
    def variant(self) -> str:
        return self.recipe.variant

    @property
    def total_bytes(self) -> int:
        return self.recipe.need_bytes


def _cuda_version(text: str | None) -> tuple[int, int] | None:
    match = re.match(r"(\d+)(?:\.(\d+))?", text or "")
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def recipe_for(host: HostAccelerator, version: str, index: str | None) -> Recipe | Unavailable:
    """The recipe for this machine, or why there is none."""
    if index:
        return Recipe(
            variant="index",
            python="3.12",
            requirement=f"vllm=={version}",
            index=index,
            need_bytes=INDEX_INSTALL_BYTES,
            untested=True,
        )
    accelerator = host.accelerator or Accelerator.none
    if accelerator is Accelerator.cuda:
        cuda = _cuda_version(host.acceleratorVersion)
        if cuda is not None and cuda < (13, 0):
            from . import vllm_container

            older = vllm_container.pinned_images().get("cuda12")
            container = (
                f", or run vLLM from its container: its CUDA 12 image is vLLM {older.version}"
                if older is not None
                else ", or run vLLM from its container"
            )
            return Unavailable(
                reason=(
                    f"vLLM {version} is built for CUDA 13.0, and this machine's NVIDIA driver "
                    f"supports CUDA up to {host.acceleratorVersion}. Update the NVIDIA driver to "
                    f"the R580 branch or newer{container}."
                )
            )
        return Recipe(
            variant="cuda",
            python="3.12",
            requirement=f"vllm=={version}",
            index=None,
            need_bytes=GPU_INSTALL_BYTES,
        )
    if accelerator is Accelerator.rocm:
        pinned = pins()
        if host.arch is Arch.arm64:
            return Unavailable(
                reason="AMD publishes vLLM for x86_64 only. Run vLLM from its container, "
                "or use your own vLLM."
            )
        if version != pinned.vllm:
            return Unavailable(
                reason=(
                    f"Eugene knows AMD's build of vLLM {pinned.vllm} only, not {version}. "
                    "Install that version, or use your own vLLM."
                )
            )
        return Recipe(
            variant=pinned.rocm_variant,
            python=pinned.rocm_python,
            requirement=f"vllm=={version}+{pinned.rocm_variant}",
            index=f"https://wheels.vllm.ai/rocm/{version}/{pinned.rocm_variant}",
            need_bytes=GPU_INSTALL_BYTES,
            untested=True,
        )
    found = "no supported graphics card" if accelerator is Accelerator.none else accelerator.value
    return Unavailable(
        reason=(
            f"Eugene installs vLLM for NVIDIA and AMD cards, and this machine has {found}. "
            "Run vLLM from its container, or use your own vLLM. An expert can set "
            f"`{CONFIG_INDEX}` to install from a package index of their own."
        )
    )


def find_compiler(get_config: Any) -> str | None:
    """`vllmCCompiler` when set (the value in effect), else the first of
    `cc`, `gcc` and `clang` on this agent's PATH, as an absolute path."""
    configured = get_config(CONFIG_COMPILER) if get_config is not None else None
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    from .. import exec_trust

    # Eugene's own account looks only in folders nobody else can change, as
    # it does for an engine's own programs (row 8c).
    try:
        search = exec_trust.search_path()
    except exec_trust.Untrusted:
        return None
    for name in COMPILER_NAMES:
        found = shutil.which(name) if search is None else shutil.which(name, path=search)
        if found:
            return str(Path(found).absolute())
    return None


def compiler_problem(path: str) -> str | None:
    """Why `path` cannot be the compiler, or None."""
    candidate = Path(path)
    if not candidate.is_absolute():
        return f"The C compiler must be named by its full path, not {path!r}."
    if not candidate.is_file():
        return f"The C compiler {path} is not there. {COMPILER_MISSING}"
    if os.name != "nt" and not os.access(candidate, os.X_OK):
        return f"The C compiler {path} cannot be run by Eugene's account."
    from .. import exec_trust

    if exec_trust.own_account():
        # Every vLLM start runs it: the same check `vllmBinary` gets (row 8).
        why = exec_trust.untrusted(
            candidate, instead="point Eugene at a compiler in a system folder, such as /usr/bin"
        )
        if why is not None:
            return why
    return None


def version_problem(version: str) -> str | None:
    if _VERSION.fullmatch(version):
        return None
    return (
        f"{version!r} is not a vLLM release number. Name one such as {pins().vllm}: digits and "
        "dots, with an optional a, b, rc or .post part."
    )


def plan(
    host: HostAccelerator,
    *,
    version: str | None,
    get_config: Any,
    compiler: str | None = None,
    require_compiler: bool = True,
) -> VllmPlan | Unavailable:
    """A managed install here, or why not. `compiler` is the path the
    request names; without one, `vllmCCompiler` or PATH gives it.
    `require_compiler=False` describes the offer without asking for one."""
    if not offered_here():
        return Unavailable(reason="Eugene installs vLLM on Linux only.")
    chosen = version or pins().vllm
    problem = version_problem(chosen)
    if problem is not None:
        return Unavailable(reason=problem)
    index = get_config(CONFIG_INDEX) if get_config is not None else None
    recipe = recipe_for(host, chosen, index if isinstance(index, str) and index.strip() else None)
    if isinstance(recipe, Unavailable):
        return recipe
    path = compiler.strip() if compiler and compiler.strip() else find_compiler(get_config)
    if require_compiler:
        if path is None:
            return Unavailable(reason=COMPILER_MISSING)
        problem = compiler_problem(path)
        if problem is not None:
            return Unavailable(reason=problem)
    return VllmPlan(version=chosen, recipe=recipe, compiler=path)


def offer_note(recipe: Recipe, version: str) -> str:
    """What the Engines page says beside Install."""
    size = (
        "about 15 GB on disk, with 25 GB free while it installs"
        if recipe.need_bytes >= GPU_INSTALL_BYTES
        else "the size of what your package index offers"
    )
    words = {
        "cuda": f"vLLM {version} with PyTorch for CUDA",
        "index": f"vLLM {version} from your package index (untested)",
    }.get(recipe.variant, f"AMD's build of vLLM {version} (untested)")
    return f"Installs {words} in its own Python environment: {size}."


# --------------------------------------------------------------------------- #
# The record of an installed environment
# --------------------------------------------------------------------------- #


def read_python(directory: Path) -> PythonEngine | None:
    """What the install recorded about its environment, or None."""
    try:
        raw = json.loads((directory / INSTALL_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    python = raw.get("python") if isinstance(raw, dict) else None
    if not isinstance(python, dict):
        return None
    try:
        return PythonEngine.model_validate(python)
    except ValueError:
        return None


def _dist_version(site: Path, name: str) -> str | None:
    """A distribution's version from its `.dist-info` folder's name and
    METADATA, read as files: nothing in the environment runs."""
    normalized = name.replace("-", "_").lower()
    for info in sorted(site.glob("*.dist-info")):
        base = info.name[: -len(".dist-info")]
        dist, _, _ = base.partition("-")
        if dist.replace("-", "_").lower() != normalized:
            continue
        try:
            for line in (info / "METADATA").read_text(encoding="utf-8").splitlines():
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            continue
        return base.partition("-")[2] or None
    return None


def _site_packages(venv: Path) -> Path | None:
    found = sorted(venv.glob("lib/python*/site-packages"))
    return found[0] if found else None


def _python_version(venv: Path) -> str | None:
    try:
        for line in (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("version_info", "version"):
                return value.strip()
    except OSError:
        return None
    return None


def _same_release(found: str | None, asked: str) -> bool:
    return found is not None and found.partition("+")[0] == asked.partition("+")[0]


# --------------------------------------------------------------------------- #
# Retention
# --------------------------------------------------------------------------- #


def prune(
    store: ManagedStore,
    *,
    keep_previous: bool,
    installing: str | None = None,
    running: Iterable[str] = (),
) -> list[str]:
    """Keep the version in use, every version a runtime is held on or runs
    now (`running`, as the supervisor reports it), and one other:
    `installing` when an install is about to add it, else the previous
    version (when `keep_previous`). Returns what went."""
    record = store.in_use()
    builds = store.list_builds()
    keep = {v for v in (record.version,) if v}
    keep.update(entry.version for entry in record.runtimes.values())
    keep.update(v for v in running if v)
    if record.version is None and builds:
        keep.add(builds[0].version)
    if installing is not None:
        keep.add(installing)
    elif keep_previous and record.previous:
        keep.add(record.previous)
    removed: list[str] = []
    for build in builds:
        if build.version in keep:
            continue
        try:
            shutil.rmtree(build.directory)
            removed.append(build.version)
        except OSError as exc:
            log.warning("could not remove vLLM %s at %s: %s", build.version, build.directory, exc)
    if installing is not None:
        # The installer runs one install at a time, so a version folder with
        # no install record here is one an earlier install never finished
        # (the agent stopped mid-install): 10 GB nobody can use.
        removed.extend(_remove_unfinished_builds(store, installing))
    if removed:
        log.info("removed vLLM %s, which nothing uses", ", ".join(removed))
    return removed


def keeps_previous(get_config: Any) -> bool:
    """`vllmKeepPrevious`, on unless the owner turned it off."""
    value = get_config(CONFIG_KEEP_PREVIOUS) if callable(get_config) else None
    return value is not False


def tidy(store: ManagedStore, get_config: Any, running: Iterable[str] = ()) -> list[str]:
    """Apply the retention rule outside an install: after an update moves
    the version in use, and when the owner turns `vllmKeepPrevious` off."""
    return prune(store, keep_previous=keeps_previous(get_config), running=running)


def _remove_unfinished_builds(store: ManagedStore, installing: str) -> list[str]:
    removed: list[str] = []
    try:
        entries = list(store.directory.iterdir())
    except OSError:
        return removed
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            _stop_orphan_uv(entry)
        if (
            entry.name == installing
            or entry.is_symlink()
            or not entry.is_dir()
            or not _VERSION.fullmatch(entry.name)
            or (entry / INSTALL_RECORD).exists()
        ):
            continue
        try:
            shutil.rmtree(entry)
            removed.append(f"{entry.name} (unfinished)")
        except OSError as exc:
            log.warning("could not remove the unfinished vLLM at %s: %s", entry, exc)
    return removed


# --------------------------------------------------------------------------- #
# uv
# --------------------------------------------------------------------------- #


def _machine() -> str:
    import platform

    machine = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


def uv_path(root: Path) -> Path:
    return root / UV_DIR / pins().uv.version / "uv"


def ensure_uv(root: Path, progress: _Progress) -> Path:
    """The pinned uv, fetched and checked against its pinned SHA-256 the
    first time. Runs in a thread."""
    pin = pins().uv
    target = uv_path(root)
    if target.is_file() and (target.parent / _VERIFIED).is_file():
        return target
    asset = pin.assets.get(_machine())
    if asset is None:
        raise AcquisitionError(
            f"uv {pin.version} is pinned for {', '.join(sorted(pin.assets))}, not {_machine()}"
        )
    name, sha256 = asset
    staging = root / UV_DIR / f".staging-{pin.version}"
    _remove_quietly(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        archive = staging / name
        release = ReleaseAsset(
            name=name,
            url=f"https://github.com/astral-sh/uv/releases/download/{pin.version}/{name}",
            size=0,
            digest=f"sha256:{sha256}",
        )
        progress.state = State.downloading
        progress.message = f"downloading uv {pin.version}"
        _download(release, archive, progress)
        progress.state = State.verifying
        progress.message = f"verifying uv {pin.version}"
        _verify(release, archive)
        progress.state = State.extracting
        _extract(archive, staging / "unpacked")
        found = [p for p in (staging / "unpacked").rglob("uv") if p.is_file()]
        if len(found) != 1:
            raise AcquisitionError(f"{name} does not hold exactly one uv program")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        shutil.move(str(found[0]), target)
        target.chmod(0o755)
        (target.parent / _VERIFIED).write_text(sha256 + "\n", encoding="utf-8")
    finally:
        _remove_quietly(staging)
    for other in (root / UV_DIR).iterdir():
        if other.is_dir() and other.name != pin.version and not other.name.startswith("."):
            shutil.rmtree(other, ignore_errors=True)
    return target


# --------------------------------------------------------------------------- #
# What uv said
# --------------------------------------------------------------------------- #

_NO_WHEEL = re.compile(r"has no wheels with a matching (platform|Python ABI|Python implementation)")
_HINT = re.compile(r"hint: (Wheels are available for `[^`]+` [^\n]*)")


def explain_uv_failure(output: str, *, version: str, recipe: Recipe, directory: Path) -> str:
    """A failed uv run, in words a person acts on; uv's own last lines
    otherwise."""
    lowered = output.lower()
    if "no space left on device" in lowered or "os error 28" in lowered:
        free = _free_bytes(directory)
        return (
            f"The disk holding {directory.parent} filled up while vLLM {version} installed "
            f"({free / 1024**3:.1f} GB free now). It needs about "
            f"{recipe.need_bytes / 1024**3:.0f} GB. Free space, then install again."
        )
    match = _NO_WHEEL.search(output)
    if match is not None:
        import platform

        what = match.group(1)
        hint = _HINT.search(output)
        machine = f"{_machine()} with glibc {platform.libc_ver()[1] or 'unknown'}"
        if what == "platform":
            words = (
                f"vLLM {version} has no build for this machine ({machine}). vLLM's builds need "
                "glibc 2.28 or newer (AMD's: 2.35). Update the system, or run vLLM from its "
                "container."
            )
        else:
            words = (
                f"vLLM {version} has no build for Python {recipe.python}. Install the version "
                "this release pins, or run vLLM from its container."
            )
        return words + (f" uv: {hint.group(1)}" if hint else "")
    if "failed to fetch" in lowered or "dns error" in lowered or "connect error" in lowered:
        return (
            f"uv could not download vLLM {version}: {_last_lines(output, 3)} Check this "
            "machine's network, then install again."
        )
    return f"uv could not install vLLM {version}: {_last_lines(output, 6)}"


def _last_lines(output: str, count: int) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return " ".join(lines[-count:])


def _free_bytes(directory: Path) -> int:
    probe = directory
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return 0


# --------------------------------------------------------------------------- #
# The install
# --------------------------------------------------------------------------- #


def _uv_environment(target: Path) -> dict[str, str]:
    """This host's environment with none of Eugene's variables and none of
    uv's own: a `UV_INDEX_URL` or a config file the agent's account happens
    to have would decide what is installed. The proxy settings stay, as
    egress needs them. uv's Python and cache live in the build's folder."""
    env = {k: v for k, v in child_environment().items() if not k.upper().startswith("UV_")}
    env.update(
        {
            "UV_NO_CONFIG": "1",
            "UV_NO_PROGRESS": "1",
            "UV_PYTHON_INSTALL_DIR": str(target / "python"),
            "UV_CACHE_DIR": str(target / ".uv-cache"),
            "UV_PYTHON_PREFERENCE": "only-managed",
        }
    )
    return env


async def _run(
    argv: list[str], *, env: dict[str, str], cwd: Path, progress: _Progress
) -> tuple[int, str]:
    """Run one uv command; its exit code and the tail of its output. Each
    line becomes the progress message. Cancelling ends it and its children."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=os.name != "nt",
    )
    with contextlib.suppress(OSError):
        (cwd / _UV_PID).write_text(str(proc.pid), encoding="utf-8")
    tail: deque[str] = deque(maxlen=_OUTPUT_TAIL_LINES)
    try:
        assert proc.stdout is not None
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                tail.append(text)
                progress.message = text[-200:]
        code = await proc.wait()
        with contextlib.suppress(OSError):
            (cwd / _UV_PID).unlink()
    except asyncio.CancelledError:
        _kill(proc)
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(proc.wait(), 10)
        raise
    return code, "\n".join(tail)


def _kill(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()


#: The uv a build's install runs, by process ID, so a later install can end
#: one that an agent stopped mid-install left running.
_UV_PID = ".uv.pid"


def _stop_orphan_uv(folder: Path) -> None:
    """End a uv that an earlier install of `folder` left running. It ran in
    its own session (`start_new_session`), so the agent's stop never reached
    it. Only a process whose command line names this folder is ended."""
    marker = folder / _UV_PID
    try:
        pid = int(marker.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return
    if sys.platform != "win32" and pid > 1:
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            cmdline = b""
        if str(folder).encode() in cmdline:
            log.warning("ending uv %d, left running by an install of %s", pid, folder)
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
            for _ in range(100):
                if not Path(f"/proc/{pid}").exists():
                    break
                import time

                time.sleep(0.05)
    with contextlib.suppress(OSError):
        marker.unlink()


def _remove_unfinished(target: Path) -> None:
    """Remove an install's folder unless it is a finished build: a failure or
    a stop part-way frees the disk, and never touches a committed one."""
    if not (target / INSTALL_RECORD).is_file():
        _remove_quietly(target)


class VllmInstaller(EngineInstaller):
    """One managed vLLM install at a time, in the background, with the same
    progress an engine install has."""

    def __init__(
        self, store: ManagedStore, *, root: Path, uv: Path | None = None, get_config: Any = None
    ) -> None:
        super().__init__(store, EngineKind.vllm)
        self._root = root
        #: A test's uv; None fetches the pinned one.
        self._uv = uv
        self.get_config = get_config
        #: The vLLM versions runtimes run now (the supervisor's
        #: `engineVersion`), set by whoever starts an install: never removed.
        self.running_versions: Callable[[], set[str]] = set

    def start(self, plan: VllmPlan) -> EngineInstall:  # type: ignore[override]
        if self.running:
            raise AcquisitionError("an install is already running for vllm")
        self._store.build_dir(plan.version)
        if version_problem(plan.version) is not None:
            raise AcquisitionError(str(version_problem(plan.version)))
        progress = _Progress(
            engine=EngineKind.vllm,
            state=State.resolving,
            version=plan.version,
            variant=plan.variant,
            message=f"preparing to install vLLM {plan.version}",
        )
        self._progress = progress
        self._task = asyncio.create_task(self._run_install(plan, progress), name="vllm-install")
        return progress.snapshot()

    async def cancel(self) -> EngineInstall | None:
        task = self._task
        if task is not None and not task.done():
            if self._progress is not None:
                self._progress.cancelled.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        return self.snapshot()

    async def _run_install(self, plan: VllmPlan, progress: _Progress) -> None:
        target = self._store.build_dir(plan.version)
        try:
            await self._build(plan, progress, target)
            progress.state = State.done
            in_use = self._store.in_use().version
            note = (
                "; not in use yet: an update moves the models to it"
                if in_use not in (None, plan.version)
                else ""
            )
            progress.message = f"installed vLLM {plan.version}{note}"
        except asyncio.CancelledError:
            progress.cancelled.set()
            progress.state = State.done if progress.committed else State.cancelled
            if not progress.committed:
                progress.message = "cancelled"
                await asyncio.to_thread(_remove_unfinished, target)
            raise
        except Exception as exc:
            log.warning("vLLM install failed: %s", exc)
            progress.state = State.failed
            progress.error = str(exc)
            if not progress.committed:
                await asyncio.to_thread(_remove_unfinished, target)
        finally:
            progress.finished_at = datetime.now(UTC)

    async def _build(self, plan: VllmPlan, progress: _Progress, target: Path) -> None:
        """The install. A failure before the commit leaves `target` to
        `_remove_unfinished`."""
        recipe = plan.recipe
        if any(b.version == plan.version for b in self._store.list_builds()):
            raise AcquisitionError(f"vLLM {plan.version} is installed already.")
        if plan.compiler is None or compiler_problem(plan.compiler) is not None:
            raise AcquisitionError(
                compiler_problem(plan.compiler) if plan.compiler else COMPILER_MISSING
            )
        # Room first: the previous version goes (two are kept), then the
        # free space is measured against what the install needs.
        self._store.pin_current()
        running = self.running_versions()
        await asyncio.to_thread(
            prune, self._store, keep_previous=False, installing=plan.version, running=running
        )
        free = await asyncio.to_thread(_free_bytes, target)
        if free < recipe.need_bytes:
            raise AcquisitionError(
                f"vLLM {plan.version} needs {recipe.need_bytes / 1024**3:.0f} GB free to install, "
                f"and the disk holding {self._store.directory} has {free / 1024**3:.1f} GB. "
                "Free space, then install again."
            )
        uv = self._uv or await asyncio.to_thread(ensure_uv, self._root, progress)
        # A folder left by a crash part-way has no install.json and is
        # nobody's: its uv is ended, and it goes.
        await asyncio.to_thread(_stop_orphan_uv, target)
        await asyncio.to_thread(_remove_quietly, target)
        await asyncio.to_thread(target.mkdir, parents=True)
        env = _uv_environment(target)
        venv = target / "venv"

        progress.state = State.downloading
        progress.message = f"making a Python {recipe.python} environment"
        code, out = await _run(
            [str(uv), "venv", "--no-config", "--python", recipe.python, str(venv)],
            env=env,
            cwd=target,
            progress=progress,
        )
        if code != 0:
            # The half-made environment goes first, so a full disk's message
            # says the space there is once it is gone.
            await asyncio.to_thread(_remove_unfinished, target)
            raise AcquisitionError(
                explain_uv_failure(out, version=plan.version, recipe=recipe, directory=target)
            )

        progress.message = f"installing vLLM {plan.version} and PyTorch"
        argv = [
            str(uv),
            "pip",
            "install",
            "--no-config",
            "--python",
            str(venv / "bin" / "python"),
            recipe.requirement,
        ]
        if recipe.index:
            # Ahead of PyPI, and with uv's default rule (a package comes from
            # the first index that has it), so PyPI cannot answer for vLLM.
            argv += ["--index", recipe.index]
        code, out = await _run(argv, env=env, cwd=target, progress=progress)
        if code != 0:
            # The half-made environment goes first, so a full disk's message
            # says the space there is once it is gone.
            await asyncio.to_thread(_remove_unfinished, target)
            raise AcquisitionError(
                explain_uv_failure(out, version=plan.version, recipe=recipe, directory=target)
            )

        progress.state = State.verifying
        progress.message = f"checking vLLM {plan.version}"
        await asyncio.to_thread(_remove_quietly, target / ".uv-cache")
        site = _site_packages(venv)
        found = _dist_version(site, "vllm") if site is not None else None
        if not _same_release(found, plan.version):
            raise AcquisitionError(
                f"uv finished, but the environment holds vLLM {found or 'nothing'}, not "
                f"{plan.version}"
            )
        binary = venv / "bin" / "vllm"
        if not binary.is_file():
            raise AcquisitionError("uv finished, but the environment has no vllm program")
        torch = _dist_version(site, "torch") if site is not None else None
        from .vllm import accelerator_from_torch_version

        python = PythonEngine(
            interpreter=str(venv / "bin" / "python"),
            pythonVersion=_python_version(venv),
            packageVersion=found,
            torchVersion=torch,
            accelerator=accelerator_from_torch_version(torch),
        )
        record = {
            "version": plan.version,
            "variant": recipe.variant,
            "binary": "venv/bin/vllm",
            "installedAt": datetime.now(UTC).isoformat(),
            "sizeBytes": await asyncio.to_thread(_directory_size, target),
            "python": python.model_dump(mode="json", exclude_none=True),
            "requirement": recipe.requirement,
            "index": recipe.index,
            "uv": pins().uv.version if self._uv is None else "test",
            "cCompiler": plan.compiler,
        }
        progress.check_cancelled()
        # The commit point: until install.json exists the folder is nobody's.
        temporary = target / f"{INSTALL_RECORD}.tmp"
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(target / INSTALL_RECORD)
        progress.committed = True
        in_use = self._store.in_use().version
        if in_use is None or all(b.version != in_use for b in self._store.list_builds()):
            self._store.set_in_use(plan.version)
        # The version in use, this one and what runs now. An install never
        # keeps a third: the previous version went before it began.
        await asyncio.to_thread(
            prune,
            self._store,
            keep_previous=False,
            installing=plan.version,
            running=self.running_versions(),
        )


__all__ = [
    "COMPILER_MISSING",
    "CONFIG_COMPILER",
    "CONFIG_INDEX",
    "CONFIG_KEEP_PREVIOUS",
    "VARIANT",
    "Recipe",
    "VllmInstaller",
    "VllmPlan",
    "compiler_problem",
    "find_compiler",
    "offer_note",
    "plan",
    "prune",
    "read_python",
    "recipe_for",
]
