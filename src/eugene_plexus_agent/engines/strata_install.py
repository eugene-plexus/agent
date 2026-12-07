"""Feed-driven Strata installer and on-demand shape engine manager (v0.2.28).

Installs `strata-control` (self-contained bundled Python, `serve/server.py`,
`setup.py`, and preparation tools) alongside the base `strata-engine` binary
in Eugene's isolated component folder (`<build>/components/engine/...`), and
fetches per-shape engine binaries (`strata-q4-lite`, `strata-hy4`,
`strata-inkling2`, `strata-ling32`, `strata-dsv41`) on demand during model
preparation with archive SHA-256 and `engine-component.json` `manifest_sha256`
verification.

Legacy v0.1.39 `.venv` + `engine/strata[.exe]` installs remain readable so
existing installations keep launching without forced reinstallation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path, PurePosixPath

from .._generated.models import EngineKind, HostAccelerator, State
from ..child_env import child_environment
from ..interpreter import command_python
from . import strata_feed
from .acquisition import (
    AcquisitionError,
    AcquisitionPlan,
    EngineInstaller,
    Unavailable,
    _download,
    _extract,
    _find_binary,
    _guard_members,
    _Progress,
    _remove_quietly,
    _verify,
)
from .strata import COMMIT, VERSION, runtime_lib_dirs
from .strata_feed import (
    ControlPackage,
    EnginePackage,
    StrataFeed,
    component_id_for,
    shape_from_component_id,
)

#: Legacy v0.1.39 llama.cpp commit kept for backward-compatible error messages and tests.
LLAMA_CPP_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
LLAMA_CPP_PARTS = ("gguf-py/", "ggml/")
SETUP_REQUIREMENTS = "requirements.txt"

COMPONENT_MANIFEST = "engine-component.json"
COMPONENT_PREFIX = "component:"


def plan(
    host: HostAccelerator,
    version: str | None,
    variant: str | None,
    *,
    feed: StrataFeed | None = None,
) -> AcquisitionPlan | Unavailable:
    """Plan a feed-driven Strata install (`strata-control` + base `strata-engine`)."""
    active_feed = feed or strata_feed.shipped_feed()
    if version not in (None, VERSION, active_feed.release):
        return Unavailable(
            f"This Strata feed supports {active_feed.release} only (requested {version!r})."
        )
    control = strata_feed.select_control(active_feed, host)
    if isinstance(control, Unavailable):
        return control
    engine = strata_feed.select_engine(active_feed, host, shape=None, variant=variant)
    if isinstance(engine, Unavailable):
        return engine
    return AcquisitionPlan(
        version=active_feed.release,
        variant=engine.variant_label,
        assets=(control.asset(), engine.asset()),
        binary_name="server.py",
    )


def strata_python(root: Path) -> Path:
    """The Python interpreter for a Strata build: bundled v0.2.28 runtime first,
    then legacy v0.1.39 `.venv`."""
    bundled = (
        root / "python" / "python.exe" if os.name == "nt" else root / "python" / "bin" / "python3"
    )
    if bundled.is_file():
        return bundled
    if os.name != "nt":
        alt = root / "python" / "bin" / "python"
        if alt.is_file():
            return alt
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def is_bundled_control(root: Path) -> bool:
    """True when `root` uses the v0.2.28 bundled `strata-control` runtime."""
    bundled = (
        root / "python" / "python.exe" if os.name == "nt" else root / "python" / "bin" / "python3"
    )
    return bundled.is_file() or (os.name != "nt" and (root / "python" / "bin" / "python").is_file())


def components_dir(root: Path) -> Path:
    """Isolated Strata component directory for a build (`<build>/components`)."""
    if root.name == "control":
        return root.parent / "components"
    return root / "components"


def _component_bucket(components: Path, component_id: str) -> Path:
    shape = shape_from_component_id(component_id)
    if shape is None:
        return components / "engine"
    if shape == "dsv41":
        return components / "dsv41"
    return components / "shapes" / shape / "engine"


def parse_component_reference(reference: str) -> tuple[str, str]:
    """`component:strata-q4-lite/strata-q4-lite` -> `('strata-q4-lite', 'strata-q4-lite')`."""
    if not reference.startswith(COMPONENT_PREFIX):
        return "", ""
    rest = reference.removeprefix(COMPONENT_PREFIX)
    comp, _, program = rest.partition("/")
    return comp.strip(), program.strip()


def _version_sort_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in version.split("."):
        if chunk.isdigit():
            parts.append(int(chunk))
    return tuple(parts)


def resolve_component_binary(root: Path, reference: str) -> Path:
    """Resolve `component:<id>[/<program>]` inside `root`'s component folder.

    Never downloads anything: a missing component raises `FileNotFoundError`
    naming the component id so the caller can explain what to install/prepare.
    """
    component_id, program = parse_component_reference(reference)
    if not component_id:
        raise FileNotFoundError(f"not a Strata component reference: {reference!r}")

    components = components_dir(root)
    bucket = _component_bucket(components, component_id)
    matches: list[tuple[tuple[int, ...], Path]] = []
    if bucket.is_dir():
        for entry in sorted(bucket.iterdir()):
            if not entry.is_dir():
                continue
            manifest_path = entry / COMPONENT_MANIFEST
            if not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict) or manifest.get("id") != component_id:
                continue
            ext = ".exe" if os.name == "nt" else ""
            if program:
                exe_name = program if program.endswith(ext) else f"{program}{ext}"
            else:
                exe_name = str(manifest.get("entrypoint") or f"strata{ext}")
            candidate = entry / exe_name
            if candidate.is_file():
                matches.append((_version_sort_key(str(manifest.get("version") or "0")), candidate))

    if matches:
        matches.sort(key=lambda item: item[0], reverse=True)
        return matches[0][1]

    # Legacy v0.1.39 fallback for base `strata-engine` installs (`<root>/engine/strata[.exe]`).
    if component_id == "strata-engine":
        ext = ".exe" if os.name == "nt" else ""
        exe_name = (
            (program if program.endswith(ext) else f"{program}{ext}") if program else f"strata{ext}"
        )
        legacy = root / "engine" / exe_name
        if legacy.is_file():
            return legacy

    raise FileNotFoundError(
        f"Strata engine component {component_id!r} is not installed in {components}"
    )


def tools_installed(root: Path) -> bool:
    """Whether this install carries Strata's preparation tools.

    v0.2.28 `strata-control` bundles Python and `setup.py` with all tools;
    legacy v0.1.39 installs carry `third_party/llama.cpp`.
    """
    if is_bundled_control(root) and (root / "setup.py").is_file():
        return True
    llama = root / "third_party" / "llama.cpp"
    return (llama / "ggml" / "CMakeLists.txt").is_file() and (llama / "gguf-py").is_dir()


def _verify_manifest_sha256(extracted_dir: Path, expected_sha256: str | None) -> Path:
    """Locate `engine-component.json` inside `extracted_dir` and check its SHA-256."""
    manifests = list(extracted_dir.rglob(COMPONENT_MANIFEST))
    if not manifests:
        raise AcquisitionError(f"Strata engine package does not contain {COMPONENT_MANIFEST}")
    manifest_path = manifests[0]
    if expected_sha256:
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest().lower()
        if actual != expected_sha256.lower():
            raise AcquisitionError(
                f"Strata engine manifest hash mismatch: expected {expected_sha256.lower()}, "
                f"got {actual}"
            )
    return manifest_path


def _install_engine_package(
    pkg: EnginePackage,
    *,
    components: Path,
    progress: _Progress,
    staging_root: Path,
    archive_path: Path | None = None,
) -> Path:
    """Download (unless `archive_path` is provided), verify archive + manifest SHA-256,
    and install `pkg` atomically into `<components>/<bucket>/<install_dirname>/`."""
    bucket = _component_bucket(components, pkg.component_id)
    final = bucket / pkg.install_dirname
    if final.is_dir() and (final / COMPONENT_MANIFEST).is_file():
        manifest = json.loads((final / COMPONENT_MANIFEST).read_text(encoding="utf-8"))
        exe_name = str(
            manifest.get("entrypoint") or ("strata.exe" if os.name == "nt" else "strata")
        )
        exe = final / exe_name
        if exe.is_file():
            return exe

    work = staging_root / f".staging-{pkg.component_id}-{pkg.install_dirname}"
    _remove_quietly(work)
    work.mkdir(parents=True, exist_ok=True)
    try:
        asset = pkg.asset()
        if archive_path is None:
            progress.check_cancelled()
            progress.state = State.downloading
            progress.message = f"downloading {pkg.component_id} {pkg.version}"
            archive = work / asset.name
            _download(asset, archive, progress)
        else:
            archive = archive_path
        progress.state = State.verifying
        _verify(asset, archive)
        progress.state = State.extracting
        extracted = work / "extracted"
        _extract(archive, extracted)
        if archive_path is None:
            archive.unlink(missing_ok=True)
        manifest_path = _verify_manifest_sha256(extracted, pkg.manifest_sha256)
        pkg_root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        exe_name = str(
            manifest.get("entrypoint") or ("strata.exe" if os.name == "nt" else "strata")
        )
        exe_in_pkg = pkg_root / exe_name
        if not exe_in_pkg.is_file():
            raise AcquisitionError(
                f"Strata {pkg.component_id} package is missing entrypoint {exe_name}"
            )
        bucket.mkdir(parents=True, exist_ok=True)
        if final.exists():
            _remove_quietly(final)
        pkg_root.replace(final)
        return final / exe_name
    finally:
        _remove_quietly(work)


def _installed_variant_from_receipt(root: Path) -> str | None:
    build_dir = root.parent if root.name == "control" else root
    receipt = build_dir / "install.json"
    if not receipt.is_file():
        return None
    try:
        data = json.loads(receipt.read_text(encoding="utf-8"))
        variant = data.get("variant")
        return str(variant) if isinstance(variant, str) and variant else None
    except (OSError, ValueError):
        return None


def _feed_for_build(root: Path, override: StrataFeed | None = None) -> StrataFeed:
    if override is not None:
        return override
    build_dir = root.parent if root.name == "control" else root
    saved = build_dir / "strata-feed.json"
    if saved.is_file():
        try:
            return strata_feed.load_feed_file(saved)
        except (OSError, ValueError, KeyError):
            pass
    return strata_feed.shipped_feed()


def ensure_shape_engine(
    root: Path,
    *,
    shape: str,
    host: HostAccelerator | None = None,
    variant: str | None = None,
    feed: StrataFeed | None = None,
    progress: _Progress | None = None,
) -> Path:
    """Ensure the shape engine for `shape` is installed in `root`'s components folder.

    Returns the installed binary immediately when already present. Otherwise
    selects the matching package from the build's feed, downloads and verifies
    archive SHA-256 + `manifest_sha256`, and installs it atomically.
    """
    comp_id = component_id_for(shape)
    try:
        return resolve_component_binary(root, f"{COMPONENT_PREFIX}{comp_id}")
    except FileNotFoundError:
        pass

    if host is None:
        from .host import detect_host

        host = detect_host()

    active_feed = _feed_for_build(root, feed)
    effective_variant = variant or _installed_variant_from_receipt(root)
    selected = strata_feed.select_engine(active_feed, host, shape=shape, variant=effective_variant)
    if isinstance(selected, Unavailable) and effective_variant is not None and variant is None:
        # Some shapes (e.g. ling32 HIP) use a generic backend variant rather than a per-GPU one.
        selected = strata_feed.select_engine(active_feed, host, shape=shape, variant=None)
    if isinstance(selected, Unavailable):
        raise AcquisitionError(selected.reason)

    components = components_dir(root)
    active_progress = progress or _Progress(EngineKind.strata)
    return _install_engine_package(
        selected,
        components=components,
        progress=active_progress,
        staging_root=components,
    )


def unpack_llama_parts(archive: Path, destination: Path) -> None:
    """Legacy helper: unpack `LLAMA_CPP_PARTS` from a llama.cpp source archive."""
    work = destination.parent / ".eugene-llama"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            _guard_members(archive, zf.namelist())
            for info in zf.infolist():
                _top, _, rest = info.filename.partition("/")
                if info.is_dir() or not rest.startswith(LLAMA_CPP_PARTS):
                    continue
                target = work.joinpath(*PurePosixPath(rest).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
        if not (work / "ggml" / "CMakeLists.txt").is_file():
            raise AcquisitionError("llama.cpp's source archive has no ggml/CMakeLists.txt")
        shutil.rmtree(destination, ignore_errors=True)
        work.replace(destination)
    except zipfile.BadZipFile as exc:
        raise AcquisitionError(f"llama.cpp's source archive could not be read: {exc}") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _readable(raw: bytes) -> str:
    """A child's output as a person can read it (handles UTF-16 Windows tools)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace").replace("\x00", "")
    odd = raw[1::2]
    if odd and odd.count(0) * 2 >= len(odd):
        return raw.decode("utf-16-le", errors="replace").replace("\x00", "")
    return raw.decode("utf-8", errors="replace").replace("\x00", "")


def _run_command(
    argv: list[str],
    progress: _Progress,
    cwd: Path,
    *,
    env: dict[str, str] | None = None,
) -> None:
    log = cwd / ".install-output.txt"
    proc_env = child_environment() if env is None else dict(env)
    proc_env["PIP_CONFIG_FILE"] = os.devnull
    lib_dirs = runtime_lib_dirs(cwd)
    if lib_dirs:
        proc_env["PATH"] = os.pathsep.join([*lib_dirs, proc_env.get("PATH", "")])
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=proc_env,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            deadline = time.perf_counter() + 1200
            while process.poll() is None:
                progress.check_cancelled()
                if time.perf_counter() > deadline:
                    raise AcquisitionError("Strata environment setup timed out")
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        check=False,
                    )
                else:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if process.returncode:
        raise AcquisitionError(
            f"Strata environment setup failed: `{Path(argv[0]).name} {' '.join(argv[1:3])}` "
            f"exited {process.returncode}: " + _readable(log.read_bytes())[-3000:]
        )
    log.unlink(missing_ok=True)


def _venv_command(target: Path) -> list[str]:
    """Legacy helper: `python -m venv`, using `command_python()` under Windows services."""
    try:
        python = command_python()
    except FileNotFoundError as e:
        raise AcquisitionError(str(e)) from e
    return [python, "-m", "venv", str(target)]


def _locate_control_root(extracted: Path) -> Path:
    server = _find_binary(extracted, "server.py")
    if server is None or server.parent.name != "serve":
        raise AcquisitionError("Strata control archive does not contain serve/server.py")
    return server.parent.parent


def _resolve_feed_packages_for_plan(
    plan: AcquisitionPlan, feed: StrataFeed
) -> tuple[ControlPackage, EnginePackage]:
    urls = {a.url for a in plan.assets}
    control = next((p for p in feed.control if p.url in urls), None)
    engine = next((p for p in feed.engine if p.url in urls), None)
    if control is None or engine is None:
        raise AcquisitionError(
            f"Strata install plan {plan.version}/{plan.variant} does not match the active feed"
        )
    return control, engine


class StrataInstaller(EngineInstaller):
    def _install(self, plan: AcquisitionPlan, progress: _Progress, staging: Path) -> None:
        progress.check_cancelled()
        final = self._store.build_dir(plan.version)
        if final.exists():
            if any(b.directory == final for b in self._store.list_builds()):
                progress.committed = True
                return  # The pinned build is immutable; never overwrite a live environment.
            raise AcquisitionError(f"{final} already exists without a complete install receipt")
        _remove_quietly(staging)
        staging.mkdir(parents=True, exist_ok=True)

        feed = strata_feed.shipped_feed()
        control_pkg, engine_pkg = _resolve_feed_packages_for_plan(plan, feed)

        # 1. Download, verify, and extract strata-control (bundled Python + server + setup)
        progress.check_cancelled()
        progress.state = State.downloading
        progress.message = f"downloading Strata control {control_pkg.version}"
        control_asset = control_pkg.asset()
        control_archive = staging / control_asset.name
        _download(control_asset, control_archive, progress)
        progress.state = State.verifying
        _verify(control_asset, control_archive)
        progress.state = State.extracting
        raw_control = staging / "control-extract"
        _extract(control_archive, raw_control)
        control_archive.unlink(missing_ok=True)
        control_src = _locate_control_root(raw_control)
        control_root = staging / "control"
        control_src.replace(control_root)
        _remove_quietly(raw_control)

        server = control_root / "serve" / "server.py"
        python = strata_python(control_root)
        if not python.is_file():
            raise AcquisitionError(
                f"Strata control archive is missing its bundled Python interpreter ({python})"
            )

        # 2. Download, verify (archive + manifest_sha256), and install base strata-engine
        components = staging / "components"
        native_exe = _install_engine_package(
            engine_pkg,
            components=components,
            progress=progress,
            staging_root=staging,
        )

        # 3. Smoke-check bundled server and native binary
        smoke_env = child_environment()
        smoke_env["STRATA_COMPONENTS_DIR"] = str(components)
        smoke_env["PYTHONNOUSERSITE"] = "1"
        progress.message = "checking Strata control runtime"
        _run_command([str(python), str(server), "--help"], progress, control_root, env=smoke_env)
        progress.message = f"checking Strata {engine_pkg.backend.upper()} engine binary"
        _run_command([str(native_exe), "--help"], progress, native_exe.parent, env=smoke_env)

        # 4. Record feed snapshot beside the build for offline on-demand shape installs
        if strata_feed.SHIPPED_FEED_FILE.is_file():
            shutil.copy2(strata_feed.SHIPPED_FEED_FILE, staging / "strata-feed.json")

        progress.check_cancelled()
        self._store.write_metadata(
            staging, version=plan.version, variant=plan.variant, binary=server
        )
        receipt = staging / self._store.METADATA_NAME
        metadata = json.loads(receipt.read_text(encoding="utf-8"))
        metadata["recipe"] = {
            "format": "strata-feed-v1",
            "sourceCommit": COMMIT,
            "controlVersion": control_pkg.version,
            "engineVersion": engine_pkg.version,
            "platform": engine_pkg.platform,
            "backend": engine_pkg.backend,
            "backendVariant": engine_pkg.variant,
            "componentsDir": "components",
            "assets": [{"url": a.url, "sha256": a.sha256} for a in plan.assets],
            "modelsIncluded": False,
        }
        receipt.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        staging.replace(final)
        progress.committed = True
