"""Row 73: vLLM installed by Eugene, in a private Python environment.

A fake `uv` records every argv it is given and the uv variables it saw, and
writes what a real one leaves: a venv with `pyvenv.cfg`, package records
(`*.dist-info`) for vLLM and PyTorch, and a `bin/vllm` program. A rule file
makes a step fail with the words real uv prints.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from eugene_plexus_agent._generated.models import (
    Accelerator,
    Arch,
    EngineKind,
    HostAccelerator,
    Os,
    State,
)
from eugene_plexus_agent.engines import vllm_managed
from eugene_plexus_agent.engines.acquisition import ManagedStore, Unavailable

_FAKE_UV = r"""
import json, os, sys
from pathlib import Path
here = Path(__file__).resolve().parent
args = sys.argv[1:]
seen = {k: v for k, v in os.environ.items() if k.startswith("UV_")}
with open(here / "calls.jsonl", "a", encoding="utf-8") as calls:
    calls.write(json.dumps({"args": args, "env": seen}) + "\n")
rules = json.loads((here / "rules.json").read_text(encoding="utf-8"))
step = args[0] if args else ""
if step in rules:
    sys.stdout.write(rules[step]["out"])
    if rules[step].get("leave"):
        venv = Path(args[-1]) if step == "venv" else Path(args[args.index("--python") + 1]).parent.parent
        (venv / "half-written").write_text("x", encoding="utf-8")
    sys.exit(rules[step].get("rc", 2))
if step == "venv":
    venv = Path(args[-1])
    (venv / "bin").mkdir(parents=True)
    (venv / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /x\nversion_info = 3.12.8\n", encoding="utf-8")
elif step == "pip":
    venv = Path(args[args.index("--python") + 1]).parent.parent
    site = venv / "lib" / "python3.12" / "site-packages"
    requirement = next(a for a in args if a.startswith("vllm=="))
    version = requirement.split("==", 1)[1]
    for name, ver in (("vllm", version), ("torch", "2.14.0+cu130")):
        info = site / f"{name}-{ver}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {ver}\n", encoding="utf-8")
    (venv / "bin" / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")
    print("Installed 2 packages")
"""


class FakeUv:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        script = directory / "uv_fake.py"
        script.write_text(_FAKE_UV, encoding="utf-8")
        if os.name == "nt":
            self.path = directory / "uv.cmd"
            self.path.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            self.path = directory / "uv"
            self.path.write_text(f"#!{sys.executable}\n" + _FAKE_UV, encoding="utf-8")
            self.path.chmod(self.path.stat().st_mode | stat.S_IEXEC)
        self.fail({})

    def fail(self, rules: dict[str, Any]) -> None:
        (self.directory / "rules.json").write_text(json.dumps(rules), encoding="utf-8")

    def calls(self) -> list[dict[str, Any]]:
        path = self.directory / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


#: The real offer check, before the autouse fixture stands in for it.
_OFFERED_HERE = vllm_managed.offered_here

CUDA = HostAccelerator(
    os=Os.linux, arch=Arch.x64, accelerator=Accelerator.cuda, acceleratorVersion="13.0"
)


@pytest.fixture
def compiler(tmp_path: Path) -> str:
    path = tmp_path / "bin" / "cc"
    path.parent.mkdir(parents=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


@pytest.fixture(autouse=True)
def _linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_managed, "offered_here", lambda: True)
    # Plenty of room, unless a test says otherwise.
    monkeypatch.setattr(vllm_managed, "_free_bytes", lambda _path: 10**15)


def _config(**values: Any) -> Any:
    return lambda key: values.get(key)


def _installer(tmp_path: Path, uv: FakeUv, **config: Any) -> vllm_managed.VllmInstaller:
    root = tmp_path / "engines"
    return vllm_managed.VllmInstaller(
        ManagedStore(root, EngineKind.vllm), root=root, uv=uv.path, get_config=_config(**config)
    )


def _plan(version: str | None, compiler: str, **config: Any) -> vllm_managed.VllmPlan:
    made = vllm_managed.plan(CUDA, version=version, get_config=_config(**config), compiler=compiler)
    assert isinstance(made, vllm_managed.VllmPlan), made
    return made


async def _install(installer: vllm_managed.VllmInstaller, plan: vllm_managed.VllmPlan) -> Any:
    installer.start(plan)
    done = await installer.wait()
    assert done is not None
    return done


async def test_install_runs_uv_with_the_pinned_versions(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """uv makes the environment with Python 3.12 and installs exactly the
    pinned vLLM, with nothing from the agent's own uv settings."""
    monkeypatch.setenv("UV_INDEX_URL", "https://elsewhere.invalid/simple")
    uv = FakeUv(tmp_path / "uv")
    installer = _installer(tmp_path, uv)
    done = await _install(installer, _plan(None, compiler))
    assert done.state is State.done, done.error

    pinned = vllm_managed.pins().vllm
    venv_call, pip_call = uv.calls()
    assert venv_call["args"][:4] == ["venv", "--no-config", "--python", "3.12"]
    assert pip_call["args"][:3] == ["pip", "install", "--no-config"]
    assert f"vllm=={pinned}" in pip_call["args"]
    assert "--index" not in pip_call["args"] and "--torch-backend=auto" not in pip_call["args"]
    for call in (venv_call, pip_call):
        assert call["env"]["UV_NO_CONFIG"] == "1"
        assert "UV_INDEX_URL" not in call["env"]
        assert call["env"]["UV_PYTHON_PREFERENCE"] == "only-managed"

    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    current = store.current()
    assert current is not None and current.version == pinned
    assert current.binary == store.build_dir(pinned) / "venv" / "bin" / "vllm"
    python = vllm_managed.read_python(current.directory)
    assert python is not None
    assert (python.packageVersion, python.torchVersion, python.pythonVersion) == (
        pinned,
        "2.14.0+cu130",
        "3.12.8",
    )
    assert python.accelerator is not None and python.accelerator.value == "cuda"
    assert not (store.build_dir(pinned) / ".uv-cache").exists(), "uv's cache is not kept"
    record = json.loads((current.directory / "install.json").read_text(encoding="utf-8"))
    assert record["cCompiler"] == compiler


async def test_two_versions_are_kept_and_the_previous_is_removed_third(
    tmp_path: Path, compiler: str
) -> None:
    uv = FakeUv(tmp_path / "uv")
    installer = _installer(tmp_path, uv)
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    assert (await _install(installer, _plan("0.1.0", compiler))).state is State.done
    assert (await _install(installer, _plan("0.2.0", compiler))).state is State.done
    # A second install stages its version; the first stays in use.
    assert store.in_use().version == "0.1.0"
    assert {b.version for b in store.list_builds()} == {"0.1.0", "0.2.0"}
    # An update moves to it: 0.1.0 is the previous version, kept.
    store.set_in_use("0.2.0")
    assert {b.version for b in store.list_builds()} == {"0.1.0", "0.2.0"}
    # A third install removes the oldest, so two are on disk.
    assert (await _install(installer, _plan("0.3.0", compiler))).state is State.done
    assert {b.version for b in store.list_builds()} == {"0.2.0", "0.3.0"}
    assert store.in_use().version == "0.2.0"


async def test_an_install_keeps_every_version_a_runtime_runs(tmp_path: Path, compiler: str) -> None:
    """The review's probe: a runtime still runs 0.1.0 (its drain was
    cancelled) while 0.2.0 is in use. Installing 0.3.0 removes the previous
    version only when nothing runs from it."""
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    uv = FakeUv(tmp_path / "uv")
    installer = _installer(tmp_path, uv)
    await _install(installer, _plan("0.1.0", compiler))
    await _install(installer, _plan("0.2.0", compiler))
    store.set_in_use("0.2.0")
    installer.running_versions = lambda: {"0.1.0", "0.2.0"}
    assert (await _install(installer, _plan("0.3.0", compiler))).state is State.done
    assert {b.version for b in store.list_builds()} == {"0.1.0", "0.2.0", "0.3.0"}


def test_turning_keep_previous_off_removes_the_previous_vllm(
    app: Any, authed_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting says what is on disk: off, the previous version goes now,
    not at the next update."""
    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "engines"))
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    _managed_build(tmp_path / "engines", "0.1.0")
    _managed_build(tmp_path / "engines", "0.2.0")
    store.set_in_use("0.1.0")
    store.set_in_use("0.2.0")
    kept = authed_client.patch("/v1/config", json={vllm_managed.CONFIG_KEEP_PREVIOUS: True})
    assert kept.is_success, kept.text
    assert {b.version for b in store.list_builds()} == {"0.1.0", "0.2.0"}
    off = authed_client.patch("/v1/config", json={vllm_managed.CONFIG_KEEP_PREVIOUS: False})
    assert off.is_success, off.text
    assert [b.version for b in store.list_builds()] == ["0.2.0"]


def test_a_compiler_setting_eugene_cannot_run_is_refused_not_stored(
    app: Any, authed_client: Any, tmp_path: Path, compiler: str
) -> None:
    """A typo would stop every vLLM start: it is refused, and the setting
    keeps the compiler in effect."""
    first = authed_client.patch("/v1/config", json={vllm_managed.CONFIG_COMPILER: compiler})
    assert vllm_managed.CONFIG_COMPILER in first.json()["applied"], first.text
    typo = str(tmp_path / "bin" / "gccc")
    refused = authed_client.patch("/v1/config", json={vllm_managed.CONFIG_COMPILER: typo})
    body = refused.json()
    assert vllm_managed.CONFIG_COMPILER not in body["applied"]
    assert [r["key"] for r in body["rejected"]] == [vllm_managed.CONFIG_COMPILER]
    assert "gccc" in body["rejected"][0]["message"]
    assert app.state.agent_state.get_config(vllm_managed.CONFIG_COMPILER) == compiler
    cleared = authed_client.patch("/v1/config", json={vllm_managed.CONFIG_COMPILER: None})
    assert vllm_managed.CONFIG_COMPILER in cleared.json()["applied"]


def test_prune_keeps_what_runtimes_run(tmp_path: Path) -> None:
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    for version in ("0.1.0", "0.2.0", "0.3.0"):
        _managed_build(tmp_path / "engines", version)
    store.set_in_use("0.2.0")
    store.set_in_use("0.3.0")
    removed = vllm_managed.prune(store, keep_previous=False, running={"0.1.0"})
    assert removed == ["0.2.0"]
    assert {b.version for b in store.list_builds()} == {"0.1.0", "0.3.0"}


def test_eugene_in_a_container_is_not_offered_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eugene_plexus_agent import container_runtime

    monkeypatch.setattr(vllm_managed, "_on_linux", lambda: True)
    monkeypatch.setattr(container_runtime, "_inside_a_container", lambda: False)
    assert _OFFERED_HERE() is True
    monkeypatch.setattr(container_runtime, "_inside_a_container", lambda: True)
    assert _OFFERED_HERE() is False


def test_eugenes_own_account_runs_only_a_compiler_nobody_else_can_change(
    compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As `vllmBinary` is checked (row 8): every vLLM start runs it."""
    from eugene_plexus_agent import exec_trust

    monkeypatch.setattr(exec_trust, "own_account", lambda: True)
    monkeypatch.setattr(
        exec_trust,
        "untrusted",
        lambda path, instead="": f"Eugene's own account will not run {path}: dana can change it",
    )
    problem = vllm_managed.compiler_problem(compiler)
    assert problem is not None and "dana can change it" in problem


def test_the_compiler_is_looked_for_only_in_folders_nobody_else_can_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eugene_plexus_agent import exec_trust

    looked: list[Any] = []

    def which(name: str, path: Any = None) -> None:
        looked.append(path)

    monkeypatch.setattr(exec_trust, "search_path", lambda configured=None: "/usr/bin:/bin")
    monkeypatch.setattr(vllm_managed.shutil, "which", which)
    assert vllm_managed.find_compiler(_config()) is None
    assert looked and all(path == "/usr/bin:/bin" for path in looked)


def _orphan_uv(folder: Path) -> Any:
    """A process in its own session whose command line names `folder`, as
    the uv of an install an agent stopped mid-way."""
    import subprocess

    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)", str(folder / "venv")],
        start_new_session=True,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="process groups and /proc are Linux's")
async def test_a_reinstall_ends_the_uv_an_earlier_agent_left_running(
    tmp_path: Path, compiler: str
) -> None:
    """uv runs in its own session, so an agent that stops mid-install
    leaves it writing into the folder the next install clears."""
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    folder = store.build_dir("0.35.0")
    folder.mkdir(parents=True)
    orphan = _orphan_uv(folder)
    try:
        (folder / ".uv.pid").write_text(str(orphan.pid), encoding="utf-8")
        uv = FakeUv(tmp_path / "uv")
        done = await _install(_installer(tmp_path, uv), _plan("0.35.0", compiler))
        assert done.state is State.done, done.error
        assert orphan.wait(timeout=10) is not None
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait()


async def test_a_missing_wheel_names_the_platform_and_the_fix(
    tmp_path: Path, compiler: str
) -> None:
    uv = FakeUv(tmp_path / "uv")
    uv.fail(
        {
            "pip": {
                "rc": 1,
                "leave": True,
                "out": (
                    "  x No solution found when resolving dependencies:\n"
                    "  `-> Because vllm==0.35.0 has no wheels with a matching platform tag "
                    "(e.g., `manylinux_2_17_x86_64`) and you require vllm==0.35.0, we can "
                    "conclude that your requirements are unsatisfiable.\n\n"
                    "      hint: Wheels are available for `vllm` (v0.35.0) on the following "
                    "platforms: `manylinux_2_28_aarch64`, `manylinux_2_28_x86_64`\n"
                ),
            }
        }
    )
    installer = _installer(tmp_path, uv)
    done = await _install(installer, _plan("0.35.0", compiler))
    assert done.state is State.failed
    assert "vLLM 0.35.0 has no build for this machine" in done.error
    assert "glibc 2.28 or newer" in done.error and "container" in done.error
    assert "manylinux_2_28_x86_64" in done.error, "uv's own hint is kept"
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    assert not store.build_dir("0.35.0").exists(), "the half-made environment is removed"
    assert store.current() is None


async def test_a_full_disk_names_the_space_and_removes_the_half_install(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv = FakeUv(tmp_path / "uv")
    uv.fail(
        {
            "pip": {
                "rc": 2,
                "leave": True,
                "out": "error: Failed to install: torch (No space left on device (os error 28))\n",
            }
        }
    )
    installer = _installer(tmp_path, uv)
    target = ManagedStore(tmp_path / "engines", EngineKind.vllm).build_dir("0.35.0")
    # Full while the half-made environment is there; 30 GB once it is gone.
    monkeypatch.setattr(
        vllm_managed,
        "_free_bytes",
        lambda _path: 0 if target.exists() else 30 * 1024**3,
    )
    done = await _install(installer, _plan("0.35.0", compiler))
    assert done.state is State.failed
    assert "(30.0 GB free now)" in done.error, done.error
    assert "filled up while vLLM 0.35.0 installed" in done.error
    assert "Free space, then install again" in done.error
    assert not ManagedStore(tmp_path / "engines", EngineKind.vllm).build_dir("0.35.0").exists()


async def test_too_little_free_space_stops_before_uv_runs(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vllm_managed, "_free_bytes", lambda _path: 3 * 1024**3)
    uv = FakeUv(tmp_path / "uv")
    done = await _install(_installer(tmp_path, uv), _plan("0.35.0", compiler))
    assert done.state is State.failed
    assert "needs 25 GB free to install" in done.error and "3.0 GB" in done.error
    assert uv.calls() == []


async def test_a_half_finished_install_is_never_current(tmp_path: Path, compiler: str) -> None:
    """A folder with no install.json (a crash part-way) is never a build, and
    the next install of that version clears it and builds it whole."""
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    leftover = store.build_dir("0.35.0") / "venv" / "bin"
    leftover.mkdir(parents=True)
    (leftover / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")
    assert store.current() is None and store.list_builds() == []
    uv = FakeUv(tmp_path / "uv")
    done = await _install(_installer(tmp_path, uv), _plan("0.35.0", compiler))
    assert done.state is State.done, done.error
    current = store.current()
    assert current is not None and current.version == "0.35.0"


async def test_an_install_clears_what_an_earlier_one_left_unfinished(
    tmp_path: Path, compiler: str
) -> None:
    """An agent stopped mid-install leaves a version folder with no record:
    the next install of any version removes it, and nothing else."""
    store = ManagedStore(tmp_path / "engines", EngineKind.vllm)
    leftover = store.build_dir("0.34.0") / "venv"
    leftover.mkdir(parents=True)
    other = store.directory / "notes"
    other.mkdir()
    uv = FakeUv(tmp_path / "uv")
    done = await _install(_installer(tmp_path, uv), _plan("0.35.0", compiler))
    assert done.state is State.done, done.error
    assert not store.build_dir("0.34.0").exists()
    assert other.is_dir()


async def test_an_installed_version_is_not_installed_again(tmp_path: Path, compiler: str) -> None:
    """The environment a runtime may be running from is never rewritten."""
    uv = FakeUv(tmp_path / "uv")
    installer = _installer(tmp_path, uv)
    await _install(installer, _plan("0.35.0", compiler))
    calls = len(uv.calls())
    done = await _install(installer, _plan("0.35.0", compiler))
    assert done.state is State.failed and "installed already" in done.error
    assert len(uv.calls()) == calls
    assert ManagedStore(tmp_path / "engines", EngineKind.vllm).current() is not None


def test_a_missing_compiler_stops_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No compiler set and none on PATH: the plan is refused with the
    words the page shows, so nothing is fetched or run."""
    monkeypatch.setattr(vllm_managed.shutil, "which", lambda _name, path=None: None)
    refused = vllm_managed.plan(CUDA, version=None, get_config=_config(), compiler=None)
    assert isinstance(refused, Unavailable)
    assert refused.reason == vllm_managed.COMPILER_MISSING
    # A path that is not there is refused too, naming it.
    gone = str(tmp_path / "no-such-cc")
    refused = vllm_managed.plan(CUDA, version=None, get_config=_config(), compiler=gone)
    assert isinstance(refused, Unavailable) and gone in refused.reason
    # The offer itself is still described, so the page can ask for the path.
    offer = vllm_managed.plan(
        CUDA, version=None, get_config=_config(), compiler=None, require_compiler=False
    )
    assert isinstance(offer, vllm_managed.VllmPlan) and offer.compiler is None


async def test_an_installer_given_no_compiler_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows runners carry a gcc on PATH: this machine has none.
    monkeypatch.setattr(vllm_managed.shutil, "which", lambda _name, path=None: None)
    uv = FakeUv(tmp_path / "uv")
    offer = vllm_managed.plan(
        CUDA, version=None, get_config=_config(), compiler=None, require_compiler=False
    )
    assert isinstance(offer, vllm_managed.VllmPlan)
    done = await _install(_installer(tmp_path, uv), offer)
    assert done.state is State.failed and done.error == vllm_managed.COMPILER_MISSING
    assert uv.calls() == []


def test_the_compiler_on_path_is_offered_and_the_setting_wins(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        vllm_managed.shutil, "which", lambda name, path=None: compiler if name == "gcc" else None
    )
    assert vllm_managed.find_compiler(_config()) == str(Path(compiler).absolute())
    assert vllm_managed.find_compiler(_config(vllmCCompiler="/opt/clang/bin/clang")) == (
        "/opt/clang/bin/clang"
    )


@pytest.mark.parametrize(
    "version",
    [
        "latest",
        "0.35.0 --index-url http://x",
        "../0.35.0",
        "0.35",
        "0.35.0+rocm",
        # Digits, but not ASCII ones: Python's `\d` takes them.
        "\u0663.\u0663.\u0663",
    ],
)
def test_a_version_that_is_not_a_release_is_refused(version: str, compiler: str) -> None:
    refused = vllm_managed.plan(CUDA, version=version, get_config=_config(), compiler=compiler)
    assert isinstance(refused, Unavailable) and "not a vLLM release number" in refused.reason


def test_a_driver_older_than_cuda_13_names_the_fix(compiler: str) -> None:
    old = CUDA.model_copy(update={"acceleratorVersion": "12.8"})
    refused = vllm_managed.plan(old, version=None, get_config=_config(), compiler=compiler)
    assert isinstance(refused, Unavailable)
    assert "supports CUDA up to 12.8" in refused.reason and "R580" in refused.reason
    assert "container" in refused.reason


def test_amd_gets_amds_build_and_the_owners_index_is_used_as_is(compiler: str) -> None:
    amd = CUDA.model_copy(update={"accelerator": Accelerator.rocm, "acceleratorVersion": None})
    made = vllm_managed.plan(amd, version=None, get_config=_config(), compiler=compiler)
    assert isinstance(made, vllm_managed.VllmPlan)
    pins = vllm_managed.pins()
    assert made.recipe.requirement == f"vllm=={pins.vllm}+{pins.rocm_variant}"
    assert made.recipe.python == pins.rocm_python and made.recipe.untested
    assert made.recipe.index == f"https://wheels.vllm.ai/rocm/{pins.vllm}/{pins.rocm_variant}"
    cpu = CUDA.model_copy(update={"accelerator": Accelerator.none})
    assert isinstance(
        vllm_managed.plan(cpu, version=None, get_config=_config(), compiler=compiler), Unavailable
    )
    indexed = vllm_managed.plan(
        cpu,
        version="0.0.1",
        get_config=_config(vllmPackageIndex="http://127.0.0.1:9/simple"),
        compiler=compiler,
    )
    assert isinstance(indexed, vllm_managed.VllmPlan)
    assert indexed.recipe.index == "http://127.0.0.1:9/simple"


def test_windows_and_macos_are_not_offered(monkeypatch: pytest.MonkeyPatch, compiler: str) -> None:
    monkeypatch.setattr(vllm_managed, "offered_here", lambda: False)
    refused = vllm_managed.plan(CUDA, version=None, get_config=_config(), compiler=compiler)
    assert isinstance(refused, Unavailable) and "Linux only" in refused.reason


def test_the_uv_pin_is_checked_against_its_own_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A uv archive whose bytes do not match the pinned SHA-256 is refused,
    and nothing of it is kept."""
    from eugene_plexus_agent.engines import acquisition

    def download(asset: Any, target: Path, progress: Any) -> None:
        target.write_bytes(b"not uv")

    monkeypatch.setattr(vllm_managed, "_download", download)
    monkeypatch.setattr(vllm_managed, "_machine", lambda: "x86_64")
    progress = acquisition._Progress(engine=EngineKind.vllm)
    with pytest.raises(acquisition.AcquisitionError, match="failed verification"):
        vllm_managed.ensure_uv(tmp_path, progress)
    assert not vllm_managed.uv_path(tmp_path).exists()
    assert not any((tmp_path / "uv").iterdir())


# --- the runtime -----------------------------------------------------------------


def _managed_build(root: Path, version: str = "0.35.0") -> Path:
    store = ManagedStore(root, EngineKind.vllm)
    directory = store.build_dir(version)
    (directory / "venv" / "bin").mkdir(parents=True)
    binary = directory / "venv" / "bin" / "vllm"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    (directory / "install.json").write_text(
        json.dumps({"version": version, "variant": "cuda", "binary": "venv/bin/vllm"}),
        encoding="utf-8",
    )
    return binary


def _planner(spec_fields: dict[str, Any], **config: Any) -> Any:
    import logging

    from eugene_plexus_agent._generated.models import RuntimeSpec
    from eugene_plexus_agent.engines.vllm import VllmAdapter
    from eugene_plexus_agent.runtimes import _RuntimePlanner

    spec = RuntimeSpec.model_validate(
        {"name": "qwen", "engine": "vllm", "modelPath": "model", "port": 19020, **spec_fields}
    )
    values = {"allowUnrestrictedEngineLaunch": True, **config}
    return _RuntimePlanner(spec, VllmAdapter(), logging.getLogger("test"), values.get)


def test_the_chosen_compiler_becomes_cc(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vllmCCompiler` reaches each vLLM it starts as CC, over the agent's
    own CC; the runtime's `env` still wins, as an expert's override."""
    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "engines"))
    monkeypatch.setenv("CC", "/usr/bin/ambient-cc")
    binary = _managed_build(tmp_path / "engines")
    plan = _planner({}, vllmCCompiler=compiler).plan()
    assert plan.argv[0] == str(binary)
    assert plan.env["CC"] == compiler
    own = _planner({"env": {"CC": "/opt/mine/cc"}}, vllmCCompiler=compiler).plan()
    assert own.env["CC"] == "/opt/mine/cc"


def test_a_compiler_that_is_gone_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eugene_plexus_agent.supervisor import SpawnPlanError

    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "engines"))
    _managed_build(tmp_path / "engines")
    gone = str(tmp_path / "no-such-cc")
    with pytest.raises(SpawnPlanError, match="no-such-cc"):
        _planner({}, vllmCCompiler=gone).plan()


def test_source_decides_between_eugenes_vllm_and_my_own(
    tmp_path: Path, compiler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eugene_plexus_agent.supervisor import SpawnPlanError

    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "engines"))
    monkeypatch.setattr("shutil.which", lambda _name: None)
    # Installed by Eugene, with none installed: refused, naming the Engines page.
    with pytest.raises(SpawnPlanError, match="Engines page"):
        _planner({"flags": {"source": "managed"}}).plan()
    binary = _managed_build(tmp_path / "engines")
    assert _planner({"flags": {"source": "managed"}}).plan().argv[0] == str(binary)
    # Unset: Eugene's vLLM when there is one.
    assert _planner({}).plan().argv[0] == str(binary)
    # My own vLLM never quietly runs Eugene's.
    with pytest.raises(SpawnPlanError, match="vllmBinary"):
        _planner({"flags": {"source": "binary"}}).plan()
    # Where Eugene installs no vLLM, a profile set to its vLLM is told so,
    # and not to install it on the Engines page.
    monkeypatch.setattr(vllm_managed, "offered_here", lambda: False)
    with pytest.raises(SpawnPlanError) as refused:
        _planner({"flags": {"source": "managed"}}).plan()
    assert "Linux only" in str(refused.value)
    assert "Install vLLM on this machine's Engines page" not in str(refused.value)


# --- the install route ------------------------------------------------------------


@pytest.fixture
def _route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[vllm_managed.VllmPlan]:
    """The install route on a CUDA 13 Linux host; the installer records the
    plan it was handed instead of running uv."""
    from eugene_plexus_agent import runtimes

    started: list[vllm_managed.VllmPlan] = []

    def start(self: vllm_managed.VllmInstaller, plan: vllm_managed.VllmPlan) -> Any:
        started.append(plan)
        return {"engine": "vllm", "state": "resolving", "version": plan.version}

    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "engines"))
    monkeypatch.setattr(runtimes, "detect_host", lambda: CUDA)
    monkeypatch.setattr(vllm_managed.VllmInstaller, "start", start)
    monkeypatch.setattr(vllm_managed.shutil, "which", lambda _name, path=None: None)
    runtimes._VLLM_MANAGED.clear()
    yield started
    runtimes._VLLM_MANAGED.clear()


def test_the_install_route_waits_for_a_compiler(
    app: Any, authed_client: Any, compiler: str, _route: list[vllm_managed.VllmPlan]
) -> None:
    """No compiler on PATH and none set: the install does not start, and
    the answer is the page's sentence. Named: it starts, and the setting
    reads back as the compiler in effect."""
    refused = authed_client.post("/v1/engines/vllm/install", json={})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"]["detail"] == vllm_managed.COMPILER_MISSING
    assert _route == []

    started = authed_client.post("/v1/engines/vllm/install", json={"cCompiler": compiler})
    assert started.status_code in (200, 202), started.text
    assert [p.compiler for p in _route] == [compiler]
    assert app.state.agent_state.get_config(vllm_managed.CONFIG_COMPILER) == compiler
    engines = authed_client.get("/v1/engines").json()
    vllm = next(e for e in engines["engines"] if e["engine"] == "vllm")
    assert vllm["acquisition"]["cCompiler"] == compiler


def test_an_operations_token_cannot_name_the_compiler(
    app: Any, client: Any, compiler: str, _route: list[vllm_managed.VllmPlan]
) -> None:
    """The compiler is a program every vLLM start runs: only the owner
    names it, even for a person who may install engines."""
    from .conftest import FakeRoot, enroll_app
    from .test_operations_gates import MACHINES, _bearer, _operations_token, _reissue

    found = FakeRoot()
    enroll_app(app, found, "gpu-a")
    _reissue(app, found)
    headers = _bearer(_operations_token(found, MACHINES))
    refused = client.post("/v1/engines/vllm/install", json={"cCompiler": compiler}, headers=headers)
    assert refused.status_code == 403, refused.text
    assert _route == []
    assert app.state.agent_state.get_config(vllm_managed.CONFIG_COMPILER) is None
