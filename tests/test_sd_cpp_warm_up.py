"""Row 67a-4: stable-diffusion.cpp reads only under its model roots, and is
`ready` only once it has made one picture.

Read off sd-server at `master-1206-baf0da0`: its file-access policy
(`async_jobs.cpp` `allowed_dgl_path`, `configure_server_file_access`) lets it
open a file only under a `--model-dir` root, `--lora-model-dir` or
`--hires-upscalers-dir`; and `--eager-load` only reads the files early: the
weights reach the card at the first picture (measured on the RTX 5090, #149).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from eugene_plexus_agent import companions, orphan_kill, process_signals, process_tree
from eugene_plexus_agent._generated.models import (
    LoraStackEntry,
    Origin,
    RuntimeSpec,
    RuntimeStatus,
)
from eugene_plexus_agent.engines import sd_cpp
from eugene_plexus_agent.engines.base import DiscoveredBinary, Ready
from eugene_plexus_agent.engines.sd_cpp import SdCppAdapter
from eugene_plexus_agent.runtimes import RuntimeSupervisor, _RuntimePlanner
from eugene_plexus_agent.supervisor import ProcessState, SpawnPlan, SupervisedProcess


def _spec(**fields: Any) -> RuntimeSpec:
    base: dict[str, Any] = {
        "name": "sd-turbo",
        "engine": "sd_cpp",
        "modelPath": "/srv/models/sd-turbo/sd_turbo.gguf",
        "port": 18500,
    }
    base.update(fields)
    return RuntimeSpec.model_validate(base)


def _roots(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, word in enumerate(argv) if word == "--model-dir"]


# --------------------------------------------------------------------------- #
# The model roots
# --------------------------------------------------------------------------- #


def test_each_library_folder_is_a_model_root_after_the_runtimes_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sd-server refuses a LoRA path outside its model roots ("file model read
    denied"), so each Library folder, as this node opens it, is a root: the
    same paths the companion is handed as `imageLibraryFolders`. The runtime's
    own empty folder stays the first (sd-server's primary root)."""
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    monkeypatch.setattr(companions, "_local_path", lambda p: p.replace("/srv/models", "/mnt/m"))
    monkeypatch.setattr(companions, "_library_folders", lambda: ["/srv/models", "/srv/more"])
    argv = SdCppAdapter().build_argv(
        _spec(),
        DiscoveredBinary(path=tmp_path / "sd-server", origin=Origin.managed),
        18500,
    )
    roots = _roots(argv)
    assert len(roots) == 3, argv
    own = Path(roots[0])
    assert own.is_relative_to(tmp_path / "engines")
    assert own.is_dir() and not any(own.iterdir())
    assert roots[1:] == ["/mnt/m", "/srv/more"]
    managed = companions.companion_overrides(_spec())
    assert [entry.split("\t")[1] for entry in managed["imageLibraryFolders"]] == roots[1:]
    # No LoRA folder of its own, and never a download into a root.
    assert "--lora-model-dir" not in argv
    assert "--autodl" not in argv


def test_a_profile_lora_opened_from_a_node_copy_gets_its_own_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile LoRA this node opens from its own copy lies in no Library
    folder; its folder is a root too, or sd-server would refuse it. One in a
    Library folder adds nothing."""
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    library = tmp_path / "library"
    copies = tmp_path / "copies" / "abc"
    monkeypatch.setattr(companions, "_local_path", lambda p: p)
    monkeypatch.setattr(companions, "_library_folders", lambda: [str(library)])
    spec = _spec(
        loras=[
            LoraStackEntry(path=str(library / "loras" / "ink.safetensors"), weight=0.8),
            LoraStackEntry(path=str(copies / "style.safetensors"), weight=1.0),
        ]
    )
    argv = SdCppAdapter().build_argv(
        spec, DiscoveredBinary(path=tmp_path / "sd-server", origin=Origin.managed), 1
    )
    assert _roots(argv)[1:] == [str(library), str(copies)]


def test_no_library_folders_known_keeps_the_one_empty_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    monkeypatch.setattr(companions, "_library_folders", None)
    argv = SdCppAdapter().build_argv(
        _spec(), DiscoveredBinary(path=tmp_path / "sd-server", origin=Origin.managed), 1
    )
    assert len(_roots(argv)) == 1


@pytest.mark.parametrize("slot", ["lora_model_dir", "hires_upscalers_dir", "output_dir"])
def test_a_slot_never_widens_what_sd_server_reads_or_writes(slot: str) -> None:
    """The flags that set sd-server's other file roots are Eugene's, like
    `--model-dir`: a slot may only add a model file."""
    spec = _spec(slots={slot: "/srv/models"})
    problem = SdCppAdapter().declaration_problem(spec)
    assert problem is not None and "is not an image model part" in problem


# --------------------------------------------------------------------------- #
# The warm-up picture
# --------------------------------------------------------------------------- #


class SdServer:
    """sd-server's capabilities and its A1111-style txt2img route."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []
        self.answer: httpx.Response = httpx.Response(
            200, json={"images": ["iVBORw0KGgo="], "parameters": {}, "info": "{}"}
        )
        self.min_side = 64
        self.multiple = 8

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.asked.append((path, body))
        if path == "/sdcpp/v1/models/status":
            return httpx.Response(200, json={"state": "configured"})
        if path == "/sdcpp/v1/capabilities":
            return httpx.Response(
                200,
                json={
                    "limits": {"min_width": self.min_side, "min_height": self.min_side},
                    "runtime": {"runtime_recipe": {"size_multiple": self.multiple}},
                },
            )
        if path == "/sdapi/v1/txt2img":
            return self.answer
        return httpx.Response(404, json={"error": "no route"})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> SdServer:
    engine = SdServer()
    client = httpx.AsyncClient(transport=httpx.MockTransport(engine.handler))
    monkeypatch.setattr(sd_cpp, "_probe_client", lambda: client)
    return engine


async def test_the_warm_up_is_one_smallest_picture_that_keeps_nothing(server: SdServer) -> None:
    """One step at the smallest size the model takes, on sd-server's
    synchronous route: the native job route keeps a finished job and its
    picture for ten minutes, this one keeps nothing once it answers."""
    assert SdCppAdapter.warms_up is True
    assert await SdCppAdapter().warm_up("http://127.0.0.1:18500") is None
    [body] = [b for p, b in server.asked if p == "/sdapi/v1/txt2img"]
    assert body["steps"] == 1
    assert (body["width"], body["height"]) == (64, 64)
    assert body["batch_size"] == 1
    assert body["prompt"]
    assert not any(p.startswith("/sdcpp/v1/img_gen") for p, _ in server.asked)


async def test_the_warm_up_size_follows_the_models_own_limits(server: SdServer) -> None:
    server.min_side = 100
    server.multiple = 16
    assert await SdCppAdapter().warm_up("http://127.0.0.1:18500") is None
    body = server.asked[-1][1]
    assert (body["width"], body["height"]) == (112, 112)


@pytest.mark.parametrize(
    ("answer", "words"),
    [
        (
            httpx.Response(500, json={"error": "failed to allocate CUDA0 buffer of size 4096"}),
            "failed to allocate CUDA0 buffer of size 4096",
        ),
        (
            httpx.Response(500, json={"error": "server_error", "message": "tensor not found"}),
            "tensor not found",
        ),
        (httpx.Response(200, json={"images": []}), "no picture"),
    ],
)
async def test_a_failed_warm_up_names_sd_servers_own_answer(
    server: SdServer, answer: httpx.Response, words: str
) -> None:
    server.answer = answer
    error = await SdCppAdapter().warm_up("http://127.0.0.1:18500")
    assert error is not None and words in error


# --------------------------------------------------------------------------- #
# The supervisor: loading until the warm-up is done
# --------------------------------------------------------------------------- #


class FakeProcess:
    state = ProcessState.starting
    pid = 4242
    last_error: str | None = None
    supervising = True
    stopping = False
    spawns = 1
    last_argv = ("/engines/sd-server",)

    def __init__(self) -> None:
        self.last_restart = datetime.now(UTC)
        self.failed: list[str] = []
        self.output_tail = ""

    def observe_readiness(self, ready: bool) -> None:
        pass

    async def fail_start(self, reason: str) -> None:
        self.failed.append(reason)

    async def stop(self) -> None:
        self.supervising = False


def _supervised(
    monkeypatch: pytest.MonkeyPatch, warm_up: Any
) -> tuple[RuntimeSupervisor, RuntimeSpec, FakeProcess]:
    spec = _spec()
    supervisor = RuntimeSupervisor(get_config={}.get)
    adapter = SdCppAdapter()
    supervisor._planners[spec.name] = _RuntimePlanner(
        spec, adapter, logging.getLogger("test"), {}.get
    )
    process = FakeProcess()
    supervisor._processes[spec.name] = process  # type: ignore[assignment]
    monkeypatch.setattr("eugene_plexus_agent.runtimes.adapter_for", lambda _: adapter)

    async def answers(*_args: object, **_kwargs: object) -> Ready:
        return Ready()

    monkeypatch.setattr(adapter, "probe_readiness", answers)
    monkeypatch.setattr(adapter, "warm_up", warm_up)
    return supervisor, spec, process


async def test_the_runtime_is_loading_until_its_first_picture_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The port answers at once (status `configured`) while nothing is on the
    card yet; the runtime stays `loading` until the warm-up answers."""
    release = asyncio.Event()
    calls: list[str] = []

    async def warm_up(base_url: str) -> str | None:
        calls.append(base_url)
        await release.wait()
        return None

    supervisor, spec, _process = _supervised(monkeypatch, warm_up)
    await supervisor._probe_one(spec)
    assert supervisor.compose(spec).status is RuntimeStatus.loading
    await asyncio.sleep(0.01)
    await supervisor._probe_one(spec)
    assert supervisor.compose(spec).status is RuntimeStatus.loading
    release.set()
    await asyncio.sleep(0.01)
    await supervisor._probe_one(spec)
    assert supervisor.compose(spec).status is RuntimeStatus.ready
    # Once per run: a ready runtime is never warmed again.
    await supervisor._probe_one(spec)
    assert calls == ["http://127.0.0.1:18500"]


async def test_a_failed_warm_up_is_a_failed_start_naming_its_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def warm_up(base_url: str) -> str | None:
        return "stable-diffusion.cpp could not make its first picture: 500 out of memory"

    supervisor, spec, process = _supervised(monkeypatch, warm_up)
    for _ in range(5):
        await supervisor._probe_one(spec)
        await asyncio.sleep(0.01)
    assert len(process.failed) == 1
    assert "500 out of memory" in process.failed[0]
    assert supervisor.compose(spec).status is not RuntimeStatus.ready


async def test_a_warm_up_failure_ends_the_process_as_a_crash_with_that_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The supervision loop: the process is stopped, reported `crashed` with
    the warm-up's words (never "exited cleanly"), and not tried again."""
    procs: list[Any] = []

    class Proc:
        pid = 4242
        stdout = None

        def __init__(self) -> None:
            self.returncode: int | None = None
            self._done = asyncio.Event()

        async def wait(self) -> int:
            await self._done.wait()
            assert self.returncode is not None
            return self.returncode

        def terminate(self) -> None:
            # A clean exit, as SIGTERM often is: still a failed start.
            self.returncode = 0
            self._done.set()

        def kill(self) -> None:
            self.terminate()

    async def create(*_args: Any, **_kwargs: Any) -> Proc:
        procs.append(Proc())
        return procs[-1]

    class Planner:
        name = "sd-turbo"
        log_prefix = "[engine: sd-turbo] "

        def plan(self) -> SpawnPlan:
            return SpawnPlan(argv=["/engines/sd-server"], env={})

        def on_crash_threshold(self) -> bool:
            return False

        def reset(self) -> None:
            pass

        def explain_exit(self, _code: int, _tail: str) -> str | None:
            return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(process_signals, "request_stop", lambda proc, **_kw: proc.terminate())
    monkeypatch.setattr(process_tree, "snapshot", lambda _pid: [])
    monkeypatch.setattr(orphan_kill, "windows_job", lambda: None)
    sp = SupervisedProcess(Planner(), logging.getLogger("test"), stop_on_startup_crash=True)  # type: ignore[arg-type]
    sp.start()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if procs:
            break
    await sp.fail_start("stable-diffusion.cpp could not make its first picture: out of memory")
    for _ in range(200):
        await asyncio.sleep(0.01)
        if not sp.supervising:
            break
    assert sp.state is ProcessState.crashed
    assert sp.last_error is not None
    assert sp.last_error.startswith(
        "stable-diffusion.cpp could not make its first picture: out of memory"
    )
    assert len(procs) == 1, "a failed start is not tried again by itself"
    await sp.stop()
