"""Prepared models, truthful readiness and ownership, without a GPU."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from eugene_plexus_agent._generated.models import EngineKind, HostAccelerator, Origin, RuntimeSpec
from eugene_plexus_agent.engines import strata, strata_models
from eugene_plexus_agent.engines.acquisition import (
    AcquisitionError,
    AcquisitionPlan,
    EngineInstaller,
    ManagedStore,
    Unavailable,
)
from eugene_plexus_agent.engines.base import DiscoveredBinary, Loading, NotAnswering, Ready
from eugene_plexus_agent.engines.strata_install import plan
from eugene_plexus_agent.runtimes import _RuntimePlanner, validate_spec
from eugene_plexus_agent.supervisor import SpawnPlanError


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from .strata_fakes import cuda, snap

    monkeypatch.setattr(
        strata, "detect_devices", lambda: snap(cuda(24, index=0), cuda(16, index=2)), raising=False
    )
    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path / "owned"))
    root = tmp_path / "borrowed"
    server = root / "serve/server.py"
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    native = root / "engine" / ("strata.exe" if os.name == "nt" else "strata")
    for f in (server, python, native):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    dll = root / ".venv/Lib/site-packages/nvidia/cu13/bin/x86_64/cublas64_13.dll"
    dll.parent.mkdir(parents=True)
    dll.touch()
    models = tmp_path / "models"
    models.mkdir()
    (models / "pack").mkdir()
    (models / "shard.gguf").touch()
    tokenizer = models / "tokenizer"
    tokenizer.mkdir()
    for f in ("vocab.json", "merges.txt", "token_type.json"):
        (tokenizer / f).touch()
    cfg = {
        "exe": "do-not-execute.exe",
        "args": ["--pack", "pack", "--native", "shard.gguf", "--max-context", "8192"],
        "tokenizer": "tokenizer",
    }
    config = models / "qwen.json"
    config.write_text(json.dumps(cfg))
    return root, server, config, cfg


@pytest.mark.parametrize("card_count", [0, 1, 2])
@pytest.mark.parametrize("flags", [None, {}, {"speedProjection": "off", "layerSplit": "auto"}])
def test_start_without_card_choices_keeps_automatic_launch_defaults(
    authed_client, prepared, monkeypatch, card_count, flags
):
    from .conftest import fake_devices

    _, server, config, _ = prepared
    original = config.read_bytes()
    snapshot = fake_devices(count=card_count)
    monkeypatch.setattr(strata, "detect_devices", lambda: snapshot)
    authed_client.app.state.device_detector = lambda: snapshot
    authed_client.patch("/v1/config", json={"strataServer": str(server)})
    request = {
        "name": "automatic",
        "engine": "strata",
        "modelPath": str(_provenance(config.parent, entry=config.name)),
        "port": 18234,
        "autoStart": False,
        "autoDriver": False,
        "flags": flags,
    }
    created = authed_client.post("/v1/runtimes", json=request)
    assert created.status_code == 201, created.text
    started = authed_client.post("/v1/runtimes/automatic/start")
    assert started.status_code == 202, started.text

    adapter = strata.StrataAdapter()
    monkeypatch.setattr(
        adapter, "resolve_binary", lambda *a, **kw: DiscoveredBinary(server, Origin.configured)
    )
    launch = _RuntimePlanner(
        RuntimeSpec.model_validate(request), adapter, logging.getLogger("test")
    ).plan()
    saved = json.loads(Path(launch.argv[launch.argv.index("--config") + 1]).read_text())
    assert saved.get("gpu") == (0 if card_count else None)
    assert saved.get("layer_split") is None
    assert "--control-vector-scaled" not in saved["args"]
    assert launch.launch_settings == (
        {"speedProjection": "off", "gpus": [0], "layerSplit": None} if card_count else None
    )
    assert config.read_bytes() == original


def test_layer_split_is_accepted_and_validated(prepared):
    root, server, config, cfg = prepared
    cfg.update(gpu=[2, 0], layer_split=[24])
    cfg["args"].append("--remote-expert-opt")
    config.write_text(json.dumps(cfg))
    spec = RuntimeSpec(
        name="split", engine="strata", modelPath=str(_provenance(config.parent, entry=config.name))
    )
    saved = strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))
    assert saved["gpu"] == [2, 0]
    assert saved["layer_split"] == "24"
    assert "--remote-expert-opt" in saved["args"]
    assert strata.prepared_config(config, alias="a", root=root)["layer_split"] == "24"


@pytest.mark.parametrize(
    "flags,cause",
    [
        ({"gpus": [0, 7]}, "7"),
        ({"gpus": [0, 0]}, "duplicate"),
        ({"gpus": [True]}, "whole"),
        ({"gpus": []}, "nonempty"),
        ({"gpus": [0, 2], "layerSplit": "48"}, "48"),
        ({"gpus": [0, 2], "layerSplit": "1"}, "2"),
        ({"gpus": [0, 2], "layerSplit": "16,32"}, "boundary"),
        ({"gpus": [0], "layerSplit": "24"}, "several"),
        ({"speedProjection": "yes"}, "speedProjection"),
    ],
)
def test_invalid_strata_settings_name_the_cause(prepared, flags, cause):
    _, server, config, _ = prepared
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        flags=flags,
    )
    with pytest.raises(SpawnPlanError, match=cause):
        strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))


def test_launch_rechecks_selected_cards_each_time(prepared, monkeypatch):
    from .strata_fakes import cuda, snap

    _, server, config, _ = prepared
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        flags={"gpus": [2, 0]},
    )
    adapter, binary = strata.StrataAdapter(), DiscoveredBinary(server, Origin.configured)
    assert adapter.prepare_config(spec, binary)["gpu"] == [2, 0]
    monkeypatch.setattr(strata, "detect_devices", lambda: snap(cuda(24, index=0)))
    with pytest.raises(SpawnPlanError, match=r"2.*not.*present"):
        adapter.prepare_config(spec, binary)


@pytest.mark.parametrize("mode", ["off", "on", None])
def test_projection_launch_uses_local_vector_and_preserves_omitted_choice(prepared, mode):
    root, server, config, cfg = prepared
    vector = (
        root
        / "data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
    )
    vector.parent.mkdir(parents=True)
    vector.touch()
    cfg["args"] += [
        "--control-vector-scaled",
        "X:/other-node/Qwen3.8-Flash-Next-experimental-speed-projection.gguf:1.0",
        "--control-vector-layer-range",
        "4",
        "44",
        "--cvec-mode",
        "project",
        "--cvec-dir",
        "per-layer",
    ]
    cfg["sampling"] = {"experimental_speed_projection": True, "temperature": 0.6}
    config.write_text(json.dumps(cfg))
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        flags={} if mode is None else {"speedProjection": mode},
    )
    saved = strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))
    args = saved["args"]
    assert ("--control-vector-scaled" in args) is (mode != "off")
    if mode != "off":
        assert args[args.index("--control-vector-scaled") + 1] == f"{vector}:1.0"
    assert saved["sampling"]["temperature"] == 0.6
    assert saved["sampling"]["experimental_speed_projection"] is (mode != "off")


def test_projection_missing_local_asset_names_it(prepared):
    _, server, config, _ = prepared
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        flags={"speedProjection": "on"},
    )
    with pytest.raises(SpawnPlanError, match=r"projection.*missing"):
        strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))


def test_strata_gui_schema_preserves_inherited_settings():
    fields = {f.key: f for f in strata.StrataAdapter().flag_schema().fields}
    assert set(fields) == {"speedProjection", "gpus", "layerSplit"}
    assert all(f.default is None and "prepared" in f.unsetMeans.lower() for f in fields.values())
    projection = fields["speedProjection"]
    assert "changes answers" in projection.description.splitlines()[0].lower()
    assert "experimental" in projection.description.splitlines()[0].lower()
    assert "refusal-direction projection" in projection.description
    assert projection.enumValues == ["off", "on"]


def test_preparation_advertises_upstreams_projection_choices():
    for model in strata_models.SUPPORTED_MODELS:
        assert [str(m) for m in model.preparation.speedProjectionModes] == (
            ["off", "on"] if model.id.startswith(("coder-", "IQ", "Q2")) else ["off"]
        )


def test_fit_sums_the_cards_in_the_split():
    choice = strata_models.SETUP_CHOICES["IQ3_XXS"]
    fit = strata_models.setup_fit(choice, 27, [16, 16])
    assert fit.verdict.value == "split"
    assert "cards" in fit.words and "SSD" in fit.words
    # Each card loses 5 GiB; summing before that subtraction invents capacity.
    assert strata_models.setup_fit(choice, 27, [14, 14]).verdict.value == "no"
    assert strata_models.setup_fit(choice, 27, [16, None]).verdict.value == "unknown"


@pytest.mark.asyncio
async def test_effective_launch_is_only_the_successfully_spawned_snapshot(prepared, monkeypatch):
    from eugene_plexus_agent.runtimes import RuntimeSupervisor
    from eugene_plexus_agent.supervisor import SupervisedProcess

    from .test_supervisor import _FakeProcess

    _, server, config, _ = prepared
    original = config.read_bytes()
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        port=18234,
        flags={"gpus": [2, 0], "layerSplit": "24"},
    )
    adapter = strata.StrataAdapter()
    monkeypatch.setattr(
        adapter, "resolve_binary", lambda *a, **kw: DiscoveredBinary(server, Origin.configured)
    )
    planner = _RuntimePlanner(spec, adapter, logging.getLogger("test"))
    process = SupervisedProcess(planner=planner, log=logging.getLogger("test"))
    runtime = RuntimeSupervisor()
    runtime._processes[spec.name] = process
    runtime._planners[spec.name] = planner
    planner.plan()
    assert runtime.compose(spec).effectiveLaunch is None
    child = _FakeProcess()

    async def spawn(*args, **kwargs):
        child._finish(0)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    await process._spawn_once()
    observed = runtime.compose(spec).effectiveLaunch.model_dump(mode="json")
    assert observed == {"speedProjection": "off", "gpus": [2, 0], "layerSplit": "24"}
    config.write_text("{}")
    planner.spec = spec.model_copy(update={"flags": {"gpus": [0], "speedProjection": "on"}})
    assert runtime.compose(planner.spec).effectiveLaunch.model_dump(mode="json") == observed
    with pytest.raises(SpawnPlanError):
        planner.plan()
    assert runtime.compose(planner.spec).effectiveLaunch.model_dump(mode="json") == observed
    config.write_bytes(original)
    planner.spec = spec.model_copy(update={"flags": {"gpus": [0]}})

    async def cannot_spawn(*args, **kwargs):
        raise OSError("recorded process creation failure")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", cannot_spawn)
    await process._spawn_once()
    assert "recorded process creation failure" in process.last_error
    assert runtime.compose(planner.spec).effectiveLaunch.model_dump(mode="json") == observed


def test_the_gui_card_rows_resolve_to_ordered_inventory_ordinals(prepared, monkeypatch):
    _, server, config, _ = prepared
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    spec = RuntimeSpec(
        name="s",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        flags={"gpus": ["2", "0"]},
    )
    saved = strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))
    # Upstream child_env resets native visibility to 2,0; those cards become
    # native devices 0,1. Report the node's 2,0, not those remapped ordinals.
    assert saved["gpu"] == [2, 0] and saved["layer_split"] == "auto"


@pytest.mark.parametrize("sampling,expected", [(False, "off"), (True, "on"), (None, "on")])
def test_effective_projection_uses_the_launch_sampling_default(prepared, sampling, expected):
    from eugene_plexus_agent.engines.strata_settings import VECTOR, effective_launch

    root, server, config, cfg = prepared
    vector = root / VECTOR
    vector.parent.mkdir(parents=True)
    vector.touch()
    cfg["args"] += [
        "--control-vector-scaled",
        f"{vector}:1.0",
        "--control-vector-layer-range",
        "4",
        "44",
        "--cvec-mode",
        "project",
        "--cvec-dir",
        "per-layer",
    ]
    cfg["sampling"] = {"experimental_speed_projection": sampling}
    config.write_text(json.dumps(cfg))
    spec = RuntimeSpec(
        name="s", engine="strata", modelPath=str(_provenance(config.parent, entry=config.name))
    )
    saved = strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))
    assert effective_launch(saved).speedProjection.value == expected


def test_private_config_preserves_assets_and_assigns_distinct_aliases(prepared):
    root, server, config, _ = prepared
    original = config.read_bytes()
    adapter = strata.StrataAdapter()
    binary = DiscoveredBinary(server, Origin.configured)
    provenance = _provenance(config.parent, entry=config.name)
    for name in ("small", "large"):
        spec = RuntimeSpec(name=name, engine="strata", modelPath=str(provenance), modelAlias=name)
        argv = adapter.build_argv(spec, binary, 8123)
        saved = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
        assert argv[argv.index("--engine") + 1] == "strata"
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert saved["model_name"] == name
        assert Path(saved["exe"]).parent == root / "engine"
        assert Path(saved["args"][1]) == config.parent / "pack"
        assert saved["parallel"] == 1
        assert saved["lib_dirs"] == [str(root / ".venv/Lib/site-packages/nvidia/cu13/bin/x86_64")]
    assert config.read_bytes() == original


def test_prepared_setup_tuning_and_metadata_are_accepted(prepared):
    root, _, config, cfg = prepared
    cfg.update(gpu=0, gpus_asked=True, draft_vocab="en")
    cfg["args"] += ["--pool-workers", "8", "--pcie-frac", "0.5"]
    config.write_text(json.dumps(cfg))
    saved = strata.prepared_config(config, alias="a", root=root)
    assert saved["gpu"] == 0
    assert saved["args"][-4:] == ["--pool-workers", "8", "--pcie-frac", "0.5"]
    assert "draft_vocab" not in saved and "gpus_asked" not in saved


@pytest.mark.parametrize(
    "change",
    [
        {"before_load": "whoami"},
        {"mcp_servers": {"x": {"command": "whoami"}}},
        {"parallel": 9},
        {"parallel": True},
        {"parallel": 0},
        {"vision": {"exe": "x"}},
        {"args": ["--batch", "8"]},
        {"tokenizer": "missing"},
        {"env": {"PYTHONPATH": "untrusted"}},
    ],
)
def test_unsupported_or_missing_assets_refuse_before_spawn(prepared, change):
    root, _, config, cfg = prepared
    config.write_text(json.dumps({**cfg, **change}))
    with pytest.raises(SpawnPlanError):
        strata.prepared_config(config, alias="a", root=root)


@pytest.mark.parametrize("parallel", [1, 2, 4, 8])
def test_prepared_parallel_requests_are_preserved(prepared, parallel):
    root, _, config, cfg = prepared
    cfg["parallel"] = parallel
    config.write_text(json.dumps(cfg))
    saved = strata.prepared_config(config, alias="a", root=root)
    assert saved["parallel"] == parallel


@pytest.mark.parametrize("gpu", [False, True])
def test_vision_config_uses_owned_executable_and_portable_assets(prepared, gpu):
    root, _, config, cfg = prepared
    encoder = root / "engine" / ("strata-vision.exe" if os.name == "nt" else "strata-vision")
    encoder.touch()
    (config.parent / "mmproj.gguf").touch()
    cfg["args"].append("--vision")
    cfg["vision"] = {
        "exe": "do-not-execute.exe",
        "mmproj": "mmproj.gguf",
        "model": "shard.gguf",
        "gpu": gpu,
        "max_tokens": 300,
    }
    config.write_text(json.dumps(cfg))
    saved = strata.prepared_config(config, alias="a", root=root)
    assert saved["vision"] == {
        **cfg["vision"],
        "exe": str(encoder),
        "mmproj": str(config.parent / "mmproj.gguf"),
        "model": str(config.parent / "shard.gguf"),
    }
    assert config.parent / "mmproj.gguf" in strata.StrataAdapter().prepared_files(
        _provenance(config.parent, entry=config.name)
    )


@pytest.mark.anyio
@pytest.mark.parametrize("enabled", [False, True, "true", None])
async def test_readiness_reports_current_vision_capability(monkeypatch, enabled):
    def answer(request):
        body = {"service": "strata", "loaded": True, "max_context": 4096}
        if request.url.path == "/v1/status":
            body["vision"] = {"enabled": enabled, "available": True, "error": None}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        monkeypatch.setattr(strata, "probe_client", lambda: client)
        result = await strata.StrataAdapter().probe_readiness("http://strata")
    assert isinstance(result, Ready)
    assert result.capabilities.vision is (enabled is True)
    assert result.capabilities.multimodal is (enabled is True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "serving,expected", [(2, 2), (4, 4), (8, 8), (0, 1), (True, 1), (None, 1), (99, 1)]
)
async def test_readiness_reports_effective_parallel_capacity(monkeypatch, serving, expected):
    def answer(request):
        assert request.headers["authorization"] == "Bearer test"
        body = {"service": "strata", "loaded": True, "max_context": 4096}
        if request.url.path == "/v1/status":
            body["concurrency"] = {"serving": serving, "requested": 8}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        monkeypatch.setattr(strata, "probe_client", lambda: client)
        result = await strata.StrataAdapter().probe_readiness(
            "http://strata", headers={"Authorization": "Bearer test"}
        )
    assert isinstance(result, Ready)
    assert result.capabilities.parallelSlots == expected
    assert result.capabilities.contextLength == 4096
    assert result.capabilities.contextPoolTokens is None


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"service": "strata", "loaded": False}, Loading),
        ({"service": "strata", "loaded": True, "max_context": 0}, Loading),
        ({"service": "strata", "loaded": True, "max_context": 4096}, Ready),
        ({"status": "ok"}, NotAnswering),
    ],
)
@pytest.mark.anyio
async def test_health_200_alone_is_not_ready(monkeypatch, body, expected):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    ) as client:
        monkeypatch.setattr(strata, "probe_client", lambda: client)
        result = await strata.StrataAdapter().probe_readiness("http://strata")
    assert isinstance(result, expected)
    if isinstance(result, Ready):
        assert result.capabilities.parallelSlots == 1
        assert result.capabilities.contextPoolTokens is None


@pytest.mark.parametrize("reuse", [False, True])
def test_a_previous_strata_listener_cannot_supply_the_next_starts_readiness(
    prepared, monkeypatch, reuse
):
    _, server, config, _ = prepared
    provenance = _provenance(config.parent, entry=config.name)
    adapter = strata.StrataAdapter()
    monkeypatch.setattr(
        adapter, "resolve_binary", lambda *a, **kw: DiscoveredBinary(server, Origin.configured)
    )
    with socket.socket() as previous:
        if reuse:
            previous.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        previous.bind(("127.0.0.1", 0))
        previous.listen()
        spec = RuntimeSpec(
            name="new", engine="strata", modelPath=str(provenance), port=previous.getsockname()[1]
        )
        planner = _RuntimePlanner(spec, adapter, logging.getLogger("test"))
        with pytest.raises(SpawnPlanError, match=r"already.*port|port.*already"):
            planner.plan()
    assert planner.plan().argv  # the same declaration can start once the old listener exits


@pytest.mark.skipif(os.name == "nt", reason="POSIX HTTPServer address reuse after TIME_WAIT")
def test_strata_can_restart_while_an_old_connection_is_in_time_wait(prepared, monkeypatch):
    from eugene_plexus_agent import ports

    _, server, config, _ = prepared
    adapter = strata.StrataAdapter()
    monkeypatch.setattr(
        adapter, "resolve_binary", lambda *a, **kw: DiscoveredBinary(server, Origin.configured)
    )
    with socket.socket() as previous:
        previous.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        previous.bind(("127.0.0.1", 0))
        port = previous.getsockname()[1]
        previous.listen()
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            connection, _ = previous.accept()
            with connection:
                connection.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
    # A conservative bind refuses TIME_WAIT, while HTTPServer's own reuse bind
    # succeeds. No listener remains to supply another process's health answer.
    assert not ports.is_free(port)
    with socket.socket() as restarted:
        restarted.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        restarted.bind(("127.0.0.1", port))
    spec = RuntimeSpec(
        name="restart",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
        port=port,
    )
    assert _RuntimePlanner(spec, adapter, logging.getLogger("test")).plan().argv


def test_recipe_is_pinned_and_platform_gated():
    host = HostAccelerator(os="windows", arch="x64", accelerator="cuda", acceleratorVersion="13.3")
    selected = plan(host, None, None)
    assert isinstance(selected, AcquisitionPlan)
    assert all(a.sha256 for a in selected.assets)
    assert isinstance(plan(host.model_copy(update={"os": "macos"}), None, None), Unavailable)
    assert isinstance(plan(host, "latest", None), Unavailable)


def test_no_automatic_eviction_or_arbitrary_gguf():
    spec = RuntimeSpec(
        name="strata", engine="strata", modelPath="prepared.json", startOnDemand=True
    )
    assert "explicit start/stop" in validate_spec(spec)
    assert "Strata loads a prepared model" in validate_spec(
        spec.model_copy(update={"startOnDemand": False, "modelPath": "file.gguf"})
    )
    library = spec.model_copy(
        update={"startOnDemand": False, "modelPath": "/m/qwen.eugene-prepared.json"}
    )
    assert validate_spec(library) is None


# --- a prepared model from the Library (LS3) -----------------------------------


def _provenance(folder: Path, **body) -> Path:
    path = folder / "qwen-flash.eugene-prepared.json"
    path.write_text(json.dumps({"engine": "strata", **body}), encoding="utf-8")
    return path


def test_a_library_model_launches_its_entry_under_its_own_name(prepared, tmp_path):
    _, server, config, _ = prepared
    beside = _provenance(config.parent, entry=config.name)
    nested_dir = config.parent / "nested"
    nested_dir.mkdir()
    nested_cfg = nested_dir / config.name
    # Rewrite relative args so nested config points back to the same assets.
    raw = json.loads(config.read_text(encoding="utf-8"))
    raw["args"] = [
        f"../{v}" if i % 2 == 1 and raw["args"][i - 1] in strata.PATH_ARGS else v
        for i, v in enumerate(raw["args"])
    ]
    raw["tokenizer"] = f"../{raw['tokenizer']}"
    nested_cfg.write_text(json.dumps(raw), encoding="utf-8")
    nested = config.parent / "qwen-flash-nested.eugene-prepared.json"
    nested.write_text(
        json.dumps({"engine": "strata", "entry": f"nested/{config.name}"}), encoding="utf-8"
    )
    for path, expected_name in ((beside, "qwen-flash"), (nested, "qwen-flash-nested")):
        spec = RuntimeSpec(name="q", engine="strata", modelPath=str(path))
        argv = strata.StrataAdapter().build_argv(
            spec, DiscoveredBinary(server, Origin.configured), 1
        )
        saved = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
        # The Library's name for it, not the provenance file's.
        assert saved["model_name"] == expected_name
        assert Path(saved["args"][1]) == config.parent / "pack"


@pytest.mark.parametrize(
    "body,said",
    [
        ({"engine": "kev", "entry": "qwen.json"}, "prepared for kev, not Strata"),
        ({"engine": "strata", "entry": "qwen.json", "formatVersion": 2}, "newer Eugene"),
        ({"engine": "strata"}, "not valid"),
        ({"engine": "strata", "entry": "elsewhere.json"}, "elsewhere.json"),
    ],
)
def test_a_provenance_file_that_cannot_launch_says_why(prepared, body, said):
    root, _, config, _ = prepared
    path = config.parent / "qwen-flash.eugene-prepared.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    spec = RuntimeSpec(name="q", engine="strata", modelPath=str(path))
    with pytest.raises(SpawnPlanError, match=said):
        strata.StrataAdapter().prepare_config(
            spec, DiscoveredBinary(root / "serve/server.py", Origin.configured)
        )


def test_a_runtime_declared_on_a_bare_configuration_is_refused_with_the_reason(prepared):
    _, server, config, _ = prepared
    spec = RuntimeSpec(name="q", engine="strata", modelPath=str(config))
    with pytest.raises(SpawnPlanError, match=r"runs prepared models from the Library") as refused:
        strata.StrataAdapter().prepare_config(spec, DiscoveredBinary(server, Origin.configured))
    assert ".eugene-prepared.json" in str(refused.value)


def test_provenance_entry_escaping_library_folder_is_refused(prepared, tmp_path):
    """agent#58: provenance entries must resolve inside the provenance file's
    Library folder; relative `..`, absolute paths, and symlink escapes are all
    refused, naming both the provenance file and the entry."""
    _, _, config, _ = prepared
    folder = tmp_path / "library"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_cfg = outside / "evil.json"
    outside_cfg.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Relative traversal (`..`)
    rel_entry = "../outside/evil.json"
    rel_prov = _provenance(folder, entry=rel_entry)
    with pytest.raises(SpawnPlanError) as exc_rel:
        strata.prepared_entry(rel_prov)
    assert rel_prov.name in str(exc_rel.value) and rel_entry in str(exc_rel.value)

    # 2. Absolute path (even to an existing config)
    abs_entry = str(outside_cfg)
    abs_prov = _provenance(folder, entry=abs_entry)
    with pytest.raises(SpawnPlanError) as exc_abs:
        strata.prepared_entry(abs_prov)
    assert abs_prov.name in str(exc_abs.value) and abs_entry in str(exc_abs.value)

    # 3. Symlink / junction escape inside the folder
    link = folder / "escape"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(outside), str(link))
        else:
            pytest.skip("symlinks unavailable in this environment")
    link_entry = "escape/evil.json"
    link_prov = _provenance(folder, entry=link_entry)
    with pytest.raises(SpawnPlanError) as exc_link:
        strata.prepared_entry(link_prov)
    assert link_prov.name in str(exc_link.value) and link_entry in str(exc_link.value)


def test_strata_declares_the_prepared_models_it_loads():
    loads = [r for r in strata.StrataAdapter.accepts if r.format.value == "prepared"]
    assert len(loads) == 1 and loads[0].preparedFor is EngineKind.strata
    assert loads[0].preparation is None
    # Older consoles see only `prepared`, so never Strata for every GGUF (B6).
    assert [f.value for f in strata.StrataAdapter.model_formats] == ["prepared"]


def test_stratas_list_is_upstream_setups_choices():
    """LS4: read off setup.py + qwen4_family.py at the pinned v0.2.28 release.
    Each choice is a named first shard at a pinned revision, needing preparation."""
    models = strata_models.SUPPORTED_MODELS
    assert [m.id for m in models] == [
        "Q2_0",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ3_S",
        "swift-IQ2_XS",
        "swift-IQ3_XXS",
        "coder-IQ1_M",
        "unsloth-UD-IQ4_XS",
        "unsloth-UD-Q4_K_XL",
        "qwen4-35b-a3b-UD-Q4_K_XL",
        "qwen4-35b-a3b-UD-IQ4_XS",
        "qwen4-35b-a3b-UD-IQ3_XXS",
        "qwen4-35b-a3b-UD-Q5_K_XL",
        "qwen4-35b-a3b-UD-Q6_K_XL",
        "qwen4-35b-a3b-UD-Q8_K_XL",
    ]
    for m in models:
        assert m.format.value == "gguf" and m.architecture == "qwen4exp"
        assert m.source.repoId and m.source.file
        assert "-00001-of-0000" in m.source.file and m.source.file.endswith(".gguf")
        assert m.source.revision and len(m.source.revision) == 40
        assert m.preparation is not None and m.preparation.recipe == "strata-prepare"
        assert m.sizeBytes and m.sizeBytes > 25_000_000_000
        assert m.quantization and m.quantization in m.source.file
    assert [m.id for m in models if m.recommended] == ["IQ2_XS"]
    assert [m.id for m in models if m.experimental] == ["unsloth-UD-Q4_K_XL"]
    assert [m.id for m in models if m.license] == ["swift-IQ2_XS", "swift-IQ3_XXS"]


def test_strata_prepares_only_the_ggufs_on_its_list():
    """Upstream's setup accepts a GGUF by name: the requirement names the
    list's first shards, so another publisher's qwen4exp GGUF is not one."""
    gguf = next(r for r in strata.StrataAdapter.accepts if r.format.value == "gguf")
    assert gguf.files == [
        Path(m.source.file).name for m in strata_models.SUPPORTED_MODELS if m.source.file
    ]
    assert "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" not in gguf.files
    assert gguf.preparation == strata_models.PREPARATION
    assert strata.StrataAdapter.supported_models == strata_models.SUPPORTED_MODELS


def test_admission_reads_the_entry_through_the_nodes_mapping(authed_client, prepared):
    _, server, config, cfg = prepared
    _provenance(config.parent, entry=config.name)
    authed_client.patch(
        "/v1/config",
        json={
            "strataServer": str(server),
            "pathMappings": [{"from": "/remote/models", "to": str(config.parent)}],
        },
    )
    model = "/remote/models/qwen-flash.eugene-prepared.json"
    request = {"name": "a", "engine": "strata", "modelPath": model}
    body = authed_client.post("/v1/runtimes/admission", json=request).json()
    assert body["decision"] == "admit", body
    assert body["fit"] == "unknown"
    cfg["args"] += ["--mtp", "missing-mtp-pack"]
    config.write_text(json.dumps(cfg))
    body = authed_client.post("/v1/runtimes/admission", json=request).json()
    assert body["decision"] == "refuse"
    assert "missing-mtp-pack" in body["reason"]


def test_uninstall_preserves_borrowed_models_and_ignores_unowned_dirs(tmp_path):
    store = ManagedStore(tmp_path / "owned", EngineKind.strata)
    build = store.build_dir("v1")
    build.mkdir(parents=True)
    binary = build / "server.py"
    binary.touch()
    store.write_metadata(build, version="v1", variant="test", binary=binary)
    unknown = store.directory / "borrowed"
    unknown.mkdir()
    (unknown / "model.gguf").touch()
    model = tmp_path / "model.gguf"
    model.touch()
    store.remove_builds()
    store.remove_builds()
    assert not build.exists()
    assert model.exists() and (unknown / "model.gguf").exists()
    with pytest.raises(AcquisitionError):
        store.build_dir("../escape")


@pytest.mark.anyio
async def test_cancel_waits_for_worker_before_cleanup_and_retry(tmp_path):
    began = threading.Event()
    ended = threading.Event()

    class SlowInstaller(EngineInstaller):
        def _install(self, plan, progress, staging):
            staging.mkdir(parents=True)
            began.set()
            while not progress.cancelled.is_set():
                time.sleep(0.005)
            time.sleep(0.025)
            (staging / "last-write").touch()
            ended.set()
            progress.check_cancelled()

    store = ManagedStore(tmp_path, EngineKind.strata)
    installer = SlowInstaller(store, EngineKind.strata)
    installer.start(AcquisitionPlan("v1", "test", (), "server.py"))
    await asyncio.to_thread(began.wait, 2)
    result = await installer.cancel()
    assert ended.is_set()
    assert result.state == "cancelled"
    assert not installer.running and not store.build_dir(".staging-v1").exists()


def test_uninstall_requires_operator(client):
    assert client.post("/v1/engines/strata/uninstall").status_code == 401


def test_prepared_config_size_is_never_a_memory_estimate(authed_client, prepared):
    _, server, config, _ = prepared
    provenance = _provenance(config.parent, entry=config.name)
    authed_client.patch("/v1/config", json={"strataServer": str(server)})
    response = authed_client.post(
        "/v1/runtimes/admission",
        json={
            "name": "a",
            "engine": "strata",
            "modelPath": str(provenance),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "admit" and body["fit"] == "unknown"
    assert body.get("requiredBytes") is None
    # A configuration that names no model on Strata's list: its setup's
    # table cannot say what it needs (LS6), and its size is never a guess.
    assert body["basis"] == "engine_table"
    assert "Strata's list" in body["reason"]
    assert not (strata.StrataAdapter().managed_store().directory / ".launch").exists()


def test_admission_checks_prepared_assets_before_disrupting_a_running_model(
    authed_client, prepared
):
    _, server, config, cfg = prepared
    authed_client.patch(
        "/v1/config",
        json={
            "strataServer": str(server),
            "pathMappings": [{"from": "/remote/models", "to": str(config.parent)}],
        },
    )
    _provenance(config.parent, entry=config.name)
    cfg["args"] += ["--mtp", "missing-mtp-pack"]
    config.write_text(json.dumps(cfg))
    response = authed_client.post(
        "/v1/runtimes/admission",
        json={
            "name": "a",
            "engine": "strata",
            "modelPath": "/remote/models/qwen-flash.eugene-prepared.json",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "refuse"
    assert "prepared model asset is missing" in body["reason"]
    assert "missing-mtp-pack" in body["reason"]


def test_uninstall_refuses_a_running_runtime_then_keeps_its_declaration(
    authed_client,
    stub_runtime_supervisor,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("EUGENE_PLEXUS_AGENT_ENGINE_ROOT", str(tmp_path))
    store = ManagedStore(tmp_path, EngineKind.strata)
    build = store.build_dir("v1")
    build.mkdir(parents=True)
    binary = build / "server.py"
    binary.touch()
    store.write_metadata(build, version="v1", variant="test", binary=binary)
    state = authed_client.app.state.agent_state
    state.add_runtime(
        RuntimeSpec(
            name="a", engine="strata", modelPath="model.eugene-prepared.json", autoStart=False
        )
    )
    stub_runtime_supervisor.started.add("a")
    assert authed_client.post("/v1/engines/strata/uninstall").status_code == 409
    assert binary.exists()
    stub_runtime_supervisor.started.clear()
    assert authed_client.post("/v1/engines/strata/uninstall").status_code == 204
    assert state.get_runtime_spec("a") is not None and not build.exists()


def test_uninstall_can_finish_a_partial_removal(tmp_path):
    store = ManagedStore(tmp_path, EngineKind.strata)
    build = store.build_dir("v1")
    build.mkdir(parents=True)
    (build / "install.json").write_text(
        json.dumps({"binary": "missing-server.py", "version": "v1"})
    )
    (build / "leftover.dll").touch()
    store.remove_builds()
    assert not build.exists()


@pytest.mark.anyio
async def test_immediate_cancel_is_reported(tmp_path):
    installer = EngineInstaller(ManagedStore(tmp_path, EngineKind.strata), EngineKind.strata)
    installer.start(AcquisitionPlan("v1", "test", (), "server.py"))
    assert (await installer.cancel()).state == "cancelled"


def test_the_service_makes_stratas_venv_with_an_interpreter_that_can_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the Windows service `sys.executable` is pythonservice.exe, which
    prints its usage for `-m venv` and exits: Strata's install failed on a
    service install (Amish_Station, 2026-10-09). The venv is made, for real,
    with the service venv's own python.exe."""
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows service interpreter")
    from eugene_plexus_agent.engines import strata_install
    from eugene_plexus_agent.engines.acquisition import _Progress

    monkeypatch.setattr(sys, "executable", str(Path(sys.prefix) / "pythonservice.exe"))
    command = strata_install._venv_command(tmp_path / ".venv")
    assert Path(command[0]) == Path(sys.prefix) / "Scripts" / "python.exe"
    strata_install._run_command(command, _Progress(EngineKind.strata), tmp_path)
    assert (tmp_path / ".venv" / "Scripts" / "python.exe").is_file()


def test_a_service_without_its_interpreter_says_which_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from eugene_plexus_agent.engines import strata_install
    from eugene_plexus_agent.engines.acquisition import AcquisitionError

    monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonservice.exe"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    with pytest.raises(AcquisitionError, match=r"interpreter is missing"):
        strata_install._venv_command(tmp_path / ".venv")


def test_a_failed_setup_command_is_named_with_its_exit_code(tmp_path: Path) -> None:
    import sys

    from eugene_plexus_agent.engines import strata_install
    from eugene_plexus_agent.engines.acquisition import AcquisitionError, _Progress

    command = [sys.executable, "-c", "print('some usage text'); raise SystemExit(3)"]
    with pytest.raises(AcquisitionError) as failed:
        strata_install._run_command(command, _Progress(EngineKind.strata), tmp_path)
    said = str(failed.value)
    assert f"`{Path(sys.executable).name} -c" in said and "exited 3" in said, said
    assert "some usage text" in said


def test_a_failed_setup_command_that_speaks_utf16_is_readable(tmp_path: Path) -> None:
    """pythonservice.exe writes its usage in UTF-16; read as UTF-8 it put a
    NUL (a box on screen) between every letter of the path (Troy, 2026-10-09)."""
    import sys

    from eugene_plexus_agent.engines import strata_install
    from eugene_plexus_agent.engines.acquisition import _Progress

    said_by = "import sys; sys.stdout.buffer.write('usage: -debug servicename'.encode('utf-16-le'))"
    command = [sys.executable, "-c", said_by + "; raise SystemExit(2)"]
    with pytest.raises(AcquisitionError) as failed:
        strata_install._run_command(command, _Progress(EngineKind.strata), tmp_path)
    said = str(failed.value)
    assert "usage: -debug servicename" in said and "\x00" not in said, repr(said)
    # UTF-8 output, the ordinary case, is unchanged.
    assert strata_install._readable("pip: ok — done".encode()) == "pip: ok — done"


def test_a_failed_start_names_the_engines_own_reason(prepared):
    """LS5's real run: a prepared model whose pack was empty failed with only
    "exited with code 1". Strata's server can say why only when its launch
    configuration names a log; with one, its error carries the engine's lines."""
    _root, server, config, _ = prepared
    adapter = strata.StrataAdapter()
    spec = RuntimeSpec(
        name="broken",
        engine="strata",
        modelPath=str(_provenance(config.parent, entry=config.name)),
    )
    argv = adapter.build_argv(spec, DiscoveredBinary(server, Origin.configured), 8123)
    launch = Path(argv[argv.index("--config") + 1])
    assert json.loads(launch.read_text())["log"] == str(launch.with_suffix(".log"))
    tail = (
        "loading the model (the first start takes a minute or two) ...\n"
        "Traceback (most recent call last):\n"
        '  File "server.py", line 478, in __init__\n'
        "RuntimeError: the engine exited before it was ready (see x.log)\n"
        "strata: cannot open pack index: empty-pack/index.txt\n"
    )
    said = adapter.explain_exit(1, tail)
    assert said is not None
    assert said.startswith("Strata stopped before its model was ready: the engine exited")
    assert "cannot open pack index" in said
    assert adapter.explain_exit(1, "a different failure\n") is None
