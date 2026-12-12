"""Row 67a: the stable-diffusion.cpp engine: its builds, its launch, its parts.

Release names are verbatim from `master-1206-baf0da0` (2026-12-08).
"""

from __future__ import annotations

import json
import logging
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from eugene_plexus_agent import companions, run_worker, runtimes
from eugene_plexus_agent._generated.models import (
    Accelerator,
    Arch,
    EngineKind,
    HostAccelerator,
    LoraStackEntry,
    ModelTask,
    Origin,
    Os,
    RuntimeMode,
    RuntimeSpec,
)
from eugene_plexus_agent.engines import adapter_for, sd_cpp
from eugene_plexus_agent.engines.acquisition import (
    AcquisitionPlan,
    Release,
    ReleaseAsset,
    Unavailable,
)
from eugene_plexus_agent.engines.base import DiscoveredBinary, Ready
from eugene_plexus_agent.engines.sd_cpp import SdCppAdapter

_NAMES = [
    "cudart-sd-bin-win-cu12-x64.zip",
    "sd-master-baf0da0-bin-Darwin-macOS-26.7.2-arm64.zip",
    "sd-master-baf0da0-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
    "sd-master-baf0da0-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip",
    "sd-master-baf0da0-bin-Linux-Ubuntu-26.04-x86_64.zip",
    "sd-master-baf0da0-bin-win-cpu-x64.zip",
    "sd-master-baf0da0-bin-win-cuda12-x64.zip",
    "sd-master-baf0da0-bin-win-rocm-10.1.0-x64.zip",
    "sd-master-baf0da0-bin-win-vulkan-x64.zip",
]


def _release(tag: str = "master-1206-baf0da0", names: list[str] | None = None) -> Release:
    return Release(
        version=tag,
        published_at=datetime(2026, 12, 8, 18, 43, tzinfo=UTC),
        assets=tuple(
            ReleaseAsset(
                name=n, url=f"https://example.invalid/{n}", size=1, digest="sha256:" + "0" * 64
            )
            for n in (names if names is not None else _NAMES)
        ),
    )


def _host(
    os_kind: Os,
    accelerator: Accelerator = Accelerator.none,
    *,
    arch: Arch = Arch.x64,
    driver: str | None = None,
    capability: str | None = None,
) -> HostAccelerator:
    return HostAccelerator(
        os=os_kind,
        arch=arch,
        accelerator=accelerator,
        acceleratorVersion=driver,
        computeCapability=capability,
    )


@pytest.fixture(autouse=True)
def _undo_release_patches() -> Any:
    yield
    vars(SdCppAdapter.releases).pop("list_releases", None)


# --------------------------------------------------------------------------- #
# Which build each host gets
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("host", "variant"),
    [
        # An RTX 5090 (12.0) on a 13.x driver: the CUDA 12 build carries 12.0.
        (
            _host(Os.windows, Accelerator.cuda, driver="13.0", capability="12.0"),
            "win-cuda12-x64",
        ),
        # A Maxwell card has no code in that build: Vulkan instead.
        (_host(Os.windows, Accelerator.cuda, driver="12.4", capability="5.2"), "win-vulkan-x64"),
        # A driver from before CUDA 12 cannot run it.
        (_host(Os.windows, Accelerator.cuda, driver="11.8", capability="8.6"), "win-vulkan-x64"),
        (_host(Os.windows, Accelerator.rocm), "win-rocm-10.1.0-x64"),
        (_host(Os.windows, Accelerator.vulkan), "win-vulkan-x64"),
        (_host(Os.windows, Accelerator.sycl), "win-vulkan-x64"),
        (_host(Os.windows), "win-cpu-x64"),
        # No Linux CUDA build exists: Vulkan runs on NVIDIA.
        (
            _host(Os.linux, Accelerator.cuda, driver="13.0", capability="8.9"),
            "Linux-Ubuntu-26.04-x86_64-vulkan",
        ),
        (_host(Os.linux, Accelerator.rocm), "Linux-Ubuntu-24.04-x86_64-rocm-10.1.0"),
        (_host(Os.linux, Accelerator.vulkan), "Linux-Ubuntu-26.04-x86_64-vulkan"),
        (_host(Os.linux), "Linux-Ubuntu-26.04-x86_64"),
        (_host(Os.macos, Accelerator.metal, arch=Arch.arm64), "Darwin-macOS-26.7.2-arm64"),
    ],
)
def test_each_host_gets_the_build_that_runs_there(host: HostAccelerator, variant: str) -> None:
    plan = SdCppAdapter().plan_acquisition(host, _release())
    assert isinstance(plan, AcquisitionPlan), plan
    assert plan.variant == variant
    assert plan.assets[0].name == f"sd-master-baf0da0-bin-{variant}.zip"
    assert plan.binary_name == "sd-server"


def test_windows_cuda_carries_its_runtime_beside_the_server() -> None:
    plan = SdCppAdapter().plan_acquisition(
        _host(Os.windows, Accelerator.cuda, driver="13.0", capability="12.0"), _release()
    )
    assert isinstance(plan, AcquisitionPlan)
    assert [a.name for a in plan.assets] == [
        "sd-master-baf0da0-bin-win-cuda12-x64.zip",
        "cudart-sd-bin-win-cu12-x64.zip",
    ]
    assert plan.runtimes == frozenset({"cudart-sd-bin-win-cu12-x64.zip"})


@pytest.mark.parametrize(
    "host",
    [_host(Os.macos, arch=Arch.x64), _host(Os.linux, arch=Arch.arm64)],
)
def test_a_platform_upstream_does_not_build_for_is_told_so(host: HostAccelerator) -> None:
    plan = SdCppAdapter().plan_acquisition(host, _release())
    assert isinstance(plan, Unavailable)
    assert not plan.release_bound
    assert "from source" in plan.reason


def test_linux_nvidia_is_told_why_it_gets_vulkan() -> None:
    host = _host(Os.linux, Accelerator.cuda, driver="13.0", capability="8.9")
    adapter = SdCppAdapter()
    plan = adapter.plan_acquisition(host, _release())
    assert isinstance(plan, AcquisitionPlan)
    note = adapter.acquisition_note(host, plan)
    assert note is not None and "no CUDA build for Linux" in note


def test_a_build_mid_upload_steps_back_to_the_one_before(monkeypatch: pytest.MonkeyPatch) -> None:
    newest = _release("master-1207-aaaaaaa", [n for n in _NAMES if not n.startswith("cudart")])
    older = _release()
    adapter = SdCppAdapter()
    monkeypatch.setattr(adapter.releases, "list_releases", lambda force=False: [older, newest])
    plan = adapter.plan_latest(
        _host(Os.windows, Accelerator.cuda, driver="13.0", capability="12.0")
    )
    assert isinstance(plan, AcquisitionPlan)
    assert plan.version == "master-1206-baf0da0"


def test_installing_goes_through_the_adapter_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """`plan_for` and `GET /v1/engines` dispatch on the adapter's hook, not on
    one adapter's class: sd.cpp is installable with no branch of its own."""
    adapter = adapter_for(EngineKind.sd_cpp)
    assert adapter is not None
    monkeypatch.setattr(adapter.releases, "list_releases", lambda force=False: [_release()])
    host = _host(Os.linux)
    plan = runtimes.plan_for(EngineKind.sd_cpp, host=host)
    assert isinstance(plan, AcquisitionPlan)
    assert plan.variant == "Linux-Ubuntu-26.04-x86_64"
    pinned = runtimes.plan_for(EngineKind.sd_cpp, host=host, version="master-1206-baf0da0")
    assert isinstance(pinned, AcquisitionPlan)
    acquisition = runtimes._acquisition_for(EngineKind.sd_cpp, host)
    assert acquisition.installable
    assert acquisition.variant == "Linux-Ubuntu-26.04-x86_64"
    assert set(acquisition.alternatives or []) == {
        "Linux-Ubuntu-24.04-x86_64-rocm-10.1.0",
        "Linux-Ubuntu-26.04-x86_64-vulkan",
        "Linux-Ubuntu-26.04-x86_64",
    }
    assert acquisition.latestVersion == "master-1206-baf0da0"


def test_runtimes_has_no_dispatch_on_the_llama_cpp_adapter() -> None:
    source = Path(runtimes.__file__).read_text(encoding="utf-8")
    assert "isinstance(adapter, LlamaCppAdapter)" not in source


# --------------------------------------------------------------------------- #
# The launch
# --------------------------------------------------------------------------- #


def _binary(tmp_path: Path) -> DiscoveredBinary:
    return DiscoveredBinary(path=tmp_path / "sd-server", origin=Origin.managed)


def _spec(**fields: Any) -> RuntimeSpec:
    base: dict[str, Any] = {
        "name": "flux-klein",
        "engine": "sd_cpp",
        "modelPath": "/lib/flux-2-klein-Q4_K_M.gguf",
        "port": 8500,
    }
    base.update(fields)
    return RuntimeSpec.model_validate(base)


def test_argv_names_each_part_by_its_own_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    spec = _spec(
        slots={
            "diffusion_model": "/lib/flux-2-klein-Q4_K_M.gguf",
            "vae": "/lib/flux2-vae.safetensors",
            "llm": "/lib/Qwen3-4B-Q4_K_M.gguf",
        },
        flags={"maxVramGiB": 6.5, "steps": 4},
    )
    argv = SdCppAdapter().build_argv(spec, _binary(tmp_path), 8500)
    assert argv[:5] == [
        str(tmp_path / "sd-server"),
        "--listen-ip",
        "127.0.0.1",
        "--listen-port",
        "8500",
    ]
    assert argv[argv.index("--diffusion-model") + 1] == "/lib/flux-2-klein-Q4_K_M.gguf"
    assert argv[argv.index("--vae") + 1] == "/lib/flux2-vae.safetensors"
    assert argv[argv.index("--llm") + 1] == "/lib/Qwen3-4B-Q4_K_M.gguf"
    assert "-m" not in argv
    assert "--eager-load" in argv
    assert argv[argv.index("--max-vram") + 1] == "6.5"
    assert argv[argv.index("--steps") + 1] == "4"
    # A model folder of the runtime's own, never a Library folder; never --autodl.
    model_dir = Path(argv[argv.index("--model-dir") + 1])
    assert model_dir.is_relative_to(tmp_path / "engines")
    assert model_dir.is_dir() and not any(model_dir.iterdir())
    assert "--autodl" not in argv
    assert "/lib" not in str(model_dir)


def _safetensors(path: Path, names: list[str]) -> Path:
    header = json.dumps({n: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for n in names})
    raw = header.encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    return path


def test_a_whole_checkpoint_is_m_and_a_diffusion_file_is_diffusion_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    whole = _safetensors(
        tmp_path / "sdxl.safetensors",
        [
            "model.diffusion_model.input_blocks.0.0.weight",
            "first_stage_model.decoder.conv_in.weight",
        ],
    )
    alone = _safetensors(tmp_path / "flux.safetensors", ["double_blocks.0.img_attn.qkv.weight"])
    adapter = SdCppAdapter()
    argv = adapter.build_argv(_spec(modelPath=str(whole)), _binary(tmp_path), 1)
    assert argv[argv.index(str(whole)) - 1] == "-m"
    argv = adapter.build_argv(_spec(modelPath=str(alone)), _binary(tmp_path), 1)
    assert argv[argv.index(str(alone)) - 1] == "--diffusion-model"


def test_admission_reservation_becomes_max_vram_unless_the_profile_set_one() -> None:
    adapter = SdCppAdapter()
    budgeted = adapter.with_memory_budget(_spec(), 7 * (1 << 30) + 1)
    assert (budgeted.flags or {})["maxVramGiB"] == 7.1
    own = adapter.with_memory_budget(_spec(flags={"maxVramGiB": 4}), 7 * (1 << 30))
    assert (own.flags or {})["maxVramGiB"] == 4
    assert adapter.with_memory_budget(_spec(), None).flags in (None, {})


def test_the_launch_opens_parts_and_loras_where_this_node_has_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    config = {"pathMappings": [{"from": "/srv/models", "to": str(tmp_path / "models")}]}
    spec = _spec(
        modelPath="/srv/models/flux.gguf",
        slots={"diffusion_model": "/srv/models/flux.gguf", "vae": "/srv/models/vae.safetensors"},
        loras=[LoraStackEntry(path="/srv/models/a.safetensors", weight=0.8)],
    )
    planner = runtimes._RuntimePlanner(
        spec, SdCppAdapter(), logging.getLogger(__name__), get_config=config.get
    )
    planner.launch_budget = lambda: 3 * (1 << 30)
    launch = planner._launch_spec()
    local = str(tmp_path / "models")
    assert (launch.slots or {})["vae"].startswith(local)
    assert (launch.loras or [])[0].path.startswith(local)
    assert (launch.flags or {})["maxVramGiB"] == 3.0


def test_ready_is_any_answer_from_the_status_route(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"configured": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(sd_cpp, "_probe_client", lambda: client)
    import asyncio

    result = asyncio.run(SdCppAdapter().probe_readiness("http://127.0.0.1:8500"))
    assert isinstance(result, Ready)
    assert seen == ["/sdcpp/v1/models/status"]
    assert SdCppAdapter.answers_while_loading is False


@pytest.mark.parametrize(
    ("tail", "words"),
    [
        (
            "./sd-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.42' not found",
            "C library",
        ),
        (
            "[ERROR] required tensor 'first_stage_model.decoder.conv_in.weight' is missing from model metadata",
            "VAE or text encoder",
        ),
        ("[ERROR] model manager cannot fit params buffer on CUDA0", "out of memory"),
        ("[ERROR] error: unknown argument: --frobnicate", "--frobnicate"),
    ],
)
def test_a_crash_names_its_observed_cause(tail: str, words: str) -> None:
    explained = SdCppAdapter().explain_exit(1, tail)
    assert explained is not None and words in explained


def test_only_sd_cpp_makes_images_and_it_makes_nothing_else() -> None:
    assert runtimes.validate_spec(_spec(mode="image")) is None or "cannot start" not in str(
        runtimes.validate_spec(_spec(mode="image"))
    )
    refused = runtimes.validate_spec(_spec(mode="chat"))
    assert refused is not None and "makes nothing else" in refused
    llama = RuntimeSpec(
        name="m", engine=EngineKind.llama_cpp, modelPath="/m.gguf", port=1, mode=RuntimeMode.image
    )
    refused = runtimes.validate_spec(llama)
    assert refused is not None and "only stable-diffusion.cpp" in refused
    parts = RuntimeSpec(
        name="m", engine=EngineKind.llama_cpp, modelPath="/m.gguf", port=1, slots={"vae": "/v"}
    )
    refused = runtimes.validate_spec(parts)
    assert refused is not None and "slots" in refused


def test_accepts_image_models_and_no_language_model() -> None:
    adapter = SdCppAdapter()
    assert {r.task for r in adapter.accepts} == {ModelTask.image_generation}
    assert {r.format.value for r in adapter.accepts} == {"gguf", "safetensors"}


# --------------------------------------------------------------------------- #
# Parts and LoRAs from the library model and its profile
# --------------------------------------------------------------------------- #

_MODEL: dict[str, Any] = {
    "id": "m1",
    "name": "FLUX.2 klein",
    "path": "/lib/flux/flux-2-klein-Q4_K_M.gguf",
    "image": {
        "layout": "diffusion",
        "slots": [
            {
                "id": "diffusion_model",
                "kind": "diffusion",
                "required": True,
                "path": "/lib/flux/flux-2-klein-Q4_K_M.gguf",
                "source": "bundled",
            },
            {
                "id": "vae",
                "kind": "vae",
                "required": True,
                "path": "/lib/flux/flux2-vae.safetensors",
                "source": "same_folder",
            },
            {
                "id": "llm",
                "kind": "text_encoder",
                "required": False,
                "path": "/lib/flux/Qwen3-4B-Q4_K_M.gguf",
                "source": "same_folder",
            },
        ],
        "missing": [],
    },
}
_PROFILE: dict[str, Any] = {"id": "p1", "name": "Default", "default": True, "engine": "sd_cpp"}


def test_the_default_fills_every_slot_with_no_profile_choice() -> None:
    spec = run_worker.runtime_spec(_MODEL, _PROFILE, start=False)
    assert spec.slots == {
        "diffusion_model": "/lib/flux/flux-2-klein-Q4_K_M.gguf",
        "vae": "/lib/flux/flux2-vae.safetensors",
        "llm": "/lib/flux/Qwen3-4B-Q4_K_M.gguf",
    }


def test_a_profile_slot_override_changes_the_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    mine = {
        **_PROFILE,
        "name": "klein + my vae",
        "default": False,
        "slots": {"vae": "/lib/vae/mine.safetensors"},
    }
    spec = run_worker.runtime_spec(_MODEL, mine, start=False)
    argv = SdCppAdapter().build_argv(spec, _binary(tmp_path), 1)
    assert argv[argv.index("--vae") + 1] == "/lib/vae/mine.safetensors"
    assert argv[argv.index("--llm") + 1] == "/lib/flux/Qwen3-4B-Q4_K_M.gguf"


def test_a_missing_required_part_is_refused_by_name() -> None:
    model = {
        **_MODEL,
        "image": {**_MODEL["image"], "slots": _MODEL["image"]["slots"][:1], "missing": ["vae"]},
    }
    with pytest.raises(ValueError, match="needs a VAE"):
        run_worker.runtime_spec(model, _PROFILE, start=False)
    chosen = {**_PROFILE, "slots": {"vae": "/lib/vae/mine.safetensors"}}
    assert run_worker.runtime_spec(model, chosen, start=False).slots == {
        "diffusion_model": "/lib/flux/flux-2-klein-Q4_K_M.gguf",
        "vae": "/lib/vae/mine.safetensors",
    }


@pytest.mark.parametrize(
    "slot",
    ["listen_ip", "model_dir", "autodl", "api_key", "max_vram", "Vae", "-m", "vae flag", ""],
)
def test_a_slot_id_never_becomes_a_flag_eugene_owns(slot: str) -> None:
    spec = run_worker.runtime_spec(_MODEL, _PROFILE, start=False)
    bad = spec.model_copy(update={"slots": {**(spec.slots or {}), slot: "/lib/x.safetensors"}})
    problem = SdCppAdapter().declaration_problem(bad)
    assert problem is not None and "is not an image model part" in problem
    assert SdCppAdapter().declaration_problem(spec) is None


def test_a_stack_of_two_loras_reaches_the_engine_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """The profile's stack rides to the companion driver, which sends it with
    each request, in order, with each weight and the path this node opens."""
    profile = {
        **_PROFILE,
        "loras": [
            {"path": "/srv/models/loras/ink.safetensors", "weight": 0.8},
            {"path": "/srv/models/loras/no-blur.safetensors", "weight": -0.3},
        ],
    }
    spec = run_worker.runtime_spec(_MODEL, profile, start=False)
    monkeypatch.setattr(companions, "_local_path", lambda p: p.replace("/srv/models", "/mnt/m"))
    managed = companions.render_config(
        runtime_name=spec.name,
        alias="flux",
        overrides=companions.companion_overrides(spec),
    )
    assert managed["imageModel"] is True
    assert managed["imageLoras"] == [
        "0.8 /mnt/m/loras/ink.safetensors",
        "-0.3 /mnt/m/loras/no-blur.safetensors",
    ]
    # A chat runtime's companion clears both.
    chat = RuntimeSpec(name="c", engine=EngineKind.llama_cpp, modelPath="/m.gguf", port=1)
    plain = companions.render_config(
        runtime_name="c", alias="c", overrides=companions.companion_overrides(chat)
    )
    assert plain["imageModel"] is None and plain["imageLoras"] is None


def test_the_companion_learns_how_this_node_opens_each_library_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 67a-3: a request may name any Library LoRA, so the companion is
    handed each Library folder as the Library spells it and as this node
    opens it, tab-separated; it opens a request's LoRA only inside one."""
    spec = run_worker.runtime_spec(_MODEL, _PROFILE, start=False)
    monkeypatch.setattr(companions, "_local_path", lambda p: p.replace("/srv/models", "/mnt/m"))
    monkeypatch.setattr(companions, "_library_folders", lambda: ["/srv/models", "/srv/more"])
    managed = companions.render_config(
        runtime_name=spec.name, alias="flux", overrides=companions.companion_overrides(spec)
    )
    assert managed["imageLibraryFolders"] == ["/srv/models\t/mnt/m", "/srv/more\t/srv/more"]
    chat = RuntimeSpec(name="c", engine=EngineKind.llama_cpp, modelPath="/m.gguf", port=1)
    plain = companions.render_config(
        runtime_name="c", alias="c", overrides=companions.companion_overrides(chat)
    )
    assert plain["imageLibraryFolders"] is None
    # Folders not read yet: nothing, so the driver says why it cannot open a LoRA.
    monkeypatch.setattr(companions, "_library_folders", lambda: [])
    empty = companions.companion_overrides(spec)
    assert empty.get("imageLibraryFolders") is None


# library#28: how sd-server applies a LoRA decides what the stack costs in card memory.


def _argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str | None = None, **fields: Any
) -> list[str]:
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    binary = _binary(tmp_path)
    return SdCppAdapter().build_argv(
        _spec(**fields), DiscoveredBinary(binary.path, binary.origin, version), 8500
    )


def test_an_unset_lora_apply_mode_starts_sd_server_at_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _argv(tmp_path, monkeypatch)
    assert argv.count("--lora-apply-mode") == 1
    assert argv[argv.index("--lora-apply-mode") + 1] == "at_runtime"
    # An empty value is unset too.
    argv = _argv(tmp_path, monkeypatch, flags={"loraApplyMode": ""})
    assert argv[argv.index("--lora-apply-mode") + 1] == "at_runtime"


@pytest.mark.parametrize("mode", ["immediately", "auto", "at_runtime"])
def test_a_profile_sets_the_lora_apply_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    argv = _argv(tmp_path, monkeypatch, flags={"loraApplyMode": mode})
    assert argv.count("--lora-apply-mode") == 1
    assert argv[argv.index("--lora-apply-mode") + 1] == mode


def test_an_experts_own_extra_arg_still_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _argv(tmp_path, monkeypatch, extraArgs=["--lora-apply-mode", "immediately"])
    assert argv[-2:] == ["--lora-apply-mode", "immediately"]


def test_the_lora_apply_mode_field_says_what_is_in_effect() -> None:
    [field] = [f for f in SdCppAdapter().flag_schema().fields if f.key == "loraApplyMode"]
    assert field.valueType.value == "enum"
    assert field.enumValues == ["at_runtime", "immediately", "auto"]
    assert len(field.enumLabels or []) == 3
    assert "at_runtime" in (field.unsetMeans or "")
    assert field.requiresRestart is True
    assert "--lora-apply-mode" in (field.description or "")


def test_a_part_may_not_become_the_lora_apply_flag() -> None:
    problem = SdCppAdapter().declaration_problem(_spec(slots={"lora_apply_mode": "/lib/x.gguf"}))
    assert problem is not None and "--lora-apply-mode" in problem


@pytest.mark.parametrize(
    ("version", "unset", "merged", "runtime"),
    [
        # master-1206 (measured) and every build before the rename know only the old names.
        ("master-1206-baf0da0", "at_runtime", "immediately", "at_runtime"),
        ("master-1213-4e1f8e1", "at_runtime", "immediately", "at_runtime"),
        # master-1217 is the first published build with the rename (upstream bdf4642); the
        # old names are deprecated aliases there, so the build's own names are passed.
        ("master-1217-e3a0da8", "forward", "merge", "forward"),
        ("master-1233-571e42f", "forward", "merge", "forward"),
        # A build whose version is not known keeps the spelling every build has taken so far.
        (None, "at_runtime", "immediately", "at_runtime"),
        ("local-build", "at_runtime", "immediately", "at_runtime"),
    ],
)
def test_the_apply_mode_is_spelled_as_the_installed_build_names_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
    unset: str,
    merged: str,
    runtime: str,
) -> None:
    def mode(**flags: Any) -> str:
        argv = _argv(tmp_path, monkeypatch, version, flags=flags)
        assert argv.count("--lora-apply-mode") == 1
        return argv[argv.index("--lora-apply-mode") + 1]

    assert mode() == unset
    assert mode(loraApplyMode="at_runtime") == runtime
    assert mode(loraApplyMode="immediately") == merged
    assert mode(loraApplyMode="auto") == "auto"


def test_a_build_installed_under_its_tag_is_known_by_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sd-server --version` prints `version unknown, commit <sha>` for a release build,
    so a binary a runtime names by path has no version; the folder Eugene installed it
    in carries the tag."""
    monkeypatch.setattr(sd_cpp, "engine_root", lambda: tmp_path / "engines")
    folder = tmp_path / "engines" / "sd_cpp" / "master-1233-571e42f"
    binary = DiscoveredBinary(path=folder / "sd-server", origin=Origin.configured, version=None)
    argv = SdCppAdapter().build_argv(_spec(), binary, 8500)
    assert argv[argv.index("--lora-apply-mode") + 1] == "forward"
    own = DiscoveredBinary(path=tmp_path / "mine" / "sd-server", origin=Origin.configured)
    argv = SdCppAdapter().build_argv(_spec(), own, 8500)
    assert argv[argv.index("--lora-apply-mode") + 1] == "at_runtime"
