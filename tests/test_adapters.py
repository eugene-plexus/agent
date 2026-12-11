"""Row 61: a language model's LoRA adapters on llama.cpp and vLLM.

Each adapter is loaded beside the model and applied only to a request that
names it; the base model's own requests get none of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from eugene_plexus_agent import _http, companions
from eugene_plexus_agent._generated.models import EngineKind, Origin, RuntimeSpec
from eugene_plexus_agent.engines import LlamaCppAdapter
from eugene_plexus_agent.engines.base import DiscoveredBinary
from eugene_plexus_agent.engines.vllm import VllmAdapter
from eugene_plexus_agent.run_worker import runtime_spec
from eugene_plexus_agent.runtimes import validate_spec

SHAKESPEARE = {"name": "shakespeare", "path": "/models/loras/shakespeare.gguf", "rank": 64}
PIRATE = {"name": "pirate", "path": "/models/loras/pirate.gguf", "rank": 8}


def _llama(**overrides: Any) -> RuntimeSpec:
    base: dict[str, Any] = {
        "name": "tiny",
        "engine": EngineKind.llama_cpp,
        "modelPath": "/models/tiny.gguf",
    }
    base.update(overrides)
    return RuntimeSpec.model_validate(base)


@pytest.fixture
def llama_binary(tmp_path: Path) -> DiscoveredBinary:
    exe = tmp_path / "llama-server"
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    return DiscoveredBinary(path=exe, origin=Origin.path, version="4589")


@pytest.fixture
def vllm_binary(tmp_path: Path) -> DiscoveredBinary:
    exe = tmp_path / "venv" / "bin" / "vllm"
    exe.parent.mkdir(parents=True)
    exe.write_text(f"#!{tmp_path}/venv/bin/python3.12\n", encoding="utf-8")
    return DiscoveredBinary(path=exe, origin=Origin.configured, version="0.29.0")


def _after(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_adapters_load_without_apply(llama_binary: DiscoveredBinary) -> None:
    """Every adapter is loaded, in order, at scale 0 until a request asks."""
    argv = LlamaCppAdapter().build_argv(
        _llama(adapters=[SHAKESPEARE, PIRATE]), llama_binary, port=8090
    )
    assert _after(argv, "--lora") == [SHAKESPEARE["path"], PIRATE["path"]]
    assert argv.count("--lora-init-without-apply") == 1

    plain = LlamaCppAdapter().build_argv(_llama(), llama_binary, port=8090)
    assert "--lora" not in plain and "--lora-init-without-apply" not in plain


def test_adapters_become_lora_modules(vllm_binary: DiscoveredBinary) -> None:
    spec = RuntimeSpec.model_validate(
        {
            "name": "qwen",
            "engine": EngineKind.vllm,
            "modelPath": "/models/Qwen3-8B",
            "adapters": [
                {"name": "pirate", "path": "/models/loras/pirate", "rank": 24},
                {"name": "poet", "path": "/models/loras/poet"},
            ],
        }
    )
    argv = VllmAdapter().build_argv(spec, vllm_binary, port=8090)

    assert "--enable-lora" in argv
    assert _after(argv, "--lora-modules") == [
        "pirate=/models/loras/pirate",
        "poet=/models/loras/poet",
    ]
    assert _after(argv, "--max-loras") == ["2"]
    # vLLM takes a rank from its own list; 24 rounds up to 32.
    assert _after(argv, "--max-lora-rank") == ["32"]

    plain = VllmAdapter().build_argv(spec.model_copy(update={"adapters": None}), vllm_binary, 8090)
    assert "--enable-lora" not in plain


def test_an_engine_that_loads_no_adapters_refuses_them() -> None:
    spec = RuntimeSpec.model_validate(
        {
            "name": "flux",
            "engine": EngineKind.sd_cpp,
            "modelPath": "/models/flux.gguf",
            "adapters": [SHAKESPEARE],
        }
    )
    problem = validate_spec(spec)
    assert problem is not None and "adapters" in problem


def test_two_adapters_of_one_name_are_refused() -> None:
    problem = validate_spec(_llama(adapters=[SHAKESPEARE, {**PIRATE, "name": "shakespeare"}]))
    assert problem is not None and "shakespeare" in problem


def test_the_companion_is_told_each_adapter_where_this_node_opens_it() -> None:
    companions.set_local_path_resolver(lambda path: path.replace("/models", "D:/m"))
    try:
        overrides = companions.companion_overrides(_llama(adapters=[SHAKESPEARE, PIRATE]))
    finally:
        companions.set_local_path_resolver(None)
    assert overrides["adapters"] == [
        "shakespeare\tD:/m/loras/shakespeare.gguf",
        "pirate\tD:/m/loras/pirate.gguf",
    ]
    assert "adapters" in companions.MANAGED_KEYS
    assert companions.render_config(runtime_name="tiny", alias="tiny")["adapters"] is None


async def test_the_engine_says_which_adapters_it_loaded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/lora-adapters"
        return httpx.Response(
            200, json=[{"id": 0, "path": "/models/loras/shakespeare.gguf", "scale": 0.0}]
        )

    _http.set_shared_client(
        "engine-probe", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    listed = await LlamaCppAdapter().read_adapters("http://127.0.0.1:8090")
    assert listed == [(0, "/models/loras/shakespeare.gguf")]


def test_a_profile_s_adapters_reach_its_runtime() -> None:
    model = {"name": "tiny", "path": "/models/tiny.gguf"}
    profile = {
        "id": "p1",
        "name": "with adapters",
        "default": True,
        "engine": "llama_cpp",
        "adapters": [SHAKESPEARE],
    }
    spec = runtime_spec(model, profile, start=False)
    assert [a.model_dump(exclude_none=True) for a in spec.adapters or []] == [SHAKESPEARE]
