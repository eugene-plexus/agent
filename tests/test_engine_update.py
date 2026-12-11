"""Row 73: a checked update of the vLLM Eugene installed (row 13's rollout).

vLLM has no speed or answers instrument here, so each model is checked by
starting it on the new version (R13-CHECK-2): a version that cannot run a
model keeps that model on the version in use, and a version that runs none
of them is kept off. Runtimes on vLLM's container or the owner's own vLLM
are never moved.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eugene_plexus_agent import engine_rollout, runtime_drain
from eugene_plexus_agent._generated.models import (
    EngineKind,
    EngineRolloutRequest,
    EngineRolloutRuntimeState,
    EngineRolloutState,
    RuntimeDrainReason,
    RuntimeDrainThen,
    RuntimeSpec,
    RuntimeStatus,
)
from eugene_plexus_agent.engines import vllm_managed
from eugene_plexus_agent.engines.acquisition import ManagedStore

ENGINE = EngineKind.vllm


def _build(store: ManagedStore, version: str, minute: int) -> None:
    """A managed vLLM build as the installer commits it."""
    directory = store.build_dir(version)
    (directory / "venv" / "bin").mkdir(parents=True)
    (directory / "venv" / "bin" / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")
    (directory / "install.json").write_text(
        json.dumps(
            {
                "version": version,
                "variant": "cuda",
                "binary": "venv/bin/vllm",
                "installedAt": f"2026-12-01T00:{minute:02d}:00+00:00",
                "sizeBytes": 1,
            }
        ),
        encoding="utf-8",
    )


def _spec(name: str, **flags: Any) -> RuntimeSpec:
    return RuntimeSpec.model_validate(
        {"name": name, "engine": "vllm", "modelPath": f"/m/{name}", "port": 9001, "flags": flags}
    )


class Fleet:
    """vLLM runtimes on one node: each runs the version its store entry names,
    and a version in `bad` cannot load the model."""

    def __init__(self, store: ManagedStore, specs: list[RuntimeSpec], bad: set[str]) -> None:
        self.store = store
        self.specs = {spec.name: spec for spec in specs}
        self.bad = bad
        self.running: dict[str, str] = {}
        self.crashed: dict[str, str] = {}
        self.config: dict[str, Any] = {}
        self.drains: Any = None
        for name in self.specs:
            self.start(name)

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        return list(self.specs.values())

    def get_runtime_spec(self, name: str) -> RuntimeSpec | None:
        return self.specs.get(name)

    def get_config(self, key: str) -> Any:
        return self.config.get(key)

    def is_running(self, name: str) -> bool:
        return name in self.running

    def start(self, name: str) -> None:
        build = self.store.current(runtime=name)
        assert build is not None
        self.crashed.pop(name, None)
        if build.version in self.bad:
            self.crashed[name] = f"ValueError: vLLM {build.version} cannot load this model"
        else:
            self.running[name] = build.version

    async def stop_one(self, name: str, **_: Any) -> None:
        self.running.pop(name, None)

    def compose(self, spec: RuntimeSpec) -> Any:
        name = spec.name
        if name in self.crashed:
            status = RuntimeStatus.crashed
        elif name in self.running:
            status = RuntimeStatus.ready
            if self.drains is not None and self.drains.leaving(name):
                status = RuntimeStatus.draining
        else:
            status = RuntimeStatus.stopped
        return SimpleNamespace(
            status=status,
            engineVersion=self.running.get(name),
            lastError=self.crashed.get(name),
            url=None,
            capabilities=None,
            container=None,
        )


def _setup(
    tmp_path: Path, specs: list[RuntimeSpec], bad: set[str]
) -> tuple[engine_rollout.EngineRollouts, ManagedStore, Fleet]:
    store = ManagedStore(tmp_path / "engines", ENGINE)
    _build(store, "0.34.0", 1)
    store.set_in_use("0.34.0")
    _build(store, "0.35.0", 2)
    fleet = Fleet(store, specs, bad)
    app = SimpleNamespace(state=SimpleNamespace())
    app.state.agent_state = fleet
    app.state.runtime_supervisor = fleet

    async def run_then(name: str, then: RuntimeDrainThen, reason: RuntimeDrainReason) -> None:
        await fleet.stop_one(name)
        if then is RuntimeDrainThen.restart:
            fleet.start(name)

    app.state.runtime_drains = runtime_drain.RuntimeDrains(
        run_then=run_then, is_running=fleet.is_running
    )
    fleet.drains = app.state.runtime_drains
    rollouts = engine_rollout.EngineRollouts(app, tmp_path / "engine-rollouts.json")
    app.state.engine_rollouts = rollouts
    rollouts.store_for = lambda engine: store

    async def launch(name: str) -> str | None:
        fleet.start(name)
        return None

    async def probe(view: Any) -> str | None:
        return None

    async def never_measured(*_: Any) -> Any:
        raise AssertionError("vLLM has no measurement; it is checked by starting it")

    rollouts.launch = launch
    rollouts.probe = probe
    rollouts.measure_model = never_measured
    rollouts.poll_seconds = 0.01
    return rollouts, store, fleet


async def _ended(rollouts: engine_rollout.EngineRollouts) -> Any:
    await asyncio.wait_for(asyncio.shield(rollouts._tasks[ENGINE.value]), 5)
    rollout = rollouts.get(ENGINE)
    assert rollout is not None
    return rollout


@pytest.fixture(autouse=True)
def _fast_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_drain, "TICK_SECONDS", 0.01)


async def test_a_failed_check_keeps_the_old_vllm(tmp_path: Path) -> None:
    """0.35.0 cannot load the model: it goes back to 0.34.0, which stays in
    use, and the reason is vLLM's own words."""
    rollouts, store, fleet = _setup(tmp_path, [_spec("qwen")], bad={"0.35.0"})
    await rollouts.start(ENGINE, EngineRolloutRequest(version="0.35.0"))
    rollout = await _ended(rollouts)
    assert rollout.state is EngineRolloutState.kept, rollout.message
    assert "cannot load this model" in (rollout.message or "")
    assert store.in_use().version == "0.34.0"
    assert fleet.running == {"qwen": "0.34.0"}
    assert {b.version for b in store.list_builds()} == {"0.34.0", "0.35.0"}


async def test_a_passed_check_moves_the_models_and_keeps_the_previous(tmp_path: Path) -> None:
    rollouts, store, fleet = _setup(tmp_path, [_spec("qwen")], bad=set())
    await rollouts.start(ENGINE, EngineRolloutRequest(version="0.35.0"))
    rollout = await _ended(rollouts)
    assert rollout.state is EngineRolloutState.done, rollout.message
    assert store.in_use().version == "0.35.0" and store.in_use().previous == "0.34.0"
    assert fleet.running == {"qwen": "0.35.0"}
    [check] = rollout.check.models
    assert vllm_managed.__name__ and engine_rollout.VLLM_UNMEASURED in (check.reason or "")
    assert {b.version for b in store.list_builds()} == {"0.34.0", "0.35.0"}


async def test_keep_previous_off_removes_the_old_vllm_after_the_move(tmp_path: Path) -> None:
    rollouts, store, fleet = _setup(tmp_path, [_spec("qwen")], bad=set())
    fleet.config[vllm_managed.CONFIG_KEEP_PREVIOUS] = False
    await rollouts.start(ENGINE, EngineRolloutRequest(version="0.35.0"))
    rollout = await _ended(rollouts)
    assert rollout.state is EngineRolloutState.done, rollout.message
    assert [b.version for b in store.list_builds()] == ["0.35.0"]


async def test_the_container_and_my_own_vllm_are_not_moved(tmp_path: Path) -> None:
    specs = [
        _spec("mine", source="binary"),
        _spec("boxed", source="container"),
        _spec("ours", source="managed"),
    ]
    rollouts, _store, _fleet = _setup(tmp_path, specs, bad=set())
    await rollouts.start(ENGINE, EngineRolloutRequest(version="0.35.0"))
    rollout = await _ended(rollouts)
    assert {r.name: r.state for r in rollout.runtimes} == {"ours": EngineRolloutRuntimeState.moved}
