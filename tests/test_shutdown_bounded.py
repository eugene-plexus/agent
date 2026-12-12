"""The agent's stop never waits for ever on one step (agent#63).

uvicorn closes its listener first, then awaits the app's lifespan shutdown
with no bound at all (`LifespanOn.shutdown` is `await shutdown_event.wait()`).
The agent's lifespan shutdown is a long run of awaits, and the one that
supervises the children is near the end. One step that never returns left the
agent alive with no listener, its health loop still polling and its gateway
still running, and nothing to end it (a launchd job stopped by its own helper
is never force-killed).

These tests stop a real lifespan with one step stuck or failing, and ask for
the two things that must hold: the stop ends, and the steps after it still run.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eugene_plexus_agent import app as app_module

#: A bound short enough for a test, long enough that a slow runner is not a flake.
STEP_SECONDS = 0.5
#: What the test allows a stop that must end: the bound, plus the steps after it.
ENDS_WITHIN = 8.0


def _stop_lifespan(app: FastAPI, release: threading.Event, last_ran: threading.Event) -> bool:
    """Start the lifespan, leave it, and say whether the stop got to its last step in time.

    A thread of its own, because without the fix the leaving never ends, and a
    test that never ends is the failure this file exists to catch. The last
    step is what is watched, not the end of `with TestClient`: the test's own
    stuck step is still alive after the stop, and the event loop's teardown
    waits for it until `release`.
    """

    def run() -> None:
        with TestClient(app):
            pass

    thread = threading.Thread(target=run, name="lifespan", daemon=True)
    thread.start()
    reached = last_ran.wait(ENDS_WITHIN)
    release.set()  # frees a stuck step so the loop can close and the test process can exit
    thread.join(timeout=10)
    return reached


def _record_last_step(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], threading.Event]:
    """`aclose_shared` is the last step of the stop; note when it runs."""
    reached: list[str] = []
    last_ran = threading.Event()

    async def last() -> None:
        reached.append("aclose_shared")
        last_ran.set()

    monkeypatch.setattr(app_module, "aclose_shared", last)
    monkeypatch.setattr(app_module, "SHUTDOWN_STEP_SECONDS", STEP_SECONDS, raising=False)
    return reached, last_ran


def test_a_step_that_ignores_its_cancel_does_not_hold_the_stop(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    reached, last_ran = _record_last_step(monkeypatch)

    async def stuck() -> None:
        # A task that swallows its cancel: the shape `await task` waits on for ever.
        while not release.is_set():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(app_module, "close_installers", stuck)
    assert _stop_lifespan(app, release, last_ran), "the stop is still waiting on the stuck step"
    assert reached == ["aclose_shared"], "the steps after the stuck one did not run"


def test_a_step_that_fails_does_not_skip_the_ones_after_it(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    reached, last_ran = _record_last_step(monkeypatch)

    async def broken() -> None:
        raise RuntimeError("a close that raises")

    monkeypatch.setattr(app_module, "close_installers", broken)
    assert _stop_lifespan(app, release, last_ran)
    # Before: the exception left the lifespan at once, and every step after it
    # (the children's stop among them) never ran.
    assert reached == ["aclose_shared"]


def test_the_stuck_step_is_named_in_the_log(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    release = threading.Event()
    _, last_ran = _record_last_step(monkeypatch)

    async def stuck() -> None:
        while not release.is_set():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(app_module, "close_installers", stuck)
    with caplog.at_level("ERROR", logger=app_module.log.name):
        assert _stop_lifespan(app, release, last_ran)
    named = [r.getMessage() for r in caplog.records if "did not finish" in r.getMessage()]
    assert len(named) == 1, named
    assert "engine downloads" in named[0] and "0.5 s" in named[0], named


def test_shutdown_step_returns_when_the_step_is_done_and_leaves_a_slow_one() -> None:
    """The helper itself: a finished step costs nothing, a stuck one costs its bound."""
    release = threading.Event()

    async def quick() -> None:
        await asyncio.sleep(0)

    async def stuck() -> None:
        while not release.is_set():
            try:
                await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                continue

    step: Callable[..., Awaitable[None]] = app_module._shutdown_step

    async def both() -> tuple[float, float]:
        began = time.perf_counter()
        await step("quick", quick(), 5.0)
        quick_took = time.perf_counter() - began
        began = time.perf_counter()
        await step("stuck", stuck(), 0.3)
        stuck_took = time.perf_counter() - began
        # `asyncio.run` cancels what is left and waits for it: let the stuck one go.
        release.set()
        return quick_took, stuck_took

    quick_took, stuck_took = asyncio.run(both())
    assert quick_took < 1.0
    assert 0.25 <= stuck_took < 3.0
