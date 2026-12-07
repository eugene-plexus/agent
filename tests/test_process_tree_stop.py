"""A stopped launcher must not leave its engine computing or holding memory."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from pathlib import Path

import psutil
import pytest

from eugene_plexus_agent import process_signals, process_tree
from eugene_plexus_agent.runtimes import RuntimeSupervisor
from eugene_plexus_agent.supervisor import SpawnPlan, SupervisedProcess

real_snapshot = process_tree.snapshot


class Planner:
    name = log_prefix = "tree-test"

    def __init__(self, script: Path, directory: Path) -> None:
        self.script, self.directory = script, directory
        self.spawns = 0

    def plan(self) -> SpawnPlan:
        self.spawns += 1
        return SpawnPlan(
            [
                getattr(sys, "_base_executable", sys.executable),
                str(self.script),
                str(self.directory),
            ],
            dict(os.environ),
        )

    def reset(self) -> None:
        pass

    def on_crash_threshold(self) -> bool:
        return False

    def explain_exit(self, return_code: int, output: list[str]) -> str | None:
        return None


async def until(predicate) -> None:
    async with asyncio.timeout(5):
        while not predicate():  # noqa: ASYNC110 - observing an OS process/file, not an asyncio producer
            await asyncio.sleep(0.01)


def child_pid(path: Path) -> int | None:
    """The pid the child wrote, or None until it can be read.

    Existing is not readable: the file can be seen before its content is
    there, and on Windows opening a file that has only just appeared is
    refused for a moment (PermissionError). Both showed on loaded CI runners.
    """
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


async def wait_for_child_pid(path: Path) -> int:
    async with asyncio.timeout(5):
        while (pid := child_pid(path)) is None:  # noqa: ASYNC110 - observing a file an OS process writes
            await asyncio.sleep(0.01)
    return pid


@pytest.mark.parametrize("action", ["stop", "restart", "kill"])
async def test_launcher_exit_waits_for_its_descendant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    monkeypatch.setattr(process_tree, "snapshot", real_snapshot)
    if action == "kill":
        monkeypatch.setattr(process_tree, "GRACE_SECONDS", 0.3)
    script = tmp_path / "tree.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "if len(sys.argv) == 2:\n"
        "    child = subprocess.Popen([sys.executable, __file__, str(p), 'child'], "
        "stdin=subprocess.DEVNULL, "
        + (
            "stdout=None, stderr=None)\n"
            if action == "kill"
            else "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        )
        + "    while True: time.sleep(.01)\n"
        "else:\n"
        # Written whole, then renamed: `write_text` creates the file empty first, and
        # the test, which waits for the file to exist, read it empty on a loaded runner.
        "    (p / 'child.tmp').write_text(str(os.getpid()))\n"
        "    os.replace(p / 'child.tmp', p / 'child')\n"
        "    while not (p / 'release').exists(): time.sleep(.01)\n",
        encoding="utf-8",
    )
    planner = Planner(script, tmp_path)
    sp = SupervisedProcess(planner, logging.getLogger("tree-test"))
    descendants: list[psutil.Process] = []
    leaf_pids: list[int] = []

    def stop_parent(proc, **kwargs):
        # Model a launcher exiting while a native engine keeps freeing memory.
        root = psutil.Process(proc.pid)
        descendants.extend(root.children(recursive=True))
        leaf_pid = leaf_pids[0]
        for process in reversed(descendants):
            if process.pid != leaf_pid:
                with contextlib.suppress(psutil.NoSuchProcess):
                    process.kill()
        proc.kill()
        return process_signals.StopSignal.terminate_process

    monkeypatch.setattr(process_signals, "request_stop", stop_parent)
    pending = None
    try:
        sp.start()
        leaf_pids.append(await wait_for_child_pid(tmp_path / "child"))
        leaf = psutil.Process(leaf_pids[0])
        original = sp._proc
        pending = asyncio.create_task(getattr(sp, "stop" if action == "kill" else action)())
        await until(lambda: original.returncode is not None)
        await asyncio.sleep(0.1)
        assert leaf.is_running()
        assert not pending.done(), "shutdown completed while the engine child was still alive"
        assert planner.spawns == 1, "replacement launched before the old engine released resources"
        if action != "kill":
            (tmp_path / "release").touch()
        await asyncio.wait_for(pending, 5)
        assert not leaf.is_running() or leaf.status() == psutil.STATUS_ZOMBIE
    finally:
        (tmp_path / "release").touch()
        for child in descendants:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        if pending is not None:
            with contextlib.suppress(Exception):
                await pending
        await sp.stop()


async def test_runtime_is_tracked_until_stop_finishes() -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class HeldStop:
        async def stop(self):
            entered.set()
            await release.wait()

    supervisor = RuntimeSupervisor()
    process = HeldStop()
    supervisor._processes["held"] = process
    pending = asyncio.create_task(supervisor.stop_one("held"))
    try:
        await entered.wait()
        assert supervisor._processes.get("held") is process
    finally:
        release.set()
        await pending
    assert "held" not in supervisor._processes


class _FakeProcess:
    """Minimal psutil.Process stand-in modeling psutil 7.2.2's recursive bug
    (comparing descendant create_time to the root rather than its immediate
    parent) and parent exit/PID-reuse races during enumeration (agent#62)."""

    def __init__(
        self,
        pid: int,
        ppid: int,
        ctime: float,
        table: dict[int, _FakeProcess],
        *,
        on_enumerate=None,
    ) -> None:
        self.pid = pid
        self._ppid = ppid
        self._ctime = ctime
        self._table = table
        self._running = True
        self._killed = False
        self._on_enumerate = on_enumerate
        table[pid] = self

    def __hash__(self) -> int:
        return hash((self.pid, self._ctime))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeProcess) and (self.pid, self._ctime) == (
            other.pid,
            other._ctime,
        )

    def ppid(self) -> int:
        if not self._running:
            raise psutil.NoSuchProcess(self.pid)
        return self._ppid

    def create_time(self) -> float:
        return self._ctime

    def is_running(self) -> bool:
        if not self._running:
            return False
        current = self._table.get(self.pid)
        return current is self

    def status(self) -> str:
        if not self.is_running():
            raise psutil.NoSuchProcess(self.pid)
        return psutil.STATUS_RUNNING

    def kill(self) -> None:
        self._killed = True
        self._running = False

    def children(self, recursive: bool = False) -> list[_FakeProcess]:
        if not self.is_running():
            raise psutil.NoSuchProcess(self.pid)
        if not recursive:
            direct = [p for p in list(self._table.values()) if p._ppid == self.pid]
            if self._on_enumerate is not None:
                self._on_enumerate(self)
            return direct
        # Reproduce psutil 7.2.2's exact recursive behavior: compare every
        # descendant's create_time against the ROOT (`self._ctime`), not the
        # immediate parent.
        found: list[_FakeProcess] = []
        stack = [self.pid]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for candidate in list(self._table.values()):
                if candidate._ppid == cur and self._ctime <= candidate._ctime:
                    found.append(candidate)
                    stack.append(candidate.pid)
        return found


async def test_snapshot_and_finish_reject_alien_process_with_stale_intermediate_ppid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """agent#62: an orphan carrying a stale PPID later reused by an
    intermediate child is newer than the root but older than its claimed
    immediate parent; snapshot() and finish() must never claim or kill it."""
    table: dict[int, _FakeProcess] = {}
    root = _FakeProcess(100, os.getpid(), 10.0, table)
    mid = _FakeProcess(200, root.pid, 30.0, table)
    real_leaf = _FakeProcess(300, mid.pid, 40.0, table)
    # Alien orphan: created at 20.0 (newer than root 10.0, older than mid 30.0)
    # with stale ppid == mid.pid.
    alien = _FakeProcess(400, mid.pid, 20.0, table)

    monkeypatch.setattr(process_tree, "snapshot", real_snapshot)
    monkeypatch.setattr(psutil, "Process", lambda pid: table[pid])
    monkeypatch.setattr(process_tree, "GRACE_SECONDS", 0.05)
    monkeypatch.setattr(process_tree, "KILL_SECONDS", 0.5)

    captured = process_tree.snapshot(root.pid)
    assert mid in captured
    assert real_leaf in captured
    assert alien not in captured

    # Also verify finish() discovering new descendants from `mid` never claims
    # or kills the alien process while still terminating genuine descendants.
    await process_tree.finish([mid], name="test-rt", logger=logging.getLogger("tree-test"))
    assert real_leaf._killed is True
    assert alien._killed is False
    assert alien.is_running() is True


@pytest.mark.parametrize("race", ["exited", "reused"])
def test_snapshot_rejects_children_when_parent_changes_during_enumeration(
    monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    """agent#62: if an intermediate parent exits or its PID is reused during
    child enumeration, its enumerated batch is rejected."""
    table: dict[int, _FakeProcess] = {}
    root = _FakeProcess(100, os.getpid(), 10.0, table)

    def mutate_parent(parent: _FakeProcess) -> None:
        if race == "exited":
            parent._running = False
            table.pop(parent.pid, None)
        else:
            # Another unrelated process reused parent's PID with a newer ctime.
            parent._running = False
            _FakeProcess(parent.pid, 1, 50.0, table)

    mid = _FakeProcess(200, root.pid, 30.0, table, on_enumerate=mutate_parent)
    suspect = _FakeProcess(300, mid.pid, 40.0, table)

    monkeypatch.setattr(process_tree, "snapshot", real_snapshot)
    monkeypatch.setattr(psutil, "Process", lambda pid: table[pid])

    captured = process_tree.snapshot(root.pid)
    assert suspect not in captured


async def test_end_tool_skips_alien_process_with_stale_intermediate_ppid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """agent#62: engine_rollout._end_tool shares the same verified immediate-
    ancestry check instead of raw psutil.Process.children(recursive=True)."""
    from eugene_plexus_agent import engine_rollout

    table: dict[int, _FakeProcess] = {}
    root = _FakeProcess(100, os.getpid(), 10.0, table)
    mid = _FakeProcess(200, root.pid, 30.0, table)
    real_leaf = _FakeProcess(300, mid.pid, 40.0, table)
    alien = _FakeProcess(400, mid.pid, 20.0, table)

    class _FakeSubprocess:
        pid = root.pid

        def kill(self) -> None:
            root.kill()

        async def wait(self) -> int:
            return 0

    monkeypatch.setattr(psutil, "Process", lambda pid: table[pid])
    await engine_rollout._end_tool(_FakeSubprocess())  # type: ignore[arg-type]
    assert mid._killed is True
    assert real_leaf._killed is True
    assert alien._killed is False
