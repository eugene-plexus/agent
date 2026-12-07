"""Wait for the descendants observed before asking their launcher to stop."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time

import psutil

GRACE_SECONDS = 30.0
KILL_SECONDS = 5.0


def _verified_direct_children(parent: psutil.Process) -> list[psutil.Process]:
    """Direct children whose immediate parent identity and creation time
    match `parent`, re-checking `parent` after enumeration (agent#62).

    `psutil.Process.children(recursive=True)` compares every descendant's
    creation time against the tree root rather than its immediate parent. On
    Windows an orphan retains a stale PPID; if an intermediate child reuses
    that PID, an unrelated process newer than the root but older than the
    intermediate child can be claimed. Walking one hop at a time and
    re-checking parent identity closes both that window and parent exit/reuse
    during enumeration.
    """
    try:
        parent_pid = parent.pid
        parent_ctime = parent.create_time()
        if not parent.is_running():
            return []
        candidates = parent.children(recursive=False)
        # Re-check parent identity after enumeration: `is_running()` compares
        # live (pid, create_time) so both parent exit and PID reuse return False.
        if not parent.is_running() or parent.create_time() != parent_ctime:
            return []
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []
    verified: list[psutil.Process] = []
    for child in candidates:
        try:
            if child.ppid() != parent_pid:
                continue
            if child.create_time() < parent_ctime:
                continue
            if not parent.is_running() or parent.create_time() != parent_ctime:
                return []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        verified.append(child)
    return verified


def verified_descendants(root: psutil.Process) -> list[psutil.Process]:
    """All descendants of `root`, verifying immediate parent ancestry at each
    level and retaining Process identities rather than bare PIDs."""
    seen: set[psutil.Process] = {root}
    descendants: list[psutil.Process] = []
    queue: list[psutil.Process] = [root]
    while queue:
        parent = queue.pop(0)
        for child in _verified_direct_children(parent):
            if child in seen:
                continue
            seen.add(child)
            descendants.append(child)
            queue.append(child)
    return descendants


def snapshot(pid: int) -> list[psutil.Process]:
    """Retain process identities, not bare PIDs which the OS can reuse."""
    try:
        root = psutil.Process(pid)
        if root.ppid() != os.getpid():
            raise RuntimeError(f"refusing to inspect pid {pid}: it is not this agent's child")
        return verified_descendants(root)
    except psutil.NoSuchProcess:
        return []


def _alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


async def finish(children: list[psutil.Process], *, name: str, logger: logging.Logger) -> None:
    """A bounded graceful drain, then kill only identities in this process tree.

    Children can have their own workers. Keep observing those while they exit,
    so workers created during shutdown join the same deadline.
    """
    known = set(children)

    def remaining() -> list[psutil.Process]:
        for child in list(known):
            if _alive(child):
                with contextlib.suppress(psutil.NoSuchProcess):
                    known.update(verified_descendants(child))
        return [child for child in known if _alive(child)]

    deadline = time.perf_counter() + GRACE_SECONDS
    while alive := remaining():
        if time.perf_counter() >= deadline:
            break
        await asyncio.sleep(0.05)
    if not alive:
        return
    logger.warning(
        "%s descendants did not exit after %.1fs: killing pids %s",
        name,
        GRACE_SECONDS,
        [child.pid for child in alive],
    )
    deadline = time.perf_counter() + KILL_SECONDS
    while alive := remaining():
        for child in alive:
            # psutil checks creation time before kill; an unrelated replacement
            # which reused this PID must never be ended by this stop request.
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        if time.perf_counter() >= deadline:
            raise RuntimeError(
                f"{name}: engine descendants still alive after kill: "
                f"{[child.pid for child in alive]}"
            )
        await asyncio.sleep(0.05)
