"""A self-restart never leaves a hung agent alive (agent#63).

The Mac daemon's restart is the agent's own helper sending TERM and relying on
`KeepAlive`. launchd force-kills a job only when launchd stopped it, so an agent
that hung while stopping stayed up with no listener. The helper now kills what
is still there after a bounded wait.

The POSIX tests run the helper's real script against fake agents: one that
ignores TERM (the hang), one that obeys it (the normal stop). They need `sh`,
`ps` and `pgrep`, which Linux and macOS share and Windows lacks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest

from eugene_plexus_agent import reach
from eugene_plexus_agent._generated.models import AgentRestart, Mechanism

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the helper is sh, ps and pgrep")

#: The grace the tests give the fake agent: short, but longer than the one-second
#: pause the helper makes before its TERM, so the TERM is seen to be ignored.
GRACE = 3


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _wait_until(check, seconds: float) -> bool:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if check():
            return True
        time.sleep(0.05)
    return check()


@pytest.fixture
def started() -> Iterator[list[subprocess.Popen[str]]]:
    """Processes a test starts, ended at the end whatever the test did."""
    procs: list[subprocess.Popen[str]] = []
    yield procs
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def _fake_agent(
    tmp_path: Path, started: list[subprocess.Popen[str]], *, obeys_term: bool
) -> tuple[subprocess.Popen[str], int]:
    """A stand-in agent with one child of its own. Returns it and the child's pid."""
    child_file = tmp_path / "child.pid"
    ignore = "" if obeys_term else "signal.signal(signal.SIGTERM, signal.SIG_IGN)"
    script = textwrap.dedent(
        f"""
        import signal, subprocess, sys, time
        {ignore}
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        open({str(child_file)!r}, "w").write(str(child.pid))
        print("ready", flush=True)
        while True:
            time.sleep(0.1)
        """
    )
    agent = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    started.append(agent)
    assert agent.stdout is not None
    assert agent.stdout.readline().strip() == "ready"
    child = int(child_file.read_text())
    return agent, child


def _bystander(started: list[subprocess.Popen[str]]) -> subprocess.Popen[str]:
    """A process of the same account that is nobody's descendant: it must survive."""
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True, text=True
    )
    started.append(other)
    return other


def _run_helper(
    pid: int, grace: int = GRACE, env: dict[str, str] | None = None
) -> subprocess.Popen[str]:
    argv = reach.restart_argv(
        AgentRestart(
            mechanism=Mechanism.launchd, canSelfRestart=True, command=reach.DAEMON_RESTART_COMMAND
        )
    )
    assert argv is not None
    # The real argv, with this test's agent in place of this process and its own grace.
    argv = [*argv[:4], str(pid), str(grace)]
    return subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


@posix_only
def test_an_agent_that_ignores_the_stop_is_killed_with_what_runs_below_it(
    tmp_path: Path, started: list[subprocess.Popen[str]]
) -> None:
    agent, child = _fake_agent(tmp_path, started, obeys_term=False)
    bystander = _bystander(started)
    helper = _run_helper(agent.pid)

    # Before the fix: the TERM is ignored and nothing else happens, for ever.
    assert _wait_until(lambda: agent.poll() is not None, GRACE + 8), (
        "the agent that ignores TERM was never killed"
    )
    assert agent.returncode == -9
    assert _wait_until(lambda: _gone(child), 5), "the agent's own child was left running"
    assert helper.wait(timeout=10) == 0
    # Only the agent's own tree: a process that is nobody's descendant lives.
    assert bystander.poll() is None


@posix_only
def test_an_agent_that_stops_is_not_killed_and_the_helper_does_not_wait_out_the_grace(
    tmp_path: Path, started: list[subprocess.Popen[str]]
) -> None:
    agent, child = _fake_agent(tmp_path, started, obeys_term=True)
    began = time.perf_counter()
    helper = _run_helper(agent.pid, grace=60)

    assert agent.wait(timeout=10) == -15, "the agent that obeys TERM did not get it"
    assert helper.wait(timeout=10) == 0
    # It stopped on the TERM: the helper left at once, and sent no KILL.
    assert time.perf_counter() - began < 10
    # The agent's child is its own business on a working stop (the real agent
    # stops its children itself); the helper must not have touched it.
    assert not _gone(child)
    psutil.Process(child).kill()


@posix_only
def test_a_pid_that_is_not_the_agent_any_more_is_never_killed(
    tmp_path: Path, started: list[subprocess.Popen[str]]
) -> None:
    """The helper is given a pid; if that pid is another process by the time of
    the kill, it is left alone. Here the pid is already gone at the start."""
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=10)
    bystander = _bystander(started)
    helper = _run_helper(gone.pid)
    assert helper.wait(timeout=10) == 0
    assert bystander.poll() is None


@posix_only
def test_when_the_start_time_cannot_be_read_it_stops_the_agent_and_kills_nothing(
    tmp_path: Path, started: list[subprocess.Popen[str]]
) -> None:
    """No `ps` answer means the helper cannot tell this process from a later one
    that reuses the pid. It sends the TERM it always sent, and never a KILL."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ps").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8", newline="\n")
    (fake / "ps").chmod(0o755)
    agent, _ = _fake_agent(tmp_path, started, obeys_term=False)
    path = f"{fake}{os.pathsep}{os.environ['PATH']}"
    helper = _run_helper(agent.pid, env={**os.environ, "PATH": path})
    assert helper.wait(timeout=15) == 0
    time.sleep(GRACE + 1)
    assert agent.poll() is None, "the agent was killed without a start time to check it by"


@posix_only
def test_the_helper_does_not_kill_itself_before_the_agents_children(
    tmp_path: Path, started: list[subprocess.Popen[str]]
) -> None:
    """The helper is a child of the agent it kills, and `spawn_restart` starts it
    before anything else the agent does later. The walk must skip its own pid, or
    it ends itself half way down the list and leaves the agent's children."""
    argv = reach.restart_argv(
        AgentRestart(
            mechanism=Mechanism.launchd, canSelfRestart=True, command=reach.DAEMON_RESTART_COMMAND
        )
    )
    assert argv is not None
    child_file = tmp_path / "child.pid"
    agent_source = textwrap.dedent(
        f"""
        import os, signal, subprocess, sys, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        helper = {list(argv[:4])!r} + [str(os.getpid()), "{GRACE}"]
        subprocess.Popen(helper, start_new_session=True)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        open({str(child_file)!r}, "w").write(str(child.pid))
        while True:
            time.sleep(0.1)
        """
    )
    agent = subprocess.Popen([sys.executable, "-c", agent_source], start_new_session=True)
    started.append(agent)
    assert _wait_until(lambda: agent.poll() is not None, GRACE + 8), "the agent was not killed"
    child = int(child_file.read_text())
    assert _wait_until(lambda: _gone(child), 5), "the helper stopped before it reached the child"


def test_the_daemon_restart_names_the_wait_and_a_kill() -> None:
    argv = reach.restart_argv(
        AgentRestart(
            mechanism=Mechanism.launchd, canSelfRestart=True, command=reach.DAEMON_RESTART_COMMAND
        )
    )
    assert argv is not None
    assert argv[:2] == ["/bin/sh", "-c"]
    assert "kill -KILL" in argv[2] and "kill -TERM" in argv[2]
    assert argv[-1] == str(reach.HUNG_STOP_SECONDS)
    # The wait covers a stop that works (a gateway's 20 s drain and five more),
    # and no more than a person will sit through.
    assert 25 <= reach.HUNG_STOP_SECONDS <= 45


def test_the_windows_service_restart_outlasts_the_services_own_stop() -> None:
    """`SvcDoRun` gives the agent's thread 90 s to stop (`winservice.py`). The
    helper that starts the service again retries the start (it fails while the
    stop is pending); a retry window shorter than that leaves the service
    stopped for good after a slow stop, which is the same hang by another road."""
    waited = sum(pace - 1 for pace in reach._RESTART_PACES)
    assert waited >= 90 + 10, f"the start is tried for {waited} s only"
