"""Timeouts, the FYMESHER_MCP_TIMEOUT override and the progress keepalive. Fake CLI processes only."""

import asyncio
import contextlib
import errno
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path

import pytest

from fymesher_mcp import tools

CLI_TOOLS = {  # command -> a call of the tool that runs it
    "info": lambda: tools.info("x"),
    "validate-guides": lambda: tools.validate_guides("x"),
    "score": lambda: tools.score("x", "y"),
    "visibility": lambda: tools.visibility("x"),
    "remesh": lambda: tools.remesh("x", "o.obj"),
    "quad": lambda: tools.quad("x", "d", [100]),
}


@pytest.fixture(autouse=True)
def _fresh_env(monkeypatch):
    """No override from the caller's shell, and the read-once cache is empty before and after."""
    monkeypatch.delenv(tools.TIMEOUT_ENV, raising=False)
    tools._env_timeout.cache_clear()
    yield
    tools._env_timeout.cache_clear()


def _fake(tmp_path, monkeypatch, body: str) -> None:
    exe = tmp_path / "fake_cli"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(exe)])


def _gone(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # ENOENT at the open, ESRCH at the read: gone
        if Path("/proc/self/stat").exists():
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    return raw.rsplit(")", 1)[1].split()[0] == "Z"


def _stat_read_gives(monkeypatch, pid: int, outcome) -> None:
    """`/proc/<pid>/stat` raises `outcome` (an exception) or reads as `outcome` (a string); no real race."""
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if str(self) != f"/proc/{pid}/stat":
            return real(self, *args, **kwargs)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="simulates reads of Linux /proc")
@pytest.mark.parametrize("outcome, expected", [
    pytest.param(FileNotFoundError(errno.ENOENT, 'gone before the open'), True, id='enoent'),
    pytest.param(OSError(errno.ESRCH, 'gone between open and read'), True, id='esrch'),
    pytest.param(PermissionError(errno.EACCES, 'denied'), PermissionError, id='eacces'),
    pytest.param('no closing paren', IndexError, id='malformed'),
])
def test_gone_when_the_stat_read_goes_wrong(monkeypatch, outcome, expected):
    pid = os.getpid()  # alive, so a signal probe passes and only the simulated read decides
    _stat_read_gives(monkeypatch, pid, outcome)
    if isinstance(expected, type):
        with pytest.raises(expected):
            _gone(pid)
    else:
        assert _gone(pid) is expected


def test_timeout_table():
    assert tools.TIMEOUTS == {"info": 300, "validate-guides": 300, "score": 1200, "visibility": 2400,
                              "remesh": 3600, "quad": 3600}
    assert set(tools.TIMEOUTS) == set(CLI_TOOLS)


@pytest.mark.parametrize("command", sorted(CLI_TOOLS))
def test_each_tool_uses_its_commands_timeout(command, tmp_path, monkeypatch):
    _fake(tmp_path, monkeypatch, "exec sleep 5\n")
    monkeypatch.setitem(tools.TIMEOUTS, command, 0.2)
    r = CLI_TOOLS[command]()
    assert "timed out after 0.2s" in r["error"], r
    assert tools.TIMEOUT_ENV in r["error"], r


def test_env_override_replaces_the_default_and_is_read_once(tmp_path, monkeypatch):
    _fake(tmp_path, monkeypatch, "exec sleep 5\n")
    monkeypatch.setenv(tools.TIMEOUT_ENV, "0.3")
    assert "timed out after 0.3s" in tools.info("x")["error"]
    monkeypatch.setenv(tools.TIMEOUT_ENV, "0.1")
    assert "timed out after 0.3s" in tools.info("x")["error"]


def test_env_override_can_lengthen_a_call(tmp_path, monkeypatch):
    _fake(tmp_path, monkeypatch, "sleep 0.5; echo '{\"ok\": 1}'\n")
    monkeypatch.setitem(tools.TIMEOUTS, "info", 0.1)
    monkeypatch.setenv(tools.TIMEOUT_ENV, "30")
    assert tools.info("x") == {"ok": 1}


def test_empty_env_override_means_unset(monkeypatch):
    monkeypatch.setenv(tools.TIMEOUT_ENV, "  ")
    assert tools._env_timeout() is None


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "nan", "inf", "1e300", "10s"])
def test_bad_env_override_is_a_clear_error_and_starts_nothing(bad, tmp_path, monkeypatch):
    marker = tmp_path / "started"
    _fake(tmp_path, monkeypatch, f"touch {shlex.quote(str(marker))}\necho '{{}}'\n")
    monkeypatch.setenv(tools.TIMEOUT_ENV, bad)
    r = tools.info("x")
    assert r["error"].startswith(f"{tools.TIMEOUT_ENV}={bad!r}: expected a positive number"), r
    assert not marker.exists()


def test_bad_env_override_is_reported_at_server_start(monkeypatch, capsys):
    from fymesher_mcp.server import build_server

    monkeypatch.setenv(tools.TIMEOUT_ENV, "soon")
    build_server()
    assert f"{tools.TIMEOUT_ENV}='soon'" in capsys.readouterr().err


def test_timeout_kills_a_child_that_ignores_sigterm(tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    _fake(tmp_path, monkeypatch, f"trap '' TERM\necho $$ > {shlex.quote(str(pidfile))}\nsleep 5\n")
    t0 = time.monotonic()
    r = tools._run(["info"], timeout=0.5)
    assert "timed out" in r["error"], r
    assert time.monotonic() - t0 < 2.0
    pid = int(pidfile.read_text())
    try:
        assert _gone(pid), f"pid {pid} survived the timeout"
    finally:
        if not _gone(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def _payload(res) -> dict:
    return json.loads(res.content[0].text)


def _call_with_progress(monkeypatch, arguments, *, token=True, linger=0.6):
    """Call `info` over the SDK's in-memory client. Returns (result, server-side send times, client messages,
    time the call returned); waits `linger` seconds after the return so that a late send would be recorded."""
    from mcp.client import Client
    from mcp.server.mcpserver import Context

    from fymesher_mcp import server

    sent: list[float] = []
    received: list[tuple[float, str]] = []
    real = Context.report_progress

    async def spy(self, *a, **kw):
        sent.append(time.monotonic())
        await real(self, *a, **kw)

    monkeypatch.setattr(Context, "report_progress", spy)

    async def on_progress(progress, total, message):
        received.append((progress, message))

    async def main():
        async with Client(server.build_server()) as client:
            res = await client.call_tool("info", arguments, progress_callback=on_progress if token else None)
            returned = time.monotonic()
            await asyncio.sleep(linger)
            return res, returned

    res, returned = asyncio.run(main())
    return res, sent, received, returned


def test_keepalive_at_a_fixed_interval_while_the_child_runs(tmp_path, monkeypatch):
    from fymesher_mcp import server

    _fake(tmp_path, monkeypatch, "sleep 1.1; echo '{\"ok\": 1}'\n")
    monkeypatch.setattr(server, "KEEPALIVE_SECONDS", 0.25)
    t0 = time.monotonic()
    res, sent, received, returned = _call_with_progress(monkeypatch, {"input_path": "x"})
    assert not res.is_error and _payload(res) == {"ok": 1}, res
    assert 3 <= len(sent) <= 5, sent  # 1.1 s / 0.25 s = 4
    assert sent[0] - t0 >= 0.25
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    assert all(0.2 <= g < 0.5 for g in gaps), gaps
    assert all(t <= returned for t in sent), (sent, returned)
    assert len(received) == len(sent), (received, sent)
    values = [p for p, _ in received]
    assert values == sorted(values) and len(set(values)) == len(values), values
    assert all(m.startswith("fymesher info still running (") for _, m in received), received


def test_no_keepalive_for_a_call_shorter_than_the_interval(tmp_path, monkeypatch):
    from fymesher_mcp import server

    _fake(tmp_path, monkeypatch, "echo '{}'\n")
    monkeypatch.setattr(server, "KEEPALIVE_SECONDS", 0.4)
    res, sent, received, _ = _call_with_progress(monkeypatch, {"input_path": "x"})
    assert not res.is_error and sent == [] and received == []


def test_keepalive_stops_when_the_call_times_out(tmp_path, monkeypatch):
    from fymesher_mcp import server

    _fake(tmp_path, monkeypatch, "exec sleep 5\n")
    monkeypatch.setattr(server, "KEEPALIVE_SECONDS", 0.2)
    monkeypatch.setenv(tools.TIMEOUT_ENV, "0.7")
    res, sent, _, returned = _call_with_progress(monkeypatch, {"input_path": "x"})
    assert "timed out" in _payload(res)["error"], res
    assert 2 <= len(sent) <= 4, sent
    assert all(t <= returned for t in sent), (sent, returned)


def test_long_call_without_a_progress_token_still_works(tmp_path, monkeypatch):
    from fymesher_mcp import server

    _fake(tmp_path, monkeypatch, "sleep 0.5; echo '{\"ok\": 1}'\n")
    monkeypatch.setattr(server, "KEEPALIVE_SECONDS", 0.1)
    res, _, received, _ = _call_with_progress(monkeypatch, {"input_path": "x"}, token=False)
    assert _payload(res) == {"ok": 1} and received == []


def test_keepalive_wrapper_leaves_the_tool_schemas_unchanged():
    from mcp.server.mcpserver import MCPServer

    from fymesher_mcp import server

    plain = MCPServer("plain")
    for fn in server.TOOLS:
        plain.tool()(fn)

    def schemas(srv):
        return {t.name: (t.description, t.input_schema, t.output_schema) for t in asyncio.run(srv.list_tools())}

    assert schemas(server.build_server()) == schemas(plain)
