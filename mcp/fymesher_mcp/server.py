"""MCP server over stdio. Requires the MCP Python SDK 2.x (`pip install mcp`, MIT)."""

from __future__ import annotations

import functools
import inspect
from importlib.metadata import PackageNotFoundError, version as pkg_version
import re
import sys
import time

from . import tools

TOOLS = (tools.remesh, tools.quad, tools.info, tools.score, tools.validate_guides, tools.visibility, tools.render_views, tools.propose_guides)

KEEPALIVE_SECONDS = 10.0  # one progress notification per interval while a tool call is still running


def _version() -> str:
    """Server version from Cargo.toml's [workspace.package].version (single source with `fymesher --version`)."""
    cargo = tools.REPO / "Cargo.toml"
    if cargo.is_file():
        text = cargo.read_text(encoding="utf-8")
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10 fallback
            m = re.search(r'(?ms)^\[workspace\.package\]\n(?:(?!\[).)*?^version\s*=\s*"([^"]+)"', text)
            if m:
                return m.group(1)
        else:
            return str(tomllib.loads(text)["workspace"]["package"]["version"])
    try:
        return pkg_version("fymesher")
    except PackageNotFoundError:
        return "0.0.0"


def _with_keepalive(fn):
    """Async form of a blocking tool: `fn` runs on a worker thread, and every KEEPALIVE_SECONDS until it returns
    a `notifications/progress` goes to the caller (the SDK drops it when the request carried no progressToken)."""
    import anyio
    from mcp.server.mcpserver import Context

    async def heartbeat(ctx: Context) -> None:
        start = time.monotonic()
        while True:
            await anyio.sleep(KEEPALIVE_SECONDS)
            elapsed = time.monotonic() - start
            try:  # progress = elapsed seconds (must increase); the total is unknown
                await ctx.report_progress(elapsed, message=f"fymesher {fn.__name__} still running ({elapsed:.0f}s)")
            except Exception:  # a lost notification must not fail the tool call
                return

    @functools.wraps(fn)
    async def wrapper(*, fymesher_ctx: Context, **kwargs):
        async with anyio.create_task_group() as tg:  # leaving it waits for the heartbeat: nothing is sent later
            tg.start_soon(heartbeat, fymesher_ctx)
            result = await anyio.to_thread.run_sync(functools.partial(fn, **kwargs))
            tg.cancel_scope.cancel()
        return result

    # The SDK builds the input schema from the signature and finds the Context parameter from the annotations.
    sig = inspect.signature(fn, eval_str=True)
    ctx_param = inspect.Parameter("fymesher_ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context)
    wrapper.__signature__ = sig.replace(parameters=[*sig.parameters.values(), ctx_param])
    wrapper.__annotations__ = {**{n: p.annotation for n, p in sig.parameters.items()},
                               "fymesher_ctx": Context, "return": sig.return_annotation}
    return wrapper


def build_server():
    from mcp.server.mcpserver import MCPServer  # mcp >= 2 (FastMCP was renamed MCPServer)

    srv = MCPServer(
        "fymesher",
        version=_version(),
        instructions="Remesh AI-generated game props; every tool returns JSON.",
    )
    try:
        tools._env_timeout()
    except ValueError as e:  # every CLI-backed tool call returns the same message
        print(f"fymesher MCP: {e}", file=sys.stderr)
    for fn in TOOLS:
        srv.tool()(_with_keepalive(fn))
    return srv


if __name__ == "__main__":
    build_server().run("stdio")
