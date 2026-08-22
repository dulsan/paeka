"""
main.py
=======
PAEKA application entrypoint.

Server: uvicorn (standard ASGI server).

[MIGRATION] Replaces Granian. Granian's only justification in this
codebase was "native WebSocket support" -- a grep of backend/ turns up
zero WebSocket routes (chat streaming is sse-starlette, not ws), so the
one feature that motivated the swap away from uvicorn was never actually
used. Granian had also already needed a Windows-specific signal-
propagation workaround (invoking granian.exe directly, bypassing `uv run`,
to fix Ctrl+C not stopping the server -- see git history / FIXES.md for
the old FIX-4). uvicorn is the FastAPI-recommended default, `mcp` already
pulls it in transitively today, and it doesn't have that Windows signal
quirk, so scripts/start_fixed.ps1 no longer needs a special-cased launch
path either.

Run:
    uv run python main.py
    uv run python main.py serve --host 0.0.0.0 --port 8000   (CLI form, via Typer)

[FIX] Bug: calling a @cli.command()-decorated function directly as a plain
Python function (serve()) bypasses Typer/Click's argument resolution
entirely. The function's parameters keep their raw, unresolved defaults --
which are typer.Option(...) calls themselves (OptionInfo instances), not
the values they're supposed to resolve to (None). Typer only substitutes
the real default in when the function is invoked through cli()'s actual
CLI dispatch, never on a bare direct call.

`if __name__ == "__main__": serve()` was exactly that direct call, so
`host` was literally an OptionInfo object, not None. `host or
settings.server.host` then evaluated to the OptionInfo (truthy, so `or`
never reached the real fallback), and uvicorn's own config construction
would fail the same way if this weren't guarded against.

Fix: the actual serving logic lives in _run_server(), a plain function
with ordinary Python defaults (None). Both the __main__ block and the
Typer CLI command call into it -- the CLI command still declares its
typer.Option() parameters (so `paeka serve --host ...` keeps working via
proper Click dispatch), but immediately hands off real resolved values to
_run_server() rather than ever using the unresolved defaults itself.
"""

from __future__ import annotations

import sys

import typer

from backend.api.app import create_app
from backend.shared.config import get_settings

# ASGI application object - referenced by uvicorn as "main:app"
app = create_app()

cli = typer.Typer(name="paeka", add_completion=False)


def _selector_loop_factory() -> "asyncio.AbstractEventLoop":
    """
    Custom uvicorn loop factory -- passed via uvicorn.Config(loop=...).

    [FIX] A prior version of this function took a `use_subprocess`
    argument and returned the *class* `asyncio.SelectorEventLoop`
    (copying the shape of uvicorn's own built-in preset factories). That
    crashed immediately on real Windows:
        TypeError: BaseEventLoop.create_task() missing 1 required
        positional argument: 'coro'
    Root cause, found by reading Config.get_loop_factory()'s source line
    by line: for a *custom* loop string (anything not one of the four
    built-in preset names), the function does
        return import_from_string(self.loop)
    inside its else-branch -- an immediate return that never reaches the
    `return loop_factory(use_subprocess=self.use_subprocess)` line at the
    bottom. That final call only ever happens for the built-in presets.
    For a custom string, whatever gets imported is handed to
    asyncio.Runner as-is, as the already-final zero-argument
    `Callable[[], AbstractEventLoop]` it expects -- so Runner called
    *this* function with no arguments, got back the SelectorEventLoop
    *class* (not an instance, since the old code never called it), and
    then tried to use that uninstantiated class as if it were a live
    loop object. `self._loop.create_task(coro, ...)` became an unbound
    method call on the class, with `coro` consumed as the implicit
    `self` -- exactly matching the "missing 1 required positional
    argument: 'coro'" error.

    Fix: zero required parameters, and actually instantiate and return a
    real loop object.
    """
    import asyncio

    return asyncio.SelectorEventLoop()


def _run_server(host: str | None = None, port: int | None = None) -> None:
    """
    Actual serving logic, with ordinary Python defaults.

    Safe to call directly (e.g. from `if __name__ == "__main__":`) without
    going through Typer/Click at all -- host=None and port=None here are
    real None values, not OptionInfo sentinels, so `host or settings...`
    falls through to the configured default correctly either way.
    """
    import uvicorn

    settings = get_settings()

    uvicorn.run(
        "main:app",
        host=host or settings.server.host,
        port=port or settings.server.port,
        workers=1,
        log_level="info",
        loop="main:_selector_loop_factory",
    )


@cli.command()
def serve(
    host: str = typer.Option(None, help="Override server host"),
    port: int = typer.Option(None, help="Override server port"),
) -> None:
    """Start the PAEKA server via uvicorn (CLI entrypoint: `paeka serve`)."""
    # By the time Click/Typer calls this, host/port are already resolved
    # real values (str/int or None) -- never OptionInfo objects. Safe to
    # hand straight to _run_server().
    _run_server(host=host, port=port)


def app_cli() -> None:
    cli()


if __name__ == "__main__":
    # Direct call, no Typer/Click dispatch involved -- _run_server()'s own
    # plain defaults (None, None) are used here, not serve()'s OptionInfo
    # defaults. This is the line that was broken before.
    _run_server()
