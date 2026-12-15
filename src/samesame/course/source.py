"""Show the real code: the app reads function source straight from the package, so it never drifts.

Only symbols inside `samesame` are allowed. The check runs before any import,
so a request can never make the server import another module.
"""

from __future__ import annotations

import importlib
import inspect
import re
import textwrap
from pathlib import Path

import samesame

# no dunder parts: blocks samesame.__main__ (would run the CLI) and attributes like __class__
SYMBOL = re.compile(r"samesame(\.(?!__)[A-Za-z_][A-Za-z0-9_]*)+")
REPO = Path(samesame.__file__).resolve().parents[2]


def _module_prefix(parts: list[str]):
    for i in range(len(parts), 0, -1):
        try:
            return importlib.import_module(".".join(parts[:i])), parts[i:]
        except ModuleNotFoundError:
            continue
    raise LookupError(".".join(parts))


def get_source(symbol: str) -> dict:
    if not SYMBOL.fullmatch(symbol):
        raise ValueError(f"only symbols inside samesame are allowed, got {symbol!r}")
    obj, rest = _module_prefix(symbol.split("."))
    for name in rest:
        if not hasattr(obj, name):
            raise LookupError(f"{symbol} not found")
        obj = getattr(obj, name)
    obj = inspect.unwrap(obj)   # lru_cache and other wrappers: show the function underneath
    if not (inspect.isfunction(obj) or inspect.isclass(obj)) or not obj.__module__.startswith("samesame"):
        raise LookupError(f"{symbol} is not a function or class in samesame")
    lines, start = inspect.getsourcelines(obj)
    path = Path(inspect.getsourcefile(obj)).resolve()
    try:
        rel = str(path.relative_to(REPO))
    except ValueError:
        rel = path.name
    return {"symbol": symbol, "file": rel, "start_line": start, "end_line": start + len(lines) - 1,
            "code": textwrap.dedent("".join(lines))}
