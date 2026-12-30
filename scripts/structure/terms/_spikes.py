"""Import the template / rings spike modules without clashing module names (FYM-FS4).

Both spikes and scripts/structure have a top-level `common.py` (and the spikes import each other's siblings by bare
name). A spike is imported with its own directory first on sys.path and with every clashing name removed from
sys.modules; afterwards its modules are taken OUT of sys.modules again (they keep references to their own siblings)
and whatever was there before is restored, so `import common` elsewhere still gets scripts/structure/common.py.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

SPIKES = Path(__file__).resolve().parents[2] / "spikes"
_LOADED: dict[str, dict[str, ModuleType]] = {}


def load(spike: str, names: tuple[str, ...]) -> dict[str, ModuleType]:
    d = SPIKES / spike
    have = _LOADED.setdefault(spike, {})
    missing = [n for n in names if n not in have]
    if missing:
        local = {p.stem for p in d.glob("*.py")}
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k in local}
        for k, m in have.items():          # this spike's modules already loaded: visible to the new imports
            sys.modules[k] = m
        sys.path.insert(0, str(d))
        shim = False
        if spike == "rings" and "igl" not in sys.modules:
            try:
                import igl  # noqa: F401
            except ImportError:                 # the repo venv has no libigl: numpy / scipy stand-in
                from terms import _igl_shim
                sys.modules["igl"] = _igl_shim
                shim = True
        try:
            for n in missing:
                importlib.import_module(n)
            for k in local:
                if k in sys.modules:
                    have[k] = sys.modules[k]
        finally:
            sys.path.remove(str(d))
            for k in local:
                sys.modules.pop(k, None)
            sys.modules.update(saved)
            if shim:
                sys.modules.pop("igl", None)
    return {n: have[n] for n in names}
