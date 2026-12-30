"""Run all spike test directories in ONE pytest process (`pytest -q -rs scripts/spikes`).

The spikes import their sibling modules by bare name (`import patterns`, `import mesh_io`, ...) after putting their own
directory on `sys.path`, and several directories use the same module names (`bridge/patterns.py` vs
`bridge_patterns/patterns.py`, `mesh_io.py` in uv / protect / toposcore). Before a test module of one directory is
imported, forget the sibling modules another directory of `scripts/spikes` left in `sys.modules`, so each test file sees
its own directory's modules. Each directory is also runnable alone (scripts/spikes/README.md).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _spike_dir(path: Path) -> Path | None:
    """Return the top-level spike directory under HERE containing `path` (so subpackages like
    `toposcore/pairs/` stay in the same isolation unit as `toposcore/`), or None if outside."""
    p = path.resolve()
    try:
        rel = p.relative_to(HERE)
    except ValueError:
        return None
    if len(rel.parts) < 2:
        return None
    d = HERE / rel.parts[0]
    return d if d.is_dir() else None


def _isolate(path: Path) -> None:
    """Make `path`'s top-level spike directory the one whose bare-name modules resolve: drop other spikes' modules."""
    mine = _spike_dir(path) or path.resolve().parent
    if str(mine) in sys.path:
        sys.path.remove(str(mine))
    sys.path.insert(0, str(mine))
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or name.startswith("test_"):
            continue
        d = _spike_dir(Path(f))
        if d is not None and d != mine:
            del sys.modules[name]


def pytest_collectstart(collector):
    path = getattr(collector, "path", None)
    if path is not None and path.suffix == ".py":
        _isolate(Path(path))


def pytest_runtest_setup(item):
    path = getattr(item, "path", None)
    if path is not None:
        _isolate(Path(path))
