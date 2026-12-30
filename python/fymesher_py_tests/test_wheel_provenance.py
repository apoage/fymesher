"""Transparency: which `fymesher` (PyO3) build the pytest gate exercises.

`pytest.ini` puts python/jax_fields, blender_addon and mcp on sys.path (SOURCE, always the tree under test) but
`fymesher` (the Rust extension) is NOT on that path: it is imported from whatever wheel is installed in the active
environment (maturin develop / pip install). So:

  source tree under test : jax_fields/*, fymesher_mcp/*, blender_addon/*, tools/*.py (gate table)
  installed wheel        : fymesher_py_tests/test_bindings_and_exchange.py (every `fymesher.*` call)
  CLI binary             : mcp tests that shell out (FYMESHER_BIN > <repo>/target/release > $CARGO_TARGET_DIR > PATH)

A stale wheel therefore gives a green pytest for a red Rust tree. These tests do not fail on that (we do not hack
the venv); they print and assert the provenance so a reader of `pytest -rA` can see it.
"""

import re
from importlib import metadata
from pathlib import Path

import pytest
from packaging.version import InvalidVersion, Version

fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
REPO = Path(__file__).resolve().parents[2]


def _tree_version() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (REPO / "Cargo.toml").read_text(), re.M)
    return m.group(1) if m else "?"


def _same_version(a: str, b: str) -> bool:
    """PEP 440-normalised equality: Cargo `0.1.0-alpha.1` == wheel `0.1.0a1`."""
    try:
        return Version(a) == Version(b)
    except InvalidVersion:
        return a == b


def test_same_version_helper_normalises_prereleases():
    assert "0.1.0-alpha.1" != "0.1.0a1"  # what the old string assert tripped on
    assert _same_version("0.1.0-alpha.1", "0.1.0a1")
    assert _same_version("0.0.2", "0.0.2")
    assert not _same_version("0.0.2", "0.0.3")
    assert not _same_version("0.1.0-alpha.1", "0.1.0a2")


def test_fymesher_is_the_installed_wheel_not_the_tree():
    f = Path(fymesher.__file__).resolve()
    print(f"fymesher_py __file__={f} version={fymesher.__version__} dist={metadata.version('fymesher')} "
          f"tree Cargo.toml={_tree_version()}")
    assert REPO not in f.parents or "site-packages" in f.parts or "target" in f.parts, (
        "fymesher resolved to an unexpected place inside the repo: " + str(f))
    assert _same_version(fymesher.__version__, metadata.version("fymesher"))


def test_wheel_version_matches_tree_workspace_version():
    # fails (by design) when the tree's version was bumped but the wheel was not rebuilt: maturin develop
    assert _tree_version() != "?", "could not parse [workspace.package] version from Cargo.toml"
    assert _same_version(fymesher.__version__, _tree_version()), "stale installed wheel: rebuild with maturin develop"
