"""FYM-POLISH4 meshing.py: the bake cage distance is validated as plain decimal text (what the Rust CLI parses)."""

from __future__ import annotations

import pytest

from fymesher_blender import meshing


@pytest.mark.parametrize("cage", ["1_0", "１２", "infinity", "nan", "-1", "1e400", "0x10", "1,5", "--rays"])
def test_bad_cage_rejected_internal(cage):
    with pytest.raises(ValueError):
        meshing.bake_internal_cmd("fymesher", "h.glb", "l.glb", "out", cage=cage)


@pytest.mark.parametrize("cage", ["0", "0.05", ".5", "2.", "1e-3", "+0.5", " 0.25 "])
def test_plain_cage_accepted_internal(cage):
    args = meshing.bake_internal_cmd("fymesher", "h.glb", "l.glb", "out", cage=cage)
    assert args[args.index("--cage") + 1] == cage.strip().lower()
