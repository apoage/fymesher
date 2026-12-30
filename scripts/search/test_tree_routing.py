"""FYM-S3 (GLM-R3 A11): the cad_hard branch must not catch a photoscan."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_export as ae  # noqa: E402

HERE = Path(__file__).resolve().parent
PROPS = json.loads((HERE / "fixtures" / "b1_model_props.json").read_text(encoding="utf-8"))


def _find(node, node_id):
    if node.get("id") == node_id:
        return node
    for br in node.get("branches", []):
        r = _find(br["node"], node_id)
        if r is not None:
            return r
    return None


def test_tree_when_string_is_the_tested_predicate() -> None:
    tree = json.loads((HERE.parents[1] / "recipes" / "tree" / "search_tree.json").read_text(encoding="utf-8"))
    whens = []

    def walk(n):
        for br in n.get("branches", []):
            if br["node"].get("id") == "clean_single_shell.cad_hard":
                whens.append(br["when"])
            walk(br["node"])

    walk(tree["root"])
    assert whens == [ae.WHEN_CAD_HARD]


def test_photoscan_tree_trunk_is_not_cad_hard() -> None:
    trunk = PROPS["ph-dead-tree-trunk"]
    assert trunk["class"] == "photoscan"
    assert not ae.cad_hard_applies(trunk["class"], trunk)


def test_cad_and_hard_surface_stay_in_cad_hard() -> None:
    for mid in ("t10k-1483721-gopro-longboard-clamp", "ph-rusted-wheel-rim-01", "ph-portable-generator", "crane-sdcc-building"):
        p = PROPS[mid]
        assert ae.cad_hard_applies(p["class"], p), mid
        # and also on geometry alone for the closed ones (no class label)
    for mid in ("t10k-1483721-gopro-longboard-clamp", "ph-rusted-wheel-rim-01"):
        assert ae.cad_hard_applies("unknown", PROPS[mid]), mid


def test_no_other_stored_model_changes_leaf() -> None:
    """Only the trunk moves: compare with the old predicate (no density exclusion) on all ten models."""
    moved = []
    for mid, p in PROPS.items():
        chi = p["euler"]
        old = p["class"] in ("cad", "hard-surface") or (
            bool(p["watertight"]) and p["components"] - chi / 2.0 > 0 and p["crease_35_share"] >= 0.02)
        if old != ae.cad_hard_applies(p["class"], p):
            moved.append(PROPS[mid]["short"])
    assert moved == ["tree_trunk"]


def test_cad_hard_applies_rejects_bool_euler_nonmanifold_and_nonfinite() -> None:
    clamp = dict(PROPS["t10k-1483721-gopro-longboard-clamp"])
    assert ae.cad_hard_applies("unknown", clamp)
    assert not ae.cad_hard_applies("unknown", dict(clamp, euler=True))
    assert not ae.cad_hard_applies("unknown", dict(clamp, euler=float("nan")))
    assert not ae.cad_hard_applies("unknown", dict(clamp, crease_35_share=float("nan")))
    assert not ae.cad_hard_applies("unknown", dict(clamp, manifold=False))

