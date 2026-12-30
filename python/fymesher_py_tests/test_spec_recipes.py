"""Check recipes/spec/*.json and recipes/tree/*.json parse and tree candidates point at existing recipe files."""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _iter_candidates(node):
    if isinstance(node, dict):
        yield from node.get("candidates", ())
        for k, v in node.items():
            if k != "candidates":
                yield from _iter_candidates(v)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_candidates(item)


def test_spec_recipes_and_tree_json():
    specs = sorted((REPO / "recipes/spec").glob("*.json"))
    trees = sorted((REPO / "recipes/tree").glob("*.json"))
    assert specs and trees
    for path in specs + trees:
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict), path
    tree = json.loads((REPO / "recipes/tree/spec_tree.json").read_text(encoding="utf-8"))
    candidates = list(_iter_candidates(tree))
    assert candidates
    for cand in candidates:
        rel = cand.get("file")
        assert isinstance(rel, str) and not Path(rel).is_absolute(), cand
        target = (REPO / rel).resolve()
        assert target.is_file() and target.is_relative_to(REPO), cand
