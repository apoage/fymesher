"""Export contract of recipes/found/*.json (FYM-S3, GLM-R3 A2).

A `recipe: 1` file cannot hold a ratio: its intermediate stage targets (decimate.qem target_faces of a
multi-stage found recipe) are absolute numbers, and the search scored them as 2x / 4x the CELL budget, capped
below the input size. `recipes/found/export_contract.json` therefore records, per exported recipe, which steps
are intermediate (mode + parameter) and which cells it won (budget, input size, face count, reward).

To run an exported recipe at a budget N on an input of T triangles:

    python3 scripts/search/export_contract.py found-05-photoscan-qem-voting --budget N --input-tris T -o inst.json
    # or from Python:
    from export_contract import instantiate, load_contract
    recipe = instantiate(json.load(open("recipes/found/found_05_....json")), entry, budget_tris=N, input_tris=T)

then `fymesher run <recipe.json> <mesh> -o <dir>` (or `--set budget.tris=N` only for recipes without intermediate
stages: single-stage files are budget-agnostic). The file on disk is the reference instance at
REFERENCE_BUDGET with no input cap; running it unchanged at another budget is NOT what the search verified.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Mapping

_SEARCH_DIR = Path(__file__).resolve().parent
if str(_SEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_SEARCH_DIR))

from space import intermediate_target  # noqa: E402

CONTRACT_SCHEMA = "fymesher.search_export/1"
REFERENCE_BUDGET = 2000
CONTRACT_REL = "recipes/found/export_contract.json"


def load_contract(repo_root: Path) -> dict[str, Any]:
    return json.loads((repo_root / CONTRACT_REL).read_text(encoding="utf-8"))


def _check_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def instantiate(
    recipe: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    budget_tris: int,
    input_tris: int | None = None,
) -> dict[str, Any]:
    """The recipe as the search scored it at `budget_tris` on an input of `input_tris` triangles."""
    if recipe.get("id") != entry.get("recipe_id"):
        raise ValueError(f"recipe_id mismatch: recipe has {recipe.get('id')!r}, contract entry has {entry.get('recipe_id')!r}")
    b = _check_pos_int(budget_tris, "budget_tris")
    in_t = None if input_tris is None else _check_pos_int(input_tris, "input_tris")
    out = copy.deepcopy(dict(recipe))
    out["budget"] = dict(out.get("budget") or {}, tris=b)
    steps = {s["id"]: s for s in out["steps"] if s.get("do") == "run"}
    for it in entry.get("intermediates", []):
        val = intermediate_target(it["mode"], b, in_t)
        steps[it["step"]]["params"][it["param"]] = [val] if it.get("is_list") else val
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Instantiate an exported FYM-M1 recipe at a target triangle budget.")
    ap.add_argument("recipe_id", help="Recipe id from recipes/found/export_contract.json (e.g. found-05-photoscan-qem-voting)")
    ap.add_argument("--budget", type=int, required=True, help="Target triangle budget (> 0)")
    ap.add_argument("--input-tris", type=int, default=None, help="Optional input triangle count for intermediate capping")
    ap.add_argument("-o", "--out", type=Path, default=None, help="Output JSON path (default: stdout)")
    args = ap.parse_args(argv)

    repo_root = _SEARCH_DIR.parents[1]
    contract = load_contract(repo_root)
    entry = next((e for e in contract["recipes"] if e["recipe_id"] == args.recipe_id), None)
    if entry is None:
        print(f"export_contract: unknown recipe_id {args.recipe_id!r}", file=sys.stderr)
        return 2
    recipe = json.loads((repo_root / entry["file"]).read_text(encoding="utf-8"))
    inst = instantiate(recipe, entry, budget_tris=args.budget, input_tris=args.input_tris)
    text = json.dumps(inst, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
