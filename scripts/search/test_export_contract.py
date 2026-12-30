"""FYM-S3 (GLM-R3 A2): exported found recipes must reproduce at their cell budget.

Offline part: instantiating an exported recipe at a won cell's (budget, input size) gives exactly the recipe the
search compiled and scored there; the bare file does not for multi-stage recipes (that was the defect).
CLI part (FYMESHER_BIN + FYMESHER_SEARCH_OUT = the search output dir with cells/, B1 models present): at the
cell's budget and at 1.5x / 2.0x of it, the exported recipe's output file is byte-identical to the search
evaluator's output for the same prefix, passes the budget guard, and at the cell budget reproduces the search's
stored face count, all 8 M1 guards, and stored reward within 1e-6 (while M2 exploit guards reject the known
M1 exploit recipes found-09 / found-14 / found-15).
"""
from __future__ import annotations

import dataclasses
import filecmp
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_export import _prefix_from_canonical  # noqa: E402
from export_contract import REFERENCE_BUDGET, instantiate  # noqa: E402
from space import build_fymesher_registry  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONTRACT = json.loads((REPO / "recipes/found/export_contract.json").read_text(encoding="utf-8"))
ENTRIES = CONTRACT["recipes"]


def _recipe(entry):
    return json.loads((REPO / entry["file"]).read_text(encoding="utf-8"))


def _steps(recipe):
    return [(s["id"], s.get("module"), s.get("params")) for s in recipe["steps"] if s.get("do") == "run"]


def test_contract_covers_every_found_file_and_statuses() -> None:
    files = sorted(p.name for p in (REPO / "recipes/found").glob("found_*.json"))
    assert files == sorted(Path(e["file"]).name for e in ENTRIES)
    by_id = {e["recipe_id"]: e for e in ENTRIES}
    assert by_id["found-16-hard-surface-tri"]["status"] == "not_reproducible"
    assert "not_reproducible" in _recipe(by_id["found-16-hard-surface-tri"])["doc"]
    assert by_id["found-10-photoscan-visibility-qem"]["duplicate_of"] == "game:qem_zero_crease"
    assert "duplicate of game:qem_zero_crease" in _recipe(by_id["found-10-photoscan-visibility-qem"])["doc"]
    tree = json.loads((REPO / "recipes/tree/search_tree.json").read_text(encoding="utf-8"))
    cands = []

    def walk(n):
        cands.extend(n.get("candidates") or [])
        for b in n.get("branches", []):
            walk(b["node"])

    walk(tree["root"])
    st = {c["recipe_id"]: c for c in cands}
    assert st["found-16-hard-surface-tri"]["status"] == "not_reproducible"
    assert st["found-10-photoscan-visibility-qem"]["evidence"]["is_novel"] is False
    assert tree["counts"]["novel_recipes_saved"] == 14


def test_instantiate_equals_what_the_search_compiled_per_cell() -> None:
    reg = build_fymesher_registry()
    multi = 0
    for e in ENTRIES:
        prefix = _prefix_from_canonical(e["prefix"])
        for cell in e["cells"]:
            want, _, _ = reg.compile_recipe(
                prefix, recipe_id=e["recipe_id"], budget_tris=cell["budget_tris"], input_tris=cell["input_tris"]
            )
            got = instantiate(_recipe(e), e, budget_tris=cell["budget_tris"], input_tris=cell["input_tris"])
            assert _steps(got) == _steps(want), (e["recipe_id"], cell["cell_id"])
            assert got["budget"]["tris"] == cell["budget_tris"]
            if e["intermediates"]:
                multi += 1
                # the defect: the bare file (budget 2000 targets) is another recipe at this cell's budget
                assert cell["budget_tris"] == REFERENCE_BUDGET or _steps(_recipe(e)) != _steps(want)
    assert multi == 8  # 6 multi-stage recipes, 8 cells (GLM-R3 A2)


def test_instantiate_reference_budget_is_the_file() -> None:
    for e in ENTRIES:
        r = _recipe(e)
        assert _steps(instantiate(r, e, budget_tris=REFERENCE_BUDGET, input_tris=None)) == _steps(r)


def test_instantiate_validates_id_and_budget_and_cli_works(tmp_path: Path) -> None:
    e0, e1 = ENTRIES[0], ENTRIES[1]
    with pytest.raises(ValueError, match="recipe_id"):
        instantiate(_recipe(e0), e1, budget_tris=1000)
    for bad in (0, -10, True):
        with pytest.raises(ValueError, match="budget_tris"):
            instantiate(_recipe(e0), e0, budget_tris=bad)
    for bad in (0, -5, False):
        with pytest.raises(ValueError, match="input_tris"):
            instantiate(_recipe(e0), e0, budget_tris=1000, input_tris=bad)
    # CLI entrypoint instantiates multi-stage recipe identically to Python API
    out_p = tmp_path / "inst.json"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/search/export_contract.py"), "found-05-photoscan-qem-voting",
         "--budget", "5090", "--input-tris", "101802", "-o", str(out_p)],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
    )
    assert res.returncode == 0, res.stderr
    e5 = next(e for e in ENTRIES if e["recipe_id"] == "found-05-photoscan-qem-voting")
    assert json.loads(out_p.read_text(encoding="utf-8")) == instantiate(_recipe(e5), e5, budget_tris=5090, input_tris=101802)


# ---------------------------------------------------------------------------------------------------- CLI part
_BIN = os.environ.get("FYMESHER_BIN")
_OUT = os.environ.get("FYMESHER_SEARCH_OUT")
_skip = pytest.mark.skipif(
    not (_BIN and _OUT and Path(_OUT, "cells").is_dir()),
    reason="needs FYMESHER_BIN and FYMESHER_SEARCH_OUT (search output dir with cells/) and the B1 models",
)


_M1_GUARD_PREFIXES = (
    "rc_missing", "rc=", "status=", "baseline_invalid:", "missing_or_invalid:",
    "budget_over:", "budget_under:", "non_manifold_on_manifold_input", "pinch_vertices:",
    "watertight_degraded", "hidden_area:", "hidden_tri:", "boundary_edges:", "sliver_area:", "normal_dev:",
)
_KNOWN_M1_EXPLOITS_REJECTED_BY_M2 = frozenset({
    "found-09-hard-surface-t210-qem",
    "found-14-hard-surface-qem",
    "found-15-multi-part-hidden-dihedral-tri",
})


@_skip
@pytest.mark.parametrize("factor", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("entry", [e for e in ENTRIES if e["status"] == "reproducible"], ids=lambda e: e["recipe_id"])
def test_exported_recipe_reproduces_the_search_result_via_cli(entry, factor, tmp_path) -> None:
    from cache import CliRecipeEvaluator, DiskPrefixCache, run_bounded_cli
    from reward import CellBaseline
    from run_search import B1_MODELS

    reg = build_fymesher_registry()
    models = {m.id: m for m in B1_MODELS}
    prefix = _prefix_from_canonical(entry["prefix"])
    for cell in entry["cells"]:
        cj = json.loads(Path(_OUT, "cells", f"{cell['cell_id']}.json").read_text(encoding="utf-8"))
        base = CellBaseline.from_dict(cj["full_baseline"])
        budget = max(8, int(round(cell["budget_tris"] * factor)))
        base = dataclasses.replace(base, budget=budget)
        mesh = models[cell["model_id"]].path()
        if not Path(mesh).is_file():
            pytest.skip(f"model {cell['model_id']} not present")
        ev = CliRecipeEvaluator(
            fymesher_bin=_BIN, registry=reg, baseline=base, input_mesh=mesh, score_ref_mesh=mesh,
            input_id=f"s3:{cell['model_id']}", cache=DiskPrefixCache(tmp_path / "cache"), tmp_root=tmp_path / "ev",
            score_samples=200_000, max_workers=1, use_prefix_cache=False, save_final_mesh_in_cache=True,
        )
        rec = ev.evaluate(prefix)
        recipe = instantiate(_recipe(entry), entry, budget_tris=budget, input_tris=cell["input_tris"])
        rp = tmp_path / f"{cell['cell_id']}_{factor}.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        outd = tmp_path / f"out_{cell['cell_id']}_{factor}"
        rc, so, se, _ = run_bounded_cli([_BIN, "run", str(rp), str(mesh), "-o", str(outd)], timeout_s=600)
        assert rc == 0, (se or so)[-500:]
        assert filecmp.cmp(outd / "out.glb", rec.output_mesh_path, shallow=False)  # same mesh the search scored
        assert not any(f.startswith(("budget_over", "budget_under")) for f in rec.reward_result.guard_failures)
        if factor == 1.0:
            # Stored cells predate M2 guard fields (CellBaseline.from_dict uses strict M2 defaults), so verify:
            # (1) all 8 M1 guards pass and raw_reward + tris_out reproduce the stored search result exactly;
            # (2) M2 exploit guards reject the known M1 exploit winners.
            m1_fails = [f for f in rec.reward_result.guard_failures if f.startswith(_M1_GUARD_PREFIXES)]
            assert m1_fails == [], (entry["recipe_id"], cell["cell_id"], m1_fails)
            assert abs(rec.reward_result.raw_reward - cell["reward"]) < 1e-6
            assert int(rec.metrics["tris_out"]) == cell["tris_out"]
            if entry["recipe_id"] in _KNOWN_M1_EXPLOITS_REJECTED_BY_M2:
                assert not rec.reward_result.passed_guards and rec.reward_result.reward == 0.0
