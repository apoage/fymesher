"""FYM-S3 (GLM-R3 A9): the hand list's builtin entries must be the CLI builtins, not look-alikes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import space  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _hand_builtins() -> dict[str, tuple[dict, space.RecipePrefix]]:
    reg = space.build_fymesher_registry()
    _, loaded = space.load_hand_priors_from_repo(reg, repo_root=REPO, include_git_branches=False, budget_tris=2000)
    return {rid: (doc, pref) for group, rid, doc, pref in loaded if group == "builtin"}


def test_remesh_budget_entry_is_the_real_builtin() -> None:
    reg = space.build_fymesher_registry()
    hand = _hand_builtins()
    assert "builtin:remesh-budget" in hand
    real = json.loads((REPO / "crates/fymesher-core/recipes/remesh_budget.json").read_text(encoding="utf-8"))
    doc_h, pref_h = hand["builtin:remesh-budget"]
    run_h = [s for s in doc_h["steps"] if s.get("do") == "run"]
    run_r = [s for s in real["steps"] if s.get("do") == "run"]
    assert [(s["module"], s["params"]) for s in run_h] == [(s["module"], s["params"]) for s in run_r]
    comp_h, _, _ = reg.compile_recipe(pref_h, recipe_id="remesh-budget", budget_tris=2000)
    run_c = [s for s in comp_h["steps"] if s.get("do") == "run"]
    assert [(s["module"], s["params"]) for s in run_c] == [(s["module"], s["params"]) for s in run_r]


def test_all_hand_builtins_match_cli_builtins() -> None:
    hand = _hand_builtins()
    mapping = {
        "builtin:decimate": "decimate.json",
        "builtin:decimate-vis": "decimate_vis.json",
        "builtin:remesh-budget": "remesh_budget.json",
        "builtin:work": "work.json",
        "builtin:remesh-quad-dominant": "remesh_quad_dominant.json",
    }
    assert set(hand) == set(mapping)
    for rid, fname in mapping.items():
        real = json.loads((REPO / "crates/fymesher-core/recipes" / fname).read_text(encoding="utf-8"))
        doc_h, _ = hand[rid]
        run_h = [s for s in doc_h["steps"] if s.get("do") == "run"]
        run_r = [s for s in real["steps"] if s.get("do") == "run"]
        assert [s["module"] for s in run_h] == [s["module"] for s in run_r], rid
        for sh, sr in zip(run_h, run_r):
            ph = sh.get("params") or {}
            pr = sr.get("params") or {}
            if sh["module"] == "analysis.visibility" and not pr:
                assert ph == {"dirs": 64}, rid
            else:
                assert ph == pr, (rid, sh["module"])


def test_anchor_remesh_budget_is_the_real_builtin() -> None:
    import run_search as rs

    reg = space.build_fymesher_registry()
    anchors = dict(rs._anchor_prefixes(reg))
    assert "builtin:remesh-budget" in anchors
    real = json.loads((REPO / "crates/fymesher-core/recipes/remesh_budget.json").read_text(encoding="utf-8"))
    comp, _, _ = reg.compile_recipe(anchors["builtin:remesh-budget"], recipe_id="remesh-budget", budget_tris=2000)
    run_a = [s for s in comp["steps"] if s.get("do") == "run"]
    run_r = [s for s in real["steps"] if s.get("do") == "run"]
    assert [(s["module"], s["params"]) for s in run_a] == [(s["module"], s["params"]) for s in run_r]
