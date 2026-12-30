"""Lightweight regression tests for FYM-TQ2 OOS priors, selection-rule bands, and deliverables."""
from __future__ import annotations

import json
from pathlib import Path

from toposcore.oos_priors_v11 import OOS_MODELS, PRIOR_LABELS
from toposcore.run_oos_v11 import _select_rule

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_oos_priors_scope_and_no_private_paths():
    new_models = [m for m, cfg in OOS_MODELS.items() if cfg["is_new_model"]]
    tq1_models = [m for m, cfg in OOS_MODELS.items() if not cfg["is_new_model"]]
    assert len(tq1_models) == 8
    assert len(new_models) >= 6, f"Need >=6 new models, got {len(new_models)}"

    for name, cfg in OOS_MODELS.items():
        path = cfg.get("path")
        if path is not None:
            assert "private/" not in str(path), f"Private path forbidden in {name}: {path}"

    # Verify both 1500 and 20000 budgets exist as OOS on all 8 TQ1 models
    oos_pairs = {(c["model"], int(c["budget"])) for c in PRIOR_LABELS if not c["in_sample"]}
    for m in tq1_models:
        assert (m, 1500) in oos_pairs
        assert (m, 20000) in oos_pairs

    in_sample = [c for c in PRIOR_LABELS if c["in_sample"]]
    oos = [c for c in PRIOR_LABELS if not c["in_sample"]]
    assert len(in_sample) == 8
    assert len(oos) >= 22
    valid_arms = {"decimate", "remesh_qd", "rings_quad", "template", "quadriflow"}
    for c in PRIOR_LABELS:
        assert c["prior_arm"] in valid_arms
        assert c["rationale"].strip()


def test_select_rule_band_variants_and_region_mask():
    def _mk(arm: str, mv: float, hv: float, T: float, U: float, tri_eq: int = 5000, manifold: bool = True, reg_T: float | None = None):
        primary_T = reg_T if reg_T is not None else T
        primary_U = (U + 0.2) if reg_T is not None else U
        v11 = {
            "primary_scope": "region" if reg_T is not None else "whole",
            "follows": max(0.0, 2.0 * primary_T - primary_U),
            "usable": primary_U,
            "topo_score": primary_T,
            "whole": {"topo_score": T, "usable": U, "tri_equiv": tri_eq},
            "region": {"topo_score": reg_T, "usable": U + 0.2} if reg_T is not None else None,
        }
        return {
            "arm": arm,
            "v11": v11,
            "bench_score": {
                "mean_vis": mv,
                "haus_vis": hv,
                "sil_iou_min": 0.98,
                "manifold": manifold,
            },
        }

    # At 1500 tri-eq: budget_sqrt widens mv tolerance by sqrt(5000/1500) ~= 1.826x
    arms_1500 = [
        _mk("decimate", mv=0.0005, hv=0.005, T=0.30, U=0.20, tri_eq=1500),
        _mk("quadriflow", mv=0.0019, hv=0.045, T=0.55, U=0.65, tri_eq=1480),
        _mk("remesh_qd", mv=0.0007, hv=0.010, T=0.45, U=0.45, tri_eq=1490, manifold=False),
    ]
    assert _select_rule(arms_1500, budget=1500, variant="tq1_abs")["pick"] == "decimate"
    assert _select_rule(arms_1500, budget=1500, variant="budget_sqrt")["pick"] == "quadriflow"
    assert _select_rule(arms_1500, budget=1500, variant="error_only")["pick"] == "decimate"
    assert _select_rule(arms_1500, budget=1500, variant="topo_only")["pick"] == "quadriflow"

    # Region mask changes ranking for stitched partial template when use_region_score=True
    arms_mask = [
        _mk("quadriflow", mv=0.0006, hv=0.015, T=0.48, U=0.62, tri_eq=4800),
        _mk("template", mv=0.0009, hv=0.025, T=0.33, U=0.34, tri_eq=4900, reg_T=0.56),
    ]
    assert _select_rule(arms_mask, budget=5000, variant="tq1_abs", use_region_score=False)["pick"] == "quadriflow"
    assert _select_rule(arms_mask, budget=5000, variant="tq1_abs", use_region_score=True)["pick"] == "template"


def test_deliverables_tree_json_and_report_line_cap():
    doc = REPO_ROOT / "docs/research/TOPOLOGY_SCORE_v11.md"
    assert doc.is_file()
    lines = doc.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 200, f"TOPOLOGY_SCORE_v11.md exceeds 200 lines: {len(lines)}"

    tree_path = REPO_ROOT / "recipes/tree/toposcore_tree.json"
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    assert tree["lane"] == "FYM-TQ2"
    assert tree["definition_commit"].startswith("153d32e")
    assert tree["prior_label_commit"].startswith("8a95e6e")
    assert tree["source_doc"] == "docs/research/TOPOLOGY_SCORE_v11.md"
