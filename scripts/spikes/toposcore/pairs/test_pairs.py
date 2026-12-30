"""Unit tests for FYM-TQ5 Design C pair-labelling tool (`fit_order.py`, `make_label_html.py`, `rules_registry.py`)."""
from __future__ import annotations

import json
import numpy as np
import pytest

pytest.importorskip("PIL", reason="spike dependency `pillow` missing: see scripts/spikes/README.md")

from toposcore.pairs.build_pairs import CandidateRecord, _within_error_band, is_private
from toposcore.pairs.fit_order import evaluate_labels, format_report, main as fit_main, wilson_interval
from toposcore.pairs.make_label_html import REASON_TAGS, build_label_html
from toposcore.pairs.render_pairs import compute_max_diff_closeup
from toposcore.pairs.rules_registry import RULES, rule_pick
from toposcore.mesh_io import make_poly_mesh


def _make_synthetic_pair_scores(n_primary: int = 40, n_repeats: int = 10, seed: int = 7) -> dict:
    """Create synthetic pair scores where every rule varies independently across pairs."""
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n_primary):
        pid = f"P{i + 1:03d}"
        sA = {}
        sB = {}
        for r in RULES:
            # Independent random values well above diff_eps so every rule differs on ~90% of pairs
            scale = max(r.diff_eps * 20.0, 0.2)
            a = float(rng.uniform(0.0, scale))
            b = float(rng.uniform(0.0, scale))
            if r.name == "B_subd_pinch_count":
                a, b = float(int(rng.integers(0, 40))), float(int(rng.integers(0, 40)))
            sA[r.name] = round(a, 6)
            sB[r.name] = round(b, 6)
        pairs.append(
            {
                "pair_id": pid,
                "is_repeat": False,
                "mirror_of": None,
                "scores_A": sA,
                "scores_B": sB,
            }
        )
    # Add mirrored repeats (side A <-> side B swapped!)
    for k in range(n_repeats):
        orig = pairs[k]
        pid = f"P{n_primary + k + 1:03d}"
        pairs.append(
            {
                "pair_id": pid,
                "is_repeat": True,
                "mirror_of": orig["pair_id"],
                "scores_A": dict(orig["scores_B"]),
                "scores_B": dict(orig["scores_A"]),
            }
        )
    return {"schema": "fymesher.topo_pair_scores/1", "dataset": "synth_test", "pairs": pairs}


def test_synthetic_labeller_ranks_every_rule_first():
    """For EVERY rule X in A1 / A2 / B_subd, a labeller following X exactly MUST rank X first."""
    scores = _make_synthetic_pair_scores(n_primary=50, n_repeats=10, seed=123)
    for target in RULES:
        labels = []
        for p in scores["pairs"]:
            pick = rule_pick(target.name, p["scores_A"][target.name], p["scores_B"][target.name])
            ch = "=" if pick == "tie" else pick
            labels.append({"pair_id": p["pair_id"], "choice": ch, "tag": "poles"})
        res = evaluate_labels({"schema": "fymesher.topo_pair_labels/1", "labels": labels}, scores)

        # Target rule must be rank 1 with 100% agreement!
        top = res["rules"][0]
        assert top["rule"] == target.name, f"Expected {target.name} #1, got {top['rule']} (rate={top['agree_rate']})"
        assert top["rank"] == 1
        assert top["orderable"] is True
        assert top["agree_rate"] == 1.0
        assert top["disagree"] == 0
        # Exact deterministic labeller has 0% flip rate on mirrored repeats!
        assert res["flip_rate"]["flipped"] == 0
        assert res["flip_rate"]["rate"] == 0.0


def test_flip_rate_exact_measurement():
    scores = _make_synthetic_pair_scores(n_primary=12, n_repeats=6, seed=9)
    # Primary pairs P001..P012 all labelled 'A'
    labels = [{"pair_id": f"P{i + 1:03d}", "choice": "A"} for i in range(12)]
    # Repeats P013..P018 are mirrors of P001..P006:
    # - P013, P014, P015 -> 'B' (consistent with orig 'A' since mirrored!) -> 3 consistent
    # - P016 -> 'A' (flipped! picked same screen side despite swap!) -> 1 flipped
    # - P017 -> '=' (one_tie)
    # - P018 -> omitted (unlabelled)
    labels.append({"pair_id": "P013", "choice": "B"})
    labels.append({"pair_id": "P014", "choice": "B"})
    labels.append({"pair_id": "P015", "choice": "B"})
    labels.append({"pair_id": "P016", "choice": "A"})
    labels.append({"pair_id": "P017", "choice": "="})

    res = evaluate_labels({"labels": labels}, scores)
    fr = res["flip_rate"]
    assert fr["repeat_pairs_total"] == 6
    assert fr["consistent"] == 3
    assert fr["flipped"] == 1
    assert fr["comparable_non_tie"] == 4
    assert fr["one_tie"] == 1
    assert fr["both_tie"] == 0
    assert fr["unlabelled"] == 1
    assert abs(fr["rate"] - 0.25) < 1e-6


def test_unorderable_rule_below_min_diff_pairs():
    scores = _make_synthetic_pair_scores(n_primary=20, n_repeats=0, seed=5)
    # Force R4_ngon_share to tie on 15 of 20 pairs (only 5 differing pairs < 8)
    for i, p in enumerate(scores["pairs"]):
        if i >= 5:
            p["scores_A"]["R4_ngon_share"] = 0.0
            p["scores_B"]["R4_ngon_share"] = 0.0
        else:
            p["scores_A"]["R4_ngon_share"] = 0.0
            p["scores_B"]["R4_ngon_share"] = 0.1
    labels = [{"pair_id": p["pair_id"], "choice": "A"} for p in scores["pairs"]]
    res = evaluate_labels({"labels": labels}, scores, min_diff_pairs=8)
    r4 = next(r for r in res["rules"] if r["rule"] == "R4_ngon_share")
    assert r4["n_decided"] == 5
    assert r4["orderable"] is False
    assert r4["rank"] is None
    assert "R4_ngon_share" in res["unorderable_rules"]
    report = format_report(res)
    assert "R4_ngon_share" in report
    assert "unorderable" in report


def test_wilson_interval_bounds():
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0 and 0.2 < hi0 < 0.35
    lo1, hi1 = wilson_interval(10, 10)
    assert 0.65 < lo1 < 0.8 and hi1 == 1.0
    lo_e, hi_e = wilson_interval(0, 0)
    assert (lo_e, hi_e) == (0.0, 1.0)


def test_fit_order_cli_roundtrip(tmp_path):
    scores = _make_synthetic_pair_scores(n_primary=25, n_repeats=5, seed=77)
    target = "A2_feature_edge_flow"
    labels = {
        "schema": "fymesher.topo_pair_labels/1",
        "dataset": "synth_test",
        "labels": [
            {
                "pair_id": p["pair_id"],
                "choice": "="
                if rule_pick(target, p["scores_A"][target], p["scores_B"][target]) == "tie"
                else rule_pick(target, p["scores_A"][target], p["scores_B"][target]),
                "tag": "loops at features",
            }
            for p in scores["pairs"]
        ],
    }
    sp = tmp_path / "pair_scores.json"
    lp = tmp_path / "labels.json"
    op = tmp_path / "order.json"
    sp.write_text(json.dumps(scores), encoding="utf-8")
    lp.write_text(json.dumps(labels), encoding="utf-8")
    rc = fit_main([str(lp), "--scores", str(sp), "--out-json", str(op)])
    assert rc == 0
    out = json.loads(op.read_text(encoding="utf-8"))
    assert out["rules"][0]["rule"] == target
    assert out["rules"][0]["rank"] == 1


def test_label_html_self_contained_and_blind():
    pairs = [
        {"pair_id": "P001", "image": "sheets/P001.jpg", "arm_A": "SECRET_ARM", "model": "SECRET_MODEL"},
        {"pair_id": "P002", "image": "sheets/P002.jpg", "arm_B": "OTHER_ARM"},
    ]
    html = build_label_html(pairs, dataset_name="topo_pairs_v01")
    # Zero network / external dependencies
    assert "http://" not in html
    assert "https://" not in html
    assert "<script src" not in html
    assert "<link rel=" not in html
    # Zero arm / model leakage
    assert "SECRET_ARM" not in html
    assert "SECRET_MODEL" not in html
    assert "OTHER_ARM" not in html
    # Required controls, storage, export, and fixed tags present
    assert "localStorage" in html
    assert "labels.json" in html
    assert 'k === "="' in html
    for tag in REASON_TAGS:
        assert tag in html


def test_privacy_filter_and_error_band():
    from pathlib import Path
    assert is_private(str(Path("/home") / "user/.cache/fymesher-bench/private/foo.obj")) is True
    assert is_private("game_props_v1") is True
    assert is_private("crane_spot") is False
    assert is_private("armadillo") is False

    from pathlib import Path
    ca = CandidateRecord("s", "m", 5000, "a", "quad", Path("a.obj"), Path("i.obj"), mean_vis=0.002, haus_vis=0.015)
    cb_ok = CandidateRecord("s", "m", 5000, "b", "quad_dom", Path("b.obj"), Path("i.obj"), mean_vis=0.003, haus_vis=0.025)
    cb_far = CandidateRecord("s", "m", 5000, "c", "template", Path("c.obj"), Path("i.obj"), mean_vis=0.020, haus_vis=0.090)
    assert _within_error_band(ca, cb_ok) is True
    assert _within_error_band(ca, cb_far) is False


def test_closeup_targets_localized_topology_difference():
    """Two identical grids except A triangulates the right corner -> close-up must aim at the right corner."""
    xs = np.linspace(-1.0, 1.0, 9)
    ys = np.linspace(-1.0, 1.0, 9)
    V = np.array([[x, y, 0.05 * (x * x - y * y)] for y in ys for x in xs], dtype=np.float64)
    F_quad = []
    F_mixed = []
    for j in range(8):
        for i in range(8):
            a = j * 9 + i
            q = [a, a + 1, a + 10, a + 9]
            F_quad.append(q)
            if i >= 6 and j >= 6:
                F_mixed.append([q[0], q[1], q[2]])
                F_mixed.append([q[0], q[2], q[3]])
            else:
                F_mixed.append(q)
    pm_a = make_poly_mesh(V, F_quad)
    pm_b = make_poly_mesh(V, F_mixed)
    cu = compute_max_diff_closeup(pm_a, pm_b, (0.0, 0.0, 0.0), V.min(axis=0), V.max(axis=0))
    # Target center must land in the positive (+x, +y) quadrant where the triangles differ!
    assert cu["center"][0] > 0.35 and cu["center"][1] > 0.35, f"Expected (+x,+y) diff region, got {cu}"


def test_clay_colour_does_not_depend_on_face_orientation():
    """The clay shader must not colour back faces differently from front faces.

    A distinct back-face colour is a generator tell: how much back-side surface a view shows depends on the
    candidate's geometry, and FYM-TQ5v measured one arm (b1_remesh_qd) whose sheets were identified from the
    pink back faces alone on 8 of 16 sheets with 0 errors, while no candidate has inconsistently oriented faces.
    This inspects the Blender script's source (no Blender needed): it fails on any shader node whose output
    depends on face orientation, and on a Base Color that is not a plain constant.
    """
    from pathlib import Path

    import ast

    tree = ast.parse(Path(__file__).with_name("blender_render_pair.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_materials")
    nodes_created = {
        n.args[0].value
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "new" and n.args and isinstance(n.args[0], ast.Constant)
    }
    assert not nodes_created & {"ShaderNodeNewGeometry", "ShaderNodeMix", "ShaderNodeMixRGB", "ShaderNodeLayerWeight"}, (
        f"shader nodes that depend on face orientation: {sorted(str(s) for s in nodes_created)}"
    )
    strings = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "Backfacing" not in strings, "the clay colour is driven by the Backfacing output"

    def is_base_color_target(t: ast.expr) -> bool:
        # matches `<something>.inputs["Base Color"].default_value`
        return (
            isinstance(t, ast.Attribute)
            and t.attr == "default_value"
            and isinstance(t.value, ast.Subscript)
            and getattr(t.value.value, "attr", "") == "inputs"
            and isinstance(t.value.slice, ast.Constant)
            and t.value.slice.value == "Base Color"
        )

    base_color_sets = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(is_base_color_target(t) for t in n.targets)]
    assert len(base_color_sets) == 1, "Base Color must be set exactly once"
    value = base_color_sets[0].value
    if isinstance(value, ast.Name):
        # `clay_col = (...)` then `bsdf.inputs["Base Color"].default_value = clay_col`
        const = [
            n.value for n in ast.walk(fn)
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == value.id for t in n.targets)
        ]
        assert len(const) == 1, "the colour must be a plain constant"
        value = const[0]
    assert isinstance(value, ast.Tuple), "Base Color must be a constant colour, not a node output"
    rgba = tuple(getattr(e, "value", None) for e in value.elts)
    assert len(rgba) == 4 and rgba[-1] == 1.0, rgba
    r, g, b = rgba[:3]
    assert b > r, "the clay must stay the neutral cool grey-blue, not a warm (pink/red) tone"
