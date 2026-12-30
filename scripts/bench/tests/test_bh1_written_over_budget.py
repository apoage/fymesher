"""FYM-BH1: a CLI arm that exits 4 (EXIT_BUDGET_MISSED: output written, more faces than the budget x (1 + tolerance)) is
read as written: status `ok` and its candidate, so the router's budget guard judges it as it did when such a run exited
0. Any other non-zero exit stays a failed arm without a candidate. Fake CLIs only (no build needed)."""
from __future__ import annotations

import stat
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from baselines import arms  # noqa: E402


def _fake_cli(tmp_path: Path, code: int) -> str:
    """`decimate IN -o OUT ...` / `voxel IN -o OUT ...`: writes OUT, prints a JSON report, exits `code`."""
    p = tmp_path / f"fake_{code}.py"
    p.write_text(f"#!{sys.executable}\nimport json, sys\n"
                 "a = sys.argv[1:]\nout = a[a.index('-o') + 1]\n"
                 "open(out, 'wb').write(b'glTF')\n"
                 "print(json.dumps({'budget_missed': True}))\n"
                 "sys.stderr.write('fymesher: budget missed: 20 faces for a budget of 4 (exit 4; pass --allow-over-budget to accept it)\\n')\n"
                 f"sys.exit({code})\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_bh1_an_arm_that_exits_4_is_written_with_its_candidate(tmp_path):
    inp = tmp_path / "in.obj"
    inp.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    for arm in ("qem", "vc_ours"):
        r = arms.run_arm(arm, inp, 4, tmp_path / "w4", (arm,), fymesher_bin=_fake_cli(tmp_path, 4), timeout_s=60)
        assert r["rc"] == 4 and r["status"] == "ok" and r["candidate"], r
        assert Path(r["candidate"]).is_file() and r.get("error", "") == "", r
        r2 = arms.run_arm(arm, inp, 4, tmp_path / "w2", (arm,), fymesher_bin=_fake_cli(tmp_path, 2), timeout_s=60)
        assert r2["rc"] == 2 and r2["status"] == "arm_error" and r2["candidate"] is None, r2
    assert arms.WRITTEN_RCS == (0, 4)
    assert arms.classify_rc(4) == "arm_error"  # the generic classifier is unchanged (Blender arms use it)


def test_bh1v_score_entry_and_valid_row_score_exit_4_and_judge_tris_out(tmp_path):
    """FYM-BH1v: `score.score_entry` runs `bench-score` on an exit-4 candidate (instead of returning an unscored
    `status == 'ok'` row with `tris_out = None`), and `_valid_row` lets `tris_out <= budget_tolerance * budget` judge
    the budget."""
    import score

    fake = tmp_path / "fake_bs.py"
    fake.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "print(json.dumps({'truth': 'input', 'status': 'ok', 'tris_out': 20,\n"
        "  'metrics': {'mean_vis': 0.001, 'haus_vis': 0.01, 'mean_all': 0.001, 'haus_all': 0.01,\n"
        "              'normal_dev_vis_deg': 2.0, 'normal_dev_vis_p95_deg': 5.0, 'back_facing_vis_share': 0.0,\n"
        "              'sil_iou_min': 0.99, 'sil_iou_mean': 0.995, 'hidden_area_share': 0.0,\n"
        "              'sliver_area_share': 0.0, 'sliver_tri_share': 0.0, 'area_out': 1.0, 'area_ratio': 1.0,\n"
        "              'component_coverage': 1.0, 'boundary_edges': 0, 'nonmanifold_edges': 0,\n"
        "              'manifold': True, 'watertight': True},\n"
        "  'truth_to_candidate': {'mean_vis': 0.001}, 'guard': 'pass'}))\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    ref = tmp_path / "ref.obj"
    cand = tmp_path / "cand.obj"
    ref.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    cand.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    row = score.score_entry(
        {"set": "s", "item": "m", "truth": "input", "budget": 4, "arm": "qem", "rc": 4, "status": "ok",
         "reference": str(ref), "candidate": str(cand)},
        fymesher_bin=str(fake),
        out_root=tmp_path / "out",
    )
    assert row["rc"] == 4 and row["status"] == "ok" and row["tris_out"] == 20 and row["mean_vis"] == 0.001, row
    # At default 1.02x budget tolerance, _valid_row rejects via tris_out > 1.02 * budget (not rc != 0)
    reasons = score._valid_row(row, budget_tolerance=1.02)
    assert len(reasons) == 1 and "tris_out 20 > 1.02 * budget (4)" in reasons[0], reasons
    assert score._valid_row(row, budget_tolerance=5.0) == []
    # A genuine arm failure (rc=2) is still rejected without running bench-score
    bad = score.score_entry(
        {"set": "s", "item": "m", "truth": "input", "budget": 4, "arm": "qem", "rc": 2, "status": "arm_error",
         "reference": str(ref), "candidate": str(cand)},
        fymesher_bin=str(fake),
        out_root=tmp_path / "out2",
    )
    assert bad["rc"] == 2 and bad["status"] == "arm_error" and bad["tris_out"] is None, bad
