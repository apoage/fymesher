"""Tests of the FYM-B3 study table maker and image metrics (pure python, no Blender)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_table as mt  # noqa: E402
import metrics as me  # noqa: E402
import run_study as rs  # noqa: E402


def cell(p_lit, p_unlit=None, faces=100):
    p_unlit = p_lit if p_unlit is None else p_unlit
    m = lambda p: {"psnr": p, "psnr_worst": p - 1, "ssim": 0.9, "iou": 0.95}  # noqa: E731
    return {"faces": faces, "lit": m(p_lit), "unlit": m(p_unlit), "tex_bytes": 2048, "seconds": 1.5,
            "peak_rss_mb": 100.0, "note": ""}


def res(model, **arms):
    return {"model": model, "cells": {"10": {k: v for k, v in arms.items()}}}


def test_wtl_tie_band_is_inclusive_and_signed():
    r = [res("a", B1=cell(20.0), A2=cell(20.2)),   # -0.2: tie (inclusive)
         res("b", B1=cell(20.0), A2=cell(19.7)),   # +0.3: win
         res("c", B1=cell(20.0), A2=cell(20.21)),  # -0.21: loss
         res("d", B1=cell(25.0), A2=cell(19.0))]   # win
    assert mt.wtl(r, "B1", "A2", "10") == (2, 1, 1)
    assert mt.wtl(r, "A2", "B1", "10") == (1, 1, 2)


def test_wtl_uses_requested_mode():
    r = [res("a", B1=cell(20.0, 30.0), A1=cell(25.0, 20.0))]
    assert mt.wtl(r, "B1", "A1", "10", "lit") == (0, 0, 1)
    assert mt.wtl(r, "B1", "A1", "10", "unlit") == (1, 0, 0)


def test_failed_or_missing_arm_is_not_counted():
    r = [res("a", B1=cell(20.0), A1={"error": "bake failed"}),
         res("b", B1=cell(20.0)),
         res("c", B1=cell(20.0), A1=cell(10.0))]
    assert mt.wtl(r, "B1", "A1", "10") == (1, 0, 0)
    assert mt.mean_psnr(r, "A1", "10") == 10.0
    assert mt.mean_psnr(r, "B3", "10") is None
    rows = mt.rows(r)
    na = [x for x in rows if x["arm"] == "A1" and x["model"] == "a"]
    assert na and na[0]["note"].startswith("n/a: bake failed")


def test_best_arm_counts_share_ties():
    r = [res("a", A1=cell(20.0), A2=cell(20.1), B1=cell(18.0)),
         res("b", A1=cell(10.0), B1=cell(30.0))]
    c = mt.best_arm_counts(r, "10")
    assert c["A1"] == 1 and c["A2"] == 1 and c["B1"] == 1 and c["B2"] == 0


def test_main_writes_csv_and_md(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    (d / "m1.json").write_text(json.dumps(res("m1", A1=cell(21.0), B1=cell(23.0), B2={"error": "x"})))
    (d / "m2.json").write_text(json.dumps(res("m2", A1=cell(22.0), B1=cell(22.1))))
    out_csv, out_md = tmp_path / "t.csv", tmp_path / "t.md"
    assert mt.main([str(d), "--csv", str(out_csv), "--md", str(out_md)]) == 0
    got = list(csv.DictReader(out_csv.open()))
    assert [(g["model"], g["arm"]) for g in got] == [("m1", "A1"), ("m1", "B1"), ("m1", "B2"), ("m2", "A1"), ("m2", "B1")]
    assert got[1]["psnr_lit"] == "23.0" and got[2]["note"] == "n/a: x"
    md = out_md.read_text()
    assert "| B1 vs A1 | 0W/0T/0L | 1W/1T/0L | 0W/0T/0L |" in md
    assert "22.55" in md  # B1 mean at 10 %


def test_main_refuses_missing_dir(tmp_path):
    assert mt.main([str(tmp_path / "nope")]) == 2


def _img(rgb, alpha, shape=(40, 40)):
    a = np.zeros(shape + (4,), dtype=np.uint8)
    a[..., :3] = rgb
    a[..., 3] = alpha
    return a


def test_psnr_matches_a3_definition_and_identity():
    a = _img((100, 100, 100), 255)
    assert me.psnr(a, a) == 60.0
    b = _img((110, 100, 100), 255)
    # one channel off by 10 over the whole union mask: mse = 100 / 3
    assert me.psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / (100 / 3)), abs=1e-9)
    # background outside both masks does not count
    c = _img((0, 0, 0), 0)
    c[10:20, 10:20] = (100, 100, 100, 255)
    d = c.copy()
    d[0:5, 0:5, :3] = 255  # colour under alpha 0 composites to the background in both
    assert me.psnr(c, d) == 60.0


def test_ssim_and_iou():
    rng = np.random.default_rng(0)
    a = _img((0, 0, 0), 255, (64, 64))
    a[..., :3] = rng.integers(0, 255, (64, 64, 3))
    assert me.ssim(a, a) == pytest.approx(1.0)
    b = a.copy()
    b[..., :3] = 255 - a[..., :3]
    assert me.ssim(a, b) < 0.0
    h = _img((50, 50, 50), 0, (10, 10))
    h[:, :5, 3] = 255
    g = _img((50, 50, 50), 0, (10, 10))
    g[:, :, 3] = 255
    assert me.sil_iou(h, g) == pytest.approx(0.5)
    assert me.sil_iou(h, h) == 1.0


def test_psnr_is_monotonic_at_cap():
    a = _img((100, 100, 100), 255, (64, 64))
    b = a.copy()
    # One pixel off by 1 in one channel: small nonzero mse (~8e-5) that used to score ~89 dB > 60 dB!
    b[0, 0, 0] = 101
    p_ident = me.psnr(a, a)
    p_diff = me.psnr(a, b)
    assert p_ident == 60.0
    assert p_diff <= p_ident


def test_timed_out_or_nonfinite_cell_rejected_as_na():
    bad_timeout = {**cell(20.0), "timed_out": True}
    bad_rc = {**cell(20.0), "rc": 137}
    bad_nan = cell(float("nan"))
    bad_inf = cell(float("inf"))
    bad_faces = cell(20.0, faces=0)
    good = cell(25.0)
    for b in (bad_timeout, bad_rc, bad_nan, bad_inf, bad_faces):
        assert not mt.ok(b)
    r = [
        res("m1", B1=bad_timeout, A2=good),
        res("m2", B1=bad_rc, A2=good),
        res("m3", B1=bad_nan, A2=good),
        res("m4", B1=bad_faces, A2=good),
    ]
    assert mt.wtl(r, "B1", "A2", "10") == (0, 0, 0)
    assert mt.mean_psnr(r, "B1", "10") is None
    na_rows = [x for x in mt.rows(r) if x["arm"] == "B1"]
    assert len(na_rows) == 4
    assert all("psnr_lit" not in x and x["note"].startswith("n/a:") for x in na_rows)


def test_error_newlines_sanitized_in_csv_and_markdown(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    (d / "m1.json").write_text(json.dumps(res("m1", A1=cell(20.0), B1={"error": "bake rc=2: refused\nextra line\n"})))
    out_csv, out_md = tmp_path / "t.csv", tmp_path / "t.md"
    assert mt.main([str(d), "--csv", str(out_csv), "--md", str(out_md)]) == 0
    # CSV must have exactly header + 2 rows (3 lines, no embedded newlines)
    assert len(out_csv.read_text().splitlines()) == 3
    md_lines = [ln for ln in out_md.read_text().splitlines() if ln.startswith("| m1 |")]
    assert len(md_lines) == 2
    assert all(ln.endswith("|") and ln.count("|") == 12 for ln in md_lines)


def test_face_mismatch_flagged_and_equal_faces_wtl():
    # Fox 4%-style mismatch: A1 stalled at 1254 faces vs target 974 (A2=974, B1=974)
    c_a1 = {**cell(17.80, faces=1254), "target_faces": 974}
    c_a2 = {**cell(17.22, faces=974), "target_faces": 974}
    c_b1 = {**cell(27.00, faces=974), "target_faces": 974}
    r = [{"model": "fox", "cells": {"4": {"A1": c_a1, "A2": c_a2, "B1": c_b1}}}]
    assert mt.wtl(r, "B1", "A1", "4", equal_faces_only=True) == (0, 0, 0)
    assert mt.wtl(r, "B1", "A2", "4", equal_faces_only=True) == (1, 0, 0)
    out_rows = mt.rows(r)
    a1_row = next(x for x in out_rows if x["arm"] == "A1")
    a2_row = next(x for x in out_rows if x["arm"] == "A2")
    assert "face_mismatch" in a1_row["note"]
    assert "face_mismatch" not in a2_row["note"]
    md = mt.markdown(r)
    assert "Face-count mismatches" in md
    assert "Equal-face" in md


def test_b1_mesh_resume_recomputes_when_mesh_missing_or_target_mismatch(tmp_path, monkeypatch):
    d = tmp_path / "10"
    d.mkdir()
    src = tmp_path / "src.glb"
    src.write_bytes(b"glTF")
    # Stale meta pointing to deleted mesh
    (d / "b1_meta.json").write_text(json.dumps({"mesh": str(d / "gone.glb"), "target": 100, "faces": 100, "seconds": 1.0, "peak_rss_mb": 10.0, "how": "router:x"}))
    calls = []
    fresh_mesh = d / "route" / "routed.glb"
    def fake_run_timed(cmd, timeout=1800, env=None, cwd=None):
        calls.append(cmd)
        fresh_mesh.parent.mkdir(parents=True, exist_ok=True)
        fresh_mesh.write_bytes(b"glTF")
        return 0, 1.2, 50.0, json.dumps({"mesh": str(fresh_mesh), "winner": "qem"}), ""
    monkeypatch.setattr(rs, "run_timed", fake_run_timed)
    monkeypatch.setattr(rs, "faces_of", lambda cli, p: 100)
    m = rs.b1_mesh("fymesher", src, 100, d)
    assert len(calls) == 1
    assert m["target"] == 100
    assert Path(m["mesh"]).is_file()
    # Second call with same target & existing mesh reuses cache
    m2 = rs.b1_mesh("fymesher", src, 100, d)
    assert len(calls) == 1 and m2["mesh"] == m["mesh"]
    # Third call with different target recomputes
    rs.b1_mesh("fymesher", src, 200, d)
    assert len(calls) == 2


def test_b1_mesh_router_timeout_raises_not_fallback(tmp_path, monkeypatch):
    d = tmp_path / "10"
    d.mkdir()
    src = tmp_path / "src.glb"
    src.write_bytes(b"glTF")
    calls = []
    def fake_run_timed(cmd, timeout=1800, env=None, cwd=None):
        calls.append(cmd)
        return 137, float(timeout), 100.0, "", "Killed"
    monkeypatch.setattr(rs, "run_timed", fake_run_timed)
    with pytest.raises(TimeoutError):
        rs.b1_mesh("fymesher", src, 100, d)
    assert len(calls) == 1  # must NOT fall back to decimate on timeout
    assert not (d / "b1_meta.json").exists()


def test_bake_resume_recomputes_when_glb_missing_or_size_mismatch(tmp_path, monkeypatch):
    src, low = tmp_path / "hi.glb", tmp_path / "lo.glb"
    src.write_bytes(b"glTF")
    low.write_bytes(b"glTF")
    out = tmp_path / "b1_bake_2048"
    out.mkdir()
    (out / "bake_report.json").write_text(json.dumps({"seconds": 2.0, "low_faces": 100, "maps": {"basecolor": {"coverage_pct": 99.0, "ray_miss_pct": 1.0}}}))
    (tmp_path / "b1_bake_2048_meta.json").write_text(json.dumps({"bake_seconds": 2.0, "wall": 2.1, "peak_rss_mb": 50.0, "tex_bytes": 10, "size": 2048}))
    # low_baked.glb is missing -> must NOT trust cache
    calls = []
    def fake_run_timed(cmd, timeout=1800, env=None, cwd=None):
        calls.append(cmd)
        (out / "low_baked.glb").write_bytes(b"glTF")
        (out / "basecolor.png").write_bytes(b"PNG")
        return 0, 2.5, 60.0, "", ""
    monkeypatch.setattr(rs, "run_timed", fake_run_timed)
    m = rs.bake(src, low, out, 2048, "smart")
    assert len(calls) == 1 and m["size"] == 2048
    # Now low_baked.glb exists with matching size -> cached
    rs.bake(src, low, out, 2048, "smart")
    assert len(calls) == 1
    # Different size -> recomputes
    rs.bake(src, low, out, 1024, "smart")
    assert len(calls) == 2


def test_run_study_records_timeout_and_skips_render_when_no_arms(tmp_path, monkeypatch):
    src = tmp_path / "m.glb"
    # minimal valid GLB header + empty JSON chunk
    j = b'{"images":[]}'
    j += b" " * ((4 - len(j) % 4) % 4)
    glb = b"glTF" + (2).to_bytes(4, "little") + (20 + len(j)).to_bytes(4, "little") + len(j).to_bytes(4, "little") + b"JSON" + j
    src.write_bytes(glb)
    a3 = tmp_path / "a3.json"
    a3.write_text(json.dumps({"rows": [{"model": "m", "pct": 10, "target": 100, "faces_raw": 1000, "input_path": str(src), "attrs_glb": str(tmp_path / "nope.glb"), "sec_attrs": 0.1, "budget_reached": True}]}))
    work, results = tmp_path / "work", tmp_path / "res"
    # Pre-seed results with different size to test size-mismatch reset
    results.mkdir()
    (results / "m.json").write_text(json.dumps({"model": "m", "size": 1024, "cells": {"25": {"B1": cell(30.0)}}}))

    def fake_b1_mesh(*args, **kwargs):
        raise TimeoutError("router timed out rc=137")
    blender_called = []
    monkeypatch.setattr(rs, "b1_mesh", fake_b1_mesh)
    monkeypatch.setattr(rs, "blender", lambda *a, **k: blender_called.append(1))
    rc = rs.main(["--model", "m", "--work", str(work), "--results", str(results), "--cli", "fymesher",
                  "--a3", str(a3), "--size", "2048", "--pcts", "10", "--arms", "B1"])
    assert rc == 0
    assert not blender_called  # skipped render when all arms failed
    out = json.loads((results / "m.json").read_text())
    assert out["size"] == 2048
    assert "25" not in out["cells"]  # old 1024-px cells were not mixed into 2048-px result
    c = out["cells"]["10"]["B1"]
    assert c.get("timed_out") is True and "error" in c
    assert not mt.ok(c)
