"""FYM-KL2 step 4 (b): bake.py `--miss-fallback nearest`: texels whose cage ray misses the high take the nearest high
point's value in the colour maps; ray_miss_pct stays the low's own rays, fallback_pct is reported next to it.

Fixture (synthetic): the high is two textured squares at x in [0, 1] and [2, 3] (a gap in between, like the hanging
parts a decimation webs into a sheet); the low is ONE quad spanning x in [0, 3] (it invents the gap's surface)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bake  # noqa: E402
import test_bake as tb  # noqa: E402


def test_kl2_flag_default_none_and_choices():
    ap = bake.build_parser()
    a = ap.parse_args(["--high", "h.glb", "--low", "l.glb", "--out", "o"])
    assert a.miss_fallback == "none"
    assert ap.parse_args(["--high", "h", "--low", "l", "--out", "o", "--miss-fallback", "nearest"]).miss_fallback == "nearest"
    with pytest.raises(SystemExit):
        ap.parse_args(["--high", "h", "--low", "l", "--out", "o", "--miss-fallback", "far"])


def _gap_models(tmp_path):
    hv, huv, hi = [], [], []
    for x0 in (0.0, 2.0):
        b = len(hv)
        hv += [(x0, 0, 0), (x0 + 1, 0, 0), (x0 + 1, 1, 0), (x0, 1, 0)]
        huv += [(0, 0), (1, 0), (1, 1), (0, 1)]
        hi += [b, b + 1, b + 2, b, b + 2, b + 3]
    high = tb._write_custom_glb(tmp_path / "high.glb", hv, huv, hi, tex_png=tb._png_bytes(8, 8, (30, 200, 60)))
    low = tb._write_custom_glb(tmp_path / "low.glb", [(0, 0, 0), (3, 0, 0), (3, 1, 0), (0, 1, 0)],
                               [(0, 0), (1, 0), (1, 1), (0, 1)], [0, 1, 2, 0, 2, 3])
    return high, low


@pytest.mark.blender
@tb.needs_blender
def test_kl2_nearest_fallback_fills_the_gap_and_reports_both_numbers(tmp_path):
    high, low = _gap_models(tmp_path)
    reps = {}
    for mode in ("none", "nearest"):
        out = tmp_path / mode
        p = tb.run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--samples", "4",
                               "--maps", "basecolor,normal", "--cage", "0.05", "--miss-fallback", mode)
        assert p.returncode == 0, p.stderr
        reps[mode] = json.loads((out / "bake_report.json").read_text())
    n, f = reps["none"]["maps"]["basecolor"], reps["nearest"]["maps"]["basecolor"]
    assert n["ray_miss_pct"] > 20.0 and "fallback_pct" not in n and "miss_fallback" not in reps["none"]
    assert f["ray_miss_pct"] == n["ray_miss_pct"]  # honest: the misses are not renamed
    assert f["fallback_pct"] > 0.8 * n["ray_miss_pct"], f
    assert reps["nearest"]["maps"]["normal"]["fallback_pct"] == 0.0
    assert reps["nearest"]["miss_fallback"]["mode"] == "nearest"
    # a gap texel (x = 1.5 -> u = 0.5) now carries the high's green, not the fill
    px = tb._png_pixel(tmp_path / "nearest" / "basecolor.png", 32, 32)
    assert all(abs(a - b) <= 6 for a, b in zip(px, (30, 200, 60))), px


@pytest.mark.blender
@tb.needs_blender
def test_kl2_nearest_fallback_with_nothing_missed_is_a_no_op(tmp_path):
    """Study regression: a low whose rays hit everywhere (no missed texel -> no probe) crashed the fallback (an empty
    probe mesh has no UV layer); it must bake as with `none` and report fallback_pct 0."""
    high, _low = _gap_models(tmp_path)
    low = tb._write_custom_glb(tmp_path / "low1.glb", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                               [(0, 0), (1, 0), (1, 1), (0, 1)], [0, 1, 2, 0, 2, 3])
    out = tmp_path / "o"
    p = tb.run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "32", "--samples", "4",
                           "--maps", "basecolor", "--cage", "0.05", "--miss-fallback", "nearest")
    assert p.returncode == 0, p.stderr
    rep = json.loads((out / "bake_report.json").read_text())
    assert rep["maps"]["basecolor"]["fallback_pct"] == 0.0
    assert rep["miss_fallback"]["probes"] == 0 and rep["miss_fallback"]["fallback_texels"] == 0


@pytest.mark.blender
@tb.needs_blender
def test_kl2v_report_cannot_confuse_ray_miss_and_fallback_pct(tmp_path):
    """FYM-KL2v step 2(f): ray_miss_pct (texels no cage ray hit = 100 - coverage_pct) and fallback_pct (texels filled
    from nearest high point in colour maps only) have distinct values and report invariants so they cannot be confused
    or used to hide ray misses."""
    high, low = _gap_models(tmp_path)
    out_none, out_near = tmp_path / "none", tmp_path / "near"
    for mode, out in (("none", out_none), ("nearest", out_near)):
        p = tb.run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--samples", "4",
                               "--maps", "basecolor,normal,ao", "--cage", "0.05", "--miss-fallback", mode)
        assert p.returncode == 0, p.stderr
    r_none = json.loads((out_none / "bake_report.json").read_text())
    r_near = json.loads((out_near / "bake_report.json").read_text())
    mf = r_near["miss_fallback"]
    for mname in ("basecolor", "normal", "ao"):
        mn, mf_map = r_none["maps"][mname], r_near["maps"][mname]
        # 1. ray_miss_pct is strictly 100 - coverage_pct and identical to --miss-fallback none on every map
        assert round(mf_map["coverage_pct"] + mf_map["ray_miss_pct"], 3) == 100.0
        assert mf_map["ray_miss_pct"] == mn["ray_miss_pct"] > 20.0
        assert mf_map["coverage_pct"] == mn["coverage_pct"]
        assert "fallback_pct" not in mn and "fallback_pct" in mf_map
    # 2. Colour vs non-colour maps take distinct fallback_pct values for the exact same ray_miss_pct
    bc, nrm, ao = r_near["maps"]["basecolor"], r_near["maps"]["normal"], r_near["maps"]["ao"]
    assert bc["fallback_pct"] == round(100.0 * mf["fallback_texels"] / bc["uv_texels"], 3) > 20.0
    assert nrm["fallback_pct"] == 0.0 and nrm["ray_miss_pct"] == bc["ray_miss_pct"]
    assert ao["fallback_pct"] == 0.0 and ao["ray_miss_pct"] == bc["ray_miss_pct"]
    assert 0.0 < bc["fallback_pct"] <= bc["ray_miss_pct"]
    assert mf["fallback_texels"] <= mf["missed_texels_located"] <= bc["uv_texels"]
