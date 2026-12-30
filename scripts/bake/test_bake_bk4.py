"""FYM-BK4: the bake carries the high's NORMAL-MAP detail into the low's normal map, and the baked material's
alphaMode follows the baked alpha (not 'BLEND if any high material is BLEND').

    python3 -m pytest -q scripts/bake/test_bake_bk4.py                   # pure-python part
    python3 -m pytest -q -m blender -rs scripts/bake/test_bake_bk4.py    # real bakes (bake.py takes the lease itself)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bake  # noqa: E402
from test_bake import _png_bytes_from_rows, _read_png_rgb, needs_blender, run_cli_blender, write_glb  # noqa: E402

NM = 64  # px of the synthetic normal map and of the bake (texel-aligned: same UV layout on high and low)


def _pattern(u: float, v: float) -> tuple[float, float, float]:
    """A strong tangent-space pattern (up to ~40 deg tilt): stripes in u x stripes in v."""
    nx = 0.55 * math.sin(2 * math.pi * 3 * u)
    ny = 0.45 * math.cos(2 * math.pi * 2 * v)
    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
    return nx, ny, nz


def _pattern_png() -> tuple[bytes, list[list[tuple[int, int, int]]]]:
    rows, ref = [], []
    for r in range(NM):
        v = 1.0 - (r + 0.5) / NM  # PNG row 0 = top = v 1 (glTF image space has v down; Blender flips on import)
        px = []
        for c in range(NM):
            u = (c + 0.5) / NM
            n = _pattern(u, v)
            px.append(tuple(int(round((k * 0.5 + 0.5) * 255)) for k in n))
        rows.append(b"".join(bytes(p) for p in px))
        ref.append(px)
    return _png_bytes_from_rows(rows, NM, NM), ref


def _psnr(a: list[list[tuple[int, int, int]]], b, border: int) -> float:
    se, n = 0.0, 0
    for r in range(border, NM - border):
        for c in range(border, NM - border):
            for k in range(3):
                d = a[r][c][k] - b[r][c][k]
                se += d * d
                n += 1
    mse = se / max(n, 1)
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)


@pytest.mark.blender
@needs_blender
def test_bake_carries_a_patterned_high_normal_map(tmp_path):
    """Flat high plane with a strong patterned normal map onto a flat low plane with the same UVs: the baked
    tangent-space normal map must reproduce the pattern (PSNR vs the source map, flat map as the floor)."""
    png, ref = _pattern_png()
    high = write_glb(tmp_path / "high.glb", grid=2, normal_png=png, metallic=0.0, roughness=0.5,
                     norm_fn=lambda x, y: (0.0, 0.0, 1.0))
    low = write_glb(tmp_path / "low.glb", grid=1, texture=False, norm_fn=lambda x, y: (0.0, 0.0, 1.0))
    out = tmp_path / "o"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", str(NM), "--margin-px", "2",
                        "--samples", "4", "--maps", "basecolor,normal", "--cage", "0.05")
    assert p.returncode == 0, p.stderr
    w, h, rows = _read_png_rgb(out / "normal.png")
    assert (w, h) == (NM, NM)
    got = [[(rows[r][3 * c], rows[r][3 * c + 1], rows[r][3 * c + 2]) for c in range(NM)] for r in range(NM)]
    flat = [[(128, 128, 255)] * NM for _ in range(NM)]
    ps, ps_flat = _psnr(got, ref, 2), _psnr(flat, ref, 2)
    print(f"BK4 synthetic: baked normal vs source normal map PSNR {ps:.2f} dB (flat map {ps_flat:.2f} dB)")
    assert ps >= 30.0, f"baked normal map lost the high's normal-map pattern: PSNR {ps:.2f} dB (flat {ps_flat:.2f})"


# ------------------------------------------------------------------ alphaMode from the baked alpha (pure python)
def _hist(levels: dict[int, int]):
    import numpy as np

    h = np.zeros(256, dtype=np.int64)
    for k, n in levels.items():
        h[k] += n
    return h


def test_alpha_mode_opaque_mask_blend_from_histogram():
    import bake_mem as bm

    d = bm.alpha_mode_from_histogram(_hist({255: 1000}))
    assert d["mode"] == "OPAQUE" and d["cutoff"] is None
    # gas stove: opaque stove + Glass at alpha 0.5, plus a few anti-aliased boundary texels
    d = bm.alpha_mode_from_histogram(_hist({255: 9000, 254: 30, 128: 950, 127: 10, 190: 5, 160: 4}))
    assert d["mode"] == "MASK" and d["cutoff"] == 0.5 and d["levels"] == [255, 128], d
    d = bm.alpha_mode_from_histogram(_hist({255: 500, 0: 500}))  # opaque + cut-out
    assert d["mode"] == "MASK"
    d = bm.alpha_mode_from_histogram(_hist({255: 700, 77: 300}))  # opaque + translucent 0.30 (< 0.5): stays BLEND so parts do not vanish
    assert d["mode"] == "BLEND" and d["cutoff"] is None and "< 0.5" in d["reason"], d
    # Exact boundary checks for ALPHA_TWO_LEVEL_SHARE (0.995), opaque_share (0.005), ALPHA_LEVEL_TOL (+-2 LSB), and p2 bounds (2 vs 3, 127 vs 128)
    assert bm.alpha_mode_from_histogram(_hist({255: 9000, 128: 949, 200: 51}))["mode"] == "BLEND"  # 0.9949 < 0.995
    assert bm.alpha_mode_from_histogram(_hist({255: 9000, 128: 950, 200: 50}))["mode"] == "MASK"   # 0.9950 >= 0.995
    assert bm.alpha_mode_from_histogram(_hist({255: 49, 128: 9951}))["mode"] == "BLEND"            # opaque 0.0049 < 0.005
    assert bm.alpha_mode_from_histogram(_hist({255: 50, 128: 9950}))["mode"] == "MASK"             # opaque 0.0050 >= 0.005
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 253: 500, 130: 4000, 128: 250, 132: 250}))["mode"] == "MASK"  # +-2 LSB in window
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 252: 100, 130: 4900}))["mode"] == "BLEND"  # -3 LSB outside +-2 window -> 0.990
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 2: 5000}))["mode"] == "MASK"             # p2=2 cut-out -> MASK
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 3: 5000}))["mode"] == "BLEND"            # p2=3 translucent -> BLEND
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 127: 5000}))["mode"] == "BLEND"          # p2=127 (< 0.5) -> BLEND
    assert bm.alpha_mode_from_histogram(_hist({255: 5000, 128: 5000}))["mode"] == "MASK"           # p2=128 (>= 0.5) -> MASK
    d = bm.alpha_mode_from_histogram(_hist({k: 10 for k in range(0, 256, 3)}))  # a ramp
    assert d["mode"] == "BLEND" and "graded" in d["reason"]
    d = bm.alpha_mode_from_histogram(_hist({128: 1000}))  # one translucent level everywhere: stays translucent
    assert d["mode"] == "BLEND"
    d = bm.alpha_mode_from_histogram(_hist({255: 900, 128: 50, 64: 50}))  # three levels: graded
    assert d["mode"] == "BLEND"
    assert bm.alpha_mode_from_histogram(_hist({}))["mode"] == "OPAQUE"


def test_alpha_histogram_counts_hit_texels_only_in_strips():
    import numpy as np

    import bake_mem as bm

    a = np.full((40, 40), 255, dtype=np.uint8)
    a[:, 20:] = 7
    hit = np.zeros((40, 40), dtype=bool)
    hit[5:15, 10:30] = True
    h = bm.alpha_histogram(a, hit, strip_rows=3)
    assert int(h[255]) == 100 and int(h[7]) == 100 and int(h.sum()) == 200


# ------------------------------------------------------------------ real bakes: one BLEND material among opaque ones
def _cube_high(tmp: Path, blend_alpha: float | None, ramp: bool = False) -> Path:
    import test_bake_pbr as tp

    hp = tp.cube_parts(4, split_x=True, low=False)
    m0 = tp.tex_mat(0, metallicFactor=0.0, roughnessFactor=0.5)
    m1 = tp.tex_mat(1, metallicFactor=0.0, roughnessFactor=0.5)
    imgs = [tp.solid((220, 30, 30)), tp.solid((30, 30, 220))]
    if blend_alpha is not None:
        m1["alphaMode"] = "BLEND"
        m1["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, blend_alpha]
    if ramp:
        imgs[1] = tp.png(16, 16, lambda x, y: (30, 30, 220, int(255 * x / 15)), 4)
    return tp.make_glb(tmp / "cube_high.glb", hp, [m0, m1], imgs)


def _cube_bake(tmp: Path, high: Path, name: str):
    import test_bake_pbr as tp

    low = tp.make_glb(tmp / "cube_low.glb", tp.cube_parts(1, split_x=False, low=True), [], [])
    return tp.bake_ok("--high", high, "--low", low, "--out", tmp / name, "--size", "96", "--samples", "2",
                      "--maps", "basecolor", "--margin-px", "2", "--cage", "0.05")


@pytest.mark.blender
@needs_blender
def test_one_blend_material_among_opaque_ones_bakes_mask_not_blend(tmp_path):
    """Gas-stove case: half the cube opaque, half a BLEND material with alpha 0.5. The baked atlas keeps per-texel
    alpha (255 / ~128) and the one baked material is MASK 0.5 (not BLEND), with the reason in bake_report.json."""
    import test_bake_pbr as tp

    rep, out = _cube_bake(tmp_path, _cube_high(tmp_path, 0.5), "o")
    m = tp.slots(out)
    assert m["alphaMode"] == "MASK" and abs(m["alphaCutoff"] - 0.5) < 1e-6, m
    dec = rep["material"]["alpha_decision"]
    assert dec["mode"] == "MASK" and dec["source_mode"] == "BLEND" and dec["levels"][0] == 255
    assert abs(dec["levels"][1] - 128) <= 2 and dec["share"] >= 0.995 and 0 < dec["hit_texels"] < 96 * 96, dec
    assert rep["material"]["alpha_mode"] == "MASK" and rep["maps"]["basecolor"]["alpha"]["mode"] == "MASK"
    assert rep["maps"]["basecolor"]["alpha"]["decision"] == dec
    assert rep["carried_features"]["alpha"]["mode"] == "BLEND"  # the source's mode, unchanged
    bc = (out / "basecolor.png").read_bytes()
    assert tp.read_png(bc)[2] == 4
    # +x face (material 0, opaque) and -x face (material 1, alpha 0.5)
    assert tp.texel(bc, *tp.low_cube_uv(0, 0.5, 0.5))[3] == 255
    assert abs(tp.texel(bc, *tp.low_cube_uv(1, 0.5, 0.5))[3] - 128) <= 2


@pytest.mark.blender
@needs_blender
def test_blend_material_with_low_translucent_alpha_stays_blend(tmp_path):
    """FYM-BK4v B(1): two-valued alpha [255, ~77] (opaque + BLEND 0.30) must stay BLEND rather than MASK 0.5,
    which would discard the alpha=0.30 half."""
    import test_bake_pbr as tp

    rep, out = _cube_bake(tmp_path, _cube_high(tmp_path, 0.30), "o_low_alpha")
    m = tp.slots(out)
    assert m["alphaMode"] == "BLEND" and m.get("alphaCutoff") is None, m
    dec = rep["material"]["alpha_decision"]
    assert dec["mode"] == "BLEND" and dec["levels"][0] == 255 and abs(dec["levels"][1] - 77) <= 2, dec
    assert "< 0.5" in dec["reason"], dec


@pytest.mark.blender
@needs_blender
def test_blend_material_with_full_alpha_bakes_opaque_and_graded_stays_blend(tmp_path):
    import test_bake_pbr as tp

    rep, out = _cube_bake(tmp_path, _cube_high(tmp_path, 1.0), "o1")
    assert tp.slots(out).get("alphaMode", "OPAQUE") == "OPAQUE"
    assert rep["material"]["alpha_decision"]["mode"] == "OPAQUE" and rep["material"]["alpha_mode"] == "OPAQUE"
    (tmp_path / "cube_high.glb").unlink()
    rep, out = _cube_bake(tmp_path, _cube_high(tmp_path, 1.0, ramp=True), "o2")
    assert tp.slots(out)["alphaMode"] == "BLEND"
    assert rep["material"]["alpha_decision"]["mode"] == "BLEND"


def test_double_sided_cli_validation(tmp_path):
    high = write_glb(tmp_path / "h.glb", grid=1)
    low = write_glb(tmp_path / "l.glb", grid=1, texture=False)
    ns = bake.build_parser().parse_args(["--high", str(high), "--low", str(low), "--out", str(tmp_path / "o")])
    assert ns.double_sided == "auto"
    assert bake.validate(ns)["double_sided"] == "auto"
    for mode in ("auto", "on", "off"):
        ns.double_sided = mode
        assert bake.validate(ns)["double_sided"] == mode
    ns.double_sided = "bogus"
    with pytest.raises(bake.Refusal, match="--double-sided"):
        bake.validate(ns)


@pytest.mark.blender
@needs_blender
def test_double_sided_auto_on_off(tmp_path):
    """FYM-BK4v D: --double-sided auto exports single-sided iff ALL high materials are single-sided; on/off override."""
    import test_bake_pbr as tp

    hp = tp.cube_parts(2, split_x=True, low=False)
    low = tp.make_glb(tmp_path / "low.glb", tp.cube_parts(1, split_x=False, low=True), [], [])
    imgs = [tp.solid((200, 60, 40)), tp.solid((40, 60, 200))]

    # All single-sided high materials -> auto produces doubleSided=False; --double-sided on forces True
    m0 = tp.tex_mat(0, metallicFactor=0.0, roughnessFactor=0.5)
    m1 = tp.tex_mat(1, metallicFactor=0.0, roughnessFactor=0.5)
    hi_ss = tp.make_glb(tmp_path / "hi_ss.glb", hp, [m0, m1], imgs)
    rep_auto, out_auto = tp.bake_ok("--high", hi_ss, "--low", low, "--out", tmp_path / "ss_auto",
                                    "--size", "32", "--samples", "1", "--maps", "basecolor", "--cage", "0.05")
    assert tp.slots(out_auto)["doubleSided"] is False
    assert rep_auto["material"]["double_sided"] is False and rep_auto["material"]["double_sided_mode"] == "auto"

    rep_on, out_on = tp.bake_ok("--high", hi_ss, "--low", low, "--out", tmp_path / "ss_on", "--double-sided", "on",
                                "--size", "32", "--samples", "1", "--maps", "basecolor", "--cage", "0.05")
    assert tp.slots(out_on)["doubleSided"] is True and rep_on["material"]["double_sided"] is True
    assert (out_auto / "basecolor.png").read_bytes() == (out_on / "basecolor.png").read_bytes()

    # Mixed (one single-sided, one double-sided) -> auto produces doubleSided=True; --double-sided off forces False
    m1_ds = dict(m1, doubleSided=True)
    hi_mix = tp.make_glb(tmp_path / "hi_mix.glb", hp, [m0, m1_ds], imgs)
    rep_ma, out_ma = tp.bake_ok("--high", hi_mix, "--low", low, "--out", tmp_path / "mix_auto",
                                "--size", "32", "--samples", "1", "--maps", "basecolor", "--cage", "0.05")
    assert tp.slots(out_ma)["doubleSided"] is True and rep_ma["material"]["double_sided"] is True

    rep_off, out_off = tp.bake_ok("--high", hi_mix, "--low", low, "--out", tmp_path / "mix_off", "--double-sided", "off",
                                  "--size", "32", "--samples", "1", "--maps", "basecolor", "--cage", "0.05")
    assert tp.slots(out_off)["doubleSided"] is False and rep_off["material"]["double_sided"] is False
