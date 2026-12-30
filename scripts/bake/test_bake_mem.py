"""Pure-python (numpy only, no Blender) tests for scripts/bake/bake_mem.py: the memory-bounded pieces of the bake.

    python3 -m pytest -q scripts/bake/test_bake_mem.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bake  # noqa: E402
import bake_mem as bm  # noqa: E402

OFFS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def brute_dilate(img, hit, iters):
    """Texel-by-texel reference of the gutter rule: per round a not-yet-filled texel takes the value of the FIRST
    neighbour (in OFFS order, neighbour = texel + (dy, dx)) that was filled at the start of the round."""
    img = img.copy()
    filled = hit.copy()
    h, w = hit.shape
    for _ in range(iters):
        start = filled.copy()
        src = img.copy()
        for y in range(h):
            for x in range(w):
                if start[y, x]:
                    continue
                for dy, dx in OFFS:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and start[yy, xx]:
                        img[y, x] = src[yy, xx]
                        filled[y, x] = True
                        break
    return img, filled


def _random_case(rng, h, w, density):
    hit = rng.random((h, w)) < density
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return img, hit


@pytest.mark.parametrize("seed,h,w,density,iters", [
    (0, 9, 11, 0.10, 1), (1, 13, 7, 0.05, 3), (2, 16, 16, 0.02, 5), (3, 8, 20, 0.30, 4), (4, 15, 9, 0.0, 3),
    (5, 12, 12, 1.0, 3), (6, 17, 5, 0.08, 40),
])
def test_dilate_inplace_matches_brute_force(seed, h, w, density, iters):
    img, hit = _random_case(np.random.default_rng(seed), h, w, density)
    ref_img, ref_fill = brute_dilate(img, hit, iters)
    got = img.copy()
    fill = bm.dilate_inplace(got, hit, iters)
    assert np.array_equal(got, ref_img) and np.array_equal(fill, ref_fill)


@pytest.mark.parametrize("seed,h,w,density,iters,strip", [
    (10, 37, 23, 0.03, 4, 5), (11, 40, 16, 0.02, 7, 3), (12, 33, 33, 0.20, 2, 1), (13, 50, 12, 0.01, 12, 8),
    (14, 29, 29, 0.05, 6, 29), (15, 31, 9, 0.05, 6, 1000), (16, 64, 8, 0.01, 9, 4), (17, 21, 21, 0.04, 0, 5),
])
def test_dilate_strips_equal_full_dilation_and_brute_force(seed, h, w, density, iters, strip):
    img, hit = _random_case(np.random.default_rng(seed), h, w, density)
    ref_img, ref_fill = brute_dilate(img, hit, iters)
    a = img.copy()
    added = bm.dilate_strips(a, hit, iters, strip_rows=strip)
    assert np.array_equal(a, ref_img), "strip gutter differs from the brute-force reference"
    assert added == int(ref_fill.sum()) - int(hit.sum())


def test_dilate_strips_does_not_modify_hit():
    img, hit = _random_case(np.random.default_rng(3), 30, 30, 0.05)
    before = hit.copy()
    bm.dilate_strips(img, hit, 5, strip_rows=4)
    assert np.array_equal(hit, before)


def test_dilate_strips_one_strip_row_is_still_exact_with_big_gutter():
    # strip height 1 with iters 20 > strip height: every strip needs the carried original rows of the previous ones
    img, hit = _random_case(np.random.default_rng(99), 45, 14, 0.005)
    ref_img, _ = brute_dilate(img, hit, 20)
    got = img.copy()
    bm.dilate_strips(got, hit, 20, strip_rows=1)
    assert np.array_equal(got, ref_img)


def test_fill_misses_and_mean_of_hits_by_strips():
    rng = np.random.default_rng(5)
    img, hit = _random_case(rng, 23, 17, 0.3)
    ref = img.copy()
    ref[~hit] = (1, 2, 3)
    got = img.copy()
    bm.fill_misses(got, hit, (1, 2, 3), strip_rows=4)
    assert np.array_equal(got, ref)
    m = bm.mean_of_hits(img, hit, strip_rows=4)
    ref = (img[hit].astype(np.float32) / np.float32(255.0)).mean(0)  # the old whole-image expression
    assert m.dtype == np.float32 and np.array_equal(m, ref)
    assert bm.mean_of_hits(img, np.zeros_like(hit)) is None


@pytest.mark.parametrize("seed,h,w,density", [(1, 400, 300, 0.7), (2, 257, 129, 0.2), (3, 1000, 50, 0.9)])
def test_mean_of_hits_is_bit_equal_to_the_whole_image_mean_on_larger_data(seed, h, w, density):
    img, hit = _random_case(np.random.default_rng(seed), h, w, density)
    ref = (img[hit].astype(np.float32) / np.float32(255.0)).mean(0)
    for strip in (7, 64, 100000):
        assert np.array_equal(bm.mean_of_hits(img, hit, strip_rows=strip), ref), strip


def test_quantize_unit_roundtrips_every_8bit_value_and_clamps():
    k = np.arange(256)
    assert np.array_equal(bm.quantize_unit(k.astype(np.float32) / np.float32(255.0)), k.astype(np.uint8))
    assert list(bm.quantize_unit([-0.5, 0.5, 1.0, 7.0])) == [0, 128, 255, 255]


@pytest.mark.parametrize("size,tile", [(64, 64), (64, 16), (100, 32), (4096, 2048), (5, 1000), (3000, 2048)])
def test_tile_grid_covers_every_texel_exactly_once(size, tile):
    cover = np.zeros((size, size), dtype=np.int32)
    for x0, y0, w, h in bm.tile_grid(size, tile):
        assert 0 < w <= min(tile, size) and 0 < h <= min(tile, size)
        cover[y0:y0 + h, x0:x0 + w] += 1
    assert (cover == 1).all()


def _brute_raster(tris, size):
    m = np.zeros((size, size), dtype=bool)
    for t in tris:
        for y in range(size):
            for x in range(size):
                px, py = x + 0.5, y + 0.5
                (ax, ay), (bx, by), (cx, cy) = t
                d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-12:
                    continue
                l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
                l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
                if l1 >= -1e-9 and l2 >= -1e-9 and 1 - l1 - l2 >= -1e-9:
                    m[y, x] = True
    return m


def test_raster_bands_equal_one_band_and_brute_force():
    rng = np.random.default_rng(7)
    size = 24
    tris = rng.random((6, 3, 2)) * size
    ref = _brute_raster(tris, size)
    for band in (1, 3, 7, 1000):
        m = np.zeros((size, size), dtype=bool)
        bm.raster_triangles(m, tris, band=band)
        assert np.array_equal(m, ref), band


def test_raster_triangles_flags_shared_edge_vs_overlap():
    # Two adjacent triangles sharing diagonal (0,0)-(16,16): 0 overlap texels; bit 0 == raster_triangles.
    adj = np.array([[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0]],
                    [[0.0, 0.0], [16.0, 16.0], [0.0, 16.0]]], dtype=np.float64)
    flags = np.zeros((16, 16), dtype=np.uint8)
    ref = np.zeros((16, 16), dtype=bool)
    bm.raster_triangles_flags(flags, adj, band=5)
    bm.raster_triangles(ref, adj, band=5)
    assert np.array_equal((flags & 1) != 0, ref)
    assert int(((flags & 4) != 0).sum()) == 0
    flags &= 1
    assert np.array_equal(flags.view(bool), ref)

    # Two stacked identical triangles: all strict-interior texels flagged as overlap.
    ov = np.array([[[2.0, 2.0], [14.0, 2.0], [2.0, 14.0]],
                   [[2.0, 2.0], [14.0, 2.0], [2.0, 14.0]]], dtype=np.float64)
    flags2 = np.zeros((16, 16), dtype=np.uint8)
    bm.raster_triangles_flags(flags2, ov, band=4)
    assert int(((flags2 & 4) != 0).sum()) > 50


def test_tile_active_tris_catches_subpixel_sliver():
    # Thin sliver strictly inside tile (256, 256) between pixel centres y=260.1 and y=260.2
    sliver = np.array([[260.1, 265.9, 260.1, 260.2]], dtype=np.float64)
    assert bm.tile_active_tris(sliver, 256, 256, 256, 256)
    assert not bm.tile_active_tris(sliver, 0, 0, 256, 256)
    assert not bm.tile_active_tris(np.empty((0, 4)), 0, 0, 256, 256)


def test_tga_stream_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, size=(7, 5, 3), dtype=np.uint8)
    p = tmp_path / "x.tga"
    bm.write_tga_rgb(str(p), a, strip_rows=2)
    d = p.read_bytes()
    assert d[2] == 2 and int.from_bytes(d[12:14], "little") == 5 and int.from_bytes(d[14:16], "little") == 7
    assert d[16] == 24 and d[17] == 0  # 24 bit, bottom-left origin
    body = np.frombuffer(d[18:], dtype=np.uint8).reshape(7, 5, 3)
    assert np.array_equal(body[:, :, ::-1], a)


# ------------------------------------------------------------------ predictor and the size policy
def test_predictor_is_monotone_and_tile_bounded():
    f = bm.predict_peak_gb
    assert f(1024, 100_000) < f(2048, 100_000) < f(4096, 100_000) < f(8192, 100_000)
    # the Cycles term is set by the tile, not by the size: a 4x bigger texture costs only the cheap array terms
    grow = f(8192, 100_000) - f(2048, 100_000)
    assert grow < 0.6, grow
    assert f(8192, 100_000, tile=1024) < f(8192, 100_000, tile=4096)
    assert f(2048, 2_000_000) > f(2048, 100_000)


def test_heavy_message_only_above_the_threshold():
    assert bm.heavy_message(1024, 100_000) is None
    big = bm.heavy_message(8192, 5_000_000, tile=4096)
    assert big is not None and big.startswith("heavy: expect about ") and big.rstrip().count("\n") == 0


def test_timeout_scales_with_work():
    assert bake.timeout_for(64, 4, 3) == bake.TIMEOUT_S
    assert bake.timeout_for(8192, 16, 3) > bake.timeout_for(4096, 16, 3) > bake.timeout_for(2048, 16, 3) >= bake.TIMEOUT_S


# peak RSS of the whole Blender process, MB, measured in FYM-B2m on this machine (Blender 5.3, tile 2048, 16 spp,
# maps basecolor+normal+ao): (size, high triangles, measured). The predictor must never promise less than was seen.
MEASURED = [(1024, 108936, 815), (2048, 108936, 1452), (4096, 108936, 1633), (8192, 108936, 1909), (16384, 108936, 4779),
            (1024, 1002528, 1500), (2048, 1002528, 2153), (4096, 1002528, 2503), (8192, 1002528, 2720)]


@pytest.mark.parametrize("size,faces,mb", MEASURED)
def test_predictor_never_under_the_measured_peak_and_is_not_wild(size, faces, mb):
    pred = bm.predict_peak_gb(size, faces) * 1000.0
    assert mb <= pred <= 1.6 * mb + 100, (size, faces, mb, pred)


def test_the_old_untiled_peak_would_have_been_flagged_heavy():
    # old whole-image Cycles call: ~225 B / texel (measured 4.2 GB at 4096, 4.5 GB with a 1M-triangle high); at 8192 the
    # model without tiling (tile = size) predicts above the heavy line, with the default tile it does not
    assert bm.predict_peak_gb(8192, 108936, tile=8192) > bm.HEAVY_GB
    assert bm.predict_peak_gb(8192, 108936) < bm.HEAVY_GB
