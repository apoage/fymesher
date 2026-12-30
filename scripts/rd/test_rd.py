"""FYM-RD1 tests: the rate counters on known sizes and the lower convex hull (pure numpy, run in the repo gate).

The codec round trips (etcpak / texture2ddecoder / meshoptimizer / zstd) need the harness's own venv and are marked
`rddeps` (opt-in: `pytest -m rddeps scripts/rd` with that venv's python)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hull  # noqa: E402
import rate  # noqa: E402
import run_rd  # noqa: E402


# ------------------------------------------------------------------------------------------- map rate: known sizes
def test_mip_chain_square_and_odd():
    assert rate.mip_chain(8, 8) == [(8, 8), (4, 4), (2, 2), (1, 1)]
    assert rate.mip_chain(8, 2) == [(8, 2), (4, 1), (2, 1), (1, 1)]


def test_gpu_map_bytes_known_sizes():
    # 1024^2 BC7: 256^2 blocks x 16 B = 1 MiB at level 0; the mip chain adds 1/3 plus whole blocks for levels < 4 px
    assert rate.gpu_map_bytes(1024, 1024, "BC7", mips=False) == 1024 * 1024
    assert rate.gpu_map_bytes(1024, 1024, "BC7") == 1048576 + 262144 + 65536 + 16384 + 4096 + 1024 + 256 + 64 + 16 * 3
    assert rate.gpu_map_bytes(1024, 1024, "BC5") == rate.gpu_map_bytes(1024, 1024, "BC7")
    # BC4: 8 B per block = 4 bit per texel
    assert rate.gpu_map_bytes(512, 512, "BC4", mips=False) == 512 * 512 // 2
    assert rate.gpu_map_bytes(512, 512, "BC4") == (131072 + 32768 + 8192 + 2048 + 512 + 128 + 32 + 8 * 3)
    # non-square, non-multiple-of-4 sides round up to whole blocks
    assert rate.gpu_map_bytes(8, 4, "BC5", mips=False) == 2 * 16
    assert rate.gpu_map_bytes(6, 6, "BC1", mips=False) == 4 * 8
    # ~4/3 for a large square texture
    assert abs(rate.gpu_map_bytes(2048, 2048, "BC7") / (2048 * 2048) - 4 / 3) < 1e-3


def test_role_formats_are_the_stated_ones():
    assert rate.ROLE_FORMAT == {"basecolor": "BC7", "normal": "BC5", "metalrough": "BC7", "occlusion": "BC4",
                                "emissive": "BC7", "height": "BC4"}


# ------------------------------------------------------------------------------------------ mesh rate: known sizes
def _quad(uv_seam: bool) -> dict:
    # two triangles sharing the edge (1, 2); the shared corners are duplicated (4 -> 6 vertices)
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    UV = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [0, 1], [1, 1]], float)
    if uv_seam:
        UV[3] = [0.5, 0.0]
    N = np.tile([0.0, 0.0, 1.0], (6, 1))
    return {"P": P, "N": N, "UV": UV, "C": None, "F": np.array([[0, 1, 2], [3, 5, 4]])}


def test_quantise_strides():
    m = _quad(False)
    assert rate.quantise(m)[1] == 16  # pos 8 + normal 4 + uv 4
    assert rate.quantise(m, uv=False)[1] == 12
    m["C"] = np.ones((6, 4))
    assert rate.quantise(m, uv=False, color=True)[1] == 16


def test_weld_merges_equal_records_and_keeps_seams():
    vb, F, stride = rate.weld_quantised(_quad(False))
    assert len(vb) == 4 and F.shape == (2, 3) and stride == 16
    vb2, F2, _ = rate.weld_quantised(_quad(True))
    assert len(vb2) == 5  # the UV seam keeps one corner split
    # the welded triangles still describe the same positions
    m = _quad(False)
    assert np.array_equal(np.sort(F.ravel()), np.sort(np.array([0, 1, 2, 1, 3, 2])))
    assert rate.gpu_mesh_bytes(len(vb), len(F), stride) == 4 * 16 + 2 * 3 * 2
    assert m["P"].shape == (6, 3)


def test_gpu_mesh_bytes_index_width():
    assert rate.gpu_mesh_bytes(100, 50, 16) == 1600 + 300
    assert rate.gpu_mesh_bytes(65536, 10, 12) == 65536 * 12 + 60
    assert rate.gpu_mesh_bytes(65537, 10, 12) == 65537 * 12 + 120


# ------------------------------------------------------------------------------------------------------ hull
def test_lower_hull_drops_points_above_and_dominated():
    pts = [(1, 10), (2, 5), (3, 4.9), (4, 1), (5, 1), (2, 7)]
    assert hull.lower_hull(pts) == [0, 1, 3]
    assert hull.pareto_front(pts) == [0, 1, 2, 3]


def test_lower_hull_ties_and_single():
    assert hull.lower_hull([(1, 3)]) == [0]
    assert hull.lower_hull([(1, 3), (1, 2), (2, 1)]) == [1, 2]
    # collinear middle point is not a hull vertex
    assert hull.lower_hull([(0, 2), (1, 1), (2, 0)]) == [0, 2]


def test_best_under_budget_and_empty_cell():
    rows = [{"r": 10, "d": 5}, {"r": 20, "d": 3}, {"r": 30, "d": 1}, {"r": 25, "d": 3}]
    pick = hull.best_under(rows, 26, lambda x: x["r"], lambda x: x["d"])
    assert pick == {"r": 20, "d": 3}
    assert hull.best_under(rows, 5, lambda x: x["r"], lambda x: x["d"]) is None


def test_ladder_is_the_preregistered_one():
    assert hull.ladder(64, 8192, 6) == [64, 169, 446, 1176, 3104, 8192]
    assert run_rd.LADDER_KIB == [64, 169, 446, 1176, 3104, 8192]


# ------------------------------------------------------------------------------------------------- driver helpers
def test_dilate_fills_from_hits_only():
    v = np.zeros((5, 5))
    m = np.zeros((5, 5), bool)
    v[2, 2], m[2, 2] = 4.0, True
    out = run_rd.dilate(v, m, 1)
    assert out[1, 1] == 4.0 and out[2, 3] == 4.0 and out[0, 0] == 0.0
    assert run_rd.dilate(v, m, 2)[0, 0] == 4.0


def test_material_roles_packed_orm_counts_once():
    js = {"textures": [{"source": 0}, {"source": 1}, {"source": 2}],
          "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                  "metallicRoughnessTexture": {"index": 1}},
                         "occlusionTexture": {"index": 1}, "normalTexture": {"index": 2}}]}
    assert run_rd.material_roles(js) == {0: "basecolor", 1: "metalrough", 2: "normal"}
    js["materials"][0]["pbrMetallicRoughness"].pop("metallicRoughnessTexture")
    assert run_rd.material_roles(js) == {0: "basecolor", 1: "occlusion", 2: "normal"}


# ------------------------------------------------------------------------------- codecs (own venv, opt-in)
@pytest.mark.rddeps
def test_bc_round_trip_quality_and_sizes():
    g = np.linspace(0, 255, 64)
    img = np.zeros((64, 64, 4), np.uint8)
    img[:, :, 0] = g[None, :]
    img[:, :, 1] = g[:, None]
    img[:, :, 2] = 128
    img[:, :, 3] = 255
    for fmt, nbytes in (("BC7", 16 * 16 * 16), ("BC4", 16 * 16 * 8)):
        enc, dec = rate.encode_decode(img, fmt)
        assert len(enc) == nbytes
        ch = 3 if fmt == "BC7" else 1
        err = dec[:, :, :ch].astype(float) - img[:, :, :ch].astype(float)
        assert 10 * np.log10(255 ** 2 / max(np.mean(err ** 2), 1e-9)) > 35
    n = np.zeros((64, 64, 4), np.uint8)
    n[:, :, 0], n[:, :, 1], n[:, :, 2], n[:, :, 3] = 128, 128, 255, 255
    enc, dec = rate.encode_decode(n, "BC5")
    assert len(enc) == 16 * 16 * 16 and abs(int(dec[0, 0, 2]) - 255) <= 2


@pytest.mark.rddeps
def test_mesh_rate_meshopt_round_trip():
    import meshoptimizer as mo

    m = _quad(True)
    r = rate.mesh_rate(m, draco=False)
    assert r["vertices"] == 5 and r["triangles"] == 2 and r["gpu_bytes"] == 5 * 16 + 12
    vb, F, stride = rate.weld_quantised(m)
    enc = mo.encode_vertex_buffer(vb, len(vb), stride)
    # the wrapper allocates vertex_count elements of `dtype`: one void record per vertex
    dec = np.asarray(mo.decode_vertex_buffer(len(vb), stride, enc, np.dtype((np.void, stride)))).view(np.uint8)
    dec = dec.reshape(len(vb), stride)
    assert np.array_equal(dec, vb)
