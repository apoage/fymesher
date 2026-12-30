"""FYM-INT309: the bench-score UV row, on meshes whose answers are known by construction."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import score  # noqa: E402

N = 64
QUAD_F = [[0, 1, 2], [0, 2, 3]]
QUAD_V = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]


def _uvs():
    import uv_score  # noqa: PLC0415  imported per test so that each one is red on its own without the module

    return uv_score


def _quad(uv_of_xy):
    V = np.array(QUAD_V, float)
    F = np.array(QUAD_F)
    UV = np.array([[uv_of_xy(*V[i, :2]) for i in f] for f in F], float)
    return V, F, UV


def _score(V, F, UV, **kw):
    return _uvs().score_arrays(V, F, UV, texture_size=N, margin_px=4, **kw)


# ------------------------------------------------------------------------------------------- the known answers

def test_identity_quad_is_perfect():
    r = _score(*_quad(lambda x, y: (x, y)))
    assert (r["uv_flipped"], r["uv_overlap_faces"], r["uv_overlap_texels"], r["uv_out_of_bounds"]) == (0, 0, 0, 0)
    assert (r["islands"], r["mirrored_islands"], r["faces"], r["degenerate_faces"]) == (1, 0, 2, 0)
    assert r["stretch_l2"] == pytest.approx(1.0) and r["stretch_linf"] == pytest.approx(1.0)
    assert r["angle_dist_mean"] == pytest.approx(0.0, abs=1e-9)
    assert r["packing"] == pytest.approx(1.0) and r["texels_used"] == pytest.approx(1.0)
    assert r["seam_len_rel"] == 0.0 and r["min_gap_px"] is None
    assert r["density_p5"] == pytest.approx(N * math.sqrt(2.0)) and r["density_spread"] == pytest.approx(1.0)


def test_mirrored_quad_is_one_flipped_island():
    r = _score(*_quad(lambda x, y: (1.0 - x, y)))
    assert (r["mirrored_islands"], r["uv_flipped"], r["islands"]) == (1, 2, 1)
    assert r["uv_overlap_faces"] == 0


def test_a_sliver_flip_below_any_tolerance_is_still_flipped():
    V, F, UV = _quad(lambda x, y: (x, y))
    UV[1] = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0 - 2.0**-40]]  # exact signed area < 0, about -1e-12
    assert _score(V, F, UV)["uv_flipped"] == 1


def test_two_quads_on_the_same_texels_overlap():
    V = np.array(QUAD_V + [[x + 3, y, z] for x, y, z in QUAD_V], float)
    F = np.array(QUAD_F + [[a + 4 for a in f] for f in QUAD_F])
    UV = np.array([[[V[i, 0] % 3 / 2, V[i, 1] / 2] for i in f] for f in F])
    r = _score(V, F, UV)
    assert (r["islands"], r["uv_overlap_faces"], r["uv_flipped"]) == (2, 4, 0)
    assert r["uv_overlap_texels"] == 32 * 32 - 32  # the shared square minus the centres on the quads' diagonal
    assert r["min_gap_px"] == 0.0


def test_quad_stretched_four_times():
    r = _score(*_quad(lambda x, y: (x, y / 4.0)))
    # one direction has 4 x fewer texels per unit than a filled tile: N / 4 per unit
    assert r["density_p5"] == pytest.approx(N / 4.0 * math.sqrt(2.0))
    assert r["angle_dist_mean"] == pytest.approx(4.0 + 0.25 - 2.0)  # s1 / s2 = 4
    assert r["stretch_linf"] == pytest.approx(2.0)  # Sander: UV scaled to the surface area, G = sqrt(4)
    assert r["stretch_l2"] == pytest.approx(math.sqrt((4.0 + 0.25) / 2.0))
    assert r["packing"] == pytest.approx(0.25) and r["texels_used"] == pytest.approx(0.25)


def _cube():
    V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]]  # outward
    F = np.array([t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])])
    return V, F, quads


def test_cube_with_six_islands_has_all_twelve_edges_cut():
    V, F, quads = _cube()
    UV = []
    for k in range(6):
        o = np.array([(k % 3) / 3.0, (k // 3) / 3.0])
        c = [o, o + [0.25, 0], o + [0.25, 0.25], o + [0, 0.25]]
        UV += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    r = _score(V, F, np.array(UV))
    assert (r["islands"], r["tiny_islands"], r["uv_flipped"], r["uv_overlap_faces"]) == (6, 6, 0, 0)
    assert r["seam_len_rel"] == pytest.approx(12.0 / math.sqrt(6.0))


def test_cube_unfolded_as_a_cross_has_seven_cut_edges():
    V, F, quads = _cube()
    # net cells (lower-left in quarter units) and the corner order of each face in the net
    bottom = {0: (0, 0), 2: (0, 1), 3: (1, 1), 1: (1, 0)}
    south = {0: (0, 0), 1: (1, 0), 5: (1, -1), 4: (0, -1)}
    north = {2: (0, 1), 3: (1, 1), 7: (1, 2), 6: (0, 2)}
    west = {0: (0, 0), 2: (0, 1), 6: (-1, 1), 4: (-1, 0)}
    east = {1: (1, 0), 3: (1, 1), 7: (2, 1), 5: (2, 0)}
    top = {5: (2, 0), 7: (2, 1), 6: (3, 1), 4: (3, 0)}
    nets = [bottom, top, south, east, north, west]
    UV = []
    for fi, f in enumerate(F):
        net = nets[fi // 2]
        UV.append([[(3 - net[int(i)][0]) / 4.0, (net[int(i)][1] + 1) / 4.0] for i in f])
    r = _score(V, F, np.array(UV))
    assert (r["islands"], r["uv_flipped"], r["uv_overlap_faces"], r["uv_out_of_bounds"]) == (1, 0, 0, 0)
    assert r["seam_len_rel"] == pytest.approx(7.0 / math.sqrt(6.0))


def test_gap_between_islands_in_texels_and_out_of_bounds():
    V = np.array(QUAD_V + [[x + 3, y, z] for x, y, z in QUAD_V], float)
    F = np.array(QUAD_F + [[a + 4 for a in f] for f in QUAD_F])
    UV = np.array([[[V[i, 0] % 3 / 4 + (0.5 if i >= 4 else 0.0), V[i, 1] / 4] for i in f] for f in F])
    r = _score(V, F, UV)
    assert r["min_gap_px"] == pytest.approx(16.0)  # columns 0..15 and 32..47 at 64 px
    assert r["uv_out_of_bounds"] == 0
    assert _score(V, F, UV + 0.5)["uv_out_of_bounds"] == 2


def test_zero_area_3d_faces_are_counted_and_left_out_of_stretch():
    V, F, UV = _quad(lambda x, y: (x, y))
    F = np.vstack([F, [0, 1, 1]])
    UV = np.concatenate([UV, [[[0, 0], [1, 0], [1, 0]]]])
    r = _score(V, F, UV)
    assert r["degenerate_faces"] == 1 and r["stretch_linf"] == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------- files

def _write_glb(path, V, F, UV, *, textured=False):
    """A minimal GLB, one primitive, vertices split per corner; `UV` is in the bottom-left convention."""
    pos = np.asarray(V, np.float32)[np.asarray(F)].reshape(-1, 3)
    uv = np.asarray(UV, np.float32).reshape(-1, 2).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    blob = pos.tobytes() + uv.tobytes()
    n = len(pos)
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
         "buffers": [{"byteLength": len(blob)}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
                         {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": uv.nbytes}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3",
                        "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
                       {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC2"}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}}]}]}
    if textured:
        g["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                           "normalTexture": {"index": 0}, "occlusionTexture": {"index": 0, "texCoord": 1}}]
        g["meshes"][0]["primitives"][0]["material"] = 0
    js = json.dumps(g).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob))
                     + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


def test_glb_row_keeps_the_front_face_convention(tmp_path):
    good = _write_glb(tmp_path / "good.glb", *_quad(lambda x, y: (x, y)))
    bad = _write_glb(tmp_path / "bad.glb", *_quad(lambda x, y: (1.0 - x, y)))
    uvs = _uvs()
    assert uvs.score_files(None, good, texture_size=N)["uv_flipped"] == 0
    assert uvs.score_files(None, bad, texture_size=N)["uv_flipped"] == 2


def test_orphaned_textures_counts_samplers_of_a_replaced_set(tmp_path):
    V, F, UV = _quad(lambda x, y: (x, y))
    inp = _write_glb(tmp_path / "in.glb", V, F, UV, textured=True)
    kept = _write_glb(tmp_path / "kept.glb", V, F, UV, textured=True)
    new = _write_glb(tmp_path / "new.glb", V, F, UV * 0.5, textured=True)
    uvs = _uvs()
    assert uvs.score_files(inp, kept, texture_size=N)["orphaned_textures"] == 0
    assert uvs.score_files(inp, new, texture_size=N)["orphaned_textures"] == 2  # occlusion samples set 1


# ------------------------------------------------------------------------------------------- the bench wiring

def _entry(tmp_path, arm, uv_of_xy=lambda x, y: (x, y), item="quad"):
    ref = _write_glb(tmp_path / f"{item}_in.glb", *_quad(lambda x, y: (x, y)))
    cand = _write_glb(tmp_path / f"{item}_{arm}.glb", *_quad(uv_of_xy))
    return {"set": "s", "item": item, "shape_id": item, "labels": "c", "truth": "input", "budget": 0, "arm": arm,
            "rc": 0, "status": "ok", "reference": str(ref), "candidate": str(cand), "wall_s": 1.0, "peak_kb": 10,
            "work_rel": ["outputs", item, arm, "b0"]}


def _row(tmp_path, arm, **kw):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return score.score_entry(_entry(tmp_path, arm, **kw), fymesher_bin="/nonexistent", out_root=out)


def test_uv_arm_entry_becomes_a_uv_row_in_the_csv(tmp_path):
    row = _row(tmp_path, "uv")
    assert row["status"] == "ok" and row["uv_flipped"] == 0 and row["packing"] == pytest.approx(1.0)
    assert (row["texture_size"], row["margin_px"], row["uv_set"]) == (1024, 4, 0)
    csv = score.write_csv(tmp_path / "out" / "s.csv", [row], out_root=tmp_path / "out")
    back = score.read_csv(csv)[1][0]
    assert back["islands"] == "1" and back["stretch_linf"] == "1.0"


def test_broken_uv_candidate_is_a_row_not_a_crash(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    entry = _entry(tmp_path, "uv")
    Path(entry["candidate"]).write_bytes(b"not a glb")
    row = score.score_entry(entry, fymesher_bin="/nonexistent", out_root=out)
    assert row["status"] == "score_error" and row["rc"] == 2 and row["uv_flipped"] is None


def test_per_item_rule_reads_a_uv_row_and_never_passes_it(tmp_path):
    base, cand = _row(tmp_path, "uv"), _row(tmp_path, "uv-wrap", uv_of_xy=lambda x, y: (1.0 - x, y))
    comp = score.best_comparator([base, cand], item="quad", budget=0, arms=("uv",))
    assert comp is not None and comp["arm"] == "best_C(uv)" and comp["packing"] == pytest.approx(1.0)
    passed, reasons = score.win(cand, comp)
    assert not passed
    assert any("uv_flipped 2" in r for r in reasons) and any("no UV win rule" in r for r in reasons)
    assert not any("mean_vis" in r for r in reasons)
    passed, reasons = score.win(base, comp)
    assert not passed and reasons == [score.UV_NO_RULE]


def test_class_verdict_reads_uv_rows_and_says_there_is_no_rule(tmp_path):
    rows = [_row(tmp_path, a) for a in ("uv", "uv-wrap")]
    v = score.class_verdict(rows, arm="uv-wrap", comparators=("uv",))
    assert v["verdict"] == "insufficient evidence" and v["shapes"] == 1
    assert score.UV_NO_RULE in v["reasons"]
    lines = score.class_summary_lines(rows, arms=["uv", "uv-wrap"])
    assert len(lines) == 1 and "uv-wrap vs uv" in lines[0]


def test_run_py_runs_a_uv_arm_once_per_item(tmp_path):
    import run  # noqa: PLC0415

    src = _write_glb(tmp_path / "data_in.glb", *_quad(lambda x, y: (x, y)))
    data = tmp_path / "data"
    data.mkdir()
    (data / "q.glb").write_bytes(src.read_bytes())
    (data / "manifest.json").write_text(json.dumps({"items": [{"id": "q", "mesh": "q.glb"}]}))
    fake = tmp_path / "fake_fymesher"
    fake.write_text(f"#!{sys.executable}\n"
                    "import shutil, sys\n"
                    "a = sys.argv[1:]\n"
                    "if a[0] == 'uv':\n"
                    "    shutil.copy(a[1], a[a.index('-o') + 1])\n"
                    "    open(a[a.index('-o') + 1] + '.args', 'w').write(' '.join(a))\n")
    fake.chmod(0o755)
    _, csv, rows = run.run_benchmark(data / "manifest.json", tmp_path / "out", arms=["uv", "uv-wrap"],
                                     budgets=[100, 500], fymesher_bin=str(fake))
    assert [(r["arm"], r["budget"], r["status"]) for r in rows] == [("uv", 0, "ok"), ("uv-wrap", 0, "ok")]
    args = sorted(p.read_text() for p in (tmp_path / "out").rglob("*.args"))
    assert sum("--wrap" in a for a in args) == 1 and all("--texture-size 1024 --margin-px 4" in a for a in args)
