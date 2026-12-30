"""FYM-FS2 tests for scripts/structure_uv (repo-root pytest collects them; numpy + scipy + trimesh only, no Blender)."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = str(HERE.parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from structure_uv import charts as CH  # noqa: E402
from structure_uv import uv_metrics as MT  # noqa: E402
from structure_uv import pipeline as PL  # noqa: E402
from structure_uv import terms as TM  # noqa: E402

trimesh = pytest.importorskip("trimesh")


def _box_term(k=0, c=(0, 0, 0), half=(1.0, 0.5, 0.25), R=np.eye(3), op="add"):
    R = np.asarray(R, float)
    return TM._term(k, op, "box", c, R[:, 0], R[:, 1], R[:, 2], {"half": list(half)})


def _cyl_term(k=0, r=0.5, z0=-1.0, z1=1.0):
    return TM._term(k, "add", "cylinder", [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], {"r": r, "z0": z0, "z1": z1})


def _mesh(m):
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


# ---------------------------------------------------------------- the metric, unit-tested on a cube and a cylinder

def test_metric_cube_six_squares():
    V, F = _mesh(trimesh.creation.box(extents=(1, 1, 1)))
    Fn, _ = CH.face_normals(V, F)
    uv = np.zeros((len(F), 3, 2))
    # each face projected on its plane, the 6 faces side by side (scale 1/6 so all fit in [0,1])
    ax = np.argmax(np.abs(Fn), 1)
    lab = ax * 2 + (Fn[np.arange(len(F)), ax] > 0)
    for f in range(len(F)):
        i, j = [(1, 2), (2, 0), (0, 1)][ax[f]]
        P = V[F[f]]
        u, v = P[:, i] + 0.5, P[:, j] + 0.5
        if Fn[f, ax[f]] < 0:
            u = 1 - u
        uv[f] = np.stack([(u + lab[f]) / 6.0 * 0.98 + 0.001, v / 6.0 * 0.98], 1)
    m = MT.uv_metrics(V, F, uv)
    assert m["islands"] == 6
    assert m["seam_len"] == pytest.approx(12.0)
    assert m["stretch_L2"] == pytest.approx(1.0, abs=1e-9)
    assert m["stretch_Linf"] == pytest.approx(1.0, abs=1e-9)
    assert m["flips"] == 0 and m["mirrored_islands"] == 0
    assert m["overlap_share"] == 0.0
    assert m["straight_share"] == pytest.approx(1.0)
    assert m["density_cv"] == pytest.approx(0.0, abs=1e-9)
    # one flipped triangle is a flip; stacking two faces undeclared is an overlap, declared it is not
    uv2 = uv.copy()
    # fold face 0 over the edge it shares with its square's other triangle: same island, opposite winding
    g = next(j for j in range(1, len(F)) if lab[j] == lab[0] and len(set(F[0]) & set(F[j])) == 2)
    a, b = [int(x) for x in set(F[0]) & set(F[g])]
    ia, ib = list(F[0]).index(a), list(F[0]).index(b)
    ic = 3 - ia - ib
    A, B, C = uv2[0, ia], uv2[0, ib], uv2[0, ic]
    d = (B - A) / np.linalg.norm(B - A)
    P = A + d * ((C - A) @ d)
    uv2[0, ic] = 2 * P - C
    assert MT.uv_metrics(V, F, uv2)["flips"] >= 1
    uv3 = uv.copy()
    uv3[lab == 1] = uv[lab == 0][: (lab == 1).sum()]
    assert MT.uv_metrics(V, F, uv3)["overlap_share"] > 0.1
    copy = (lab == 1).astype(int)
    key = np.where(lab <= 1, 0, lab)
    assert MT.uv_metrics(V, F, uv3, stack_key=key, copy_idx=copy)["overlap_share"] == 0.0


def test_metric_cylinder_strip_and_stretch():
    V, F = _mesh(trimesh.creation.cylinder(radius=0.5, height=2.0, sections=32))
    t = _cyl_term()
    res = PL.unwrap(V, F, [t], np.ones(len(F)), residual_backend="planar")
    m = MT.uv_metrics(V, F, res["uv0"], res["stack_key"], res["copy_idx"])
    assert m["islands"] == 3  # strip + two caps
    assert m["stretch_L2"] == pytest.approx(1.0, abs=1e-6)
    assert max(m["island_L2"]) == pytest.approx(1.0, abs=1e-6)
    assert m["flips"] == 0 and m["overlap_share"] == 0.0 and m["mirrored_islands"] == 0
    # the strip is one seam long: seam = 2 cap rims + one vertical line
    assert m["seam_len"] == pytest.approx(2 * 32 * 2 * 0.5 * math.sin(math.pi / 32) + 2.0, rel=1e-6)
    # an 8-gon prism: the unrolled facets are exact (an arc-length map would stretch each facet by 2.6 %)
    V8, F8 = _mesh(trimesh.creation.cylinder(radius=0.5, height=2.0, sections=8))
    r8 = PL.unwrap(V8, F8, [_cyl_term()], np.ones(len(F8)), residual_backend="planar")
    m8 = MT.uv_metrics(V8, F8, r8["uv0"], r8["stack_key"], r8["copy_idx"])
    assert m8["stretch_Linf"] == pytest.approx(1.0, abs=1e-6) and m8["islands"] == 3
    # an anisotropic squash shows up in the stretch
    uv = res["uv0"].copy()
    uv[..., 0] *= 2.0
    assert MT.uv_metrics(V, F, uv)["stretch_Linf"] > 1.3


# ---------------------------------------------------------------- the unwrap rules

def test_box_is_one_cross_isometric():
    V, F = _mesh(trimesh.creation.box(extents=(2, 1, 0.5)))
    res = PL.unwrap(V, F, [_box_term()], np.ones(len(F)), residual_backend="planar")
    m = MT.uv_metrics(V, F, res["uv0"], res["stack_key"], res["copy_idx"])
    assert res["structured"].all()
    assert m["islands"] == 1 and m["stretch_L2"] == pytest.approx(1.0, abs=1e-9)
    assert m["flips"] == 0 and m["overlap_share"] == 0.0 and m["out_of_unit"] == 0.0
    assert m["straight_share"] == pytest.approx(1.0)
    # the cross: 7 cut edges of a 2 x 1 x 0.5 box = 2+2 (x) + 1+1 (y)... measured: 12 edges total length 14, 5 uncut
    assert m["seam_len"] < 14.0


def test_weld_joins_float_mismatch_keeps_real_seams():
    from structure_uv import layout as LY
    # two triangles sharing edge (1,2); corner of vertex 2 differs by 1e-6 in the second face (float mismatch)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [1, 1], [0, 1 + 1e-6]]], float)
    key = np.zeros(2, int)
    assert LY.islands(F, uv, key).max() == 1          # unwelded: cut at the mismatch
    w = LY.weld_corners(F, uv, key)
    assert LY.islands(F, w, key, tol=1e-12).max() == 0  # welded: exactly continuous
    assert np.allclose(w, uv, atol=1e-6)
    # a real seam (corners 0.5 apart) stays cut
    uv2 = uv.copy()
    uv2[1, 2] = [0, 1.5]
    assert LY.islands(F, LY.weld_corners(F, uv2, key), key).max() == 1
    # different keys never weld
    uv3 = LY.weld_corners(F, uv, np.array([0, 1]))
    assert np.array_equal(uv3, uv)


def test_uv1_keeps_uv0_seams_on_noisy_mesh():
    # vertex noise far below the classification tolerance gives per-patch fits with float mismatches at shared
    # corners; UV1 must cut nowhere UV0 does not
    rng = np.random.default_rng(3)
    V, F = _mesh(trimesh.creation.box(extents=(2, 1, 0.5)).subdivide().subdivide())
    V = V + rng.normal(scale=1e-5, size=V.shape)
    res = PL.unwrap(V, F, [_box_term()], np.ones(len(F)), residual_backend="planar")
    m0 = MT.uv_metrics(V, F, res["uv0"], res["stack_key"], res["copy_idx"])
    m1 = MT.uv_metrics(V, F, res["uv1"])
    assert m1["islands"] == m0["islands"]
    assert m1["seam_len"] == pytest.approx(m0["seam_len"], rel=1e-6)


def test_cylinder_seam_on_least_visible_side():
    V, F = _mesh(trimesh.creation.cylinder(radius=0.5, height=2.0, sections=32))
    C = V[F].mean(1)
    ang = np.arctan2(C[:, 1], C[:, 0])
    vis = np.where(np.cos(ang - 2.0) > 0.9, 0.0, 1.0)  # hidden around angle 2.0 rad
    t = _cyl_term()
    res = PL.unwrap(V, F, [t], vis, residual_backend="planar")
    seam = res["report"]["terms"][0]["seams"]["side"]
    assert abs((seam - 2.0 + math.pi) % (2 * math.pi) - math.pi) < 0.25


def test_instances_stack_and_unique_switch():
    a = trimesh.creation.box(extents=(1.0, 0.4, 0.2))
    b = a.copy()
    Rz = trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1])
    b.apply_transform(Rz)
    b.apply_translation([3, 0, 0])
    m = trimesh.util.concatenate([a, b])
    V, F = _mesh(m)
    V, F = PL.load_mesh_arrays(V, F)
    t0 = _box_term(0, half=(0.5, 0.2, 0.1))
    t1 = _box_term(1, c=(3, 0, 0), half=(0.5, 0.2, 0.1), R=Rz[:3, :3])
    res = PL.unwrap(V, F, [t0, t1], np.ones(len(F)), residual_backend="planar")
    assert res["groups"] == [[0, 1]]
    m0 = MT.uv_metrics(V, F, res["uv0"], res["stack_key"], res["copy_idx"])
    assert m0["overlap_share"] == 0.0 and m0["flips"] == 0
    # stacked: the two boxes' UV0 coincide
    f0 = res["owner"] == 0
    f1 = res["owner"] == 1
    assert np.allclose(np.sort(res["uv0"][f0].reshape(-1, 2), axis=0), np.sort(res["uv0"][f1].reshape(-1, 2), axis=0), atol=1e-9)
    # UV1 never stacks
    m1 = MT.uv_metrics(V, F, res["uv1"])
    assert m1["overlap_share"] == 0.0 and m1["islands"] == 2
    ru = PL.unwrap(V, F, [_box_term(0, half=(0.5, 0.2, 0.1)), _box_term(1, c=(3, 0, 0), half=(0.5, 0.2, 0.1), R=Rz[:3, :3])],
                   np.ones(len(F)), unique=True, residual_backend="planar")
    assert ru["groups"] == [[0], [1]]
    assert MT.uv_metrics(V, F, ru["uv0"])["overlap_share"] == 0.0


def test_mirrored_extrusion_is_a_declared_instance():
    L = [[0, 0], [1, 0], [1, 0.2], [0.3, 0.2], [0.3, 0.6], [0, 0.6]]  # chiral L (arms differ)
    t0 = TM._term(0, "add", "extrude", [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], {"loops": [L], "z0": 0, "z1": 0.3, "taper": [1, 1]})
    Lm = TM.ccw(np.array([[-x, y] for x, y in L])).tolist()
    t1 = TM._term(1, "add", "extrude", [5, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], {"loops": [Lm], "z0": 0, "z1": 0.3, "taper": [1, 1]})
    g = TM.group_instances([t0, t1])
    assert g == [[0, 1]] and t1["mirrored"] is True and not t0["mirrored"]


def test_residual_faces_get_the_placeholder_band():
    box = trimesh.creation.box(extents=(1, 1, 1))
    ico = trimesh.creation.icosphere(1, radius=0.3)
    ico.apply_translation([3, 0, 0])
    V, F = _mesh(trimesh.util.concatenate([box, ico]))
    res = PL.unwrap(V, F, [_box_term(half=(0.5, 0.5, 0.5))], np.ones(len(F)), residual_backend="planar")
    assert res["report"]["residual_faces"] == len(ico.faces)
    top = res["report"]["uv0"]["residual_band_top_v"]
    res_uv = res["uv0"][~res["structured"]]
    str_uv = res["uv0"][res["structured"]]
    assert res_uv[..., 1].max() <= top + 1e-9 < str_uv[..., 1].min() + 1e-9
    m = MT.uv_metrics(V, F, res["uv0"], res["stack_key"], res["copy_idx"])
    assert m["overlap_share"] == 0.0


def test_truth_and_spike_readers():
    tt = {"o": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0], "w": [0, 0, 1], "op": "sub", "type": "cylinder", "p": {"r": 0.1, "z0": -1, "z1": 1}}
    t = TM.from_truth_term(0, tt)
    assert t["type"] == "cylinder" and t["op"] == "sub" and t["p"]["r"] == 0.1
    s = TM.from_spike_spec(0, "add", {"type": "cyl", "c": [0, 0, 0], "axis": [0, 0, 2], "r": 0.5, "h0": -1, "h1": 1})
    assert s["type"] == "cylinder" and np.allclose(s["w"], [0, 0, 1])
    terms, info = TM.terms_from_bundle({"accepted_terms": [{"op": "add", "spec": {"type": "box", "c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [1, 1, 1]}}]})
    assert info["source"] == "structure_arm:single" and terms[0]["type"] == "box"


# ---------------------------------------------------------------- the command

def _write_case(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    m = trimesh.creation.box(extents=(2, 1, 0.5))
    m.export(d / "mesh.obj")
    prog = {"accepted_terms": [{"op": "add", "spec": {"type": "box", "c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [1, 0.5, 0.25]}}]}
    (d / "analysis.json").write_text(json.dumps(prog))


def _run(args):
    return subprocess.run([sys.executable, str(HERE / "unwrap.py")] + args, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env={"PATH": "/usr/bin:/bin", "FYMESHER_BIN": "/nonexistent"})


def test_cli_writes_glb_with_two_uv_sets_and_report(tmp_path):
    _write_case(tmp_path / "in")
    r = _run(["--in", str(tmp_path / "in"), "--out", str(tmp_path / "o" / "m_uv.glb"), "--residual", "planar"])
    assert r.returncode == 0, r.stderr
    g = PL.read_glb_uv(tmp_path / "o" / "m_uv.glb")
    assert g["T0"].shape == g["T1"].shape and len(g["I"]) == 36
    assert g["T0"].min() >= 0 and g["T0"].max() <= 1 and g["T1"].min() >= 0 and g["T1"].max() <= 1
    rep = json.loads((tmp_path / "o" / "uv_report.json").read_text())
    c = rep["charts"][0]
    assert {"term", "class", "area3d", "stretch_L2", "instance_group"} <= set(c)
    assert c["class"] == "box:cross" and c["stretch_L2"] == pytest.approx(1.0, abs=1e-9)


def test_cli_deterministic(tmp_path):
    _write_case(tmp_path / "in")
    hs = []
    for k in range(2):
        out = tmp_path / f"o{k}" / "m.glb"
        assert _run(["--in", str(tmp_path / "in"), "--out", str(out), "--residual", "planar"]).returncode == 0
        hs.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert hs[0] == hs[1]


def test_cli_bad_input_exit_2(tmp_path):
    assert _run(["--in", str(tmp_path / "missing"), "--out", str(tmp_path / "x.glb")]).returncode == 2
    (tmp_path / "empty").mkdir()
    assert _run(["--in", str(tmp_path / "empty"), "--out", str(tmp_path / "x.glb")]).returncode == 2
    _write_case(tmp_path / "in")
    assert _run(["--in", str(tmp_path / "in"), "--out", str(tmp_path / "x.obj")]).returncode == 2
    assert _run(["--in", str(tmp_path / "in"), "--out", str(tmp_path / "x.glb"), "--texel-density", "0"]).returncode == 2
