"""FYM-FS10 brep_patches: patches bounded by feature curves, drawn at every level.

Ground truth is built WITHOUT the family code (patch_bench/gt_shapes.py, numpy only). Checks: patch types and
parameters within 2 %, curve types, watertight ladders within budget, edge loops on the curves, and three mutants
(curve samples not shared between neighbours, patch type forced to plane, level ignored) that the checks must catch."""
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patch_bench"))

import gt_shapes as G  # noqa: E402
from terms import Region  # noqa: E402
from terms import patches as PT  # noqa: E402

LADDER = (100, 400, 1600)


@functools.lru_cache(maxsize=None)
def _shape(name):
    return G.SHAPES[name]()


@functools.lru_cache(maxsize=None)
def _desc(name, force=None):
    V, F, _ = _shape(name)
    return PT.describe_mesh(V, F, force_type=force)


def _match_params(gt: dict, p: dict, diag: float) -> bool:
    """One GT patch vs one found patch: same type and parameters within 2 %."""
    if gt["type"] != p["type"]:
        return False
    q = p["params"]
    if gt["type"] == "plane":
        n = np.asarray(q["n"])
        s = 1.0 if n @ gt["n"] > 0 else -1.0
        return float(s * n @ gt["n"]) >= 0.9998 and abs(s * q["d"] - gt["d"]) <= 0.02 * diag
    if gt["type"] == "cylinder":
        a = np.asarray(q["a"])
        dv = np.asarray(q["c"]) - np.asarray(gt["axis_point"])
        off = np.linalg.norm(dv - (dv @ a) * a)
        return abs(abs(a @ gt["a"]) - 1) <= 2e-4 and abs(q["r"] - gt["r"]) <= 0.02 * gt["r"] and off <= 0.02 * gt["r"]
    if gt["type"] == "cone":
        a = np.asarray(q["a"])
        return (float(a @ gt["a"]) >= 0.9998 and abs(q["al"] - gt["al"]) <= 0.02 * gt["al"]
                and np.linalg.norm(np.asarray(q["c"]) - gt["apex"]) <= 0.02 * diag)
    return False


def gt_ok(desc: dict, gt: dict) -> tuple[bool, str]:
    """Every GT patch found once with its parameters (2 %), no extra patch, curve type counts equal."""
    diag = desc["input"]["diag"]
    found = list(desc["patches"])
    if len(found) != len(gt["patches"]):
        return False, f"{len(found)} patches, expected {len(gt['patches'])}"
    used = set()
    for g in gt["patches"]:
        hit = [i for i, p in enumerate(found) if i not in used and _match_params(g, p, diag)]
        if not hit:
            return False, f"no match for {g}"
        used.add(hit[0])
    ct = desc["summary"]["curves_by_type"]
    for k, v in gt["curves"].items():
        if ct.get(k, 0) != v:
            return False, f"curves {k}: {ct.get(k, 0)} != {v}"
    return True, "ok"


def ladder_ok(desc: dict, ems: list[dict]) -> tuple[bool, str]:
    prev = 0
    for b, em in zip(LADDER, ems):
        if not em.get("ok"):
            return False, f"level {b} failed"
        if em["triangles"] > b:
            return False, f"level {b}: {em['triangles']} triangles over budget"
        if em["triangles"] <= prev:
            return False, f"level {b}: not finer than the level before"
        wt = PT.watertight(em["V"], em["faces"])
        if not wt["closed"]:
            return False, f"level {b}: not closed {wt}"
        prev = em["triangles"]
    return True, "ok"


def edges_follow_curves(em: dict) -> float:
    """Share of curve polyline segments that are mesh edges (1.0 = every curve is an edge path)."""
    E = set()
    for f in em["faces"]:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            E.add((min(a, b), max(a, b)))
    tot = hit = 0
    for ids in em["curve_vertex_ids"]:
        for a, b in zip(ids[:-1], ids[1:]):
            tot += 1
            hit += (min(a, b), max(a, b)) in E
    return hit / max(tot, 1)


@functools.lru_cache(maxsize=None)
def _ladder(name):
    d = _desc(name)
    return [PT.emit_level(d, b) for b in LADDER]


@pytest.mark.parametrize("name", sorted(G.SHAPES))
def test_gt_patch_types_parameters_and_curve_types(name):
    _, _, gt = _shape(name)
    d = _desc(name)
    ok, why = gt_ok(d, gt)
    assert ok, why
    assert d["summary"]["free_share"] < 1e-9


@pytest.mark.parametrize("name", sorted(G.SHAPES))
def test_gt_ladder_watertight_within_budget_and_edges_on_curves(name):
    d = _desc(name)
    ems = _ladder(name)
    ok, why = ladder_ok(d, ems)
    assert ok, why
    for em in ems:
        assert edges_follow_curves(em) == 1.0
    assert 2 * ems[-1]["n_quads"] / ems[-1]["triangles"] >= 0.8      # quad-dominant at the finest level


def test_mutant_curves_not_shared_cracks_are_caught():
    d = _desc("plate_boss")
    s = PT.spacing_for_budget(d, 400)
    good = PT.emit_at_spacing(d, s)
    bad = PT.emit_at_spacing(d, s, share_curves=False)
    assert PT.watertight(good["V"], good["faces"])["closed"] == 1
    assert PT.watertight(bad["V"], bad["faces"])["closed"] == 0


def test_mutant_patch_type_forced_to_plane_is_caught():
    _, _, gt = _shape("cone_on_cyl")
    ok, _ = gt_ok(_desc("cone_on_cyl", "plane"), gt)
    assert not ok


def test_mutant_level_ignored_is_caught():
    d = _desc("box_fillet")
    ems = [PT.emit_level(d, b, ignore_level=True) for b in LADDER]
    ok, _ = ladder_ok(d, ems)
    assert not ok


def test_open_crease_inside_a_patch_is_an_open_curve():
    """A fading crease: a box whose top is folded along a ridge that fades out (dihedral decays to 0 inside the
    face). The ridge becomes ONE open curve inside the top patch, ending on the face."""
    n = 40
    xs = np.linspace(0, 2, n + 1)
    ys = np.linspace(-1, 1, n + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    k = 0.25 * np.clip(1 - X / 1.4, 0, 1) ** 2        # fold amplitude fades to 0 at x = 1.4
    Z = 1.0 - k * np.abs(Y)
    top = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    V, F = [], []

    def grid(P, flip):
        i0 = len(V)
        V.extend(P)
        for i in range(n):
            for j in range(n):
                a = i0 + i * (n + 1) + j
                b, c, dd = a + 1, a + n + 1, a + n + 2
                F.extend([[a, c, dd], [a, dd, b]] if not flip else [[a, dd, c], [a, b, dd]])
    grid(top, False)
    bot = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    grid(bot, True)
    V = np.asarray(V)
    # side walls: stitch the borders of top and bottom (one strip each)
    def border(off):
        ids = [off + i * (n + 1) + 0 for i in range(n + 1)]                       # y = -1, x up
        ids += [off + n * (n + 1) + j for j in range(1, n + 1)]                    # x = 2, y up
        ids += [off + i * (n + 1) + n for i in range(n - 1, -1, -1)]               # y = 1, x down
        ids += [off + j for j in range(n - 1, 0, -1)]                             # x = 0, y down
        return ids
    bt, bb = border(0), border((n + 1) ** 2)
    m = len(bt)
    for i in range(m):
        a, b = bt[i], bt[(i + 1) % m]
        c, dd = bb[i], bb[(i + 1) % m]
        F.extend([[a, c, b], [b, c, dd]])
    F = np.asarray(F, np.int64)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    if vol < 0:
        F = F[:, [0, 2, 1]]
    assert PT.watertight(V, F.tolist())["closed"] == 1
    d = PT.describe_mesh(V, F)
    cre = [c for c in d["curves"] if c["open_crease"]]
    assert len(cre) == 1, d["summary"]
    em = PT.emit_level(d, 800)
    assert em["ok"] and PT.watertight(em["V"], em["faces"])["closed"] == 1
    assert edges_follow_curves(em) == 1.0


def test_family_contract_opt_in_and_deterministic():
    V, F, _ = _shape("plate_boss")
    fam = PT.BrepPatches()
    os.environ.pop("FYMESHER_PATCHES", None)
    assert fam.propose(Region(V, F)) == []
    cands = fam.propose(Region(V, F, hints={"patches": True}))
    assert len(cands) == 1
    from terms import Level
    em = fam.emit(cands[0].params, Level.for_budget(400, Region(V, F).area, Region(V, F).diag))
    assert len(em.F) and em.loops and em.strokes
    assert "brep" in fam.describe(cands[0].params) and fam.complexity(cands[0].params) > 0
    a = json.dumps(PT.describe_mesh(V, F), sort_keys=True)
    b = json.dumps(PT.describe_mesh(V, F), sort_keys=True)
    assert a == b


def _find_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        return explicit
    try:
        from fymesher_mcp import tools as _mcp_tools
        return _mcp_tools._bin()
    except (FileNotFoundError, ImportError):
        return ""


def test_guides_json_is_accepted_by_the_cli(tmp_path):
    cli = _find_bin()
    if not cli:
        pytest.skip("fymesher CLI not built")
    assert Path(cli).exists(), f"FYMESHER_BIN={cli} missing"
    d = _desc("cone_on_cyl")
    em = PT.emit_level(d, 400)
    g = tmp_path / "g.json"
    g.write_text(json.dumps(PT.guides_from(d, em, "cone_on_cyl")))
    r = subprocess.run([cli, "validate-guides", str(g)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    # FYM-STR8P (STR5c section 1: any guides.json the CLI parses passed): the file describes THIS fixture — one loop
    # per closed curve, one stroke per open curve, and every point on its own curve. Probe 2026-12-27: the emitted
    # points sit at most 0.0052 from the analytic curve (the samples' chord spacing), so the review's 1e-3 was replaced
    # by 0.01; a +0.05-offset guides file (which validate-guides accepts) fails this.
    doc = json.loads(g.read_text())
    closed = [c for c in d["curves"] if c["closed"]]
    assert len(doc["loops"]) == len(closed) and len(doc["strokes"]) == len(d["curves"]) - len(closed), \
        (len(doc["loops"]), len(doc["strokes"]), len(closed))
    corners = np.asarray(d["corners"], float).reshape(-1, 3)
    for lp in doc["loops"] + doc["strokes"]:
        c = next(cc for cc in d["curves"] if cc["id"] == int(lp["id"].split("_")[0][len("curve"):]))
        t = np.linspace(0.0, 1.0, 400, endpoint=not c["closed"])
        X = PT.curve_point(c, t, corners)
        pts = np.asarray(lp["points"], float)
        err = np.linalg.norm(pts[:, None, :] - X[None, :, :], axis=-1).min(axis=1)
        assert err.max() <= 0.01, (lp["id"], f"guides point {err.max():.4f} from its curve (allowed 0.01)")
