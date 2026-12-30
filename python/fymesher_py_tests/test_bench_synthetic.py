"""FYM-L3 / FYM-L3r / FYM-L3s: synthetic benchmark generators with ground truth + the generator-artefact degrader
(scripts/bench/gen/).

The --quick set (2 shapes per class, clean + generated-like) is built twice (different job counts) into tmp dirs:
byte-identical files; every mesh loads in `fymesher info` with the manifest's triangle count and the same topology
counts as our own measurement. Ground truth is checked independently of the stored numbers: clean-mesh volume vs the
analytic shell volumes, the program volume vs a fresh Monte Carlo of the program SDF, every declared relation of EVERY
shape (no meshing needed) to 1e-6, every clean mesh closed 2-manifold. The degrader's log is checked against the change
measured on the output mesh (a 2 deg tilt is measured as 2 deg by rigid registration, a 3 % radius change as 3 %, the
double skin offset, the noise RMS, holes and fins).

FYM-L3r gates (review REV-FYM-L3 M1-M3):
  - strict distinct designs: design_id = join of the explicit design key (noise / rounding / hidden-extras variants
    share it) and the proportion clustering (equal canonical signature, all proportions within 10 %); every geometry
    class has >= 40 distinct designs, and the stored design_ids are exactly that partition;
  - defect labels = the measured topology (quick set: re-measured from the GLB; full set: the stored measurement).
FYM-L3s gates (review REV-FYM-L3r M1, M2, S2-S4), each RED on the v2 data (the FYM-L3r manifest):
  - class labels = design.classes_from_shares(the stored visible-surface shares) for every item; a fresh build
    measures the same shares; the area-based hand labels of the review (REVIEWER_LABELS) agree except for the listed
    disagreements;
  - the coverage property (ROUTER_v02 5.5 rules 2 and abstain): in every surface class >= 90 % of the in-class designs
    have >= 0.2 of their visible area of the class's surface type and no out-of-class design has >= 0.5 of it;
  - one solid, one label set and one design: a box and a 4-gon prism, a cylinder and an extruded circle; poses and
    scales; the 4:1:1 box built two ways; pure wall-thickness variants of a thin shell;
  - generated-like items: non-manifold edges only where the explicit op ran; >= 10k triangles (every ROUTER budget).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from fymesher_mcp import tools

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / "scripts" / "bench" / "gen"
MANIFEST = REPO / "scripts" / "bench" / "manifest" / "synthetic_v3.json"
sys.path.insert(0, str(GEN))

import build_set  # noqa: E402
import degrade as dg  # noqa: E402
import design  # noqa: E402
import topology  # noqa: E402
from geom import edge_use_counts, kabsch, read_glb, rotation_angle_deg, signed_volume  # noqa: E402
from program import construction_mesh, program_sdf, relation_residual, residual_max, term_sdf, \
    transform_relation, transform_term  # noqa: E402
import shapes  # noqa: E402
import surface  # noqa: E402

GEOMETRY_CLASSES = ("planar_hard", "extrusion", "revolution", "assembly", "organic", "thin_shell", "double_shell",
                    "mixed")

# The review's 100-row area-based label sample (REV-FYM-L3r rev/labels_sample.txt: 40 random shapes, seed 20261206,
# + the first shape of each of its 66 families), the REVIEWER'S column, not the rule's: the 45 listed rows verbatim,
# the 55 unlisted rows are those where the reviewer agreed with the v2 labels (copied from the v2 manifest). Seed for
# the fixture until labels written from renders by someone who has not seen the rule exist (review M1 fix).
REVIEWER_LABELS = {
    "angle_bracket_holes_00": ["assembly", "extrusion", "planar_hard"],
    "arc_profile_00": ["extrusion", "planar_hard"],
    "banded_rock_00": ["assembly", "mixed", "revolution"],  # agreed with v2
    "barrel_00": ["revolution"],  # agreed with v2
    "barrel_05": ["revolution"],  # agreed with v2
    "beam_00": ["extrusion", "planar_hard", "thin_shell"],  # agreed with v2
    "beam_05": ["extrusion", "planar_hard", "thin_shell"],  # agreed with v2
    "bent_tube_00": ["organic"],  # agreed with v2
    "blind_pocket_box_00": ["extrusion", "planar_hard"],
    "blob_box_00": ["assembly", "extrusion", "planar_hard"],
    "blob_box_04": ["assembly", "extrusion", "planar_hard"],
    "bolted_rock_00": ["assembly", "extrusion", "organic"],
    "bone_00": ["organic"],  # agreed with v2
    "bottle_00": ["revolution"],  # agreed with v2
    "bowl_00": ["revolution", "thin_shell"],  # agreed with v2
    "bowl_05": ["revolution", "thin_shell"],  # agreed with v2
    "bowl_07": ["revolution", "thin_shell"],  # agreed with v2
    "box_00": ["extrusion", "planar_hard"],
    "box_bosses_00": ["assembly", "extrusion", "planar_hard"],
    "bracket_00": ["extrusion", "planar_hard"],  # agreed with v2
    "bracket_02": ["extrusion", "planar_hard"],  # agreed with v2
    "branch_00": ["organic"],  # agreed with v2
    "branch_04": ["organic"],  # agreed with v2
    "capsule_00": ["revolution"],  # agreed with v2
    "cavity_block_00": ["extrusion", "planar_hard"],
    "chamfer_block_00": ["extrusion", "planar_hard"],  # agreed with v2
    "chamfer_block_01": ["extrusion", "planar_hard"],  # agreed with v2
    "chamfer_block_02": ["extrusion", "planar_hard"],  # agreed with v2
    "chamfer_block_04": ["extrusion", "planar_hard"],  # agreed with v2
    "cone_00": ["revolution"],  # agreed with v2
    "crate_00": ["assembly", "extrusion", "planar_hard"],
    "cup_00": ["revolution", "thin_shell"],  # agreed with v2
    "cup_02": ["revolution", "thin_shell"],  # agreed with v2
    "cup_05": ["revolution", "thin_shell"],  # agreed with v2
    "curved_panel_00": ["extrusion", "revolution", "thin_shell"],
    "cylinder_00": ["extrusion", "revolution"],
    "cylinder_03": ["extrusion", "revolution"],
    "double_shell_00": ["double_shell", "extrusion", "planar_hard"],
    "double_shell_03": ["double_shell", "extrusion", "planar_hard"],
    "double_shell_16": ["double_shell", "extrusion", "planar_hard"],  # agreed with v2
    "double_shell_22": ["double_shell", "extrusion", "planar_hard"],  # agreed with v2
    "double_shell_52": ["double_shell", "revolution"],  # agreed with v2
    "double_shell_60": ["double_shell", "organic"],  # agreed with v2
    "double_shell_84": ["double_shell", "organic"],  # agreed with v2
    "drafted_00": ["extrusion", "planar_hard"],  # agreed with v2
    "ellipsoid_blend_00": ["organic"],  # agreed with v2
    "fillet_block_00": ["oov_control"],  # agreed with v2
    "fillet_block_03": ["oov_control"],  # agreed with v2
    "flange_00": ["assembly", "extrusion", "planar_hard"],
    "flange_02": ["assembly", "extrusion", "planar_hard", "revolution"],
    "gear_00": ["extrusion", "planar_hard"],
    "lathe_00": ["revolution"],  # agreed with v2
    "lobed_00": ["organic"],  # agreed with v2
    "lobed_03": ["organic"],  # agreed with v2
    "lumpy_sphere_00": ["organic"],  # agreed with v2
    "mace_00": ["assembly", "extrusion", "mixed", "revolution"],
    "metaballs_00": ["organic"],  # agreed with v2
    "mushroom_00": ["assembly", "extrusion", "mixed"],
    "occluded_cyl_00": ["assembly", "extrusion", "planar_hard", "revolution"],
    "open_box_00": ["extrusion", "planar_hard", "thin_shell"],
    "open_box_05": ["extrusion", "planar_hard", "thin_shell"],
    "panel_00": ["extrusion", "planar_hard", "thin_shell"],
    "pebble_00": ["organic"],  # agreed with v2
    "pillar_rubble_00": ["assembly", "extrusion", "planar_hard", "revolution"],
    "pipe_00": ["revolution", "thin_shell"],  # agreed with v2
    "pipe_junction_00": ["assembly", "extrusion", "revolution"],
    "pipe_junction_03": ["assembly", "extrusion", "revolution"],
    "pipe_junction_04": ["assembly", "extrusion", "revolution"],
    "plate_holes_00": ["extrusion", "planar_hard"],
    "plate_holes_06": ["extrusion", "planar_hard", "revolution"],
    "plate_pockets_00": ["extrusion", "planar_hard"],
    "plate_pockets_03": ["extrusion", "planar_hard"],
    "potted_plant_00": ["assembly", "organic"],
    "potted_plant_01": ["assembly", "organic"],
    "prism_00": ["extrusion", "planar_hard"],  # agreed with v2
    "prism_03": ["extrusion", "planar_hard"],  # agreed with v2
    "prism_08": ["extrusion", "planar_hard"],  # agreed with v2
    "rod_through_00": ["assembly", "extrusion", "planar_hard"],
    "rod_through_06": ["assembly", "extrusion", "planar_hard"],
    "rod_through_13": ["assembly", "extrusion", "oov_control"],
    "sack_crate_00": ["assembly", "extrusion", "mixed"],
    "sphere_00": ["revolution"],  # agreed with v2
    "spool_00": ["revolution"],  # agreed with v2
    "stacked_boxes_00": ["assembly", "extrusion", "planar_hard"],
    "star_00": ["extrusion", "planar_hard"],  # agreed with v2
    "stepped_block_00": ["extrusion", "planar_hard"],  # agreed with v2
    "stone_00": ["organic"],  # agreed with v2
    "stone_05": ["organic"],  # agreed with v2
    "stone_plinth_00": ["assembly", "extrusion", "mixed"],
    "stump_00": ["assembly", "extrusion", "mixed"],
    "stump_01": ["assembly", "extrusion", "mixed"],
    "table_00": ["assembly", "extrusion", "planar_hard", "thin_shell"],
    "tapered_tube_00": ["organic"],  # agreed with v2
    "torus_00": ["revolution"],  # agreed with v2
    "torus_blob_00": ["organic"],  # agreed with v2
    "tray_00": ["extrusion", "planar_hard", "thin_shell"],
    "tree_00": ["assembly", "extrusion", "organic"],
    "twisted_tube_00": ["organic"],  # agreed with v2
    "wedge_00": ["extrusion", "planar_hard"],  # agreed with v2
    "wheel_00": ["revolution"],  # agreed with v2
}
# Where the v3 rule (measured shares) disagrees with the reviewer: (added by the rule, dropped by the rule, why).
# Listed in the FYM-L3s hand-back with the shares; the fixture above is NOT edited.
DISAGREEMENTS = {
    "banded_rock_00": (["organic"], [],
               "planar 0.00 revolved 0.22 prism 0.00 free 0.78; v3 organic = free >= 0.5 (the brief rule, >= 0.8, "
               "would agree)"),
    "bolted_rock_00": ([], ["extrusion"],
               "planar 0.01 revolved 0.09 prism 0.09 free 0.91; the bolt prisms are < 0.2 of the visible area (the "
               "reviewer counted any prism term)"),
    "drafted_00": ([], ["extrusion"],
               "planar 1.00 revolved 0.00 prism 0.00 free 0.00; a tapered extrusion is a frustum, not a right prism"),
    "fillet_block_00": (["planar_hard", "revolution"], [],
               "planar 0.59 revolved 0.41 prism 0.00 free 0.00; rounded box: flat faces planar >= 0.5, fillets are "
               "quarter cylinders / sphere corners (revolved)"),
    "fillet_block_03": (["planar_hard", "revolution"], [],
               "planar 0.72 revolved 0.28 prism 0.00 free 0.00; rounded box: flat faces planar >= 0.5, fillets are "
               "quarter cylinders / sphere corners (revolved)"),
    "flange_00": (["revolution"], [],
               "planar 0.66 revolved 1.00 prism 1.00 free 0.00; an extruded disc is a solid of revolution: its caps "
               "count as revolved (cylinder = extruded circle)"),
    "mace_00": (["organic"], ["extrusion"],
               "planar 0.00 revolved 0.22 prism 0.18 free 0.78; v3 organic = free >= 0.5; the handle prism is < 0.2 "
               "of the visible area"),
    "mushroom_00": (["planar_hard"], [],
               "planar 0.66 revolved 0.04 prism 0.69 free 0.31; v3 planar_hard = planar >= 0.5 (the brief rule adds "
               "free < 0.2 and would agree)"),
    "pipe_00": (["extrusion"], [],
               "planar 0.01 revolved 1.00 prism 1.00 free 0.00; a tube is a right prism (an extruded annulus)"),
    "potted_plant_00": (["mixed", "revolution"], [],
               "planar 0.15 revolved 0.42 prism 0.00 free 0.58; the cone pot is 0.42 of the visible area; the "
               "review's sampler dropped about half of the cone / revolve / extrude surface (its inside test is +-1 "
               "for them)"),
    "potted_plant_01": (["extrusion", "mixed", "revolution"], [],
               "planar 0.15 revolved 0.36 prism 0.36 free 0.64; the pot (r0 == r1: a cylinder, a right prism) is "
               "0.36 of the visible area; same sampler artefact"),
    "rod_through_06": (["revolution"], [],
               "planar 0.74 revolved 0.26 prism 1.00 free 0.00; slot base: its arc ends are cylindrical walls "
               "(0.26); same sampler artefact"),
    "rod_through_13": (["planar_hard", "revolution"], ["extrusion"],
               "planar 0.61 revolved 0.40 prism 0.04 free 0.00; rounded box (planar 0.61, fillets 0.40); the rod is "
               "0.04: not extrusion"),
    "sack_crate_00": (["planar_hard"], [],
               "planar 0.80 revolved 0.00 prism 0.80 free 0.20; v3 planar_hard = planar >= 0.5 (the brief rule adds "
               "free < 0.2 and would agree)"),
    "spool_00": (["planar_hard"], [],
               "planar 0.71 revolved 1.00 prism 0.00 free 0.00; flat flanges are planar (0.71) and revolved (caps of"
               " a revolved term count for both)"),
    "stone_plinth_00": (["planar_hard"], [],
               "planar 0.67 revolved 0.00 prism 0.67 free 0.33; v3 planar_hard = planar >= 0.5 (the brief rule adds "
               "free < 0.2 and would agree)"),
    "stump_00": (["planar_hard"], [],
               "planar 0.76 revolved 0.00 prism 0.76 free 0.24; v3 planar_hard = planar >= 0.5 (the brief rule adds "
               "free < 0.2 and would agree)"),
    "stump_01": (["planar_hard"], [],
               "planar 0.74 revolved 0.00 prism 0.74 free 0.26; v3 planar_hard = planar >= 0.5 (the brief rule adds "
               "free < 0.2 and would agree)"),
    "tree_00": ([], ["extrusion"],
               "planar 0.01 revolved 0.08 prism 0.08 free 0.92; the trunk prism is < 0.2 of the visible area (the "
               "reviewer counted any prism term)"),
    "wheel_00": (["planar_hard"], [],
               "planar 0.52 revolved 1.00 prism 0.00 free 0.00; flat discs are planar (0.52) and revolved (caps of a"
               " revolved term count for both)"),
}


def _need_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit and not Path(explicit).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit} (typo? unset it to fall through to the lookup)")
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _run(*args, timeout=300):
    return subprocess.run([sys.executable, "-I", *map(str, args)], capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def committed():
    return json.loads(MANIFEST.read_text())


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    """Two independent --quick builds (4 and 2 workers), run concurrently."""
    a, b = tmp_path_factory.mktemp("quick_a"), tmp_path_factory.mktemp("quick_b")
    procs = [subprocess.Popen([sys.executable, "-I", str(GEN / "build_set.py"), "--quick", "--dest", str(d), "--jobs", j],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for d, j in ((a, "4"), (b, "2"))]
    for p in procs:
        out, err = p.communicate(timeout=900)
        assert p.returncode == 0, err[-3000:]
    return a, b, json.loads((a / "manifest.json").read_text())


def test_every_generator_has_help():
    for script, needle in (("shapes.py", "--list"), ("degrade.py", "UNCALIBRATED"), ("build_set.py", "--quick")):
        r = _run(GEN / script, "--help")
        assert r.returncode == 0 and needle in r.stdout, (script, r.stderr)
    r = _run(GEN / "degrade.py", "--list-ops")
    assert r.returncode == 0 and all(op in r.stdout for op in dg.OPS)


def test_quick_build_is_deterministic(quick):
    a, b, m = quick
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert fa == fb and len(fa) > 3 * len(m["items"]) // 2
    diff = [str(p) for p in fa if (a / p).read_bytes() != (b / p).read_bytes()]
    assert diff == [], diff
    cls = {c for it in m["items"] for c in it["labels"]["classes"]}
    assert set(shapes.CLASSES) <= cls
    assert {it["labels"]["provenance"] for it in m["items"]} == {"synthetic-clean", "synthetic-generated-like"}


def test_quick_items_load_in_fymesher_info(quick):
    """Every quick mesh loads; the CLI's topology counts equal our measurement (same exact-position weld)."""
    exe = _need_bin()
    a, _, m = quick

    def info(it):
        r = subprocess.run([exe, "info", str(a / it["mesh"])], capture_output=True, text=True, timeout=300)
        return it, r
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(info, m["items"]))
    for it, r in res:
        assert r.returncode == 0, (it["id"], r.stderr)
        j = json.loads(r.stdout)["topology"]
        assert j["faces"] == it["tris"], it["id"]
        assert 0 < it["tris"] <= 300_000
        tp = it["topology"]
        assert (j["boundary_edges"], j["nonmanifold_edges"], j["components"]) == \
            (tp["boundary_edges"], tp["nonmanifold_edges"], tp["components"]), (it["id"], j, tp)
        if it["labels"]["provenance"] == "synthetic-clean":  # review N5: the clean design is ground truth
            assert j["closed_manifold"], (it["id"], j)


def test_clean_meshes_match_the_ground_truth(quick):
    a, _, m = quick
    rng = np.random.default_rng(12345)
    for it in m["items"]:
        if it["labels"]["provenance"] != "synthetic-clean":
            continue
        truth = json.loads((a / it["truth"]).read_text())
        V, F = read_glb(a / it["mesh"])
        vol = truth["volume"]
        # the clean mesh is the exact construction: its volume is the sum of the analytic shell volumes (+ extras),
        # up to the chord error of the polygonised curved surfaces
        assert signed_volume(V, F) == pytest.approx(vol["clean_mesh_expected"], rel=0.01), it["id"]
        assert (edge_use_counts(F) == 2).all(), f"{it['id']}: clean construction must be closed 2-manifold"
        # the program volume vs a FRESH Monte Carlo of the program SDF (independent of the stored mc)
        lo, hi = map(np.asarray, truth["bbox"])
        P = lo + (hi - lo) * rng.random((1 << 17, 3))
        p = float((program_sdf(truth["program"]["terms"], P) < 0).mean())
        vb = float(np.prod(hi - lo))
        se = vb * np.sqrt(p * (1 - p) / len(P))
        assert abs(vb * p - vol["value"]) <= 5 * se + 2e-3 * vol["value"], (it["id"], vb * p, vol)
        # feature curves lie on the final surface where the truth says so
        for cv in truth["curves"]:
            on = np.abs(program_sdf(truth["program"]["terms"], np.asarray(cv["points"]))) <= 1e-3 * truth["diag"]
            assert on.mean() == pytest.approx(cv["on_surface"]), (it["id"], cv["type"])
            assert cv["type"] in ("line", "arc", "circle")


def test_declared_relations_hold_on_every_clean_design():
    """Every shape (posed programs, no meshing): every declared relation to 1e-6; plenty of relations exist."""
    n_rel = 0
    kinds = set()
    for sid in shapes.shape_ids():
        fam, k = shapes.parse_id(sid)
        sh = shapes.build_local(fam, k)
        R, tr = shapes.pose(sid)
        terms = [transform_term(t, R, tr) for t in sh["terms"]]
        lo, hi = shapes.program_bbox(terms)
        diag = float(np.linalg.norm(hi - lo))
        for r in sh["relations"]:
            res = relation_residual(transform_relation(r, R, tr), terms, diag)
            assert residual_max(res) <= 1e-6, (sid, r["type"], res)
            n_rel += 1
            kinds.add(r["type"])
    assert n_rel >= 300
    assert {"parallel", "orthogonal", "coaxial", "equal", "symmetric", "pattern_linear", "pattern_circular",
            "profile_mirror", "profile_rotational"} <= kinds


def _shell_vertices(truth, terms, term_index):
    shells = construction_mesh(terms, truth["construction"], truth["seg"], truth["diag"] / 110.0)
    for V, F, si in shells:
        if truth["construction"][si]["term"] == term_index:
            return V
    raise KeyError(term_index)


def test_degrader_log_matches_the_measured_change_on_the_mesh():
    truth, _, _ = shapes.finalize("box_bosses_02")  # box + 2 equal bosses; relations parallel/equal/pattern
    ops = {"relation_jitter": {"explicit": [{"kind": "tilt", "term": 1, "deg": 2.0},
                                            {"kind": "scale", "term": 2, "pct": 3.0}]}}
    V, F, log = dg.degrade(truth, ops, seed=7)
    eff = log["ops"][0]["effects"]
    assert [e["kind"] for e in eff] == ["tilt", "scale"] and eff[0]["deg"] == 2.0
    # tilt: rigid registration of the boss's shell, clean vs degraded output
    parts = {p.get("term"): p for p in log["parts"] if p["part"] == "main"}
    before = _shell_vertices(truth, truth["program"]["terms"], 1)
    after = V[parts[1]["v0"]:parts[1]["v1"]]
    Rm, _, rms = kabsch(before, after)
    assert rotation_angle_deg(Rm) == pytest.approx(2.0, abs=1e-9) and rms < 1e-12
    # scale: the other boss's radius measured from its shell vertices
    t2 = truth["program"]["terms"][2]
    o, w = np.asarray(t2["o"]), np.asarray(t2["w"])

    def rmax(X):
        D = X - o
        return float(np.linalg.norm(D - np.outer(D @ w, w), axis=1).max())
    b2 = _shell_vertices(truth, truth["program"]["terms"], 2)
    a2 = V[parts[2]["v0"]:parts[2]["v1"]]
    assert rmax(a2) / rmax(b2) == pytest.approx(1.03, abs=1e-12)
    # the relation log: the parallel(base, boss 1) residual is exactly the tilt, equal(r) the radius mismatch
    rl = {(r["type"], tuple(truth["relations"][r["index"]].get("terms", []))): r for r in log["ops"][0]["relations"]}
    assert rl[("parallel", (0, 1))]["after"]["angle_deg"] == pytest.approx(2.0, abs=1e-9)
    assert rl[("parallel", (0, 2))]["broken"] is False
    assert rl[("equal", (1, 2))]["after"]["size_rel"] == pytest.approx(0.03 / 1.03, abs=1e-12)
    assert sorted(log["relations_broken"]) == sorted(r["index"] for r in rl.values() if r["broken"])


def test_relation_jitter_skips_shapes_without_relations_between_terms():
    """Review N2: a rigid jitter of a single body is an unobservable global similarity; it is skipped (no label)."""
    truth, _, _ = shapes.finalize("prism_00")  # only a single-term profile relation
    V, F, log = dg.degrade(truth, {"relation_jitter": {}}, seed=3)
    op = log["ops"][0]
    assert op["effects"] == [] and "skipped" in op and "relation_jitter" not in log["defects"]
    assert log["degraded_terms"] == truth["program"]["terms"]


def test_degrader_remesh_ops_are_measured_as_logged():
    truth, _, _ = shapes.finalize("box_00")
    diag = truth["diag"]
    V, F, log = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0}}, seed=3)
    rm = log["ops"][0]
    assert log["output"]["faces"] == len(F) and 0.5 * 30000 < len(F) < 2 * 30000
    assert signed_volume(V, F) == pytest.approx(truth["volume"]["value"], rel=0.02)
    cnt = edge_use_counts(F)  # remesh alone keeps the box a closed 2-manifold (4-face nets edges are split, S3 knob 1)
    assert (cnt == 1).sum() == 0 and rm["main_boundary_edges"] == 0
    assert rm["main_nonmanifold_edges"] == (cnt > 2).sum() == 0 and "nonmanifold" not in log["defects"]
    # double skin: the inner part sits at the logged offset inside
    V, F, log = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0},
                                   "double_skin": {"offset_rel": 0.01}}, seed=3)
    h = [o for o in log["ops"] if o["op"] == "remesh"][0]["h"]
    skin = [p for p in log["parts"] if p["part"] == "double_skin"][0]
    d = program_sdf(truth["program"]["terms"], V[skin["v0"]:skin["v1"]])
    assert np.median(d) == pytest.approx(-0.01 * diag, abs=0.3 * h)
    # surface noise: the logged sigma is the measured RMS of the displacement
    V0, F0, _ = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0}}, seed=3)
    V1, F1, log = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0},
                                     "surface_noise": {"sigma_rel": 0.001}}, seed=3)
    assert np.array_equal(F0, F1)
    rms = float(np.sqrt(((V1 - V0) ** 2).sum(1).mean()))
    sn = [o for o in log["ops"] if o["op"] == "surface_noise"][0]
    assert rms == pytest.approx(sn["measured_rms"], rel=1e-9) and rms == pytest.approx(0.001 * diag, rel=0.1)
    # holes and fins: a removed patch is a closed boundary loop (holes), a fin a closed two-sided flap on an edge
    # (4 faces: non-manifold, no boundary)
    V2, F2, log = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0}, "holes": {"count": 2},
                                     "nonmanifold": {"count": 3}}, seed=3)
    ho = [o for o in log["ops"] if o["op"] == "holes"][0]
    nm = [o for o in log["ops"] if o["op"] == "nonmanifold"][0]
    assert len(F2) == len(F0) - ho["faces_removed"] + 2 * len(nm["fins"]) and ho["faces_removed"] > 0
    cnt = edge_use_counts(F2)
    assert (cnt == 1).sum() > 0 and (cnt == 4).sum() == len(nm["fins"]) == 3 and (cnt == 3).sum() == 0
    tp = log["output"]["topology"]
    assert tp["boundary_loops"] >= 1 and tp["boundary_chains"] == 0 and {"holes", "nonmanifold"} <= set(log["defects"])
    _, F3, log = dg.degrade(truth, {"remesh": {"target_tris": 30000, "staircase": 0.0}, "nonmanifold": {"count": 2}},
                            seed=3)
    assert "nonmanifold" in log["defects"] and "holes" not in log["defects"]  # fins alone are not holes
    assert (edge_use_counts(F3) == 1).sum() == 0  # and add no boundary edge


def test_degrader_thin_walls_do_not_shatter():
    """Review M3: the open box / tray walls shattered into up to 224 pieces; the field is now thickened (logged) so the
    main surface keeps the design's single component."""
    truth, _, _ = shapes.finalize("open_box_03")  # 2 cm walls, 1.6 m box: the worst case of the review
    ops = {"wobble": {"amp_rel": 0.004}, "lumpy_rounding": {"sigma_rel": 0.01}, "remesh": {"target_tris": 60000, "max_n": 110}}
    _, _, log = dg.degrade(truth, ops, seed=11)
    rm = [o for o in log["ops"] if o["op"] == "remesh"][0]
    tp = log["output"]["topology"]
    assert rm["wall_after_thicken"] >= dg.MIN_WALL_H * rm["h"] - 1e-12
    assert tp["expected_components"] == 1 and tp["parts"]["main"]["major"] == 1, tp
    assert "thin_wall_under_resolved" not in log["defects"]


def test_degrader_is_marked_uncalibrated_and_seeded(quick):
    a, _, m = quick
    assert "UNCALIBRATED" in m["degrader_calibration"] and "UNCALIBRATED" in dg.CALIBRATION
    src = (GEN / "degrade.py").read_text()
    assert src.count("UNCALIBRATED") >= 3 and set(dg.DEFAULTS) == set(dg.OPS)
    for it in m["items"]:
        if it["log"]:
            log = json.loads((a / it["log"]).read_text())
            assert "UNCALIBRATED" in log["calibration"]
            assert all(o["calibration"] == "UNCALIBRATED" for o in log["ops"])
            assert it["labels"]["defects"] == log["defects"], it["id"]
            assert log["max_displacement_bound"]["total"] > 0
    with pytest.raises(ValueError, match="needs remesh"):
        dg.degrade(json.loads((a / m["items"][0]["truth"]).read_text()), {"wobble": {}}, seed=0)


# ---------------------------------------------------------------- FYM-L3r gates

def _records(items):
    rec = {}
    for it in items:
        rec[it["shape_id"]] = {"signature": it["design"]["signature"], "features": it["design"]["features"],
                               "design_key": it["design_key"]}
    return rec


def test_strict_distinct_designs_per_class(committed, monkeypatch):
    """M1: the sign-test unit is design_id = join(explicit design key, proportion clustering at 10 %); the stored ids
    are exactly that partition and every geometry class has >= 40 distinct designs."""
    items = committed["items"]
    part = design.design_partition(_records(items))
    stored = {it["shape_id"]: it["design_id"] for it in items}
    assert stored == part
    for c in GEOMETRY_CLASSES:
        inn = [it for it in items if c in it["labels"]["classes"]]
        n = len({it["design_id"] for it in inn})
        assert n >= 40, (c, n)
        assert committed["classes"][c]["distinct_designs"] == n
        assert sum(c not in it["labels"]["classes"] for it in items) >= 60
    # noise variants share a design (lead decision 1): e.g. all stones of one stretch, every lumpy sphere
    by_key = {}
    for it in items:
        by_key.setdefault(it["design_key"], set()).add(it["design_id"])
    assert all(len(v) == 1 for v in by_key.values())
    lumpy = {it["design_id"] for it in items if it["family"] == "lumpy_sphere"}
    assert len(lumpy) == 1
    # double_shell: inner copy and debris of one base share it; no base reuses another item's exact parameter set
    ds = {}
    for it in items:
        if it["family"] == "double_shell" and it["log"] is None:  # gen items carry degrader params
            ds.setdefault(it["params"]["b"], set()).add(it["design_id"])
    assert len(ds) >= 40 and all(len(v) == 1 for v in ds.values())
    for fam, prm in shapes.DS_BASES:
        lattice = json.loads(json.dumps(shapes.FAMILIES[fam]["variants"]))
        assert json.loads(json.dumps(prm)) not in lattice, (fam, prm)

    # Distinct signatures must bucket in O(n) without cross-signature close() comparisons
    close_calls = 0

    def spy_close(*a, **kw):
        nonlocal close_calls
        close_calls += 1
        return False

    monkeypatch.setattr(design, "close", spy_close)

    def make_recs(n: int) -> dict:
        return {f"s{i:05d}": {"signature": f"sig_{i}", "features": {"a": float(i)}, "design_key": f"dk_{i}"}
                for i in range(n)}

    # work COUNT instead of wall-clock: distinct signatures never reach close(); one shared signature of m records is
    # compared pairwise exactly once (m*(m-1)/2), i.e. work is bounded by the bucket sizes, not by n^2 overall
    design.design_partition(make_recs(4000))
    assert close_calls == 0, close_calls
    m = 40
    same = {f"s{i:03d}": {"signature": "one", "features": {"a": 1000.0 * i}, "design_key": f"dk_{i}"} for i in range(m)}
    design.design_partition(same)
    assert close_calls == m * (m - 1) // 2, close_calls


def test_stored_design_features_are_reproduced(quick, committed):
    """The committed signatures / proportions / surface shares are what a fresh build measures (quick set)."""
    _, _, m = quick
    ref = {it["id"]: it for it in committed["items"]}
    for it in m["items"]:
        r = ref[it["id"]]
        assert it["design"]["signature"] == r["design"]["signature"], it["id"]
        f, g = it["design"]["features"], r["design"]["features"]
        assert f["kind"] == g["kind"], it["id"]
        for k in design.FEATURES[f["kind"]]:
            assert f[k] == pytest.approx(g[k], rel=1e-9), (it["id"], k)
        assert it["design_id"] == r["design_id"]
        for k in surface.TYPES + ("visible",):
            assert it["surface_shares"][k] == pytest.approx(r["surface_shares"][k], abs=1e-12), (it["id"], k)
        assert it["labels"]["classes"] == r["labels"]["classes"], it["id"]


def _rule_labels(it):
    fam, k = shapes.parse_id(it["shape_id"])
    sh = shapes.build_local(fam, k)  # program only (no meshing): terms, declared wall, extras
    return design.classes_from_shares(it["surface_shares"], sh["terms"], sh.get("thin"), shapes.local_diag(sh),
                                      [e["kind"] for e in sh.get("extras", [])])


def test_class_labels_are_the_rule(committed):
    """M1: labels.classes = design.classes_from_shares(the stored visible-surface shares) for every item; the area-based
    hand labels of the review agree except for the listed (measured, explained) disagreements; the double_shell
    variants of one base and the rod-through items are labelled consistently."""
    items = committed["items"]
    assert committed["label_rule"] == design.LABEL_RULE
    rule = {}
    for it in items:
        if it["shape_id"] not in rule:
            rule[it["shape_id"]] = _rule_labels(it)
        assert it["labels"]["classes"] == rule[it["shape_id"]], it["id"]
    got_dis = {}
    for sid, want in REVIEWER_LABELS.items():
        got = set(rule[sid])
        if got != set(want):
            got_dis[sid] = (sorted(got - set(want)), sorted(set(want) - got))
    assert got_dis == {sid: (sorted(p), sorted(m)) for sid, (p, m, _) in DISAGREEMENTS.items()}
    # the inner-copy and debris variants of one double_shell base: the same design, the same shares and labels
    ds = {}
    for it in items:
        if it["family"] == "double_shell" and it["log"] is None:
            ds.setdefault(it["params"]["b"], []).append(it)
    for b, its in ds.items():
        assert len(its) == 2 and "double_shell" in its[0]["labels"]["classes"]
        assert its[0]["labels"]["classes"] == its[1]["labels"]["classes"], b
        for k in surface.TYPES:
            assert its[0]["surface_shares"][k] == pytest.approx(its[1]["surface_shares"][k], abs=0.01), (b, k)
    assert all("assembly" in it["labels"]["classes"] for it in items if it["family"] == "rod_through")


def coverage_violations(items, frac=0.9, claim=0.2, out_max=0.5):
    """The coverage property per surface class (ROUTER_v02 5.5 rule 2 + abstain gate, review REV-FYM-L3r M1), over
    DESIGNS: >= frac of the in-class designs have >= claim of their visible area of the class's surface type (every
    in-class shape of the design), and no out-of-class design (no shape in the class) has >= out_max of it (any shape).
    -> {class: description} of the violations."""
    by_design = {}
    for it in items:
        if it["labels"]["provenance"] == "synthetic-clean":
            by_design.setdefault(it["design_id"], []).append(it)
    bad = {}
    for c, ty in design.SURFACE_CLASS.items():
        inn = [d for d, its in by_design.items() if any(c in it["labels"]["classes"] for it in its)]
        ok = [d for d in inn if min(it["surface_shares"][ty] for it in by_design[d]
                                    if c in it["labels"]["classes"]) >= claim]
        out = [(max(it["surface_shares"][ty] for it in its), d) for d, its in by_design.items() if d not in set(inn)]
        over = sorted(x for x in out if x[0] >= out_max)
        if len(ok) < frac * len(inn) or over:
            bad[c] = f"in-class {len(ok)}/{len(inn)} >= {claim}; out-of-class >= {out_max}: {over[-6:]}"
    return bad


def test_coverage_property_per_surface_class(committed):
    """A correct module of a surface class can pass ROUTER_v02 5.5: in-class designs show its surface type (>= 0.2 on
    >= 90 %), out-of-class designs never carry >= 0.5 of it (its correct claims there are not false claims)."""
    assert coverage_violations(committed["items"]) == {}


def _shares_of(terms, cons=None, key="t"):
    cons = cons or [{"shell": "term", "term": i} for i, t in enumerate(terms) if t["op"] == "add"]
    lo, hi = shapes.program_bbox(terms)
    diag = float(np.linalg.norm(hi - lo))
    shells = construction_mesh(terms, cons, 96, diag / 110.0)
    return surface.surface_shares(key, terms, cons, shells, diag)


def test_one_solid_one_label_set_however_built():
    """Review M1: the same geometry gets the same labels (and shares) whatever its program: a box and a 4-gon prism
    (as a rectangle and as a rotated square n-gon), a cylinder, a straight cone, an axis-rectangle revolve and an
    extruded circle."""
    from program import term
    a, b, c = 0.8, 0.3, 0.25
    box = [term("box", half=[a, b, c])]
    prism = [shapes.extr([shapes.rect(a, b)], -c, c)]
    sq = [shapes.extr([shapes.ngon(4, 0.5, np.pi / 4)], -c, c)]
    cube = [term("box", half=[0.5 / np.sqrt(2)] * 2 + [c])]
    r, h = 0.6, 0.15
    cyl = [term("cylinder", r=r, z0=-h, z1=h)]
    cone = [term("cone", r0=r, r1=r, z0=-h, z1=h)]
    rv = [shapes.rev([(0, -h), (r, -h), (r, h), (0, h)])]
    disc = [shapes.extr([shapes.circle_loop((0, 0), r)], -h, h)]
    for group in ((box, prism), (sq, cube), (cyl, cone, rv, disc)):
        sh = [_shares_of(t) for t in group]
        lab = [design.classes_from_shares(x, t) for x, t in zip(sh, group)]
        assert all(x == lab[0] for x in lab), lab
        for x in sh[1:]:
            for k in surface.TYPES:
                assert x[k] == pytest.approx(sh[0][k], abs=0.02), (k, sh)
        assert len({design.signature(t) for t in group}) == 1, [design.signature(t) for t in group]
    assert design.classes_from_shares(_shares_of(cyl), cyl)[:3] == ["planar_hard", "extrusion", "revolution"]


def test_design_identity_is_pose_scale_and_frame_free(committed):
    """Review M2: one solid under 5 random poses x 3 scales is one design (rotation-invariant moments: a degenerate
    inertia never picks an arbitrary basis); the 4:1:1 box built two ways is one design; pure wall-thickness variants
    of a thin shell are one design (mid-surface proportions)."""
    from program import term
    rng = np.random.default_rng(7)
    for sid in ("box_02", "prism_04", "cylinder_00", "gear_01"):
        fam, k = shapes.parse_id(sid)
        sh = shapes.build_local(fam, k)
        rec = {}
        for i in range(5):
            Rm = geom_random_rotation(rng)
            for s in (0.5, 1.0, 3.0):
                tr = rng.normal(size=3)
                terms = [transform_term(t, Rm, tr) for t in sh["terms"]]
                terms = [_scale_term(t, s) for t in terms]
                lo, hi = shapes.program_bbox(terms)
                shells = construction_mesh(terms, sh["cons"], sh["seg"], float(np.linalg.norm(hi - lo)) / 110.0)
                vol = sum(shapes.shell_volume(terms, c)[0] for c in sh["cons"])
                rec[f"{sid}/{i}/{s}"] = {"signature": design.signature(terms), "design_key": f"{i}/{s}",
                                         "features": design.features([(V, F) for V, F, _ in shells], vol)}
        assert len(set(design.design_partition(rec).values())) == 1, sid
    # the 4:1:1 box as a box and as an extruded rectangle (another frame): one signature, one design
    b1 = [term("box", half=[1.0, 0.25, 0.25])]
    b2 = [shapes.extr([shapes.rect(0.2, 0.2)], -0.8, 0.8, w=(0, 1, 0), u=(1, 0, 0))]
    rec = {}
    for i, t in enumerate((b1, b2)):
        shells = construction_mesh(t, [{"shell": "term", "term": 0}], 64, 0.01)
        rec[str(i)] = {"signature": design.signature(t), "design_key": str(i),
                       "features": design.features([(V, F) for V, F, _ in shells], shapes.term_volume(t[0])[0])}
    assert len(set(design.design_partition(rec).values())) == 1
    did = {it["shape_id"]: it["design_id"] for it in committed["items"]}
    # (tray_00 / tray_03 of the review's list differ in footprint, 1.6 x 1.0 vs 1.0 x 0.7: not a thickness variant)
    for a, b in (("box_02", "box_04"), ("bowl_00", "bowl_01"), ("panel_00", "panel_01")):
        assert did[a] == did[b], (a, b)


def geom_random_rotation(rng):
    from geom import random_rotation
    return random_rotation(rng)


def _scale_term(t, s):
    """A term scaled by s about the world origin (frame origin and every length parameter)."""
    import copy
    t = copy.deepcopy(t)
    t["o"] = (np.asarray(t["o"]) * s).tolist()
    p = t["p"]
    for k in ("half",):
        if k in p:
            p[k] = [x * s for x in p[k]]
    for k in ("r", "r0", "r1", "z0", "z1", "R"):
        if k in p:
            p[k] = p[k] * s
    if "loops" in p:
        p["loops"] = [[_scale_seg(x, s) for x in L] for L in p["loops"]]
    if "profile" in p:
        p["profile"] = [_scale_seg(x, s) for x in p["profile"]]
    if "pivot" in p:
        p["pivot"] = [x * s for x in p["pivot"]]
    return t


def _scale_seg(x, s):
    x = dict(x)
    if x["type"] == "line":
        x["a"] = [v * s for v in x["a"]]
        x["b"] = [v * s for v in x["b"]]
    else:
        x["c"] = [v * s for v in x["c"]]
        x["r"] = x["r"] * s
    return x


def _measure_item(root, it):
    V, F = read_glb(root / it["mesh"])
    if it["log"]:
        log = json.loads((root / it["log"]).read_text())
        fpart, names = topology.face_parts_from_ranges(F, log["parts"])
        expected = log["output"]["topology"]["expected_components"]
        return topology.measure(V, F, fpart, names, expected), log
    truth = json.loads((root / it["truth"]).read_text())
    c = truth["clean"]
    fpart, names = topology.face_parts_from_counts(c["part_faces"], c["part_names"], truth["subdiv"])
    tp = topology.measure(V, F, fpart, names, None)
    terms = truth["program"]["terms"]
    shells = construction_mesh(terms, truth["construction"], truth["seg"], truth["diag"] / 110.0)
    tp["interpenetrating_pairs"] = topology.interpenetrating_pairs(
        terms, [(truth["construction"][si]["term"], Vs, Fs) for Vs, Fs, si in shells], term_sdf, 1e-7 * truth["diag"])
    return tp, None


def test_defect_labels_are_the_measured_topology(quick):
    """M3 (quick set): the topology stored with every item is what the GLB measures, and the topology labels are a
    function of it; the expected design components are recomputed from the degraded program."""
    a, _, m = quick
    # forked workers (Linux): the re-measure is per item and independent; serial it dominated the module's runtime
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), mp_context=mp.get_context("fork")) as ex:
        measured = list(ex.map(_measure_item, [a] * len(m["items"]), m["items"]))
    for it, (tp, log) in zip(m["items"], measured):
        stored = dict(it["topology"])
        assert tp == stored, it["id"]
        topo_labels = set(it["labels"]["defects"]) & set(topology.TOPOLOGY_LABELS)
        assert topo_labels == set(topology.topology_defects(tp)), it["id"]
        if log is not None and log["output"]["topology"]["expected_components"] is not None:
            truth = json.loads((a / it["truth"]).read_text())
            fuse = sum(o.get("blend", 0.0) for o in log["ops"] if o["op"] == "fused_parts")
            assert dg.degraded_design_components(truth, log["degraded_terms"], fuse) == tp["expected_components"]


def test_defect_labels_match_the_stored_measurement_full_set(committed):
    """M3 (full set, manifest level): every item's topology labels = topology_defects(stored measurement); clean
    designs are closed 2-manifold; the review's lists are labelled (non-manifold, shattered surfaces)."""
    for it in committed["items"]:
        tp = it["topology"]
        topo_labels = set(it["labels"]["defects"]) & set(topology.TOPOLOGY_LABELS)
        assert topo_labels == set(topology.topology_defects(tp)), it["id"]
        assert ("nonmanifold" in it["labels"]["defects"]) == (tp["nonmanifold_edges"] > 0)
        if it["labels"]["provenance"] == "synthetic-clean":
            assert tp["boundary_edges"] == 0 and tp["nonmanifold_edges"] == 0, it["id"]
    assert committed["defects"] == build_set.defect_counts(committed["items"])


def test_committed_manifest_counts_and_freshness(committed):
    m = committed
    items = m["items"]
    assert m["set"] == "synthetic_v3"
    assert not [p.name for p in MANIFEST.parent.glob("synthetic_v[12].json")]
    assert m["classes"] == build_set.class_counts(items)
    plan = build_set.plan()
    assert [build_set.plan_view(it) for it in items] == plan, "stale manifest: rerun build_set.py --write-manifest"
    assert m["quick"] == build_set.quick_ids(plan)
    tris = [it["tris"] for it in items if it["labels"]["provenance"] == "synthetic-generated-like"]
    # review S4: every generated-like item can be reduced at every ROUTER_v02 budget (largest 5000): >= 2 x 5000
    assert max(tris) <= 300_000 and min(tris) >= 2 * build_set.ROUTER_MAX_BUDGET
    assert all(it["tris"] <= 300_000 for it in items)


def test_generated_nonmanifold_edges_come_only_from_the_op(committed):
    """Review S3 knob 1: the remesh is 2-manifold (surface nets' 4-face edges are split), so a generated-like item has
    non-manifold edges exactly when the explicit `nonmanifold` op ran; boundary edges only with holes / fins."""
    for it in committed["items"]:
        if it["labels"]["provenance"] != "synthetic-generated-like":
            continue
        ops = it["params"]["ops"]
        assert (it["topology"]["nonmanifold_edges"] > 0) == ("nonmanifold" in ops), it["id"]
        assert (it["topology"]["boundary_edges"] > 0) <= ("holes" in ops), it["id"]


def test_dest_inside_the_repo_is_refused():
    r = _run(GEN / "build_set.py", "--quick", "--dest", REPO / "scripts" / "bench" / "x")
    assert r.returncode == 2 and "inside the repo" in r.stderr
    assert not (REPO / "scripts" / "bench" / "x").exists()
