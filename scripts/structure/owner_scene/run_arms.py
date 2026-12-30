#!/usr/bin/env python3
"""FYM-FS5 step 2: what every arm we have makes of the owner scene (measurement; no product code).

    python run_arms.py <variant dir> <results dir> --cli BIN --fs1 DIR --fs3 DIR --spike-python PY --repo-python PY
                       [--budgets 300,1500,6000] [--only arm1,arm2] [--blender]

<variant dir> holds input.obj, gt.json, labels.npz (build_parts.py, build_blender.py, scene_score.py label).
--fs1 / --fs3: `git archive` exports of the function-search branches (FS1 c09c314: scripts/structure/run.py;
FS3 a0edbf2: scripts/structure/terms/bench_fs3.py); they are run, not copied.
Every arm writes <results>/<arm>_<budget>/ (mesh.obj + arm.json); an existing arm.json is reused (resumable).
Every subprocess: `timeout -s KILL` + `prlimit --as` (Blender: 10 GB, the rest: 12 GB); one at a time; bounded loops.
Then `score` rows: scene_score.py stats (components, watertight, quad share, irregular vertices, T-junctions, double walls,
triangles nearest each true part) + `fymesher bench-score` against the input (mean_vis / diag, silhouette IoU).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import scene_score as S  # noqa: E402
from scene_common import PARTS, read_obj, triangulate, write_obj  # noqa: E402

PLAIN = ("decimate", "quad", "voxel", "route_default", "route_low_poly")
FUNC = ("fs1_terms", "fs1_spike", "fs3_deformed", "fs3_horn", "fs3_curves", "fs3_repeat", "template", "template_headcrop")
BLENDER = ("bl_decimate", "bl_quadriflow", "bl_quadriflow_on_voxel", "bl_voxel_quads")


def sh(cmd: list, log: Path, timeout: int = 900, mem: str = "12000000000", cwd: Path | None = None) -> tuple[int, float]:
    full = ["timeout", "-s", "KILL", str(timeout), "prlimit", f"--as={mem}"] + [str(c) for c in cmd]
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(full, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd)
    return r.returncode, round(time.time() - t0, 1)


def blender(script: Path, args: list, log: Path) -> tuple[int, float]:
    cmd = ["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "900", "prlimit", "--as=10000000000",
           "blender", "-b", "--factory-startup", "-P", str(script), "--"] + [str(a) for a in args]
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return r.returncode, round(time.time() - t0, 1)


def to_obj(src: Path, dst: Path, py: str) -> bool:
    """Copy / convert an arm's mesh to OBJ (glb via trimesh in the spike venv)."""
    if not src.is_file():
        return False
    if src.suffix.lower() == ".obj":
        shutil.copyfile(src, dst)
        return True
    code = ("import sys,trimesh;m=trimesh.load(sys.argv[1],force='mesh',process=False);"
            "m.export(sys.argv[2])")
    r = subprocess.run(["timeout", "-s", "KILL", "300", py, "-c", code, str(src), str(dst)], capture_output=True)
    return r.returncode == 0 and dst.is_file()


def run_arm(arm: str, b: int | None, vdir: Path, res: Path, a) -> dict:
    tag = f"{arm}_{b}" if b is not None else arm
    d = res / tag
    j = d / "arm.json"
    if j.is_file():
        return json.loads(j.read_text())
    d.mkdir(parents=True, exist_ok=True)
    inp = vdir / "input.obj"
    rec: dict = {"arm": arm, "budget": b}
    log = d / "log.txt"
    mesh = None
    if arm == "decimate":
        rc, t = sh([a.cli, "decimate", inp, "-o", d / "out.obj", "--target-faces", b], log)
        mesh = d / "out.obj"
    elif arm == "voxel":
        rc, t = sh([a.cli, "voxel", inp, "-o", d / "out.obj", "--faces", b], log)
        mesh = d / "out.obj"
    elif arm == "quad":
        rc, t = sh([a.cli, "quad", inp, "--out", d / "q", "--budgets", b], log)
        mesh = d / "q" / "lod0_quads_v01.obj"
    elif arm in ("route_default", "route_low_poly"):
        # route.py refuses an --out inside a git repository: route under $TMPDIR, then copy the result back
        rt = Path(os.environ.get("TMPDIR", "/nonexistent")) / "route" / vdir.name / tag
        if rt.exists():
            shutil.rmtree(rt)
        cmd = [a.repo_python, REPO / "scripts" / "router" / "route.py", "--in", inp, "--budget", b, "--out", rt,
               "--fymesher", a.cli]
        if arm == "route_low_poly":
            cmd += ["--purpose", "low_poly"]
        rc, t = sh(cmd, log, timeout=1500)
        (d / "r").mkdir(exist_ok=True)
        for q in list(rt.glob("route.json")) + list(rt.glob("routed*")):
            shutil.copyfile(q, d / "r" / q.name)
        rj = d / "r" / "route.json"
        if rj.is_file():
            r = json.loads(rj.read_text())
            rec["route"] = {"status": r.get("status"), "winner": r.get("winner") or (r.get("chosen") or {}).get("arm")}
        cands = sorted((d / "r").glob("routed.*")) + sorted((d / "r").glob("routed_best_failing.*"))
        mesh = cands[0] if cands else None
    elif arm == "fs1_spike":
        rc, t = sh([a.spike_python, a.fs1 / "scripts" / "structure" / "run.py", "--in", inp, "--out", d / "s",
                    "--budget", b, "--engine", "spike", "--fymesher", a.cli, "--timeout", 900], log, timeout=1000)
        mesh = d / "s" / "structure.obj"
        pj = d / "s" / "program.json"
        if pj.is_file():
            p = json.loads(pj.read_text())
            rec["decision"] = p.get("decision")
            rec["emit"] = p.get("emit")
            rec["terms"] = p.get("terms")
    elif arm == "fs1_terms":  # one program, the whole ladder; per-budget rows are split out in score()
        bud = ",".join(str(x) for x in a.budgets)
        rc, t = sh([a.spike_python, a.fs1 / "scripts" / "structure" / "run.py", "--in", inp, "--out", d / "s",
                    "--levels", bud, "--engine", "terms", "--fymesher", a.cli, "--timeout", 900], log, timeout=1000)
        pj = d / "s" / "program.json"
        if pj.is_file():
            p = json.loads(pj.read_text())
            rec["decision"] = p.get("decision")
            rec["terms"] = p.get("terms")
            rec["levels"] = p.get("levels")
        for x in a.budgets:
            to_obj(d / "s" / f"level_{x}.obj", d / f"mesh_{x}.obj", a.spike_python)
    elif arm.startswith("fs3_"):
        fam = arm[4:]
        rc, t = sh([a.spike_python, a.fs3 / "scripts" / "structure" / "terms" / "bench_fs3.py", "real", inp, d / "f",
                    "--family", fam, "--name", "scene"], log, timeout=1500, cwd=a.fs3 / "scripts" / "structure" / "terms")
        rj = d / "f" / fam / "real" / "scene.json"
        if rj.is_file():
            r = json.loads(rj.read_text())
            rec["accepted_terms"] = r.get("accepted_terms")
            rec["explained_area"] = r.get("explained_area")
            rec["parts"] = [{k: v for k, v in q.items() if k != "params"} for q in r.get("parts", [])]
            rec["describe"] = r.get("describe")
    elif arm in ("template", "template_headcrop"):
        src = inp if arm == "template" else res / "oracle_crops" / "head.obj"
        rc, t = sh([a.spike_python, REPO / "scripts" / "spikes" / "template" / "template_arm.py", src, "--budget", b,
                    "-o", d / "out.obj", "--fymesher-bin", a.cli, "--report", d / "report.json"], log)
        mesh = d / "out.obj"
        if (d / "report.json").is_file():
            r = json.loads((d / "report.json").read_text())
            rec["template"] = {k: r.get(k) for k in ("status", "accepted", "reason", "template_id", "stitched",
                                                     "emitted_lod", "emitted_tris_equiv", "quad_share",
                                                     "unexplained_input_share")}
            fl = (r.get("feature_loop_alignment") or {}).get("per_loop") or {}
            rec["template"]["loops"] = {k: v.get("median_pct_diag_in") for k, v in sorted(fl.items())}
            rk = r.get("ranking") or []
            rec["template"]["top"] = [{"id": c.get("template_id"), "accepted": c.get("accepted"),
                                       "why": (c.get("decline_reasons") or [])[:3]} for c in rk[:3]]
    elif arm == "bl_decimate":
        rc, t = blender(REPO / "scripts" / "longshot" / "_blender_decimate.py",
                        ["--in-obj", inp, "--out-obj", d / "out.obj", "--target-faces", b], log)
        mesh = d / "out.obj"
    elif arm in ("bl_quadriflow", "bl_voxel_quads", "bl_quadriflow_on_voxel"):
        barm = "voxel_quads" if arm == "bl_voxel_quads" else "qf_default"
        src = inp
        if arm == "bl_quadriflow_on_voxel":  # the artist's way round QuadriFlow's manifold refusal: a closed pre-pass
            src = res / "voxel_40000_pre.obj"
            if not src.is_file():
                sh([a.cli, "voxel", inp, "-o", src, "--faces", 40000], d / "pre_log.txt")
            rec["pre"] = "fymesher voxel --faces 40000"
        rc, t = blender(REPO / "scripts" / "quads_bench" / "_blender_arm.py",
                        [src, d / "out.obj", barm, max(b // 2, 4), d / "blender.json"], log)
        mesh = d / "out.obj"
        if (d / "blender.json").is_file():
            rec["blender"] = {k: v for k, v in json.loads((d / "blender.json").read_text()).items()
                              if k in ("ok", "error", "output", "voxel_size")}
    else:
        raise SystemExit(f"unknown arm {arm}")
    rec["rc"], rec["seconds"] = rc, t
    if mesh is not None:
        rec["mesh"] = "mesh.obj" if to_obj(Path(mesh), d / "mesh.obj", a.spike_python) else None
    j.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    return rec


def score_mesh(mesh: Path, vdir: Path, cli: str) -> dict:
    out = S.cmd_stats(mesh, vdir)
    r = subprocess.run(["timeout", "-s", "KILL", "600", "prlimit", "--as=12000000000", cli, "bench-score",
                        vdir / "input.obj", mesh, "--samples", "100000"], capture_output=True, text=True)
    if r.returncode == 0:
        b = json.loads(r.stdout)
        m = b.get("metrics") or {}
        dg = float(b.get("d") or 1.0)
        out["bench"] = {"status": b.get("status"), "mean_vis_rel": round(float(m.get("mean_vis", np.nan)) / dg, 6),
                        "haus_vis_rel": round(float(m.get("haus_vis", np.nan)) / dg, 5),
                        "sil_iou_mean": m.get("sil_iou_mean"), "sil_iou_min": m.get("sil_iou_min"),
                        "normal_dev_vis_deg": m.get("normal_dev_vis_deg")}
    else:
        out["bench"] = {"status": f"exit {r.returncode}"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("res", type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--fs1", type=Path, required=True)
    ap.add_argument("--fs3", type=Path, required=True)
    ap.add_argument("--spike-python", required=True)
    ap.add_argument("--repo-python", required=True)
    ap.add_argument("--budgets", default="300,1500,6000")
    ap.add_argument("--only", default=None)
    ap.add_argument("--blender", action="store_true", help="also the Blender floor arms (one Blender per run)")
    a = ap.parse_args(argv)
    a.budgets = [int(x) for x in a.budgets.split(",")]
    a.res.mkdir(parents=True, exist_ok=True)
    arms = list(FUNC + PLAIN + (BLENDER if a.blender else ()))
    if a.only:
        arms = [x for x in arms if x in a.only.split(",")]
    rows = []
    for arm in arms:  # bounded: |arms| x |budgets|
        per_budget = arm not in ("fs1_terms",) and not arm.startswith("fs3_")
        for b in (a.budgets if per_budget else [None]):
            rec = run_arm(arm, b, a.vdir, a.res, a)
            print(json.dumps({"arm": arm, "budget": b, "rc": rec.get("rc"), "s": rec.get("seconds")}), flush=True)
            meshes = []
            if arm == "fs1_terms":
                meshes = [(x, a.res / arm / f"mesh_{x}.obj") for x in a.budgets]
            elif rec.get("mesh"):
                meshes = [(b, a.res / f"{arm}_{b}" / "mesh.obj")]
            for bb, m in meshes:
                sj = m.with_suffix(".score.json")
                if not sj.is_file() and m.is_file():
                    sj.write_text(json.dumps(score_mesh(m, a.vdir, a.cli), sort_keys=True) + "\n")
                rows.append({"arm": arm, "budget": bb, "rc": rec.get("rc"), "seconds": rec.get("seconds"),
                             "score": json.loads(sj.read_text()) if sj.is_file() else None})
            if not meshes:
                rows.append({"arm": arm, "budget": b, "rc": rec.get("rc"), "seconds": rec.get("seconds"), "score": None})
    (a.res / "rows.json").write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
