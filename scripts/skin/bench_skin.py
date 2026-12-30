#!/usr/bin/env python3
"""FYM-SK1 step 3: posed (deformed) error of skinned decimation, arms `attributes.skin_weight` in {0, 0.1, 1.0}.

For each model x ratio x arm: `fymesher run <recipe> <model> --attributes` (weld + decimate.qem to ratio x faces), then
pose the ORIGINAL and the decimated mesh the same way (5 animation times of animation 0, or 5 synthetic bends of the
largest joints by 60 deg when the model has no animation; plus the rest pose) with scripts/skin/pose_skin.py, and score
each posed pair with `fymesher bench-score <posed original> <posed decimated>`. One CSV row per cell x pose.

Usage: bench_skin.py --cli FYMESHER --out DIR MODEL.glb [MODEL.glb ...]
Every subprocess runs under `timeout -s KILL` and `prlimit --as=12e9`, one at a time; the loops are bounded by the
model / ratio / arm / pose lists.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RATIOS = [0.5, 0.25, 0.10]
ARMS = [0.0, 0.1, 1.0]
POSES = 5


def sh(args, timeout=900):
    cmd = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000"] + args
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return r


def faces_of(cli, model, out):
    rec = os.path.join(out, "pass.json")
    with open(rec, "w") as f:
        json.dump({"recipe": 1, "id": "pass", "load": {"weld": {"mode": "raw"}}, "steps": [{"do": "save", "path": "x.glb"}]}, f)
    r = sh([cli, "run", rec, model, "-o", os.path.join(out, "pass"), "--attributes"])
    if r.returncode != 0:
        raise SystemExit(f"pass run failed: {r.stderr.strip()}")
    return json.loads(r.stdout)["faces"]


def pose(mesh, outdir, ref, bend):
    args = [sys.executable, os.path.join(HERE, "pose_skin.py"), "export", mesh, outdir, "--n", str(POSES), "--ref", ref]
    if bend:
        args += ["--bend", "4", "--deg", "60"]
    r = sh(args, 600)
    if r.returncode != 0:
        raise SystemExit(f"pose failed for {mesh}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout)["written"]


def score(cli, ref, cand):
    r = sh([cli, "bench-score", ref, cand, "--json", "--samples", "100000"], 900)
    if r.returncode != 0:
        return {"status": f"rc{r.returncode}"}
    return json.loads(r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for model in a.models[:8]:
        name = os.path.splitext(os.path.basename(model))[0]
        mdir = os.path.join(a.out, name)
        os.makedirs(mdir, exist_ok=True)
        has_anim = bool(json.loads(subprocess.run([sys.executable, os.path.join(HERE, "pose_skin.py"), "info", model],
                                                  capture_output=True, text=True, timeout=300).stdout)["animations"])
        bend = not has_anim
        ref_dir = os.path.join(mdir, "posed_ref")
        ref_poses = pose(model, ref_dir, model, bend)
        n_faces = faces_of(a.cli, model, mdir)
        for ratio in RATIOS:
            target = max(4, int(round(n_faces * ratio)))
            for sw in ARMS:
                cell = f"r{int(ratio * 100):02d}_sw{sw:g}"
                cdir = os.path.join(mdir, cell)
                os.makedirs(cdir, exist_ok=True)
                rec = os.path.join(cdir, "recipe.json")
                with open(rec, "w") as f:
                    json.dump({"recipe": 1, "id": "sk1", "load": {"weld": {"mode": "raw"}}, "steps": [
                        {"do": "run", "id": "c", "module": "clean.t210", "params": {"weld": 1e-7, "min_escapes": 0, "strip": False,
                                                                                    "strip_after_seal": False, "seal": False, "passes": 1}},
                        {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": target, "attributes": {"skin_weight": sw}}},
                        {"do": "save", "path": "out.glb"}]}, f)
                r = sh([a.cli, "run", rec, model, "-o", os.path.join(cdir, "run"), "--attributes"])
                if r.returncode != 0:
                    rows.append({"model": name, "ratio": ratio, "skin_weight": sw, "pose": "-", "status": f"run rc{r.returncode}: {r.stderr.strip()[:200]}"})
                    continue
                rep = json.loads(r.stdout)
                outglb = os.path.join(cdir, "run", "out.glb")
                cand_poses = pose(outglb, os.path.join(cdir, "posed"), model, bend)
                for pname in ref_poses:
                    if pname not in cand_poses:
                        continue
                    s = score(a.cli, os.path.join(ref_dir, pname), os.path.join(cdir, "posed", pname))
                    rows.append({"model": name, "ratio": ratio, "skin_weight": sw, "target_faces": target, "faces_out": rep["faces"],
                                 "pose": pname[:-4], "pose_kind": "bend60" if bend else "anim", "status": s.get("status", "ok"),
                                 "mean_all": s.get("metrics", {}).get("mean_all"), "haus_all": s.get("metrics", {}).get("haus_all"),
                                 "mean_vis": s.get("metrics", {}).get("mean_vis"), "haus_vis": s.get("metrics", {}).get("haus_vis"),
                                 "d": s.get("d")})
                print(json.dumps({"cell": f"{name}/{cell}", "faces": rep["faces"]}), flush=True)
    keys = ["model", "ratio", "skin_weight", "target_faces", "faces_out", "pose", "pose_kind", "status", "mean_all", "haus_all", "mean_vis", "haus_vis", "d"]
    with open(os.path.join(a.out, "posed_error.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    return 0


if __name__ == "__main__":
    sys.exit(main())
