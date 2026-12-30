#!/usr/bin/env python3
"""FYM-A10 F2/F3 study (no Blender). Cells = the E1v 24 cells (8 models x 25/10/4 %), recipe as bench_e1.py.
Usage: a10_study.py <work> <mode: slide|locked> <arm:binary:guard>... e.g. base_on:/p/fym-base:on new_on:/p/fym-new:on new_off:/p/fym-new:off
Writes <work>/<mode>_rows.json; per arm: faces, stopped, stop_cost, stop_error, mean_vis, haus_vis, sha256 of out.glb."""
import hashlib, json, os, subprocess, sys

WORK, MODE = sys.argv[1], sys.argv[2]
ARMS = [a.split(":") for a in sys.argv[3:]]
RAW = os.path.expanduser("~/.cache/fymesher-bench/raw")
MODELS = [
    ("khr-water-bottle", f"{RAW}/khr-water-bottle/WaterBottle.glb"),
    ("khr-lantern", f"{RAW}/khr-lantern/Lantern.glb"),
    ("khr-boombox", f"{RAW}/khr-boombox/BoomBox.glb"),
    ("khr-chair-damask", f"{RAW}/khr-chair-damask/ChairDamaskPurplegold.glb"),
    ("khr-traffic-cone", f"{RAW}/khr-traffic-cone/TrafficCone.glb"),
    ("arena-spar3d-fox", f"{RAW}/arena-spar3d-fox/a_fox.glb"),
    ("obja-diane-iv-louvre-museum-84dbfc", f"{RAW}/obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb"),
    ("si-shuttle-discovery", f"{RAW}/si-shuttle-discovery/Orbiter_Space_Shuttle_OV-103_Discovery-150k-4096.glb"),
]
CLEAN = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
         "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
         "seal": False, "passes": 1}


def run(cmd):
    p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"] + cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode} {' '.join(cmd)}\n{p.stderr[:1500]}")
    return p.stdout


os.makedirs(WORK, exist_ok=True)
rp = os.path.join(WORK, f"{MODE}_rows.json")
rows = json.load(open(rp)) if os.path.exists(rp) else []
done = {(r["model"], r["pct"], r["arm"]) for r in rows}
for name, path in MODELS:
    f_raw = None
    for pct in (25, 10, 4):
        for arm, cli, guard in ARMS:
            if (name, pct, arm) in done:
                continue
            if f_raw is None:
                rec0 = os.path.join(WORK, f"{name}_probe.json")
                json.dump({"recipe": 1, "id": "p", "load": {"weld": {"mode": "raw"}}, "steps": [{"do": "save", "id": "o", "path": "in.glb"}]}, open(rec0, "w"))
                f_raw = json.loads(run([cli, "run", rec0, path, "-o", os.path.join(WORK, f"{name}_probe"), "--attributes"]))["faces_in"]
            target = max(4, int(f_raw * pct / 100))
            tag = f"{MODE}_{name}_{pct}_{arm}"
            rec = os.path.join(WORK, tag + ".json")
            qp = {"target_faces": target, "attributes": {"seam_mode": MODE}}
            if guard == "off":
                qp["stall_guard"] = False
            json.dump({"recipe": 1, "id": tag, "load": {"weld": {"mode": "raw"}}, "steps": [
                {"do": "run", "id": "c", "module": "clean.t210", "params": CLEAN},
                {"do": "run", "id": "d", "module": "decimate.qem", "params": qp},
                {"do": "save", "id": "o", "path": "out.glb"}]}, open(rec, "w"))
            d = os.path.join(WORK, tag)
            js = json.loads(run([cli, "run", rec, path, "-o", d, "--attributes"]))
            glb = os.path.join(d, "out.glb")
            mt = json.loads(run([cli, "bench-score", path, glb])).get("metrics", {})
            dd = js["decimate"][0]
            r = dict(model=name, pct=pct, mode=MODE, arm=arm, target=target, faces=dd["faces_out"], stopped=dd.get("stopped"),
                     stop_cost=dd.get("stop_cost"), mean_vis=mt.get("mean_vis"), haus_vis=mt.get("haus_vis"),
                     sha=hashlib.sha256(open(glb, "rb").read()).hexdigest(), uv_flips=dd["attributes"]["uv_flips_out"])
            rows.append(r)
            json.dump(rows, open(rp, "w"), indent=1)
            print(f"{MODE} {name[:20]:20s} {pct:2d}% {arm:9s} faces {r['faces']} stop {r['stopped']} mv {r['mean_vis']:.3e} hv {r['haus_vis']:.3e}", flush=True)
            os.system(f"rm -rf '{d}'")
