#!/usr/bin/env python3
"""FYM-A15: keep-UV decimation below its floor: one run per model x budget x arm, one at a time, resumable.

Usage: a15_bench.py --bin CLI --work DIR --out ROWS.jsonl [--arm NAME=JSON ...] [--pcts 25,10,4,1] [--models a,b]
                    [--no-tex]

Recipe per run (the keep-UV path of `fymesher run --attributes`): load.weld raw (run --attributes exact-welds 3D
positions before decimate.qem), ONE `decimate.qem` step with `target_faces = max(4, faces_in * pct / 100)` and
`attributes = {"diagnose_floor": true} + arm JSON`, save out.glb. Per run one JSON line: rc, seconds, faces_out,
stop reason, the attribute report fields that name the floor (refusals, stall histogram, floor_in / floor_out,
keep_uv_floor), the stderr floor line, the independent counter scripts/attrs/a15_seamcheck.py on the output and the
textured PSNR of scripts/attrs/tex_err.py (FYM-A5; output against input, 100k samples). Every fymesher call:
`timeout -s KILL 900 prlimit --as=12000000000`; python: `timeout -s KILL 900 prlimit --as=8000000000`. PUBLIC models.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

RAW = os.path.expanduser("~/.cache/fymesher-bench/raw")
MODELS = {
    "arena-trellis2-baseball-hat": "arena-trellis2-baseball-hat/a_black_baseball_hat.glb",
    "arena-trellis2-bowl": "arena-trellis2-bowl/a_bowl.glb",
    "obja-abandoned-washed-up-boat-a806f2": "obja-abandoned-washed-up-boat-a806f2/a806f2016fd34f80be69dca8956da0f7.glb",
    "si-helen-keller-bust": "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
    "si-lincoln-life-mask": "si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
    "unirig-tripo-carrot": "unirig-tripo-carrot/tripo_carrot.glb",
}
HERE = os.path.dirname(os.path.abspath(__file__))
FY = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]
PY = ["timeout", "-s", "KILL", "900", "prlimit", "--as=8000000000", sys.executable, "-I"]


def model_path(name: str) -> str:
    p = os.path.join(RAW, MODELS[name])
    if os.path.isfile(p):
        return p
    d = os.path.dirname(p)
    for f in sorted(os.listdir(d)):
        if f.endswith((".glb", ".gltf")):
            return os.path.join(d, f)
    raise SystemExit(f"no glb in {d}")


def last_json(s: str):
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    for line in reversed((s or "").strip().splitlines()):
        try:
            v = json.loads(line)
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--pcts", default="25,10,4,1")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--no-tex", action="store_true")
    a = ap.parse_args()
    arms = [x.partition("=") for x in (a.arm or ["main={}"])]
    pcts = [float(x) for x in a.pcts.split(",")]
    os.makedirs(a.work, exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["model"], r["pct"], r["arm"]))
    faces_in: dict[str, int] = {}
    for name in a.models.split(","):  # bounded: at most 6 models x 4 budgets x len(arms) runs
        src = model_path(name)
        chk_in = last_json(subprocess.run(PY + [os.path.join(HERE, "a15_seamcheck.py"), src], capture_output=True, text=True,
                                          stdin=subprocess.DEVNULL).stdout)
        faces_in[name] = chk_in["faces"]
        for pct in pcts:
            target = max(4, int(faces_in[name] * pct / 100))
            for arm, _, js in arms:
                if (name, pct, arm) in done:
                    continue
                attrs = {"diagnose_floor": True}
                attrs.update(json.loads(js or "{}"))
                step = {"target_faces": target, "attributes": attrs}
                if "stall_guard" in attrs:
                    step["stall_guard"] = attrs.pop("stall_guard")
                rec = {"recipe": 1, "id": "a15", "load": {"weld": {"mode": "raw"}},
                       "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "params": step},
                                 {"do": "save", "id": "o", "path": "out.glb"}]}
                tag = f"{name}_{pct:g}_{arm}"
                rp = os.path.join(a.work, tag + ".json")
                json.dump(rec, open(rp, "w"))
                odir = os.path.join(a.work, tag)
                t0 = time.perf_counter()
                p = subprocess.run(FY + [a.bin, "run", rp, src, "-o", odir, "--attributes"], capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL)
                sec = round(time.perf_counter() - t0, 2)
                row = dict(model=name, pct=pct, arm=arm, target=target, faces_in=faces_in[name], rc=p.returncode, sec=sec,
                           stderr=[l for l in p.stderr.splitlines() if l.startswith("decimate")][:4], chk_in=chk_in)
                j = last_json(p.stdout) if p.returncode in (0, 4) else None  # FYM-BH1v: 4 = written over budget
                if j:
                    d = j["decimate"][0]
                    at = d["attributes"]
                    row.update(faces=d["faces_out"], stopped=d.get("stopped"), budget_reached=d.get("budget_reached"))
                    for k in ("refused_uv_flip", "refused_uv_stretch", "refused_normal_flip", "uv_flips_out", "opened_seams",
                              "stretch_p95", "seam_edges_in", "seam_edges_out", "locked_junctions", "junction_merges",
                              "refused_junction", "refused_seam_place", "stretch_priced", "flip_fallbacks", "stall_refusals",
                              "stall_edges", "stall_edges_core_legal", "stall_edges_live", "floor_in", "floor_out",
                              "keep_uv_floor", "budget_message", "passes"):
                        if k in at:
                            row[k] = at[k]
                    glb = os.path.join(odir, "out.glb")
                    row["chk_out"] = last_json(subprocess.run(PY + [os.path.join(HERE, "a15_seamcheck.py"), glb], capture_output=True,
                                                              text=True, stdin=subprocess.DEVNULL).stdout)
                    if not a.no_tex:
                        t = subprocess.run(PY + [os.path.join(HERE, "tex_err.py"), src, glb, "--n", "100000"], capture_output=True,
                                           text=True, stdin=subprocess.DEVNULL)
                        tj = last_json(t.stdout) or {}
                        row.update(tex_psnr=tj.get("psnr"), seam_psnr=tj.get("seam_psnr"))
                    for f in os.listdir(odir):  # keep the work dir small: outputs are re-creatable
                        if f.endswith((".glb", ".png", ".jpg", ".webp", ".bin")):
                            os.remove(os.path.join(odir, f))
                else:
                    row["err"] = p.stderr[-600:]
                with open(a.out, "a") as fo:
                    fo.write(json.dumps(row) + "\n")
                print(f"{tag}: rc={p.returncode} faces={row.get('faces')}/{target} stop={row.get('stopped')} "
                      f"psnr={row.get('tex_psnr')} sec={sec}", flush=True)


if __name__ == "__main__":
    main()
