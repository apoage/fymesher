#!/usr/bin/env python3
"""FYM-A5 harness: attribute-preserving decimation, seam modes side by side.

Usage: seam_bench.py <fymesher-cli> <work-dir> <mode>[,<mode>...] [--models a,b] [--pcts 25,10]

A mode is `plain` (no --attributes) or `NAME=<json attributes object>` (e.g. `locked={}` or
`slide={"seam_mode":"slide"}`). Prints one row per model x budget x mode: faces reached / target, UV flips,
opened seams (3D-coincidence check, from the step's JSON), seam length in -> out, stretch P95, mean_vis, haus_vis
(bench-score against the raw input), seconds; with --tex also the texture PSNR of tex_err.py (overall and near
UV seams). Writes <work-dir>/rows.json. PUBLIC models only.
"""
import json, os, subprocess, sys, time

RAW = os.path.expanduser("~/.cache/fymesher-bench/raw")
MODELS = {
    "khr-flight-helmet": f"{RAW}/khr-flight-helmet/FlightHelmet.gltf",
    "khr-lantern": f"{RAW}/khr-lantern/Lantern.glb",
    "khr-boombox": f"{RAW}/khr-boombox/BoomBox.glb",
    "arena-spar3d-fox": f"{RAW}/arena-spar3d-fox/a_fox.glb",
}
WELD_ONLY_CLEAN = {
    "weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
    "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
    "seal": False, "passes": 1,
}


def run(cmd):
    full = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"] + cmd
    t0 = time.perf_counter()
    p = subprocess.run(full, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {' '.join(cmd)}\n{p.stderr[:2000]}")
    return p.stdout, time.perf_counter() - t0


def main():
    cli, work, modes = sys.argv[1], sys.argv[2], sys.argv[3]
    args = sys.argv[4:]
    names = list(MODELS)
    pcts = [25, 10]
    tex = "--tex" in args
    for i, a in enumerate(args):
        if a == "--models":
            names = args[i + 1].split(",")
        if a == "--pcts":
            pcts = [int(x) for x in args[i + 1].split(",")]
    modes = [m for m in modes.split(";")]
    os.makedirs(work, exist_ok=True)
    rows = []
    hdr = f"{'model':18} {'pct':>3} {'mode':10} {'faces/target':>13} {'flips':>5} {'opened':>6} {'seam len in->out':>22} {'seam e':>11} {'str95':>6} {'mean_vis':>9} {'haus_vis':>9} {'sec':>6} {'texPSNR':>7} {'seamPSNR':>8}"
    print(hdr, flush=True)
    for name in names:
        path = MODELS[name]
        probe = os.path.join(work, f"{name}_probe.json")
        json.dump({"recipe": 1, "id": "probe", "load": {"weld": {"mode": "raw"}},
                   "steps": [{"do": "save", "id": "o", "path": "raw.glb"}]}, open(probe, "w"))
        out, _ = run([cli, "run", probe, path, "-o", os.path.join(work, f"{name}_raw"), "--attributes"])
        f_raw = json.loads(out)["faces_in"]
        for pct in pcts:
            target = max(4, int(f_raw * pct / 100))
            for mode in modes:
                mname, _, mjson = mode.partition("=")
                qem = {"target_faces": target}
                if mname != "plain":
                    qem["attributes"] = json.loads(mjson or "{}")
                rec = os.path.join(work, f"{name}_{pct}_{mname}.json")
                json.dump({"recipe": 1, "id": f"a5_{pct}", "load": {"weld": {"mode": "raw"}},
                           "steps": [{"do": "run", "id": "c", "module": "clean.t210", "params": WELD_ONLY_CLEAN},
                                     {"do": "run", "id": "d", "module": "decimate.qem", "params": qem},
                                     {"do": "save", "id": "o", "path": "out.glb"}]}, open(rec, "w"))
                odir = os.path.join(work, f"{name}_{pct}_{mname}")
                cmd = [cli, "run", rec, path, "-o", odir] + ([] if mname == "plain" else ["--attributes"])
                out, sec = run(cmd)
                j = json.loads(out)
                glb = os.path.join(odir, "out.glb")
                sc, _ = run([cli, "bench-score", path, glb])
                m = json.loads(sc).get("metrics", {})
                row = dict(model=name, pct=pct, mode=mname, target=target, sec=round(sec, 3),
                           mean_vis=m.get("mean_vis"), haus_vis=m.get("haus_vis"))
                if mname == "plain":
                    inf, _ = run([cli, "info", glb])
                    row["faces"] = json.loads(inf)["topology"]["faces"]
                else:
                    d = j["decimate"][0]
                    at = d["attributes"]
                    row.update(faces=d["faces_out"], flips=at["uv_flips_out"], opened=at.get("opened_seams"),
                               seam_len_in=at["seam_length_in"], seam_len_out=at["seam_length_out"],
                               seam_edges_in=at["seam_edges_in"], seam_edges_out=at["seam_edges_out"],
                               stretch_p95=at["stretch_p95"], passes=len(at["passes"]))
                if tex and mname != "plain":
                    pr = subprocess.run(["timeout", "-s", "KILL", "600", "python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex_err.py"), path, glb, "--n", "100000"],
                                        capture_output=True, text=True, stdin=subprocess.DEVNULL)
                    lines = (pr.stdout or pr.stderr or "").strip().splitlines()
                    try:
                        tj = json.loads(lines[-1])
                        row.update(tex_psnr=tj["psnr"], seam_psnr=tj["seam_psnr"])
                    except (IndexError, ValueError, KeyError):
                        row.update(tex_psnr=f"ERR rc={pr.returncode}", seam_psnr=None)
                rows.append(row)
                g = row.get
                sl = "" if mname == "plain" else f"{g('seam_len_in'):.2f}->{g('seam_len_out'):.2f}"
                se = "" if mname == "plain" else f"{g('seam_edges_in')}->{g('seam_edges_out')}"
                s95 = f"{g('stretch_p95'):.3f}" if g('stretch_p95') else ""
                print(f"{name:18} {pct:>3} {mname:10} {str(g('faces'))+'/'+str(target):>13} {str(g('flips','')):>5} {str(g('opened','')):>6} {sl:>22} {se:>11} "
                      f"{s95:>6} {g('mean_vis'):9.3e} {g('haus_vis'):9.3e} {sec:6.2f} {str(g('tex_psnr', '')):>7} {str(g('seam_psnr', '')):>8}", flush=True)
                json.dump(rows, open(os.path.join(work, "rows.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
