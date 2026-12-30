#!/usr/bin/env python3
"""FYM-KL1 measurement harness: the aggressive LOD route against today's `--route bake` and the voxel ladder + uv + bake.

    python scripts/lod/study/kl1_study.py arms   --name N --in IN --faces a,b,c --work ROOT --tex T --fymesher CLI \
        [--arms aggressive,bake,voxel]
    python scripts/lod/study/kl1_study.py render --name N --in IN --work ROOT [--extra LABEL=PATH ...]
    python scripts/lod/study/kl1_study.py score  --name N --work ROOT --fymesher CLI        (needs flip-evaluator)
    python scripts/lod/study/kl1_study.py table  --work ROOT --out OUT.md [--names a,b]

Every step is resumable (finished work is skipped) and runs one heavy process at a time. arms: `make_lods.py --route
aggressive` and `--route bake` (wall time + peak RSS by /usr/bin/time -v), and `fymesher voxel IN --budgets` + `fymesher
uv` + `scripts/bake/bake.py` (cage auto). render: the FYM-RD1 renderer (scripts/rd/_blender_rd_render.py: 12 views x 3
light rigs, source = IN). score: masked PSNR / FLIP / silhouette IoU (scripts/rd/run_rd.image_scores) + `fymesher info`
facts + the bake reports' ray_miss_pct. table: the pre-registered pass line (FYM-KL1 hand-back): budget reached
(faces <= target x 1.02), max ray miss < 2 %, watertight, lit PSNR no more than 1 dB below `--route bake` where bake
reaches the budget. The harness never loads a mesh in Python.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MAKE = REPO / "scripts" / "lod" / "make_lods.py"
BAKE = REPO / "scripts" / "bake" / "bake.py"
RD = REPO / "scripts" / "rd"
PY = os.environ.get("KL1_PYTHON", sys.executable)
TOL = 2.0


def sh(cmd: list, timeout: int, log: Path | None = None) -> tuple[int, float]:
    t0 = time.perf_counter()
    with open(log, "w") if log else open(os.devnull, "w") as f:
        try:
            rc = subprocess.run(["timeout", "-s", "KILL", str(timeout)] + [str(c) for c in cmd], stdout=f,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        except OSError:
            rc = 127
    return rc, time.perf_counter() - t0


def jload(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def jdump(p: Path, o: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, sort_keys=True))


def time_v(path: Path) -> dict:
    out = {}
    try:
        for line in path.read_text().splitlines():
            if "Maximum resident set size" in line:
                out["peak_rss_mb"] = round(int(line.split(":")[-1]) / 1024, 1)
            if "Elapsed (wall clock)" in line:
                t = line.split("): ")[-1].strip().split(":")
                out["wall_s"] = round(sum(float(x) * 60 ** i for i, x in enumerate(reversed(t))), 1)
    except OSError:
        pass
    return out


def run_route(route: str, a, wd: Path) -> None:
    out = wd / route
    if (out / "lods.json").is_file():
        return
    tv = wd / f"{route}.time"
    rc, _ = sh(["/usr/bin/time", "-v", "-o", tv, "prlimit", "--as=12000000000", PY, MAKE, "--in", a.inp, "--out", out,
                "--faces", a.faces, "--route", route, "--tex", a.tex, "--fymesher", a.fymesher, "--force"], 14400,
               wd / f"{route}.log")
    jdump(wd / f"{route}.run.json", {"rc": rc, **time_v(tv)})


def run_voxel(a, wd: Path) -> None:
    vd = wd / "voxel"
    if (vd / "voxel.json").is_file():
        return
    vd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rc, _ = sh(["prlimit", "--as=12000000000", a.fymesher, "voxel", a.inp, "--budgets", a.faces, "-o", vd / "ladder"],
               1800, vd / "voxel.log")
    rows = []
    for i, f in enumerate(a.faces.split(",")):
        low = vd / "ladder" / f"lod{i}.glb"
        row: dict[str, Any] = {"name": f"LOD{i + 1}", "target": int(f), "voxel_rc": rc}
        if low.is_file():
            uvm = vd / f"lod{i}_uv.glb"
            row["uv_rc"], _ = sh([a.fymesher, "uv", low, "-o", uvm, "--texture-size", a.tex, "--margin-px", 8], 1800)
            if uvm.is_file():
                row["bake_rc"], _ = sh([PY, BAKE, "--high", a.inp, "--low", uvm, "--out", vd / f"bake{i}", "--size",
                                        a.tex, "--unwrap", "none"], 7200, vd / f"bake{i}.log")
                mesh = vd / f"bake{i}" / "low_baked.glb"
                if mesh.is_file():
                    row["file"] = str(mesh)
        rows.append(row)
    jdump(vd / "voxel.json", {"rc": rc, "seconds": round(time.perf_counter() - t0, 1), "lods": rows})


def cmd_arms(a) -> int:
    wd = Path(a.work) / a.name
    wd.mkdir(parents=True, exist_ok=True)
    jdump(wd / "input.json", {"in": str(a.inp), "faces": a.faces, "tex": a.tex})
    for arm in a.arms.split(","):
        if arm in ("aggressive", "bake"):
            run_route(arm, a, wd)
        elif arm == "voxel":
            run_voxel(a, wd)
    return 0


def candidates(wd: Path) -> list[dict]:
    out = []
    for route in ("aggressive", "bake"):
        doc = jload(wd / route / "lods.json")
        for e in (doc or {}).get("lods", [])[1:]:
            if e.get("file"):
                out.append({"name": f"{route}_{e['name']}", "arm": route, "lod": e["name"], "target": e["target"],
                            "path": str(wd / route / e["file"]), "entry": e})
    vx = jload(wd / "voxel" / "voxel.json") or {}
    for r in vx.get("lods", []):
        if r.get("file"):
            out.append({"name": f"voxel_{r['name']}", "arm": "voxel", "lod": r["name"], "target": r["target"],
                        "path": r["file"], "bake_report": str(Path(r["file"]).parent / "bake_report.json")})
    for x in jload(wd / "extra.json", []) or []:
        out.append({"name": f"extra_{x['label']}", "arm": "extra", "lod": x["label"], "target": None, "path": x["path"]})
    return out


def cmd_render(a) -> int:
    wd = Path(a.work) / a.name
    if a.extra:
        jdump(wd / "extra.json", [{"label": e.split("=", 1)[0], "path": e.split("=", 1)[1]} for e in a.extra])
    cs = [{"name": "ref"}] + [{"name": c["name"], "path": c["path"]} for c in candidates(wd)]
    todo = [c for c in cs if not (wd / "render" / c["name"] / "info.json").is_file()]
    sys.path.insert(0, str(RD))
    for i in range(0, len(todo), 12):
        jp = wd / f"render_job_{i}.json"
        jdump(jp, {"source": str(a.inp), "res": 384, "samples": 16, "clay": False, "out": str(wd / "render"),
                   "cands": todo[i:i + 12]})
        ud = Path(os.environ.get("TMPDIR", str(wd))) / "kl1_blender_user"
        ud.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, BLENDER_USER_RESOURCES=str(ud), BLENDER_USER_CONFIG=str(ud / "config"),
                   BLENDER_USER_SCRIPTS=str(ud / "scripts"))
        cmd = ["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "1800", "prlimit", "--as=10000000000",
               os.environ.get("BLENDER_BIN", "blender"), "-b", "--factory-startup", "-P",
               str(RD / "_blender_rd_render.py"), "--", str(jp)]
        with open(wd / f"render_{i}.log", "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env).returncode
        print(f"render {a.name} batch {i}: rc {rc}", file=sys.stderr)
    return 0


def mesh_facts(cli: str, mesh: str) -> dict:
    p = subprocess.run(["timeout", "-s", "KILL", "900", cli, "info", mesh], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    try:
        d = json.loads(p.stdout)
        w = d["watertight"]
        return {"faces": w["faces"], "components": d["topology"]["components"], "watertight": w["watertight"],
                "boundary_edges": w["boundary_edges"], "nonmanifold_edges": w["nonmanifold_edges"]}
    except (ValueError, KeyError):
        return {}


def ray_miss(c: dict, wd: Path) -> dict | None:
    if c["arm"] == "voxel":
        rep = jload(Path(c["bake_report"])) or {}
    elif c["arm"] == "aggressive":
        return ((c["entry"].get("candidates") or {}).get("aggressive") or {}).get("report", {}).get("ray_miss_pct")
    elif c["arm"] == "bake":
        rep = jload(wd / "bake" / "work" / c["lod"] / "bake" / "bake" / "bake_report.json") or {}
    else:
        return None
    return {k: v.get("ray_miss_pct") for k, v in (rep.get("maps") or {}).items() if isinstance(v, dict)}


def cmd_score(a) -> int:
    wd = Path(a.work) / a.name
    sys.path[:0] = [str(RD), str(REPO / "scripts" / "bake" / "study"), str(REPO / "scripts" / "lod")]
    import run_rd  # noqa: E402
    sc = jload(wd / "scores.json", {}) or {}
    for c in candidates(wd):
        if c["name"] in sc and not a.force:
            continue
        r = {k: c[k] for k in ("arm", "lod", "target", "path")}
        r.update(mesh_facts(a.fymesher, c["path"]))
        r["ray_miss_pct"] = ray_miss(c, wd)
        if (wd / "render" / c["name"] / "info.json").is_file():
            try:
                r.update(run_rd.image_scores(wd / "render" / "ref", wd / "render" / c["name"]))
            except Exception as e:  # noqa: BLE001 - a missing view is a row note, not a crash
                r["score_error"] = f"{type(e).__name__}: {e}"[:200]
        sc[c["name"]] = r
        jdump(wd / "scores.json", sc)
    for route in ("aggressive", "bake"):
        sc[f"_{route}_run"] = jload(wd / f"{route}.run.json")
    sc["_voxel_run"] = {k: v for k, v in (jload(wd / "voxel" / "voxel.json") or {}).items() if k != "lods"}
    jdump(wd / "scores.json", sc)
    return 0


def passes(r: dict, bake: dict | None) -> tuple[bool, list[str]]:
    why = []
    t = r.get("target")
    if not (t and r.get("faces") is not None and r["faces"] <= t * (1 + TOL / 100)):
        why.append("budget")
    rm = [v for v in (r.get("ray_miss_pct") or {}).values() if v is not None]
    if not rm or max(rm) >= 2.0:
        why.append("ray_miss")
    if not r.get("watertight"):
        why.append("watertight")
    if bake and bake.get("faces") is not None and bake["faces"] <= bake["target"] * (1 + TOL / 100):
        if r.get("psnr_mean") is None or bake.get("psnr_mean") is None or r["psnr_mean"] < bake["psnr_mean"] - 1.0:
            why.append("psnr_vs_bake")
    return not why, why


def cmd_table(a) -> int:
    root = Path(a.work)
    names = a.names.split(",") if a.names else sorted(p.name for p in root.iterdir() if (p / "scores.json").is_file())
    lines = ["| model | LOD | target | arm | faces | comps | watertight | max ray miss % | PSNR mean / worst | FLIP | "
             "sil IoU min | pass (why not) |", "|---|---|---:|---|---:|---:|---|---:|---|---:|---:|---|"]
    rows_all = []
    for n in names:
        sc = jload(root / n / "scores.json", {}) or {}
        for k, r in sorted(sc.items()):
            if k.startswith("_"):
                continue
            bake = sc.get(f"bake_{r['lod']}")
            ok, why = passes(r, bake) if r["arm"] != "extra" else (None, [])
            rm = [v for v in (r.get("ray_miss_pct") or {}).values() if v is not None]
            rows_all.append(dict(r, model=n, passed=ok, why=why))
            lines.append(f"| {n} | {r['lod']} | {r.get('target') or '-'} | {r['arm']} | {r.get('faces')} | "
                         f"{r.get('components')} | {r.get('watertight')} | {max(rm) if rm else '-'} | "
                         f"{r.get('psnr_mean')} / {r.get('psnr_worst')} | {r.get('flip_mean')} | {r.get('sil_iou_min')} | "
                         f"{'-' if ok is None else ('PASS' if ok else 'fail: ' + ','.join(why))} |")
        for route in ("aggressive", "bake"):
            run = sc.get(f"_{route}_run") or {}
            lines.append(f"| {n} | run | | {route} | rc {run.get('rc')} | | | | wall {run.get('wall_s')} s | "
                         f"| | peak RSS {run.get('peak_rss_mb')} MB |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    jdump(Path(a.out).with_suffix(".json"), rows_all)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("arms", "render", "score", "table"))
    ap.add_argument("--name")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--faces")
    ap.add_argument("--work", required=True)
    ap.add_argument("--tex", type=int, default=1024)
    ap.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""))
    ap.add_argument("--arms", default="aggressive,bake,voxel")
    ap.add_argument("--extra", action="append", default=None, metavar="LABEL=PATH")
    ap.add_argument("--out")
    ap.add_argument("--names")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    return {"arms": cmd_arms, "render": cmd_render, "score": cmd_score, "table": cmd_table}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
