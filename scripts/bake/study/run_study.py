"""FYM-B3 bake study driver: one model per call, resumable (every finished step leaves a file that is reused).

    python3 scripts/bake/study/run_study.py --model NAME --work DIR --results DIR --cli FYMESHER \
        [--a3 out/attrs_v03/results.json] [--size 2048] [--pcts 25,10,4] [--arms A1,A2,B1,B2,B3]

Arms per budget (targets = the `target` face counts of the A3 study, so the numbers line up):
  A1  fymesher decimate WITH attributes (UVs carried) + the ORIGINAL texture: the stored A3v output GLB is reused.
  A2  Blender Decimate COLLAPSE with UVs kept + the original texture (the A3 comparator; decimated inside the render).
  B1  fymesher plain decimation chosen by the router (scripts/router/route.py, arbiter k=3; `fymesher decimate` when
      the router produces nothing) + Blender Smart UV + scripts/bake/bake.py (base colour, normal, AO).
  B2  the same B1 mesh + OUR UV map (scripts/spikes/uv via uv_ours.py) + bake.py.
  B3  Blender-only: Blender Decimate COLLAPSE without UV constraint + Smart UV + bake.py.
Then one Blender run renders the source and every arm lit + unlit (6 views, 768 px, A3 scene), and metrics.py scores
each arm against the source. Writes RESULTS/<model>.json (schema in make_table.py).

Blender runs: bake.py takes the `blender` lease itself; prep and render go through `orch-res run blender` here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PY = sys.executable
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

A3_DEFAULT = REPO / "out/attrs_v03/results.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_timed(cmd, timeout=1800, env=None, cwd=None):
    """Run under /usr/bin/time -v; return (rc, wall_s, peak_rss_mb, stdout, stderr)."""
    tf = Path(os.environ.get("TMPDIR", "/tmp")) / f"time_{os.getpid()}.txt"
    full = ["/usr/bin/time", "-v", "-o", str(tf), "timeout", "-s", "KILL", str(timeout)] + [str(c) for c in cmd]
    t0 = time.perf_counter()
    p = subprocess.run(full, capture_output=True, text=True, env=env, cwd=cwd, stdin=subprocess.DEVNULL)
    dt = time.perf_counter() - t0
    rss = None
    if tf.is_file():
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", tf.read_text())
        rss = round(int(m.group(1)) / 1024.0, 1) if m else None
        tf.unlink()
    return p.returncode, round(dt, 2), rss, p.stdout, p.stderr


def blender(job: dict, job_path: Path, timeout=900):
    job_path.write_text(json.dumps(job, indent=1))
    cmd = ["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", str(timeout), "blender", "-b",
           "--factory-startup", "-P", str(HERE / "_blender_study.py"), "--", str(job_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0 or not Path(job["out_json"]).is_file():
        raise RuntimeError(f"blender {job['mode']} rc={p.returncode}: {(p.stdout + p.stderr)[-1500:]}")
    return json.loads(Path(job["out_json"]).read_text())


def source_texture_bytes(path: Path) -> int:
    """Bytes of every image a glTF / GLB references (embedded bufferViews or external files)."""
    data = path.read_bytes()
    if data[:4] == b"glTF":
        jlen = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + jlen])
    else:
        doc = json.loads(data)
    tot = 0
    for im in doc.get("images", []):
        if "bufferView" in im:
            tot += int(doc["bufferViews"][im["bufferView"]]["byteLength"])
        elif "uri" in im and not im["uri"].startswith("data:"):
            f = path.parent / im["uri"]
            tot += f.stat().st_size if f.is_file() else 0
    return tot


def faces_of(cli: str, mesh: Path) -> int:
    p = subprocess.run([cli, "info", str(mesh)], capture_output=True, text=True, timeout=600)
    return int(json.loads(p.stdout)["quality"]["faces"])


TIMEOUT_RCS = frozenset({124, 137, -9})


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _read_json_or_none(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def bake(src: Path, low: Path, out: Path, size: int, unwrap: str, heavy: bool = False) -> dict:
    rep_p = out / "bake_report.json"
    glb_p = out / "low_baked.glb"
    meta_p = out.parent / (out.name + "_meta.json")
    cached = _read_json_or_none(meta_p)
    if cached and rep_p.is_file() and glb_p.is_file() and cached.get("size") == size:
        return cached
    cmd = [PY, str(REPO / "scripts/bake/bake.py"), "--high", str(src), "--low", str(low), "--out", str(out),
           "--size", str(size), "--unwrap", unwrap]
    if heavy:
        cmd = ["orch-res", "run", "heavy", "--"] + cmd
    timeout_s = 3600 if size > 2048 else 1800
    rc, dt, rss, so, se = run_timed(cmd, timeout=timeout_s)
    if rc in TIMEOUT_RCS:
        raise TimeoutError(f"bake timed out after {timeout_s}s (rc={rc})")
    if rc != 0:
        raise RuntimeError(f"bake rc={rc}: {' '.join((so + se)[-800:].split())}")
    if not rep_p.is_file() or not glb_p.is_file():
        raise RuntimeError("bake exited 0 but did not write bake_report.json and low_baked.glb")
    rep = json.loads(rep_p.read_text())
    tex = sum((out / f"{m}.png").stat().st_size
              for m in ("basecolor", "normal", "ao", "metallicRoughness", "emission", "orm")
              if (out / f"{m}.png").is_file())
    meta = {"size": size, "bake_seconds": rep.get("seconds"), "wall": dt, "peak_rss_mb": rss, "tex_bytes": tex,
            "low_faces": rep.get("low_faces"), "warnings": rep.get("warnings", []),
            "uv_overlap_pct": rep.get("uv_overlap_pct"),
            "coverage_pct": rep.get("maps", {}).get("basecolor", {}).get("coverage_pct"),
            "ray_miss_pct": rep.get("maps", {}).get("basecolor", {}).get("ray_miss_pct"),
            "cage": rep.get("cage")}
    _atomic_write_json(meta_p, meta)
    return meta


def b1_mesh(cli: str, src: Path, target: int, d: Path) -> dict:
    meta_p = d / "b1_meta.json"
    cached = _read_json_or_none(meta_p)
    if cached and cached.get("target") == target and cached.get("mesh") and Path(cached["mesh"]).is_file():
        return cached
    rd = d / "route"
    rc, dt, rss, so, se = run_timed([PY, str(REPO / "scripts/router/route.py"), "--in", str(src), "--budget",
                                     str(target), "--out", str(rd), "--k", "3", "--fymesher", cli], timeout=1800)
    if rc in TIMEOUT_RCS:
        raise TimeoutError(f"router timed out (rc={rc})")
    meta = {"target": target, "route_rc": rc, "seconds": dt, "peak_rss_mb": rss}
    mesh = None
    if rc == 0:
        lines = [ln for ln in so.strip().splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("router rc=0 but produced empty stdout")
        j = json.loads(lines[-1])
        mesh, meta["how"] = j["mesh"], f"router:{j['winner']}"
        if not Path(mesh).is_file():
            raise RuntimeError(f"router rc=0 but mesh missing: {mesh}")
    elif rc == 3:
        meta["route_err"] = " ".join((so + se)[-400:].split())
        out = d / "b1_decimate.glb"
        rc2, dt2, rss2, so2, se2 = run_timed([cli, "decimate", str(src), "--target-faces", str(target), "-o", str(out)])
        if rc2 in TIMEOUT_RCS:
            raise TimeoutError(f"fallback decimate timed out (rc={rc2})")
        if rc2 not in (0, 4) or not out.is_file():  # FYM-BH1v: 4 = written over budget
            raise RuntimeError(f"router rc={rc} and decimate rc={rc2}: {' '.join(se2[-400:].split())}")
        mesh, meta["how"] = str(out), "builtin:decimate (router refused)"
        meta["seconds"] = round(dt + dt2, 2)
        meta["peak_rss_mb"] = max(x for x in (rss, rss2) if x is not None)
    else:
        raise RuntimeError(f"router failed rc={rc}: {' '.join((so + se)[-400:].split())}")
    meta["mesh"] = mesh
    meta["faces"] = faces_of(cli, Path(mesh))
    _atomic_write_json(meta_p, meta)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--a3", type=Path, default=A3_DEFAULT)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--pcts", default="25,10,4")
    ap.add_argument("--arms", default="A1,A2,B1,B2,B3")
    a = ap.parse_args(argv)
    arms = a.arms.split(",")
    pcts = a.pcts.split(",")
    a3 = [r for r in json.loads(a.a3.read_text())["rows"] if r["model"] == a.model]
    if not a3:
        print(f"model {a.model} not in {a.a3}", file=sys.stderr)
        return 2
    by_pct = {str(r["pct"]): r for r in a3}
    src = Path(a3[0]["input_path"])
    d = a.work / a.model
    d.mkdir(parents=True, exist_ok=True)
    a.results.mkdir(parents=True, exist_ok=True)
    res_p = a.results / f"{a.model}.json"
    prev = _read_json_or_none(res_p)
    if prev and prev.get("size") == a.size:
        out = prev
        out.setdefault("cells", {})
    else:
        out = {"model": a.model, "cells": {}}
    out.update({"source": f"~/.cache/fymesher-bench/raw/{src.parent.name}/{src.name}", "faces_src": a3[0]["faces_raw"],
                "src_tex_bytes": source_texture_bytes(src), "size": a.size})
    errors: dict[tuple[str, str], dict] = {}
    render_arms = []
    arm_meta: dict[tuple[str, str], dict] = {}

    # B3 geometry: one Blender prep run for all budgets
    b3 = {}
    if "B3" in arms:
        b3_json = d / "b3_prep.json"
        b3 = _read_json_or_none(b3_json) or {}
        if not all(p in b3 and b3[p].get("path") and Path(b3[p]["path"]).is_file() for p in pcts):
            b3_json.unlink(missing_ok=True)
            log(f"{a.model}: B3 prep (Blender decimate, no UV constraint)")
            b3 = blender({"mode": "prep", "input": str(src), "out_dir": str(d), "out_json": str(b3_json),
                          "targets": {p: by_pct[p]["target"] for p in pcts}}, d / "b3_prep_job.json")

    def _err_entry(exc: Exception, prefix: str = "") -> dict:
        msg = " ".join(f"{prefix}{exc}".split())[:300]
        entry: dict = {"error": msg}
        if isinstance(exc, TimeoutError):
            entry["timed_out"] = True
        return entry

    for pct in pcts:
        row = by_pct[pct]
        target = int(row["target"])
        pd_ = d / pct
        pd_.mkdir(exist_ok=True)
        if "A1" in arms:
            g = Path(row["attrs_glb"])
            if g.is_file():
                render_arms.append({"name": f"A1_{pct}", "path": str(g), "materials": "rebind"})
                arm_meta[(pct, "A1")] = {"target_faces": target, "seconds": row["sec_attrs"],
                                         "tex_bytes": out["src_tex_bytes"],
                                         "note": f"stored A3v output; budget_reached={row['budget_reached']}"}
            else:
                errors[(pct, "A1")] = {"error": f"stored A3 output missing: {g}"}
        if "A2" in arms:
            render_arms.append({"name": f"A2_{pct}", "bl_decimate": target})
            arm_meta[(pct, "A2")] = {"target_faces": target, "tex_bytes": out["src_tex_bytes"]}
        b1 = None
        if "B1" in arms or "B2" in arms:
            try:
                log(f"{a.model} {pct}%: B1 mesh (router)")
                b1 = b1_mesh(a.cli, src, target, pd_)
            except Exception as e:  # noqa: BLE001
                err = _err_entry(e, "B1 mesh: ")
                if "B1" in arms:
                    errors[(pct, "B1")] = dict(err)
                if "B2" in arms:
                    errors[(pct, "B2")] = dict(err)
        if "B1" in arms and b1:
            try:
                log(f"{a.model} {pct}%: B1 bake (Smart UV)")
                m = bake(src, Path(b1["mesh"]), pd_ / f"b1_bake_{a.size}", a.size, "smart", heavy=a.size > 2048)
                render_arms.append({"name": f"B1_{pct}", "path": str(pd_ / f"b1_bake_{a.size}" / "low_baked.glb"),
                                    "materials": "own"})
                arm_meta[(pct, "B1")] = {"target_faces": target, "seconds": round(b1["seconds"] + m["wall"], 2),
                                         "decimate_seconds": b1["seconds"],
                                         "bake_seconds": m["bake_seconds"], "tex_bytes": m["tex_bytes"],
                                         "peak_rss_mb": max(x for x in (b1["peak_rss_mb"], m["peak_rss_mb"]) if x),
                                         "note": f"{b1['how']}; overlap {m['uv_overlap_pct']}%", "bake": m}
            except Exception as e:  # noqa: BLE001
                errors[(pct, "B1")] = _err_entry(e)
        if "B2" in arms and b1:
            try:
                uv_obj = pd_ / "b2_uv.obj"
                um_p = uv_obj.with_suffix(".json")  # written by uv_ours.py last, after the OBJ
                um = _read_json_or_none(um_p)
                if not (um and uv_obj.is_file()):
                    log(f"{a.model} {pct}%: B2 UVs (scripts/spikes/uv)")
                    rc, dt, rss, so, se = run_timed([PY, str(HERE / "uv_ours.py"), "--low", b1["mesh"], "--high", str(src),
                                                     "--out", str(uv_obj), "--fymesher", a.cli, "--atlas", str(a.size)],
                                                    timeout=3600)
                    if rc in TIMEOUT_RCS:
                        raise TimeoutError(f"uv_ours timed out (rc={rc})")
                    um = _read_json_or_none(um_p)
                    if rc != 0 or not um or not uv_obj.is_file():
                        raise RuntimeError(f"uv_ours rc={rc}: {' '.join((so + se)[-600:].split())}")
                log(f"{a.model} {pct}%: B2 bake")
                m = bake(src, uv_obj, pd_ / f"b2_bake_{a.size}", a.size, "none", heavy=a.size > 2048)
                render_arms.append({"name": f"B2_{pct}", "path": str(pd_ / f"b2_bake_{a.size}" / "low_baked.glb"),
                                    "materials": "own"})
                arm_meta[(pct, "B2")] = {"target_faces": target, "seconds": round(b1["seconds"] + um["seconds"] + m["wall"], 2),
                                         "uv_seconds": um["seconds"], "bake_seconds": m["bake_seconds"],
                                         "tex_bytes": m["tex_bytes"],
                                         "peak_rss_mb": max(x for x in (b1["peak_rss_mb"], um["peak_rss_mb"], m["peak_rss_mb"]) if x),
                                         "note": f"{b1['how']}; overlap {m['uv_overlap_pct']}%", "bake": m}
            except Exception as e:  # noqa: BLE001
                errors[(pct, "B2")] = _err_entry(e)
        if "B3" in arms:
            try:
                g = Path(b3[pct]["path"])
                log(f"{a.model} {pct}%: B3 bake (Smart UV)")
                m = bake(src, g, pd_ / f"b3_bake_{a.size}", a.size, "smart", heavy=a.size > 2048)
                render_arms.append({"name": f"B3_{pct}", "path": str(pd_ / f"b3_bake_{a.size}" / "low_baked.glb"),
                                    "materials": "own"})
                arm_meta[(pct, "B3")] = {"target_faces": target, "seconds": round(b3[pct]["seconds"] + m["wall"], 2),
                                         "bake_seconds": m["bake_seconds"], "tex_bytes": m["tex_bytes"],
                                         "peak_rss_mb": m["peak_rss_mb"], "note": f"overlap {m['uv_overlap_pct']}%",
                                         "bake": m}
            except Exception as e:  # noqa: BLE001
                errors[(pct, "B3")] = _err_entry(e)

    rdir = d / f"render_{a.size}"
    info_p = d / f"render_{a.size}.json"
    if render_arms:
        log(f"{a.model}: render {len(render_arms)} arms lit + unlit")
        info = blender({"mode": "render", "input": str(src), "render_dir": str(rdir), "out_json": str(info_p),
                        "arms": render_arms, "res": 768, "samples": 16}, d / f"render_{a.size}_job.json", timeout=1800)
        for ra in render_arms:
            arm, pct = ra["name"].split("_")
            c = dict(arm_meta.get((pct, arm), {}))
            c.update(info.get(ra["name"], {}))
            if arm == "A2":
                c["seconds"] = c.get("seconds")
            c["lit"] = metrics.compare_dirs(rdir / "lit" / "input", rdir / "lit" / ra["name"])
            c["unlit"] = metrics.compare_dirs(rdir / "unlit" / "input", rdir / "unlit" / ra["name"])
            out["cells"].setdefault(pct, {})[arm] = c
    for (pct, arm), err in errors.items():
        out["cells"].setdefault(pct, {})[arm] = err
    out["render_dir"] = str(rdir)
    _atomic_write_json(res_p, out)
    log(f"{a.model}: done; errors={len(errors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
