#!/usr/bin/env python3
"""FYM-FS4 step 5 evidence: the template spike's model set x 3 levels through the function search with the
`template` family (terms/characters.py), against the best existing quad arm (`fymesher remesh --mode quad`, route A
all-quad) and plain `fymesher decimate` at the same triangle count.

Per cell: accepted template (or declined), the term's common loss, loops around each template feature (closed quad
loops, terms/loops_measure.py) for ours and for the quad arm (decimate: triangles, 0 by definition), quad share,
irregular vertices (interior valence != 4), watertight verdict (WATERTIGHT RULE), mean two-way distance to the input
(`fymesher dist`, share of the bbox diagonal), seconds. Negatives / clothed: accept or decline only.

    python3 bench_characters.py --fymesher BIN --models-dir DIR --out DIR [--only a,b] [--levels 1500,6000,20000]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import characters as C  # noqa: E402
import terms.loops_measure as LM  # noqa: E402

BENCH = Path.home() / ".cache" / "fymesher-bench"
# (short, path, group): the spike's set (TEMPLATE_LIBRARY_v0 section 4) minus the two procedural primitives
MODELS = [
    ("lincoln_mask", "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb", "pos"),
    ("helen_keller_bust", "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", "pos"),
    ("synth_human_head", "@synth_human_head.obj", "pos"),
    ("synth_stylized_head", "@synth_stylized_head.obj", "pos"),
    ("synth_body_01", "@synth_body_01_apose.obj", "pos"),
    ("synth_body_02", "@synth_body_02_contrapposto.obj", "pos"),
    ("synth_body_03", "@synth_body_03_stride.obj", "pos"),
    ("synth_hand", "@synth_hand.obj", "pos"),
    ("poseable_hand", "raw/t10k-444166-poseable-hand/444166.obj", "pos"),
    ("synth_foot", "@synth_foot.obj", "pos"),
    ("synth_animal_head", "@synth_animal_head.obj", "pos"),
    ("synth_quadruped", "@synth_quadruped_body.obj", "pos"),
    ("diane_louvre", "raw/obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb", "clothed"),
    ("northern_warrior", "converted/t10k-79093-northern-warrior.obj", "clothed"),
    ("nerdy_bear", "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb", "neg"),
    ("coast_rocks", "raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf", "neg"),
    ("flight_helmet", "raw/khr-flight-helmet/FlightHelmet.gltf", "neg"),
    ("gopro_clamp", "converted/t10k-1483721-gopro-longboard-clamp.obj", "neg"),
    ("bunny", "raw/stanford-bunny/bun_zipper.ply", "neg"),
    ("flipflops", "raw/gso-reef-star-cushion-flipflops-size-8-black/model.obj", "neg"),
]


def topo(V: np.ndarray, faces: list[list[int]]) -> dict[str, float]:
    """Quad share and irregular interior vertices (valence != 4) of a polygon mesh."""
    nq = sum(1 for f in faces if len(f) == 4)
    c: Counter = Counter()
    for f in faces:
        for i in range(len(f)):
            a, b = int(f[i]), int(f[(i + 1) % len(f)])
            c[(a, b) if a < b else (b, a)] += 1
    val = np.zeros(len(V), int)
    bnd = np.zeros(len(V), bool)
    for (a, b), n in c.items():
        val[a] += 1
        val[b] += 1
        if n == 1:
            bnd[a] = bnd[b] = True
    used = val > 0
    inner = used & ~bnd
    irr = int(((val != 4) & inner).sum())
    return {"faces": len(faces), "quad_share": round(nq / max(1, len(faces)), 4),
            "tris_equiv": int(sum(len(f) - 2 for f in faces)), "irregular": irr,
            "irregular_share": round(irr / max(1, int(inner.sum())), 4)}


def dist(cli: Path, ref: Path, cand: Path) -> dict[str, float] | None:
    r = subprocess.run([str(cli), "dist", str(ref), str(cand), "--samples", "100000"], capture_output=True, text=True,
                       timeout=900)
    if r.returncode != 0:
        return None
    d = json.loads(r.stdout)
    diag = float(d["bbox_diag"])
    D = d["distance"]
    return {"mean_rel": round(0.5 * (D["ref_to_cand"]["mean"] + D["cand_to_ref"]["mean"]) / diag, 7),
            "haus_rel": round(float(D["hausdorff"]) / diag, 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fymesher", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, required=True, help="the spike's synthetic_library directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--levels", default="1500,6000,20000")
    ap.add_argument("--purpose", default="general")
    a = ap.parse_args()
    os.environ["FYMESHER_BIN"] = str(a.fymesher)
    levels = [int(x) for x in a.levels.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    rows_p = a.out / "characters_bench.json"
    rows = json.loads(rows_p.read_text()) if rows_p.is_file() else []
    done = {(r["model"], r["level"]) for r in rows}
    only = set(a.only.split(",")) if a.only else None
    for short, rel, group in MODELS[:40]:
        if only and short not in only:
            continue
        if any(m == short for m, _ in done):
            continue
        inp = a.models_dir / rel[1:] if rel.startswith("@") else BENCH / rel
        if not inp.is_file():
            rows.append({"model": short, "group": group, "level": None, "error": f"input missing: {rel}"})
            continue
        md = a.out / short
        t0 = time.perf_counter()
        try:
            doc = C.run(inp, md, levels if group == "pos" else levels[:1], a.purpose, a.fymesher, True)
        except Exception as e:  # one model's failure is a row, not the end of the bench
            rows.append({"model": short, "group": group, "level": None, "error": f"{type(e).__name__}: {e}"[:300]})
            rows_p.write_text(json.dumps(rows, indent=1, default=float) + "\n")
            continue
        acc = doc["template_accepted"]
        loss = {t["family"]: round(t["loss_h"], 4) for t in doc["terms"] if t["family"] == "template"}
        ref = md / "work" / "input_welded.obj"
        for lv in doc["levels"]:
            row = {"model": short, "group": group, "level": lv["level"], "accepted": acc, "template_loss_h": loss,
                   "gate_fits": [(f["template"], f["accepted_by_gate"]) for f in doc["template_fits"]],
                   "partial_split": [s.get("split") for s in doc["partial_split"]],
                   "seconds_total_model": doc["seconds"]}
            tl = (lv.get("template") or [None])[0]
            # our output for the level: joined mesh, else the template's own quads when the template is the only
            # term of a fully explained single region, else the engine's level mesh
            name = lv["level"]
            cand = md / f"level_{name}.obj"
            kind = "engine"
            if tl and tl.get("join", {}).get("joined"):
                cand, kind = md / f"level_{name}_joined.obj", "joined"
            elif tl and (md / f"level_{name}_quads.obj").is_file() and lv["residual"].get("faces_in", 0) == 0:
                cand, kind = md / f"level_{name}_quads.obj", "template_quads"
            row["ours_kind"] = kind
            if tl:
                row.update(plan=tl["plan"], loops_kept_template=tl["loops_kept"], features=tl["features"],
                           dropped=tl["dropped"])
            if cand.is_file():
                Vo, Fo = LM.read_poly_obj(cand)
                row["ours"] = topo(Vo, Fo)
                row["ours"]["edges"] = C.edge_stats(Fo)
                row["ours"]["watertight_ok"] = C.watertight_ok(doc["edges_in"], row["ours"]["edges"])
                if tl:
                    row["ours"]["loops"] = LM.count_feature_loops(Vo, Fo, tl["features"])
                if group == "pos" and ref.is_file():
                    row["ours"]["dist"] = dist(a.fymesher, ref, cand)
            if group == "pos" and ref.is_file() and "ours" in row:
                n = int(row["ours"]["tris_equiv"])
                dec = md / f"decimate_{name}.obj"
                t1 = time.perf_counter()
                rr = subprocess.run([str(a.fymesher), "decimate", str(ref), "-o", str(dec), "--target-faces", str(n)],
                                    capture_output=True, text=True, timeout=900)
                if rr.returncode == 0:
                    Vd, Fd = LM.read_poly_obj(dec)
                    row["decimate"] = {**topo(Vd, Fd), "dist": dist(a.fymesher, ref, dec),
                                       "seconds": round(time.perf_counter() - t1, 1),
                                       "watertight_ok": C.watertight_ok(doc["edges_in"], C.edge_stats(Fd))}
                qd = md / f"quad_{name}"
                t1 = time.perf_counter()
                rr = subprocess.run([str(a.fymesher), "remesh", str(ref), "-o", str(qd), "--mode", "quad",
                                     "--target-faces", str(max(4, n // 2))], capture_output=True, text=True, timeout=900)
                qobj = sorted(qd.glob("lod0*quads*.obj")) if qd.is_dir() else []
                if rr.returncode == 0 and qobj:
                    Vq, Fq = LM.read_poly_obj(qobj[0])
                    row["quad_arm"] = {**topo(Vq, Fq), "dist": dist(a.fymesher, ref, qobj[0]),
                                       "seconds": round(time.perf_counter() - t1, 1), "file": qobj[0].name,
                                       "watertight_ok": C.watertight_ok(doc["edges_in"], C.edge_stats(Fq))}
                    if tl:
                        row["quad_arm"]["loops"] = LM.count_feature_loops(Vq, Fq, tl["features"])
                else:
                    row["quad_arm"] = {"rc": rr.returncode, "stderr": rr.stderr.strip()[-200:]}
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("model", "level", "accepted", "ours_kind")}), flush=True)
            rows_p.write_text(json.dumps(rows, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
