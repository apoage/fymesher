#!/usr/bin/env python3
"""Build the synthetic benchmark set (FYM-L3) deterministically: every shape of shapes.py as a clean ('artist') mesh +
ground truth, and a 'generated-like' copy made by degrade.py (preset 'generated', UNCALIBRATED magnitudes).

usage:
  python3 scripts/bench/gen/build_set.py [--dest DIR] [--class C] [--max-items N] [--quick] [--jobs J]
  python3 scripts/bench/gen/build_set.py --plan            print the plan (no build): items and class counts
  python3 scripts/bench/gen/build_set.py --write-manifest  full build + rewrite scripts/bench/manifest/synthetic_v3.json

--dest default: $FYMESHER_BENCH_DIR/synthetic, else ~/.cache/fymesher-bench/synthetic (never inside the repo).
Output layout (paths in the manifest are relative to --dest):
  meshes/<item>.glb        clean or degraded mesh (GLB: float32 positions, uint32 indices; `fymesher info` loads it)
  truth/<shape>.truth.json ground truth: program, construction, relations, feature curves, volume, labels
  logs/<item>.log.json     degrader log (generated-like items): every op, its magnitude, the broken relations
  manifest.json            the manifest of what was built (same format as the committed one)
Two runs give byte-identical files (asserted by python/fymesher_py_tests/test_bench_synthetic.py).

Labels (FYM-L3s): `classes` from the MEASURED visible-surface shares of the clean design (surface.py, stored as
`surface_shares`; rule design.classes_from_shares): every build measures them; the plan (--plan, --class, --quick
selection) uses the committed manifest's classes so it needs no geometry. `defects` from the MEASURED topology of the
built mesh (topology.py: clean meshes in finalize, generated-like ones in the degrader log) plus the geometric ops that
had an effect. design_id (the sign-test unit) = design.design_partition over the full set: a full build computes it, a
partial build (--quick / --class / --max-items) copies it from the committed manifest.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # determinism + no oversubscription
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from _safety import UnsafeDest, check_output_dir, fresh, safe_file  # noqa: E402
from degrade import CALIBRATION, degrade, preset_ops  # noqa: E402
import design  # noqa: E402
from design import design_partition  # noqa: E402
from geom import dumps, rng_of, seed_of, write_mesh  # noqa: E402
from shapes import (CLASSES, committed_classes, design_key, finalize, parse_id, shape_classes, shape_ids,  # noqa: E402
                    variant)

MANIFEST = REPO / "scripts" / "bench" / "manifest" / "synthetic_v3.json"
FORMAT = "fymesher-synthetic-manifest/3"
SET = "synthetic_v3"
ROUTER_MAX_BUDGET = 5000  # ROUTER_v02 5.5 budgets {100, 500, 2000, 5000}
TRIS_MIN, TRIS_MAX = 2 * ROUTER_MAX_BUDGET, 200000  # review S4: every item can be reduced at every budget
QUICK_PER_CLASS = 2  # FYM-L3s: generated-like items are >= 10k triangles now; keeps the pytest module < 60 s


def default_dest() -> Path:
    env = os.environ.get("FYMESHER_BENCH_DIR")
    return (Path(env) if env else Path.home() / ".cache" / "fymesher-bench") / "synthetic"


def gen_target(sid) -> int:
    """Triangle target of the generated-like copy: log-uniform in [10k, 200k], seeded by the shape id."""
    r = rng_of("target", sid)
    return int(round(np.exp(r.uniform(np.log(TRIS_MIN), np.log(TRIS_MAX)))))


def _measure_classes(sid):
    return sid, shape_classes(sid, fresh=True)


def plan(missing="measure", jobs=1):
    """Deterministic item list. Classes: the committed manifest's (no geometry built); a shape missing there is
    measured (missing="measure", in `jobs` processes) or left with no classes (missing="empty": a full build, which
    measures every shape anyway)."""
    known = committed_classes()
    todo = [s for s in shape_ids() if s not in known]
    fresh = {}
    if todo and missing == "measure":
        if jobs > 1:
            with get_context("fork").Pool(jobs) as pool:
                fresh = dict(pool.map(_measure_classes, todo))
        else:
            fresh = dict(map(_measure_classes, todo))
    items = []
    for sid in shape_ids():
        fam, k = parse_id(sid)
        shape = {"shape_id": sid, "family": fam, "variant": k, "design_key": design_key(fam, k)}
        classes = list(known[sid]) if sid in known else fresh.get(sid, [])
        dv = variant(fam, k)
        items.append(dict(shape, id=f"{sid}__clean", generator="scripts/bench/gen/shapes.py", params=dv, seed=0,
                          labels={"classes": classes, "provenance": "synthetic-clean"},
                          mesh=f"meshes/{sid}__clean.glb", truth=f"truth/{sid}.truth.json", log=None))
        seed = seed_of("gen", sid) % (1 << 31)
        ops = preset_ops("generated", seed)
        target = gen_target(sid)
        items.append(dict(shape, id=f"{sid}__gen", generator="scripts/bench/gen/degrade.py",
                          params={"preset": "generated", "ops": list(ops), "remesh.target_tris": target}, seed=seed,
                          labels={"classes": classes, "provenance": "synthetic-generated-like"},
                          mesh=f"meshes/{sid}__gen.glb", truth=f"truth/{sid}.truth.json",
                          log=f"logs/{sid}__gen.log.json"))
    return json.loads(json.dumps(items))  # plain JSON values (tuples -> lists), as the manifest stores them


def quick_ids(items):
    """--quick: per class the QUICK_PER_CLASS shapes with the smallest generated-like target (cheap, still real)."""
    tgt = {it["shape_id"]: it["params"]["remesh.target_tris"] for it in items if it["log"]}
    chosen = []
    for c in CLASSES:
        sids = sorted({it["shape_id"] for it in items if c in it["labels"]["classes"]}, key=lambda s: (tgt[s], s))
        for s in sids[:QUICK_PER_CLASS]:
            if s not in chosen:
                chosen.append(s)
    return chosen


def class_counts(items):
    out = {}
    for c in CLASSES:
        inn = [it for it in items if c in it["labels"]["classes"]]
        sh = {it["shape_id"] for it in inn}
        out[c] = {"shapes": len(sh), "items": len(inn), "out_of_class_items": len(items) - len(inn)}
        if all(it.get("design_id") for it in inn):
            out[c]["distinct_designs"] = len({it["design_id"] for it in inn})
    return out


def defect_counts(items):
    out = {}
    for it in items:
        for d in it["labels"].get("defects", []):
            k = out.setdefault(d, {"synthetic-clean": 0, "synthetic-generated-like": 0})
            k[it["labels"]["provenance"]] += 1
    return dict(sorted(out.items()))


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def build_shape(args):
    sid, dest, shape_items = args
    dest = Path(dest)
    t0 = time.time()
    truth, V, F = finalize(sid)
    tb = dumps(truth).encode()
    fresh(dest / "truth" / f"{sid}.truth.json").write_bytes(tb)
    res = []
    design = {"signature": truth["design"]["signature"], "features": truth["design"]["features"]}
    for it in shape_items:
        if it["log"] is None:
            data = write_mesh(fresh(dest / it["mesh"]), V, F)
            res.append({"id": it["id"], "tris": int(len(F)), "sha256": _sha(data), "truth_sha256": _sha(tb),
                        "defects": truth["defects"], "topology": truth["clean"]["topology"], "design": design,
                        "classes": truth["classes"], "surface_shares": truth["surface_shares"]})
        else:
            ops = {o: {} for o in it["params"]["ops"]}
            tgt = it["params"]["remesh.target_tris"]
            for _ in range(4):  # the remesh can undershoot its target (double skin, thin walls): raise it until the
                # output keeps >= TRIS_MIN triangles (review S4: reducible at every ROUTER budget)
                ops["remesh"] = {"target_tris": tgt}
                Vd, Fd, log = degrade(truth, ops, it["seed"], clean=(V, F),
                                     calibration=None)  # synthetic_v3 is frozen on the invented magnitudes
                if len(Fd) >= TRIS_MIN:
                    break
                tgt = int(np.ceil(1.15 * tgt * TRIS_MIN / len(Fd)))
            if len(Fd) > 300_000:
                raise RuntimeError(f"{it['id']}: {len(Fd)} triangles > 300k")
            data = write_mesh(fresh(dest / it["mesh"]), Vd, Fd)
            lb = dumps(log).encode()
            fresh(dest / it["log"]).write_bytes(lb)
            res.append({"id": it["id"], "tris": int(len(Fd)), "remesh_target_used": tgt, "sha256": _sha(data),
                        "log_sha256": _sha(lb),
                        "relations_broken": len(log.get("relations_broken", [])), "defects": log["defects"],
                        "topology": log["output"]["topology"], "design": design,
                        "classes": truth["classes"], "surface_shares": truth["surface_shares"]})
    return sid, res, time.time() - t0


def check_outputs(dest: Path, items) -> None:
    """Every path build() writes stays inside dest (REV-FYM-T29: a symlink planted in dest is not followed out)."""
    for d in ("meshes", "truth", "logs", "manifest.json"):
        safe_file(dest, d)
    for it in items:
        safe_file(dest, it["mesh"])
        safe_file(dest, "truth", f"{it['shape_id']}.truth.json")
        if it["log"]:
            safe_file(dest, it["log"])


def build(dest: Path, items, jobs):
    for d in ("meshes", "truth", "logs"):
        (dest / d).mkdir(parents=True, exist_ok=True)
    by_shape = {}
    for it in items:
        by_shape.setdefault(it["shape_id"], []).append(it)
    work = sorted(by_shape, key=lambda s: -max(it["params"].get("remesh.target_tris", 0) for it in by_shape[s]))
    args = [(s, str(dest), by_shape[s]) for s in work]
    results = {}
    t0 = time.time()
    if jobs > 1:
        with get_context("fork").Pool(jobs, maxtasksperchild=8) as pool:
            for sid, res, dt in pool.imap_unordered(build_shape, args):
                for r in res:
                    results[r["id"]] = r
                print(f"  {sid:24s} {dt:6.1f}s  ({len(results)}/{len(items)} items, {time.time() - t0:.0f}s)",
                      file=sys.stderr, flush=True)
    else:
        for a in args:
            sid, res, dt = build_shape(a)
            for r in res:
                results[r["id"]] = r
            print(f"  {sid:24s} {dt:6.1f}s", file=sys.stderr, flush=True)
    out = []
    for it in items:
        e = json.loads(json.dumps(it))
        r = results[it["id"]]
        e["labels"]["defects"] = r["defects"]
        e["labels"]["classes"] = r["classes"]  # measured now (the plan's are the committed manifest's)
        e.update({k: v for k, v in r.items() if k not in ("id", "defects", "classes")})
        out.append(e)
    return out


def assign_design_ids(items, full):
    """Full set: design.design_partition over every shape; partial builds copy the committed manifest's ids."""
    if full:
        rec = {}
        for it in items:
            rec[it["shape_id"]] = {"signature": it["design"]["signature"], "features": it["design"]["features"],
                                   "design_key": it["design_key"]}
        part = design_partition(rec)
    else:
        part = {}
        if MANIFEST.exists():
            for it in json.loads(MANIFEST.read_text())["items"]:
                part[it["shape_id"]] = it.get("design_id")
    for it in items:
        it["design_id"] = part.get(it["shape_id"])
    return items


def manifest(items, quick):
    return {"format": FORMAT, "set": SET,
            "supersedes": "the v2 manifest (FYM-L3r; review REV-FYM-L3r FAIL M1 labels by term presence, M2 doc sentences)",
            "doc": "docs/BENCH_SYNTHETIC.md; paths are relative to the build --dest; sha256 values were measured on "
                   "the build host (byte-identical rebuilds on the same host; other CPUs/numpy builds may differ in "
                   "the last float bits)",
            "build": "python3 scripts/bench/gen/build_set.py --dest <dir>",
            "degrader_calibration": CALIBRATION,
            "label_rule": design.LABEL_RULE,
            "tris_range_generated_like": [TRIS_MIN, TRIS_MAX],
            "classes": class_counts(items), "defects": defect_counts(items), "quick": quick, "items": items}


PLAN_KEYS = ("id", "shape_id", "family", "variant", "design_key", "generator", "params", "seed", "labels", "mesh",
             "truth", "log")


def plan_view(it):
    """The part of a manifest item the plan fixes before any build (labels: classes and provenance)."""
    e = {k: it[k] for k in PLAN_KEYS}
    e["labels"] = {k: it["labels"][k] for k in ("classes", "provenance")}
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=None, help=f"output dir (default {default_dest()})")
    ap.add_argument("--class", dest="cls", choices=CLASSES, help="only shapes with this class label")
    ap.add_argument("--max-items", type=int, default=None, help="at most N items (plan order)")
    ap.add_argument("--quick", action="store_true", help=f"{QUICK_PER_CLASS} shapes per class (clean + generated-like)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--label-rule", choices=sorted(design.RULES), default=design.LABEL_RULE,
                    help="class-label thresholds (design.py; default %(default)s)")
    ap.add_argument("--plan", action="store_true", help="print the plan summary as JSON, build nothing")
    ap.add_argument("--write-manifest", action="store_true", help=f"full build, then rewrite {MANIFEST.relative_to(REPO)}")
    a = ap.parse_args(argv)
    design.LABEL_RULE = a.label_rule  # forked workers inherit it
    full = not (a.quick or a.cls or a.max_items is not None or a.plan)
    items = plan("empty" if full else "measure", a.jobs)
    n_all = len(items)
    quick = quick_ids(items)
    if a.quick:
        items = [it for it in items if it["shape_id"] in quick]
    if a.cls:
        items = [it for it in items if a.cls in it["labels"]["classes"]]
    if a.max_items is not None:
        items = items[:a.max_items]
    if a.write_manifest and len(items) != n_all:
        ap.error("--write-manifest needs the full set (no --quick / --class / --max-items)")
    if a.plan:
        print(json.dumps({"items": len(items), "shapes": len({it['shape_id'] for it in items}),
                          "classes": class_counts(items), "quick": quick}, indent=1))
        return 0
    try:
        dest = check_output_dir(a.dest or default_dest(), "--dest")
        check_outputs(dest, items)
    except UnsafeDest as e:
        print("build_set: " + " ".join(str(e).split()), file=sys.stderr)  # one line, even for a newline in --dest, exit 2, nothing created
        return 2
    t0 = time.time()
    built = build(dest, items, a.jobs)
    assign_design_ids(built, full=len(items) == n_all)
    if len(items) == n_all:
        quick = quick_ids(built)  # from the measured classes
    m = manifest(built, [q for q in quick if any(it["shape_id"] == q for it in built)])
    fresh(dest / "manifest.json").write_text(dumps(m))
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"built {len(built)} items ({len({it['shape_id'] for it in built})} shapes) in {time.time() - t0:.0f}s -> "
          f"{dest} ({size / 1e6:.1f} MB)")
    if a.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(dumps(m))
        print(f"wrote {MANIFEST.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
