#!/usr/bin/env python3
"""FYM-K1: measure the keep-inner-parts default (router and clean) against today on the PRE-REGISTERED sets of the
FYM-K1 hand-back (R7's 110 + R7v's 40 routed; DG3's 48 cleaned).

    python3 scripts/router/k1_eval.py sets   --fixtures DIR --fixtures7v DIR --heldout R7_HELDOUT.json --out SETS.json
    python3 scripts/router/k1_eval.py routes --sets SETS.json --arm today|k1 --route-py PATH --bin CLI --diag-bin CLI
                                             --work DIR --out ROUTES.json [--deadline-s 500]
    python3 scripts/router/k1_eval.py cleans --sets SETS.json --arm today|k1|k1drop --bin CLI --diag-bin CLI
                                             --work DIR --out CLEANS.json [--deadline-s 500]
    python3 scripts/router/k1_eval.py table  --routes-today R --routes-k1 R --cleans-today C --cleans-k1 C
                                             [--cleans-k1drop C] --out TABLE.md [--json SUMMARY.json]

routes: `route.py --in M --budget max(4, min(5000, faces // 4)) --want tris --out DIR --fymesher CLI` (no other flag:
each arm's DEFAULT router); the input and the routed mesh are diagnosed with ONE binary (--diag-bin, the K1 CLI: its
route_signals carry inner_part_volume) so both arms are measured the same way. cleans: `clean M -o out.glb` (default),
`k1drop` adds `--params '{"inner_parts": "drop"}'`. Resumable (a model already in OUT is skipped) and bounded: stops
after --deadline-s seconds of work (one model at a time, every CLI call under `timeout -s KILL 900 prlimit
--as=12000000000`, every route under `timeout -s KILL 3600`); run it again until it prints `done`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "diagnose"))
import r6_eval  # noqa: E402
import r7v_fixtures as fx7  # noqa: E402
import route  # noqa: E402

BENCH = Path.home() / ".cache" / "fymesher-bench"
TIE_DB = 0.2


def load(p: Path | None) -> dict:
    return json.loads(p.read_text()) if p and Path(p).is_file() else {}


def save(p: Path, d: dict) -> None:
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(p)


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def kind_of(group: str) -> str:
    if group.startswith(("POS", "GEN", "G_")):
        return "generated"
    if group.startswith(("NEG", "HELD", "P_")):
        return "deliberate"
    return "unlabelled"


# ---------------------------------------------------------------- sets
def phase_sets(a) -> int:
    import dg3_eval  # noqa: E402
    held = load(a.heldout)
    rows: dict[str, dict] = {}

    def add(mid: str, group: str, sset: str, path: Path | None) -> None:
        r = rows.setdefault(mid, {"id": mid, "group": group, "kind": kind_of(group), "sets": [],
                                  "path": str(path) if path else None})
        r["sets"].append(sset)
        if r["path"] is None and path is not None:
            r["path"] = str(path)

    for mid, g in r6_eval.models():
        add(mid, g, "S110", r6_eval.resolve(mid, a.bench, a.fixtures))
    for g, key in (("HELD_SINGLE", "single"), ("HELD_MULTI", "multi")):
        for mid in held.get(key, []):
            p = (held.get("rows") or {}).get(mid, {}).get("path")
            add(mid, g, "S110", Path(p) if p else None)
    for mid in fx7.POS_IDS:
        add(mid, "POS_R7V", "S40", fx7.resolve_model(mid, a.bench, a.fixtures7v))
    for mid in fx7.NEG_IDS:
        add(mid, "NEG_R7V", "S40", fx7.resolve_model(mid, a.bench, a.fixtures7v))
    for mid in dg3_eval.GEN:
        add(mid, "G_DG3", "S48", r6_eval.resolve(mid, a.bench, a.fixtures))
    for mid in dg3_eval.PROPS:
        add(mid, "P_DG3", "S48", r6_eval.resolve(mid, a.bench, a.fixtures))
    for r in rows.values():
        r["exists"] = bool(r["path"]) and Path(r["path"]).is_file()
    save(a.out, {"rows": rows, "counts": {s: sum(s in r["sets"] for r in rows.values()) for s in ("S110", "S40", "S48")}})
    print(json.dumps({s: sum(s in r["sets"] for r in rows.values()) for s in ("S110", "S40", "S48")}),
          "missing:", [m for m, r in rows.items() if not r["exists"]])
    return 0


# ---------------------------------------------------------------- shared
def diag(bin_: str, mesh: Path) -> dict:
    d = r6_eval.diagnose_signals(bin_, mesh)
    return {k: d.get(k) for k in ("rc", "seconds", "faces", "inner_parts", "inner_part_components",
                                  "inner_part_volume", "double_shell_area_share", "cavities", "components")}


def faces_of(bin_: str, mesh: Path) -> int | None:
    rc, out, _, _ = r6_eval.cli(bin_, "info", str(mesh))
    return int(json.loads(out)["topology"]["faces"]) if rc == 0 else None


def wt_of(bin_: str, mesh: Path) -> bool | None:
    rc, out, _, _ = r6_eval.cli(bin_, "info", str(mesh))
    if rc != 0:
        return None
    t = json.loads(out)["topology"]
    # `info` has no watertight key: closed 2-manifold with 0 boundary edges is the router's watertight
    return bool(t.get("closed_manifold")) and t.get("boundary_edges") == 0 if "closed_manifold" in t else None


def todo(a, sets_wanted: tuple[str, ...]) -> list[dict]:
    rows = load(a.sets)["rows"]
    return [r for _, r in sorted(rows.items()) if r["exists"] and any(s in r["sets"] for s in sets_wanted)]


# ---------------------------------------------------------------- routes
def phase_routes(a) -> int:
    res = load(a.out)
    t_end = time.monotonic() + a.deadline_s
    left = 0
    for r in todo(a, ("S110", "S40")):
        mid = r["id"]
        if mid in res:
            continue
        if time.monotonic() > t_end:
            left += 1
            continue
        mesh = Path(r["path"])
        cell: dict = {"id": mid, "group": r["group"], "kind": r["kind"], "sets": r["sets"]}
        cell["faces"] = faces_of(a.diag_bin, mesh)
        if not cell["faces"]:
            cell["error"] = "info failed"
            res[mid] = cell
            save(a.out, res)
            continue
        budget = max(4, min(5000, int(cell["faces"]) // 4))
        cell["budget"] = budget
        cell["input"] = diag(a.diag_bin, mesh)
        out = a.work / "routes" / f"{mid}_{a.arm}"
        t0 = time.monotonic()
        cmd = ["timeout", "-s", "KILL", "3600", "prlimit", "--as=8000000000:12000000000", sys.executable, str(a.route_py),
               "--in", str(mesh), "--budget", str(budget), "--out", str(out), "--want", "tris", "--fymesher", a.bin]
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        cell["rc"], cell["route_s"] = p.returncode, round(time.monotonic() - t0, 3)
        cell["stderr_warning"] = "warning: every guard-passing candidate" in p.stderr
        doc = load(out / "route.json")
        cell["status"] = doc.get("status")
        w = doc.get("winner") or {}
        cell["winner"] = w.get("arm")
        cell["mean_vis"] = w.get("mean_vis")
        cell["tris_out"] = w.get("tris_out")
        cell["budget_met"] = w.get("tris_out") is not None and w["tris_out"] <= route.BUDGET_TOL * budget
        ip = doc.get("inner_parts") or {}
        cell["k1"] = {k: ip.get(k) for k in ("policy", "source", "outcome", "seconds")} | {
            "generated_shell": (ip.get("generated_shell") or {}).get("fired"),
            "fallback_step": (ip.get("fallback") or {}).get("step"), "checked": len(ip.get("checked") or [])}
        if w.get("mesh") and Path(w["mesh"]).is_file():
            wm = Path(w["mesh"])
            cell["mesh"] = str(wm)
            cell["sha"] = sha(wm)
            row = next((c for c in doc.get("candidates") or [] if c.get("arm") == w.get("arm")), {})
            cell["watertight"] = route.is_watertight(row) if row else wt_of(a.diag_bin, wm)
            cell["output"] = diag(a.diag_bin, wm)
            ds = cell["output"].get("double_shell_area_share")
            cell["out_ds"] = ds
            cell["kept_share"] = route.inner_parts_kept_share(cell["input"], cell["output"])
        else:
            cell["sha"] = None
        res[mid] = cell
        print(mid, r["kind"], "in_inner", cell["input"].get("inner_parts"), cell["status"], cell["winner"],
              cell.get("kept_share"), cell["route_s"], file=sys.stderr)
        save(a.out, res)
    print("done" if left == 0 else f"{left} left")
    return 0


def phase_rediag(a) -> int:
    """Re-diagnose the input and the routed / cleaned mesh of every cell with --diag-bin (the arm ran before the K1
    CLI existed; the routed meshes stay on disk)."""
    res = load(a.out)
    rows = load(a.sets)["rows"]
    for mid, cell in sorted(res.items()):
        if cell.get("rediag") == a.diag_bin or not rows.get(mid):
            continue
        cell["input"] = diag(a.diag_bin, Path(rows[mid]["path"]))
        m = Path(cell["mesh"]) if cell.get("mesh") else None
        if m is not None and m.is_file():
            cell["output"] = diag(a.diag_bin, m)
            cell["out_ds"] = cell["output"].get("double_shell_area_share")
            if "route_s" in cell:
                cell["kept_share"] = route.inner_parts_kept_share(cell["input"], cell["output"])
        if "route_s" not in cell and m is not None and m.is_file():
            cell["watertight"] = wt_of(a.diag_bin, m)
        cell["rediag"] = a.diag_bin
        save(a.out, res)
    print("done")
    return 0


# ---------------------------------------------------------------- cleans
def phase_cleans(a) -> int:
    res = load(a.out)
    t_end = time.monotonic() + a.deadline_s
    left = 0
    for r in todo(a, ("S48",)):
        mid = r["id"]
        if mid in res:
            continue
        if time.monotonic() > t_end:
            left += 1
            continue
        mesh = Path(r["path"])
        out = a.work / "cleans" / a.arm / f"{mid}.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        args = ["clean", str(mesh), "-o", str(out)]
        if a.arm == "k1drop":
            args += ["--params", '{"inner_parts": "drop"}']
        rc, so, se, wall = r6_eval.cli(a.bin, *args)
        cell: dict = {"id": mid, "group": r["group"], "kind": r["kind"], "rc": rc, "seconds": round(wall, 3)}
        try:
            rep = json.loads(so)
        except ValueError:
            rep = {}
        cell["inner_parts_kept"] = rep.get("inner_parts_kept") or (rep.get("report") or {}).get("inner_parts_kept")
        if out.is_file():
            cell["mesh"] = str(out)
            cell["sha"] = sha(out)
            cell["faces_out"] = faces_of(a.diag_bin, out)
            cell["output"] = diag(a.diag_bin, out)
            cell["watertight"] = wt_of(a.diag_bin, out)
        cell["input"] = diag(a.diag_bin, mesh)
        res[mid] = cell
        print(mid, a.arm, rc, cell.get("faces_out"), (cell.get("output") or {}).get("inner_parts"), file=sys.stderr)
        save(a.out, res)
    print("done" if left == 0 else f"{left} left")
    return 0


# ---------------------------------------------------------------- tables
def db(new, old):
    if not isinstance(new, (int, float)) or not isinstance(old, (int, float)) or new <= 0 or old <= 0:
        return None
    return 20 * math.log10(new / old)


def phase_table(a) -> int:
    rt, rk = load(a.routes_today), load(a.routes_k1)
    ct, ck = load(a.cleans_today), load(a.cleans_k1)
    cd = load(a.cleans_k1drop) if a.cleans_k1drop else {}
    L: list[str] = []
    S: dict = {}

    def has_inner(c: dict) -> bool:
        n = (c.get("input") or {}).get("inner_parts")
        return isinstance(n, int) and n >= 1

    ids = sorted(set(rt) & set(rk))
    S["routes_compared"] = len(ids)
    # (a) deliberate
    L.append("## (a) deliberate models with inner parts (router default today vs K1)")
    L.append("| id | set | in inner (comps) | today: status / winner / kept share | K1: status / winner / outcome / kept share | dB (K1 vs today) | budget met t/K1 | wt t/K1 |")
    L.append("|---|---|---|---|---|---|---|---|")
    agg = {"n": 0, "kept_today": 0, "kept_k1": 0, "share_today": [], "share_k1": [], "nocand_today": 0, "nocand_k1": 0,
           "W": 0, "T": 0, "L": 0, "budget_missed_k1": 0, "wt_worse": 0, "partially": 0, "lost": 0}
    for mid in ids:
        t, k = rt[mid], rk[mid]
        if k.get("kind") != "deliberate" or not has_inner(k):
            continue
        agg["n"] += 1
        st, sk = t.get("kept_share"), k.get("kept_share")
        agg["kept_today"] += int(isinstance(st, float) and st >= route.INNER_KEEP_ALL_SHARE)
        agg["kept_k1"] += int(isinstance(sk, float) and sk >= route.INNER_KEEP_ALL_SHARE)
        agg["share_today"].append(st if isinstance(st, float) else 0.0)
        agg["share_k1"].append(sk if isinstance(sk, float) else 0.0)
        agg["nocand_today"] += int(t.get("status") != "ok")
        agg["nocand_k1"] += int(k.get("status") != "ok")
        d = db(k.get("mean_vis"), t.get("mean_vis"))
        if d is not None:
            agg["W" if d < -TIE_DB else ("L" if d > TIE_DB else "T")] += 1
        agg["budget_missed_k1"] += int(k.get("status") == "ok" and not k.get("budget_met"))
        agg["wt_worse"] += int(bool(t.get("watertight")) and k.get("watertight") is False)
        agg["partially"] += int((k.get("k1") or {}).get("outcome") == "partially_kept")
        agg["lost"] += int((k.get("k1") or {}).get("outcome") == "lost")
        fmt = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
        L.append(f"| {mid} | {'+'.join(k['sets'])} | {k['input'].get('inner_parts')} ({k['input'].get('inner_part_components')}) "
                 f"| {t.get('status')} / {t.get('winner')} / {fmt(st)} | {k.get('status')} / {k.get('winner')} / "
                 f"{(k.get('k1') or {}).get('outcome')} / {fmt(sk)} | {fmt(d)} | {t.get('budget_met')}/{k.get('budget_met')} "
                 f"| {t.get('watertight')}/{k.get('watertight')} |")
    for key in ("share_today", "share_k1"):
        v = agg[key]
        agg[key] = round(sum(v) / len(v), 4) if v else None
    S["a"] = agg
    L.append(f"\nSummary (a): {json.dumps(agg)}")
    # (b) generated
    L.append("\n## (b) generated models (router default today vs K1): nested parts kept, output double-wall share")
    L.append("| id | set | in inner | gen shell (K1) | today out inner / ds | K1 out inner / ds | sha equal |")
    L.append("|---|---|---|---|---|---|---|")
    gb = {"n": 0, "junk_kept_today": 0, "junk_kept_k1": 0, "ds_higher_k1": 0, "sha_equal": 0}
    for mid in ids:
        t, k = rt[mid], rk[mid]
        if k.get("kind") != "generated":
            continue
        gb["n"] += 1
        ti = (t.get("output") or {}).get("inner_parts") or 0
        ki = (k.get("output") or {}).get("inner_parts") or 0
        gb["junk_kept_today"] += int(ti > 0)
        gb["junk_kept_k1"] += int(ki > 0)
        tds, kds = t.get("out_ds"), k.get("out_ds")
        gb["ds_higher_k1"] += int(isinstance(tds, (int, float)) and isinstance(kds, (int, float)) and kds > tds + 1e-6)
        gb["sha_equal"] += int(t.get("sha") is not None and t.get("sha") == k.get("sha"))
        L.append(f"| {mid} | {'+'.join(k['sets'])} | {k['input'].get('inner_parts')} | {(k.get('k1') or {}).get('generated_shell')} "
                 f"| {ti} / {tds} | {ki} / {kds} | {t.get('sha') == k.get('sha')} |")
    S["b_routes"] = gb
    L.append(f"\nSummary (b, routes): {json.dumps(gb)}")
    # (c) seconds
    def med(v):
        v = sorted(x for x in v if isinstance(x, (int, float)))
        return v[len(v) // 2] if v else None
    dr = [rk[m]["route_s"] - rt[m]["route_s"] for m in ids if "route_s" in rk[m] and "route_s" in rt[m]]
    ks = [(rk[m].get("k1") or {}).get("seconds") for m in ids]
    S["c"] = {"route_wall_delta_median_s": med(dr), "route_wall_delta_sum_s": round(sum(dr), 1) if dr else None,
              "k1_check_seconds_median": med(ks), "k1_check_seconds_max": max((x for x in ks if x), default=None),
              "k1_check_seconds_sum": round(sum(x for x in ks if x), 1)}
    # (d) identity on inputs without inner parts
    noin = [m for m in ids if not has_inner(rk[m]) and (rk[m].get("input") or {}).get("rc") == 0]
    eq = [m for m in noin if rt[m].get("sha") is not None and rt[m].get("sha") == rk[m].get("sha")]
    both_none = [m for m in noin if rt[m].get("sha") is None and rk[m].get("sha") is None]
    diff = [m for m in noin if m not in eq and m not in both_none]
    S["d_routes"] = {"n_no_inner": len(noin), "identical": len(eq), "both_no_candidate": len(both_none), "differ": diff}
    # cleans
    cids = sorted(set(ct) & set(ck))
    L.append("\n## cleans (S48): default clean today vs K1 (and K1 drop)")
    L.append("| id | kind | in inner (gen shell?) | today faces / out inner | K1 faces / out inner / in comps | K1 drop == today | s today / K1 |")
    L.append("|---|---|---|---|---|---|---|")
    cs = {"n": len(cids), "deliberate_with_inner": 0, "deliberate_kept_k1": 0, "deliberate_kept_today": 0,
          "generated_with_inner_in": 0, "wt_today": 0, "wt_k1": 0, "wt_worse": 0, "generated_junk_kept_models_k1": 0, "generated_junk_kept_faces_k1": 0, "generated_junk_kept_models_today": 0,
          "no_inner_identical": 0, "no_inner_n": 0, "drop_identical_to_today": 0, "drop_n": 0, "sec_delta": []}
    for mid in cids:
        t, k = ct[mid], ck[mid]
        dd = cd.get(mid) or {}
        ki_in = k.get("input") or {}
        gen = (ki_in.get("double_shell_area_share") or 0) >= 0.5 or (ki_in.get("cavities") or 0) >= 3
        hi = has_inner(k)
        ti = (t.get("output") or {}).get("inner_parts") or 0
        ki = (k.get("output") or {}).get("inner_parts") or 0
        if k["kind"] == "deliberate" and hi:
            cs["deliberate_with_inner"] += 1
            cs["deliberate_kept_k1"] += int(ki >= 1)
            cs["deliberate_kept_today"] += int(ti >= 1)
        if k["kind"] == "generated":
            # the clean summary on stdout has no inner_parts_kept (only --report has): measured on the output instead
            cs["generated_with_inner_in"] += int(hi)
            cs["generated_junk_kept_models_k1"] += int(ki > 0)
            if ki > 0 and isinstance(k.get("faces_out"), int) and isinstance(t.get("faces_out"), int):
                cs["generated_junk_kept_faces_k1"] += k["faces_out"] - t["faces_out"]
            cs["generated_junk_kept_models_today"] += int(ti > 0)
        cs["wt_today"] += int(t.get("watertight") is True)
        cs["wt_k1"] += int(k.get("watertight") is True)
        cs["wt_worse"] += int(t.get("watertight") is True and k.get("watertight") is False)
        if not hi:
            cs["no_inner_n"] += 1
            cs["no_inner_identical"] += int(t.get("sha") is not None and t.get("sha") == k.get("sha"))
        if dd:
            cs["drop_n"] += 1
            cs["drop_identical_to_today"] += int(t.get("sha") is not None and t.get("sha") == dd.get("sha"))
        if isinstance(t.get("seconds"), (int, float)) and isinstance(k.get("seconds"), (int, float)):
            cs["sec_delta"].append(k["seconds"] - t["seconds"])
        L.append(f"| {mid} | {k['kind']} | {k['input'].get('inner_parts')} ({gen}) | "
                 f"{t.get('faces_out')} / {ti} | {k.get('faces_out')} / {ki} / {ki_in.get('inner_part_components')} | "
                 f"{(t.get('sha') == dd.get('sha')) if dd else '-'} | {t.get('seconds')} / {k.get('seconds')} |")
    v = cs.pop("sec_delta")
    cs["clean_seconds_delta_median"] = med(v)
    cs["clean_seconds_delta_sum"] = round(sum(v), 2) if v else None
    S["cleans"] = cs
    L.append(f"\nSummary (cleans): {json.dumps(cs)}")
    L.append(f"\nSummary (c): {json.dumps(S['c'])}\nSummary (d, routes): {json.dumps(S['d_routes'])}")
    a.out.write_text("\n".join(L) + "\n")
    if a.json:
        save(a.json, S)
    print(json.dumps(S, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    s = sub.add_parser("sets")
    s.add_argument("--bench", type=Path, default=BENCH)
    s.add_argument("--fixtures", type=Path, required=True)
    s.add_argument("--fixtures7v", type=Path, required=True)
    s.add_argument("--heldout", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    for name in ("routes", "cleans"):
        p = sub.add_parser(name)
        p.add_argument("--sets", type=Path, required=True)
        p.add_argument("--arm", required=True, choices=("today", "k1", "k1drop"))
        p.add_argument("--bin", required=True)
        p.add_argument("--diag-bin", required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--deadline-s", type=float, default=500.0)
        if name == "routes":
            p.add_argument("--route-py", type=Path, required=True)
    rd = sub.add_parser("rediag")
    rd.add_argument("--sets", type=Path, required=True)
    rd.add_argument("--diag-bin", required=True)
    rd.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("table")
    for k in ("routes-today", "routes-k1", "cleans-today", "cleans-k1"):
        t.add_argument(f"--{k}", type=Path, required=True)
    t.add_argument("--cleans-k1drop", type=Path, default=None)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    return {"sets": phase_sets, "routes": phase_routes, "cleans": phase_cleans, "rediag": phase_rediag, "table": phase_table}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
