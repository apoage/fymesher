"""FYM-FS7: match the cuts the search found against the generator's ground truth (gen_shapes.py gt.json).

A GT cut is RECOVERED when a found cut of the same kind lies at its place (hole / counterbore / pocket: the GT rim
centre within POS_TOL x diag of the found axis line and the axes parallel; dimple: centres; wedge: the GT centre within
POS_TOL x diag of the found planes) and every parameter is within PARAM_TOL (relative): radius / radii, pocket
sizes, blind depths, counterbore depth, dimple radius and depth, wedge depth; through / blind must agree."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

POS_TOL = 0.03
PARAM_TOL = 0.03


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def found_params(cut: dict[str, Any]) -> dict[str, Any]:
    """Readable parameters of a found cut (terms/subtractive.py cut dict)."""
    k = cut["kind"]
    out: dict[str, Any] = {"kind": k, "through": bool(cut.get("through"))}
    if k in ("hole", "counterbore", "pocket"):
        a = np.asarray(cut["axis"], float)
        p0 = np.asarray(cut["p0"], float)
        ta, tb = cut["host_t"]
        secs = sorted(cut["sections"], key=lambda s: -(s.get("r") or min(s.get("hx", 0), s.get("hy", 0))))
        big = secs[0]
        out.update(axis=a, p0=p0)
        if k == "pocket":
            e1 = np.asarray(big["e1"], float)
            e2 = np.cross(a, e1)
            out["p0"] = p0 + big["c_off"][0] * e1 + big["c_off"][1] * e2
            out["size"] = sorted([2 * big["hx"], 2 * big["hy"]])
        else:
            out["r"] = min(s["r"] for s in secs)
            if k == "counterbore":
                out["r_bore"] = big["r"]
                out["bore_depth"] = min(big["t1"], tb) - max(big["t0"], ta)
        lo = min(s["t0"] for s in secs)
        hi = max(s["t1"] for s in secs)
        out["depth"] = None if out["through"] else min(hi, tb) - max(lo, ta)
    elif k == "dimple":
        out.update(c=np.asarray(cut["c"], float), r=cut["r"], depth=cut["depth"])
    else:
        out.update(planes=[(np.asarray(p["n"], float), float(p["d"])) for p in cut["planes"]], depth=cut["depth"])
    return out


def _match_one(g: dict[str, Any], f: dict[str, Any], diag: float) -> tuple[bool, bool, list[str]]:
    """(at its place, params within tolerance, notes)."""
    notes = []
    gk = g["kind"]
    if gk in ("hole", "counterbore", "pocket"):
        ga = np.asarray(g["axis"], float)
        if abs(ga @ f["axis"]) < 0.995:
            return False, False, ["axis"]
        d = np.asarray(g["center"], float) - f["p0"]
        dist = float(np.linalg.norm(d - (d @ f["axis"]) * f["axis"]))
        if dist > POS_TOL * diag:
            return False, False, [f"pos {dist:.3g}"]
        ok = bool(g["through"]) == f["through"]
        if not ok:
            notes.append("through/blind")
        if gk == "pocket":
            for x, y in zip(sorted(g["size"]), f["size"]):
                if _rel(y, x) > PARAM_TOL:
                    ok = False
                    notes.append(f"size {y:.4g} vs {x:.4g}")
        else:
            if _rel(f["r"], g["r"]) > PARAM_TOL:
                ok = False
                notes.append(f"r {f['r']:.4g} vs {g['r']:.4g}")
            if gk == "counterbore":
                if _rel(f["r_bore"], g["r_bore"]) > PARAM_TOL:
                    ok = False
                    notes.append(f"r_bore {f['r_bore']:.4g} vs {g['r_bore']:.4g}")
                if _rel(f["bore_depth"], g["bore_depth"]) > PARAM_TOL:
                    ok = False
                    notes.append(f"bore_depth {f['bore_depth']:.4g} vs {g['bore_depth']:.4g}")
        if not g["through"] and f["depth"] is not None and _rel(f["depth"], g["depth"]) > PARAM_TOL:
            ok = False
            notes.append(f"depth {f['depth']:.4g} vs {g['depth']:.4g}")
        return True, ok, notes
    if gk == "dimple":
        dist = float(np.linalg.norm(np.asarray(g["center"], float) - f["c"]))
        if dist > POS_TOL * diag:
            return False, False, [f"pos {dist:.3g}"]
        ok = _rel(f["r"], g["r"]) <= PARAM_TOL and _rel(f["depth"], g["depth"]) <= PARAM_TOL
        return True, ok, [] if ok else [f"r {f['r']:.4g} vs {g['r']:.4g}, depth {f['depth']:.4g} vs {g['depth']:.4g}"]
    # wedge
    gc = np.asarray(g["center"], float)
    if len(f["planes"]) != g["planes"]:
        return False, False, ["plane count"]
    # the GT centre is the middle of the removed region: within the wedge (n.x >= d - tol for every plane)
    if any(n @ gc < dd - POS_TOL * diag for n, dd in f["planes"]):
        return False, False, ["pos"]
    gd = g["depth"] if "depth" in g else g["leg"] / math.sqrt(2)
    ok = _rel(f["depth"], gd) <= PARAM_TOL
    return True, ok, [] if ok else [f"depth {f['depth']:.4g} vs {gd:.4g}"]


def match(gt: dict[str, Any], found: list[dict[str, Any]]) -> dict[str, Any]:
    diag = float(gt["diag"])
    fp = [found_params(c) for c in found]
    used = set()
    placed = params_ok = 0
    notes = []
    for g in gt["cuts"]:
        best = None
        for j, f in enumerate(fp):
            if j in used or f["kind"] != g["kind"]:
                continue
            at, ok, nt = _match_one(g, f, diag)
            if at and (best is None or (ok and not best[1])):
                best = (j, ok, nt)
        if best is None:
            notes.append(f"{g['kind']} not found")
            continue
        used.add(best[0])
        placed += 1
        params_ok += int(best[1])
        notes += best[2]
    return {"n_gt": len(gt["cuts"]), "n_found": len(found), "placed": placed, "params_ok": params_ok,
            "count_ok": len(found) == len(gt["cuts"]),
            "recovered": placed == params_ok == len(gt["cuts"]) == len(found), "notes": notes[:8]}
