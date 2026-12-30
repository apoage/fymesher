#!/usr/bin/env python3
"""FYM-BK3v: compare the baker's MikkTSpace tangents (examples/bk3v_mikk_dump.rs) with Blender's (bk3v_tangents_blender.py).
Corners are matched on (position, UV, normal); prints corners matched, max / p99 angle between tangents (degrees) and
bitangent-sign agreement as one JSON line.

    python3 bk3v_tangents_compare.py ours.json blender.json
"""
import json
import sys

import numpy as np


def key(r, qp, qu, qn):
    return (tuple(np.round(np.asarray(r[0:3]) / qp).astype(np.int64)), tuple(np.round(np.asarray(r[3:5]) / qu).astype(np.int64)),
            tuple(np.round(np.asarray(r[5:8]) / qn).astype(np.int64)))


def main():
    a = json.load(open(sys.argv[1]))["corners"]
    b = json.load(open(sys.argv[2]))["corners"]
    pa = np.asarray([r[0:3] for r in a])
    diag = float(np.linalg.norm(pa.max(0) - pa.min(0))) or 1.0
    qp, qu, qn = 1e-5 * diag, 1e-5, 2e-3
    tb = {}
    for r in b:
        tb.setdefault(key(r, qp, qu, qn), []).append(r)
    ang, sign_ok, n, unmatched, degenerate = [], 0, 0, 0, 0
    for r in a:
        c = tb.get(key(r, qp, qu, qn))
        if not c:
            unmatched += 1
            continue
        t1 = np.asarray(r[8:11], float)
        best = None
        for s in c:
            t2 = np.asarray(s[8:11], float)
            if np.linalg.norm(t1) < 1e-6 or np.linalg.norm(t2) < 1e-6:
                continue
            d = float(np.degrees(np.arccos(np.clip(np.dot(t1, t2) / (np.linalg.norm(t1) * np.linalg.norm(t2)), -1, 1))))
            if best is None or d < best[0]:
                best = (d, s[11])
        if best is None:
            degenerate += 1
            continue
        n += 1
        ang.append(best[0])
        sign_ok += int(np.sign(best[1]) == np.sign(r[11]))
    ang = np.asarray(ang) if ang else np.zeros(1)
    print(json.dumps({"corners": len(a), "matched": n, "unmatched": unmatched, "zero_tangent": degenerate,
                      "max_deg": round(float(ang.max()), 4), "p99_deg": round(float(np.percentile(ang, 99)), 4),
                      "share_le_0_1deg": round(float((ang <= 0.1).mean()), 5),
                      "sign_agree": round(sign_ok / max(n, 1), 5)}))


if __name__ == "__main__":
    main()
