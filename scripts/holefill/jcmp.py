#!/usr/bin/env python3
"""Compare two ident.sh trees: mesh files byte-exact; JSON / text with timing, memory and output-path fields removed.
Usage: jcmp.py <ident dir>"""
import json, os, re, sys
O = sys.argv[1]
TIME = re.compile(r"(seconds|secs|_s$|peak_rss|rss_mb|elapsed|^ms$|_ms$|time)", re.I)


def norm(x, side):
    if isinstance(x, dict):
        return {k: norm(v, side) for k, v in x.items() if not TIME.search(k)}
    if isinstance(x, list):
        return [norm(v, side) for v in x]
    if isinstance(x, str):
        return x.replace(f"{O}/{side}", "@OUT@").replace("/br/", "/@/").replace("/mn/", "/@/")
    if isinstance(x, float):
        return x
    return x


def text(p, side):
    s = open(p, errors="replace").read().replace(f"{O}/{side}", "@OUT@")
    s = re.sub(r"\[\s*[0-9.]+s\]", "[t]", s)
    s = re.sub(r"[0-9]+(\.[0-9]+)? ?(s|ms|MB)\b", "#", s)
    s = re.sub(r"fym-(h1c|main)", "fym", s)
    return s


res = {"IDENT": 0, "SAME": 0, "DIFF": []}
for root, _, files in os.walk(f"{O}/br"):
    for f in sorted(files):
        a = os.path.join(root, f)
        rel = os.path.relpath(a, f"{O}/br")
        b = os.path.join(O, "mn", rel)
        if not os.path.exists(b):
            res["DIFF"].append(rel + " (missing on main)")
            continue
        if open(a, "rb").read() == open(b, "rb").read():
            res["IDENT"] += 1
            continue
        if f.endswith((".glb", ".obj", ".bin", ".gltf")):
            res["DIFF"].append(rel + " (mesh)")
            continue
        try:
            same = norm(json.load(open(a)), "br") == norm(json.load(open(b)), "mn")
        except Exception:
            same = text(a, "br") == text(b, "mn")
        if same:
            res["SAME"] += 1
        else:
            res["DIFF"].append(rel)
print(json.dumps(res, indent=1))
