import json, re, sys, os, csv
W = sys.argv[1]; out = sys.argv[2]
runs = open(f"{W}/runs.txt").read()
loads = dict(re.findall(r"== (\S+) \S+ load: (\S+)", runs))
rcs = dict(re.findall(r"^(\S+) rc=(\d+)", runs, re.M))
rows = []
gen_faces = {}
for tag in ["gen50", "m50_voxel_on", "m50_decimate_on", "m50_vis_auto", "gen20", "m20_voxel_off", "m20_voxel_on",
            "m20_decimate_off", "m20_decimate_on", "m20_vis_off", "m20_vis_auto"]:
    if tag not in rcs: continue
    err = open(f"{W}/logs/{tag}.err").read()
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", err)
    parts = [float(x) for x in m.group(1).split(":")] if m else []
    wall = sum(p * 60 ** (len(parts) - 1 - i) for i, p in enumerate(parts)) if parts else None
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", err).group(1))
    cmd = re.search(r'Command being timed: "(.*)"', err).group(1)
    cmd = re.sub(r"\S*/(fymesher-main-\w+|bigmesh_gen\S*)", r"\1", cmd).replace(W + "/", "").replace("timeout -s KILL 1800 prlimit --as=18000000000 ", "")
    cmd = re.sub(r"/\S+/fymesher-bench/raw/", "<bench>/raw/", cmd)
    j = {}
    try: j = json.load(open(f"{W}/logs/{tag}.json"))
    except Exception: pass
    pre = j.get("prepass") or {}
    faces_in = pre.get("faces_in") or j.get("faces") if tag.startswith("m") else None
    if tag.startswith("gen"):
        g = re.search(r"-> faces (\d+)", err); faces_in = int(g.group(1)) if g else None
    wt = (j.get("watertight_check") or {}).get("watertight")
    hs = j.get("hidden_share") or {}
    hidden = next((h.get("area_share") for h in hs.get("hidden", []) if h.get("rule") == "score == 0"), None)
    if faces_in is None:
        faces_in = gen_faces.get(tag[:3])
    if tag.startswith("gen"):
        gen_faces["m" + tag[3:5]] = faces_in
    rows.append({"run": tag, "faces_in": faces_in, "command": cmd, "rc": int(rcs[tag]), "wall_s": round(wall, 2) if wall else None,
                 "max_rss_kb": rss, "max_rss_gib": round(rss / 1024 / 1024, 2), "prepass_mode": pre.get("mode"),
                 "prepass_ran": pre.get("ran"), "prepass_faces_out": pre.get("faces_out"),
                 "prepass_bad_edges_last": (pre.get("report") or {}).get("bad_edges_last"),
                 "watertight": wt, "hidden_area_share_score0": hidden, "load_1min_at_start": loads.get(tag)})
with open(out, "w", newline="") as f:
    f.write("# FYM-F1 item 9 (review LB4): 50 M and 20 M runs on main's release CLI 81beeaf, organic synthetic input (bigmesh_gen spot_triangulated.obj N 0.003 1), one process at a time under /usr/bin/time -v + timeout -s KILL 1800 + prlimit --as=18000000000, RAYON_NUM_THREADS=4, machine shared with other jobs (load column); raw logs in f1_50m_20261216/\n")
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(open(out).read())
