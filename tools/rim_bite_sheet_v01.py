"""Before / after sheet of the barrel's bottom rim (V-FYMESHER-M2.2 item (1b): the rework-1 fairing carved a 39.4 mm
bite there, visible in docs/m2/barrel_field_v03.jpg). Panels: (1) cross-sections through the axis at the bite's angle:
the 200 k source vs the rework-1 gate copy vs the rework-2 gate copy; (2) point-to-surface deviation of the source's
bottom-rim vertices around the rim (max per 2 deg bin) for both copies; (3) + (4) unrolled bottom-rim band (angle x
height), coloured by deviation, rework-1 and rework-2. Distances: m2_eval_v01.surf_dist (exact), bench-frame mm.
Runs with a Python that has matplotlib (the project's shellclean_env_v03, read-only):
python -I rim_bite_sheet_v01.py <source 200k.glb> <rework-1 copy.glb> <rework-2 copy.glb> <out.png (new)>"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import glb_np  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

def surf_dist(P, V, F):
    # same method as m2_eval_v01.surf_dist (imported lazily: that module also imports the project's scorer)
    import m2_eval_v01 as M
    return M.surf_dist(P, V, F)


def section(V, F, th):
    """Segments of the mesh cut by the half-plane through the y axis at angle th (x = r cos th, z = r sin th)."""
    n = np.array([-np.sin(th), 0.0, np.cos(th)])
    u = np.array([np.cos(th), 0.0, np.sin(th)])
    s = V @ n
    out = []
    for t in F:
        d = s[t]
        if (d > 0).all() or (d < 0).all():
            continue
        pts = []
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if (s[a] > 0) != (s[b] > 0):
                w = s[a] / (s[a] - s[b])
                pts.append(V[a] + w * (V[b] - V[a]))
        if len(pts) == 2 and min(p @ u for p in pts) > 0:
            out.append([(p @ u, p[1]) for p in pts])
    return out


def main():
    src, r1, r2, out = sys.argv[1:5]
    if os.path.exists(out):
        raise SystemExit("exists " + out)
    import m2_eval_v01 as M
    sc = json.load(open(os.path.join(M.SC.BENCH, "oil_barrel", "bakeref_v01.json")))["frame"]["scale"]
    Vs, Fs = glb_np.load(src)
    meshes = {"rework-1 (20 k, unbounded fairing)": glb_np.load(r1), "rework-2 (16 k, bounded)": glb_np.load(r2)}
    y, r = Vs[:, 1], np.hypot(Vs[:, 0], Vs[:, 2])
    bot = (np.abs(y + 0.50) < 0.045) & (r > 0.30)
    P = Vs[bot]
    ang = np.degrees(np.arctan2(P[:, 2], P[:, 0]))
    dev = {k: surf_dist(P, V, F) * sc * 1000 for k, (V, F) in meshes.items()}
    k1 = list(meshes)[0]
    th = np.radians(ang[np.argmax(dev[k1])])
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(2, 2, 1)
    for (name, (V, F)), col, lw in zip([("200 k source", (Vs, Fs))] + list(meshes.items()), ["0.3", "tab:red", "tab:blue"], [3, 1.5, 1.5]):
        for i, sgm in enumerate(section(V, F, th)):
            a = np.array(sgm)
            ax.plot(a[:, 0], a[:, 1], color=col, lw=lw, label=name if i == 0 else None)
    ax.set_xlim(0.26, 0.37)
    ax.set_ylim(-0.53, -0.43)
    ax.set_aspect("equal")
    ax.set_title("bottom rim cross-section at %.1f deg (r, y in m, HIGH frame)" % np.degrees(th))
    ax.legend(loc="upper left", fontsize=8)
    ax = fig.add_subplot(2, 2, 2)
    bins = np.arange(-180, 182, 2)
    for (name, d), col in zip(dev.items(), ["tab:red", "tab:blue"]):
        idx = np.digitize(ang, bins)
        mx = [d[idx == i].max() if (idx == i).any() else np.nan for i in range(1, len(bins))]
        ax.plot(bins[:-1] + 1, mx, color=col, label="%s: max %.1f mm" % (name, d.max()))
    ax.axhline(15, color="k", ls="--", lw=0.8, label="15 mm floor")
    ax.set_xlabel("angle around the axis (deg)")
    ax.set_ylabel("max deviation of source rim vertices (bench mm)")
    ax.set_title("bottom rim: source -> copy point-to-surface deviation")
    ax.legend(fontsize=8)
    for j, (name, d) in enumerate(dev.items()):
        ax = fig.add_subplot(2, 2, 3 + j)
        o = np.argsort(d)
        s_ = ax.scatter(ang[o], P[o, 1], c=d[o], s=2, cmap="magma", vmin=0, vmax=40)
        ax.set_title("%s: unrolled bottom rim, colour = deviation (mm, 0-40)" % name)
        ax.set_xlabel("angle (deg)")
        ax.set_ylabel("y (m)")
        fig.colorbar(s_, ax=ax)
    plt.tight_layout()
    plt.savefig(out, dpi=72)
    print(json.dumps({"bite_angle_deg": round(float(np.degrees(th)), 1), **{k: round(float(d.max()), 1) for k, d in dev.items()}}))


if __name__ == "__main__":
    main()
