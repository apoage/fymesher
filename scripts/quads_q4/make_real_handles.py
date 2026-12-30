"""FYM-Q4: the 4 synthetic real-handle models (designed handles that must survive the size rule).

torus (genus 1), cup (hollow cylinder + torus handle, genus 1), chain link (stadium ring, genus 1), cad3 (plate with
3 bolt holes and a chamfered block on top, genus 3). Built with manifold3d (Apache-2.0) booleans; written as OBJ via
trimesh (MIT). Usage: python make_real_handles.py <out_dir>   (needs: numpy, trimesh, manifold3d; own venv)
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold, CrossSection

Q = 96  # segments per full circle


def torus(R, r):
    return Manifold.revolve(CrossSection.circle(r, Q).translate([R, 0]), 2 * Q)


def cup():
    outer = Manifold.cylinder(2.4, 1.0, 1.0, Q)
    inner = Manifold.cylinder(2.4, 0.88, 0.88, Q).translate([0, 0, 0.15])
    handle = torus(0.55, 0.12).rotate([90, 0, 0]).translate([1.05, 0, 1.25])
    return (outer + handle) - inner


def chain_link():
    R, r, L = 0.7, 0.18, 1.4
    half = Manifold.revolve(CrossSection.circle(r, Q).translate([R, 0]), 2 * Q, 180.0)
    a = half.translate([0, L / 2, 0])  # the half ring spans y >= 0: the +y end
    b = half.rotate([0, 0, 180]).translate([0, -L / 2, 0])
    bar = Manifold.cylinder(L, r, r, Q, True).rotate([90, 0, 0])
    return a + b + bar.translate([R, 0, 0]) + bar.translate([-R, 0, 0])


def cad3():
    plate = Manifold.cube([4.0, 2.0, 0.5], True)
    block = Manifold.cube([1.2, 1.2, 0.8], True).translate([0, 0, 0.6])
    m = plate + block
    for x in (-1.4, 1.4):
        m = m - Manifold.cylinder(2.0, 0.3, 0.3, Q, True).translate([x, 0, 0])
    m = m - Manifold.cylinder(4.0, 0.25, 0.25, Q, True).translate([0, 0, 0.5])
    return m


def save(m, path):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
    chi = len(t.vertices) - len(t.edges_unique) + len(t.faces)
    t.export(path)
    print(f"{path.name}: faces {len(t.faces)} chi {chi} genus {(2 - chi) // 2} watertight {t.is_watertight}")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in [("torus", lambda: torus(1.0, 0.35)), ("cup", cup), ("chain_link", chain_link), ("cad3", cad3)]:
        save(fn(), out / f"{name}.obj")


if __name__ == "__main__":
    main()
