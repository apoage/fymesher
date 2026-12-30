"""Smooth 4-RoSy cross field on a triangle mesh, face-based, as a differentiable JAX energy.

Representation (after Knöppel et al. 2013 "Globally Optimal Direction Fields" and Ray et al. 2008 "N-Symmetry
Direction Field Design"; implemented from the papers): each face f has a tangent frame (e1, e2, n) and a complex
number z_f whose argument / 4 is the cross direction measured from e1. Across an interior edge shared by faces
f and g, the edge direction has angle t_f in f's frame and t_g in g's frame. The cross is consistent across the
edge iff z_f * exp(-4i t_f) == z_g * exp(-4i t_g) (angles relative to the shared edge agree mod pi/2), so

    E_smooth(z) = sum_edges | z_f * exp(-4i t_f) - z_g * exp(-4i t_g) |^2

Feature alignment (sharp edges, guide strokes) is a soft penalty |z_f - c_f|^2 with c_f = exp(4i t_edge) on the
faces next to a constrained edge, and a unit-modulus penalty keeps z away from the trivial zero solution.
The energy is quadratic in z apart from that penalty: M2 swaps plain gradient descent for a sparse solve in the
Rust core; JAX stays the place where new energies (curvature alignment, VLM-stroke alignment, density) are
prototyped and differentiated.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class MeshFrames:
    e1: np.ndarray  # (F,3)
    e2: np.ndarray  # (F,3)
    n: np.ndarray  # (F,3)
    edge_f: np.ndarray  # (E,) face on one side of each interior edge
    edge_g: np.ndarray  # (E,) face on the other side
    t_f: np.ndarray  # (E,) edge angle in f's frame
    t_g: np.ndarray  # (E,) edge angle in g's frame
    edge_verts: np.ndarray  # (E,2) sorted vertex pair of each interior edge


def mesh_frames(v: np.ndarray, f: np.ndarray) -> MeshFrames:
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    e1 = p1 - p0
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    owner: dict[tuple[int, int], list[int]] = {}
    for fi, tri in enumerate(f):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            owner.setdefault((min(a, b), max(a, b)), []).append(fi)
    ef, eg, tf, tg, ev = [], [], [], [], []
    for (a, b), fl in owner.items():
        if len(fl) != 2:
            continue
        d = v[b] - v[a]
        fa, fb = fl
        ef.append(fa)
        eg.append(fb)
        tf.append(np.arctan2(d @ e2[fa], d @ e1[fa]))
        tg.append(np.arctan2(d @ e2[fb], d @ e1[fb]))
        ev.append((a, b))
    return MeshFrames(e1, e2, n, np.array(ef), np.array(eg), np.array(tf), np.array(tg), np.array(ev).reshape(-1, 2))


def _complex(z: jnp.ndarray) -> jnp.ndarray:
    return z[:, 0] + 1j * z[:, 1]


def smoothness_energy(z: jnp.ndarray, fr: MeshFrames) -> jnp.ndarray:
    """z: (F,2) real (re, im) of the 4-RoSy representative per face."""
    zc = _complex(z)
    a = zc[fr.edge_f] * jnp.exp(-4j * fr.t_f)
    b = zc[fr.edge_g] * jnp.exp(-4j * fr.t_g)
    return jnp.sum(jnp.abs(a - b) ** 2)


def feature_constraints(v: np.ndarray, f: np.ndarray, fr: MeshFrames, edges: np.ndarray):
    """Faces next to each constrained edge (vertex pairs, e.g. Rust `fymesher.feature_edges`) and their target z."""
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    want = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in np.asarray(edges).reshape(-1, 2)}
    faces, targets = [], []
    for fi, tri in enumerate(f):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            if (min(a, b), max(a, b)) in want:
                d = v[b] - v[a]
                t = np.arctan2(d @ fr.e2[fi], d @ fr.e1[fi])
                faces.append(fi)
                targets.append(np.exp(4j * t))
    return np.array(faces, dtype=np.int64), np.array(targets, dtype=np.complex128)


def total_energy(z, fr: MeshFrames, c_faces, c_targets, w_align=10.0, w_unit=1.0):
    zc = _complex(z)
    e = smoothness_energy(z, fr)
    if len(c_faces):
        e = e + w_align * jnp.sum(jnp.abs(zc[c_faces] - c_targets) ** 2)
    e = e + w_unit * jnp.sum((jnp.abs(zc) ** 2 - 1.0) ** 2)
    return e


def optimize_crossfield(v, f, feature_edges=None, steps=2000, lr=0.05, seed=0, w_align=10.0, w_unit=1.0):
    """Gradient descent (jit-compiled) on total_energy. Returns (z (F,2) numpy, MeshFrames, final energy)."""
    fr = mesh_frames(v, f)
    if feature_edges is not None and len(feature_edges):
        cf, ct = feature_constraints(v, f, fr, feature_edges)
    else:
        cf, ct = np.zeros(0, np.int64), np.zeros(0, np.complex128)
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, len(f))
    z0 = jnp.asarray(np.stack([np.cos(ang), np.sin(ang)], axis=1))
    energy = lambda z: total_energy(z, fr, cf, ct, w_align, w_unit)  # noqa: E731
    grad = jax.grad(energy)

    @jax.jit
    def run(z):
        def body(_, z):
            g = grad(z)
            # normalised step: robust to mesh size without a line search (M2 replaces this with a sparse solve)
            return z - lr * g / (1.0 + jnp.max(jnp.abs(g)))

        return jax.lax.fori_loop(0, steps, body, z)

    z = run(z0)
    return np.asarray(z), fr, float(energy(z))


def crossfield_directions(z: np.ndarray, fr: MeshFrames) -> np.ndarray:
    """One world-space representative direction (F,3) of each face's cross."""
    theta = np.arctan2(z[:, 1], z[:, 0]) / 4.0
    return np.cos(theta)[:, None] * fr.e1 + np.sin(theta)[:, None] * fr.e2
