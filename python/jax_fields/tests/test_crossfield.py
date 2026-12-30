import jax
import jax.numpy as jnp
import numpy as np

from jax_fields import crossfield_directions, grid_mesh, mesh_frames, optimize_crossfield, smoothness_energy, total_energy


def boundary_edges(f):
    cnt = {}
    for tri in f:
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            cnt[key] = cnt.get(key, 0) + 1
    return np.array([e for e, c in cnt.items() if c == 1])


def test_constant_field_on_plane_has_zero_energy():
    v, f = grid_mesh(5)
    fr = mesh_frames(v, f)
    # world-aligned cross expressed in each face's frame: angle of world x in that frame
    t = np.arctan2(np.array([1.0, 0, 0]) @ fr.e2.T, np.array([1.0, 0, 0]) @ fr.e1.T)
    z = jnp.asarray(np.stack([np.cos(4 * t), np.sin(4 * t)], axis=1))
    assert float(smoothness_energy(z, fr)) < 1e-20


def test_gradient_matches_finite_differences():
    v, f = grid_mesh(3)
    fr = mesh_frames(v, f)
    rng = np.random.default_rng(1)
    z = jnp.asarray(rng.normal(size=(len(f), 2)))
    cf, ct = np.array([0, 3]), np.array([1.0 + 0j, 1j])
    e = lambda z: total_energy(z, fr, cf, ct)  # noqa: E731
    g = np.asarray(jax.grad(e)(z))
    h = 1e-6
    for i, k in [(0, 0), (5, 1), (10, 0)]:
        dz = np.zeros((len(f), 2))
        dz[i, k] = h
        fd = (float(e(z + dz)) - float(e(z - dz))) / (2 * h)
        assert abs(fd - g[i, k]) < 1e-5 * max(1.0, abs(fd))


def test_boundary_aligned_field_on_plane():
    v, f = grid_mesh(6)
    z, fr, energy = optimize_crossfield(v, f, boundary_edges(f), steps=3000, lr=0.05)
    d = crossfield_directions(z, fr)
    # every face's cross is axis-aligned (x or y) like the square's boundary
    off_axis = np.minimum(np.abs(d[:, 0]), np.abs(d[:, 1]))
    assert off_axis.max() < 0.05, off_axis.max()
    assert float(smoothness_energy(jnp.asarray(z), fr)) < 1e-3
