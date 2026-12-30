"""Recognise open ring strips and project the leaflets into arc-length coordinates."""
from collections import Counter, defaultdict

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

W, H = 768, 288
UP = np.array([0., 1., 0.])


def components(tri):
    points, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(points),)*2)
    labels = connected_components(graph, directed=False)[1][faces[:, 0]]
    order = np.argsort(labels, kind='stable')
    for group in np.split(order, np.flatnonzero(np.diff(labels[order]))+1):
        yield group, points, faces[group]


def tube(points, faces):
    """Two boundary cycles; graph distance from one end labels every successive ring."""
    adj = defaultdict(set)
    edges = Counter()
    for a, b in zip(faces.ravel(), np.roll(faces, 1, axis=1).ravel()):
        adj[a].add(b)
        adj[b].add(a)
        edges[min(a, b), max(a, b)] += 1
    rim = defaultdict(set)
    for (a, b), count in edges.items():
        if count == 1:
            rim[a].add(b)
            rim[b].add(a)
        elif count != 2:
            return None
    if not rim or any(len(n) != 2 for n in rim.values()):
        return None
    ring = {min(rim)}
    while True:
        extra = set().union(*(rim[i] for i in ring)) - ring
        if not extra:
            break
        ring.update(extra)
    if len(ring)*2 != len(rim):
        return None
    end = rim.keys() - ring
    seen, curve, radii = set(), [], []
    while ring:
        if len(ring) != len(end):
            return None
        xyz = points[sorted(ring)]
        curve.append(xyz.mean(0))
        radii.append(np.linalg.norm(xyz-curve[-1], axis=1).max())
        seen.update(ring)
        if ring == end:
            break
        ring = set().union(*(adj[i] for i in ring)) - seen
    length = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    if ring == end and len(seen) == len(adj) and length.min() > 0 and length.sum() > 3*max(radii):
        return np.array(curve)
    return None


def chains(parts, tol):
    if not parts:
        return
    ends = np.vstack([curve[[0, -1]] for _, curve in parts])
    links = {}
    # Many fronds may start at one crown hub. Only join mutual, unique pairs.
    neighbors = cKDTree(ends).query_ball_point(ends, tol)
    for a, group in enumerate(neighbors):
        if len(group) == 2:
            b, = set(group) - {a}
            if len(neighbors[b]) == 2 and a//2 != b//2:
                links[a] = b
    used = set()
    for i in range(len(ends)):
        if i in links or i//2 in used:
            continue
        groups, path = [], []
        while i//2 not in used:
            used.add(i//2)
            faces, curve = parts[i//2]
            groups.append(faces)
            path.extend(curve[::1 if i%2 == 0 else -1][int(bool(path)):])
            if i^1 not in links:
                break
            i = links[i^1]
        if len(path) >= 3:
            yield np.concatenate(groups), np.array(path)


def nearest(x, segments):
    a = segments[:, 0]
    v = segments[:, 1]-a
    q = x[:, None]-a
    t = np.clip((q*v).sum(-1)/(v*v).sum(-1), 0, 1)
    dist = np.linalg.norm(q-t[..., None]*v, axis=-1)
    i = dist.argmin(1)
    return i, t[np.arange(len(i)), i], dist.min(1)


def detect(x, selected):
    if not selected.any() or selected.all():
        raise ValueError('need both separate leaflets and support')
    parts, leaves = [], []
    for g, points, faces in components(x):
        if selected[g].any():
            if not selected[g].all() or len(g) > 32:
                raise ValueError('mixed or joined leaf sheets')
            leaves.append(g)
        else:
            curve = tube(points, faces)
            if curve is not None:
                parts.append((g, curve))
    scale = np.linalg.norm(np.ptp(x.reshape(-1, 3), axis=0))
    ribs = list(chains(parts, scale*1e-5))
    if not ribs or len(leaves) < 6:
        raise ValueError('need unbranched twig chains with separate leaflets')
    segments = np.vstack([np.stack([p[:-1], p[1:]], 1) for _, p in ribs])
    owners = np.repeat(np.arange(len(ribs)), [len(p)-1 for _, p in ribs])
    assignments = defaultdict(list)
    for g in leaves:
        q = x[g].reshape(-1, 3)
        i, t, d = nearest(q, segments)
        j = d.argmin()
        if d[j] > .16*np.linalg.norm(np.ptp(q, axis=0)):
            raise ValueError('leaflet detached from twig')
        k = owners[i[j]]
        assignments[k].append((g, i[j]+t[j]))
    result = []
    for k, group in assignments.items():
        g, path = ribs[k]
        stations = [v for _, v in group]
        if len(group) < 6 or np.ptp(stations) < .35*(len(path)-1):
            raise ValueError('too few leaflets distributed along a twig')
        result.append((np.concatenate([g]+[leaf for leaf, _ in group]), path))
    return sorted(result, key=lambda pair: -len(pair[0]))


def paint(tile, xy, uv, texture):
    for triangle, st in zip(xy, uv):
        x, y = np.floor(triangle.min(0)).astype(int)
        r, b = np.ceil(triangle.max(0)).astype(int)
        matrix = triangle[1:]-triangle[0]
        if abs(np.linalg.det(matrix)) < 1e-8:
            continue
        yy, xx = np.mgrid[y:b, x:r]
        q = (np.stack([xx, yy], -1)+.5-triangle[0]) @ np.linalg.inv(matrix)
        hit = (q.min(-1) >= 0) & (q.sum(-1) <= 1)
        sample = st[0]+q[hit] @ (st[1:]-st[0])
        size = texture.shape[1::-1]
        s, t = np.clip(sample*size, 0, np.subtract(size, 1)).astype(int).T
        rgba = texture[t, s]
        tile[yy[hit], xx[hit]] = np.where(rgba[:, 3:] >= 128, rgba, tile[yy[hit], xx[hit]])


def bake(x, uv, materials, textures, ribs):
    cols = max(1, round(np.sqrt(len(ribs)*H/W)))
    rows = (len(ribs)+cols-1)//cols
    if rows*cols > 128:
        raise ValueError('too many fronds for one atlas')
    atlas = np.zeros((H*rows, W*cols, 4), np.uint8)
    cards = []
    for k, (group, path) in enumerate(ribs):
        q = x[group].reshape(-1, 3)
        side = np.cross(path[-1]-path[0], UP)
        if np.linalg.norm(side) <= .01*np.linalg.norm(path[-1]-path[0]):
            raise ValueError('vertical twig without reliable transverse axis')
        side /= np.linalg.norm(side)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.r_[0, lengths.cumsum()]
        center = interp1d(s, path, axis=0, fill_value='extrapolate')
        i, t, _ = nearest(q, np.stack([path[:-1], path[1:]], 1))
        u = s[i]+lengths[i]*t
        # Either end can be the tip. Include overhang beyond the terminal ring.
        for end, other, mask, sign in [(0, 1, i == 0, -1), (-1, -2, i == len(path)-2, 1)]:
            axis = path[end]-path[other]
            u[mask] += sign*np.maximum(0, (q[mask]-path[end]) @ axis/np.linalg.norm(axis))
        delta = q-center(u)
        h = delta @ side
        width = abs(h).max()*1.02
        if width <= 0 or min(h.max(), -h.min()) < .2*width:
            raise ValueError('leaflets must spread to both sides of the rib')
        xy = np.stack([4+(W-8)*(u-u.min())/np.ptp(u), H/2+(H-8)*h/(2*width)], -1)
        left, top = k%cols*W, k//cols*H
        tile = atlas[top:top+H, left:left+W]
        for m in np.unique(materials[group]):
            mask = materials[group] == m
            paint(tile, xy.reshape(-1, 3, 2)[mask], uv[group[mask]], textures[m])
        if np.mean(tile[..., 3] >= 128) < .01:
            raise ValueError('empty or degenerate projection')
        nearest_hit = distance_transform_edt(tile[..., 3] < 128, return_distances=False, return_indices=True)
        tile[..., :3] = tile[tuple(nearest_hit)][..., :3]
        # Two ribbons share the projection but tilt opposite ways, so level
        # fronds still present some area to an eye-height camera.
        n = 3
        grid = np.linspace(u.min(), u.max(), n+1)
        mid = center(grid)
        tangent = np.gradient(mid, axis=0)
        normal = np.cross(side, tangent)
        if (np.linalg.norm(normal, axis=1) == 0).any():
            raise ValueError('folded-back twig')
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        sag = np.clip(-np.median(delta[:, 1]), 0, .35*width)
        pieces = []
        for slope in (-1, 1):
            strip = []
            for v in (-1, 1):
                pos = mid + width*(v*side-.35*slope*v*UP) - sag*UP
                bent = normal + .45*v*side
                bent /= np.linalg.norm(bent, axis=1, keepdims=True)
                st = np.column_stack([(left+np.linspace(4, W-4, n+1))/(cols*W),
                                      np.full(n+1, (top+H/2+v*(H-8)/2)/(rows*H))])
                strip.append(np.column_stack([pos, st, bent]))
            idx = np.array([[0, 1, 2], [1, 3, 2]]) + 2*np.arange(n)[:, None, None]
            pieces.append(np.stack(strip, 1).reshape(-1, 8)[idx.reshape(-1, 3)])
        cards.append(np.concatenate(pieces))
    return atlas, cards
