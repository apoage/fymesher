"""Small generated crown, independent of any asset library."""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'bake'))
import glb_tools
import test_bake as tb


def palm(path, fault=None, support_names=None):
    verts, uv, wood, leaves = [], [], [], []

    def add(points, faces, leaf=False):
        indices = leaves if leaf else wood
        indices.extend(len(verts) + i for tri in faces for i in tri)
        verts.extend(points)
        uv.extend([(.75 if leaf else .1, .2 + .1 * (i % 4)) for i in range(len(points))])

    add([(0, -2, 0), (-.2, 0, -.2), (.2, 0, -.2), (0, 0, .2)],
        [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)])
    for sign in (-1, 1):
        if fault != 'grass':
            rings = [[(sign * (x + .05), y, z) for y, z in ((.02, 0), (-.01, .02), (-.01, -.02))]
                     for x in range(4)]
            for k in range(3):
                strip = []
                for i in range(3):
                    j = (i + 1) % 3
                    strip.extend([(i, j, j+3), (i, j+3, i+3)])
                # One welded curve, one chain of distinct rings with equal centres.
                start = rings[k] if sign < 0 else [(x, -y, -z) for x, y, z in rings[k]]
                add(start + rings[k+1], strip)
        if fault == 'nonplant':
            continue
        for k in range(8):
            x = sign * (.25 + .33*k)
            z = .5 * (-1)**k
            y = 2 if fault == 'bush' else 0
            add([(x, y, 0), (x+.1, y, 0), (x+.2, y-.15, z), (x+.1, y-.15, z)],
                [(0, 1, 2), (2, 3, 0)], True)
    if fault == 'joined':
        for k in range(1, 16):
            leaves.extend([leaves[0], leaves[k*6], leaves[k*6+1]])
    groups = [(0, wood), (1, leaves)] if leaves else [(0, wood)]
    if support_names:
        groups = [(0, wood[:6]), (1, leaves), (2, wood[6:])]
    tb._write_custom_glb(path, verts, uv, [], mat_prims=groups,
                         textures_list=[(tb._png_bytes(), 0), (tb._png_bytes(rgb=(30, 180, 50)), 0)])
    doc, data = glb_tools.read_glb(path)
    doc['materials'][1]['name'] = 'green'
    if support_names:
        doc['materials'][0]['name'] = support_names[0]
        doc['materials'].append(dict(doc['materials'][0], name=support_names[1]))
    glb_tools.write_glb(path, doc, data)


def run(tmp, name, *selection):
    return subprocess.run([sys.executable, HERE / 'frond_cards.py', '--in', tmp / 'in.glb',
                           '--out', tmp / name, '--faces', '32,16', *selection], capture_output=True, text=True)


def test_refuse_non_fronds(tmp_path):
    for fault in ('grass', 'bush', 'joined', 'nonplant', None):
        palm(tmp_path / 'in.glb', fault)
        r = run(tmp_path, 'bad', '--material', 'green' if fault else 'missing')
        assert r.returncode == 2 and 'no fronds' in r.stderr and 'Traceback' not in r.stderr, r.stderr
        assert not (tmp_path / 'bad').exists()
    r = run(tmp_path, 'cut', '--uv', '.7,.24,.8,.26')
    assert r.returncode == 2 and 'cuts triangles' in r.stderr
    assert not (tmp_path / 'cut').exists()


def test_support_names(tmp_path):
    for folder, names in [('unique', ('Trunk', 'Fruit')), ('duplicate', ('Bark', 'Bark')),
                          ('atlas', ('Fronds', 'Fruit'))]:
        palm(tmp_path / 'in.glb', support_names=names)
        r = run(tmp_path, folder, '--material', 'green')
        assert r.returncode == 0, r.stderr
        for level in (1, 2):
            doc, _ = glb_tools.read_glb(tmp_path / folder / f'LOD{level}.glb')
            actual = [m['name'] for m in doc['materials']]
            assert len(actual) == len(set(actual)) == 3
            assert actual[-1] == 'Fronds'
            assert actual[:2] == {'unique': ['Trunk', 'Fruit'], 'duplicate': ['Bark', 'Bark-1'],
                                  'atlas': ['Fronds-1', 'Fruit']}[folder]


def test_nested_deterministic_mask(tmp_path):
    palm(tmp_path / 'in.glb')
    for name in ('a', 'b', 'c'):
        args = ['--uv', '.6,0,1,1'] if name == 'c' else ['--material', 'green']
        r = run(tmp_path, name, *args)
        assert r.returncode == 0, r.stderr
    import frond_cards as cards
    ids = []
    for i, budget in enumerate((32, 16), 1):
        file = f'LOD{i}.glb'
        path = tmp_path / 'a' / file
        for name in ('b', 'c'):
            assert path.read_bytes() == (tmp_path / name / file).read_bytes()
        assert 4 < glb_tools.scene_triangles(path) <= budget
        doc, data = glb_tools.read_glb(path)
        mat = doc['materials'][-1]
        assert mat['alphaMode'] == 'MASK' and mat['doubleSided'] and mat['alphaCutoff'] == .5
        prim = doc['meshes'][0]['primitives'][-1]
        assert 'NORMAL' in prim['attributes']
        ids.append(set(prim['extras']['fronds']))
        view = doc['bufferViews'][doc['images'][-1]['bufferView']]
        start = view['byteOffset']
        tex = cards.decode_png(data[start:start+view['byteLength']])
        assert tex[:, :, :3].min() > 0
        coverage = np.mean(tex[:, :, 3] >= 128)
        assert .01 < coverage < .95
        for level in range(1, int(np.log2(max(tex.shape[:2])))+1):
            mip = cards.decode_png((tmp_path / 'a' / f'mip{level}.png').read_bytes())
            alpha = mip[:, :, 3]
            assert alpha.shape == tuple(max(1, n >> level) for n in tex.shape[:2])
            assert abs(np.sum(alpha >= 128) - coverage * alpha.size) <= .51
    assert len(ids[0]) == 2 and ids[1] < ids[0] and ids[1]
