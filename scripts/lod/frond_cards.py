#!/usr/bin/env python3
"""Opt-in frond replacement for static, Y-up, textured GLBs. See docs/API.md."""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

import glb_tools
from frond_geometry import bake, detect
from frond_texture import decode_png, levels, png


def load(path):
    doc, data = glb_tools.read_glb(path)
    node, = doc['nodes']
    mesh, = doc['meshes']
    if (node.get('mesh') != 0 or set(node) - {'name', 'mesh', 'extras'} or doc.get('animations')
            or doc.get('extensionsRequired') or len(doc['buffers']) != 1 or 'uri' in doc['buffers'][0]):
        raise ValueError('need one static mesh without transforms or external buffers')

    def array(i, kind):
        a = doc['accessors'][i]
        view = doc['bufferViews'][a['bufferView']]
        if a['type'] != kind or 'sparse' in a or view['buffer'] != 0 or a['count'] < 1:
            raise ValueError('unsupported accessor')
        width = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[kind]
        dtype = np.dtype({5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']])
        if (width == 1) != (dtype.kind == 'u'):
            raise ValueError('need float attributes and unsigned indices')
        stride = view.get('byteStride', width*dtype.itemsize)
        off = a.get('byteOffset', 0)
        if (stride < width*dtype.itemsize or off < 0 or
                off+(a['count']-1)*stride+width*dtype.itemsize > view['byteLength']):
            raise ValueError('bad accessor extent')
        return np.ndarray((a['count'], width), dtype, data, view.get('byteOffset', 0)+off,
                          (stride, dtype.itemsize))

    pieces, mats = [], []
    for p in mesh['primitives']:
        attrs = p['attributes']
        if (p.get('mode', 4) != 4 or p.get('targets') or
                set(attrs) - {'POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT'}):
            raise ValueError('need triangles with UV0, without extra colour or UV sets')
        indices = array(p['indices'], 'SCALAR').reshape(-1, 3)
        fields = [array(attrs['POSITION'], 'VEC3'), array(attrs['TEXCOORD_0'], 'VEC2')]
        if 'NORMAL' in attrs:
            fields.append(array(attrs['NORMAL'], 'VEC3'))
        pieces.append(np.column_stack(fields)[indices].astype(float))
        mats.extend([p['material']]*len(indices))
    triangles = np.concatenate(pieces)
    if not np.isfinite(triangles).all() or min(mats) < 0 or max(mats) >= len(doc['materials']):
        raise ValueError('invalid coordinates or materials')
    return doc, data, triangles, np.array(mats)


def textures(doc, data, used):
    cache, result = {}, {}
    for m in used:
        mat = doc['materials'][m]
        pbr = mat.get('pbrMetallicRoughness', {})
        ref = pbr.get('baseColorTexture')
        if mat.get('alphaMode', 'OPAQUE') not in ('OPAQUE', 'MASK'):
            raise ValueError('blended source material')
        if ref is None:
            image = np.full((1, 1, 4), 255, np.uint8)
        else:
            if ref.get('texCoord', 0) or ref.get('extensions'):
                raise ValueError('need untransformed UV0')
            i = doc['textures'][ref['index']]['source']
            if i not in cache:
                v = doc['bufferViews'][doc['images'][i]['bufferView']]
                start = v.get('byteOffset', 0)
                cache[i] = decode_png(data[start:start+v['byteLength']])
            image = cache[i]
        rgba = np.full((*image.shape[:2], 4), 255, np.uint8)
        factor = pbr.get('baseColorFactor', [1]*4)
        rgba[..., :3] = np.round(image[..., :3]*np.power(factor[:3], 1/2.2))
        if mat.get('alphaMode') == 'MASK':
            alpha = image[..., 3]/255 if image.shape[2] == 4 else 1
            rgba[..., 3] = np.where(alpha*factor[3] >= mat.get('alphaCutoff', .5), 255, 0)
        result[m] = rgba
    return result


def append(doc, data, raw):
    data.extend(b'\0'*(-len(data)%4))
    doc['bufferViews'].append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
    data.extend(raw)
    doc['buffers'][0]['byteLength'] = len(data)
    return len(doc['bufferViews'])-1


def primitive(doc, data, tri, material):
    def accessor(values, kind):
        view = append(doc, data, values.tobytes())
        a = dict(bufferView=view, count=len(values), type=kind,
                 componentType=5125 if kind == 'SCALAR' else 5126)
        if kind == 'VEC3':
            a.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        doc['accessors'].append(a)
        return len(doc['accessors'])-1

    vertices, ids = np.unique(tri.reshape(-1, tri.shape[-1]).astype('<f4'), axis=0, return_inverse=True)
    attrs = dict(POSITION=accessor(vertices[:, :3], 'VEC3'), TEXCOORD_0=accessor(vertices[:, 3:5], 'VEC2'))
    if vertices.shape[1] == 8:
        attrs['NORMAL'] = accessor(vertices[:, 5:], 'VEC3')
    p = dict(attributes=attrs, indices=accessor(ids.ravel().astype('<u4'), 'SCALAR'), material=material)
    doc['meshes'][0]['primitives'].append(p)
    return p


def support(path, source, tri, mats):
    doc = dict(asset={'version': '2.0'}, scene=0, scenes=[{'nodes': [0]}], nodes=[{'mesh': 0}],
               meshes=[{'primitives': []}], buffers=[{}], bufferViews=[], accessors=[], materials=[])
    data = bytearray()
    for m in np.unique(mats):
        primitive(doc, data, tri[mats == m], len(doc['materials']))
        doc['materials'].append({'name': f'support-{m}'})
    glb_tools.write_glb(path, doc, data)
    report = glb_tools.transplant_materials(source, path, path)
    if report['unmatched']:
        raise ValueError('could not carry support materials')


def generate(args):
    budgets = [int(n) for n in args.faces.split(',')]
    if min(budgets) < 13 or budgets != sorted(set(budgets), reverse=True):
        raise ValueError('need decreasing budgets of at least 13 triangles')
    if args.out.exists() or args.out.is_symlink():
        raise ValueError('use a new output directory')
    doc, data, tri, mats = load(args.source)
    x, uv = tri[..., :3], tri[..., 3:5]
    if args.uv is not None:
        a, b, c, d = map(float, args.uv.split(','))
        if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError('expected u0,v0,u1,v1 in [0,1]')
        inside = ((uv >= [a, b]) & (uv <= [c, d])).all(-1)
        selected = inside.all(1)
        # Separating axes for rectangle vs triangle: U, V, and all three edge normals.
        overlap = ((uv.max(1) >= [a, b]) & (uv.min(1) <= [c, d])).all(1)
        corners = np.array([[a, b], [a, d], [c, b], [c, d]])
        edges = np.roll(uv, 1, axis=1)-uv
        for axis in (edges[..., ::-1]*[-1, 1]).transpose(1, 0, 2):
            face = (uv*axis[:, None]).sum(-1)
            box = axis @ corners.T
            overlap &= (face.min(1) <= box.max(1)) & (box.min(1) <= face.max(1))
        if (overlap & ~selected).any():
            raise ValueError('UV rectangle cuts triangles')
    else:
        matches = [i for i, m in enumerate(doc['materials']) if m.get('name') == args.material]
        if len(matches) != 1:
            raise ValueError('need one matching leaf material')
        selected = mats == matches[0]
    ribs = detect(x, selected)
    replaced = np.concatenate([g for g, _ in ribs])
    fixed = np.ones(len(x), bool)
    fixed[replaced] = False
    if not fixed.any() or uv[replaced].min() < 0 or uv[replaced].max() > 1:
        raise ValueError('need remaining support and non-tiling frond UVs')
    atlas, cards = bake(x, uv, mats, textures(doc, data, np.unique(mats[replaced])), ribs)
    raw = png(atlas)
    report = dict(atlas=list(atlas.shape[1::-1]), atlas_bytes=len(raw),
                  source_bytes=glb_tools.texture_bytes(args.source), lods=[])
    # Synthetic unique names survive the CLI even when source names are absent or duplicated.
    source_names = {}
    for i, mat in enumerate(doc['materials']):
        source_names[f'support-{i}'] = mat.get('name')
        mat['name'] = f'support-{i}'
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = base / 'named.glb'
        glb_tools.write_glb(src, doc, data)
        original = base / 'support.glb'
        support(original, src, tri[fixed], mats[fixed])
        dest = base / 'finished'
        dest.mkdir()
        for level, mip in enumerate(levels(atlas), 1):
            (dest / f'mip{level}.png').write_bytes(png(mip))
        for i, budget in enumerate(budgets, 1):
            count = min(len(cards), (budget-min(int(fixed.sum()), max(4, budget//3)))//12)
            if count < 1:
                raise ValueError('budget cannot hold support and a frond')
            geometry = np.concatenate(cards[:count])
            target = budget-len(geometry)
            path = original
            if fixed.sum() > target:
                run = base / str(i)
                proc = subprocess.run([args.fymesher, 'run', 'builtin:decimate', original, '--attributes',
                                       '-o', run, '--set', f'decimate.target_faces={target}'],
                                      capture_output=True, text=True, timeout=300)
                if proc.returncode not in (0, 4):
                    raise ValueError('support decimation: '+proc.stderr[-400:])
                path = run / 'out.glb'
                if glb_tools.transplant_materials(original, path, path)['unmatched']:
                    raise ValueError('unmatched decimated material')
            faces = glb_tools.scene_triangles(path)+len(geometry)
            if not len(geometry) < faces <= budget:
                raise ValueError(f'support missed budget ({faces}/{budget})')
            out, binary = glb_tools.read_glb(path)
            # Restore names only after matching materials, and only disambiguate surviving slots.
            used = {'Fronds'}
            reserved = {source_names[m['name']] for m in out['materials']}
            for mat in out['materials']:
                original_name = source_names[mat['name']]
                base_name = original_name or mat['name']
                name = base_name
                suffix = 1
                while name in used or (name != original_name and name in reserved):
                    name = f'{base_name}-{suffix}'
                    suffix += 1
                mat['name'] = name
                used.add(name)
            buf = bytearray(binary)
            out.setdefault('images', []).append(dict(bufferView=append(out, buf, raw), mimeType='image/png'))
            out.setdefault('samplers', []).append(dict(minFilter=9729, magFilter=9729, wrapS=33071, wrapT=33071))
            out.setdefault('textures', []).append(dict(source=len(out['images'])-1, sampler=len(out['samplers'])-1))
            pbr = dict(baseColorTexture=dict(index=len(out['textures'])-1), metallicFactor=0, roughnessFactor=.92)
            out['materials'].append(dict(name='Fronds', doubleSided=True, alphaMode='MASK', alphaCutoff=.5,
                                         pbrMetallicRoughness=pbr))
            prim = primitive(out, buf, geometry, len(out['materials'])-1)
            prim['extras'] = {'fronds': [int(g.min()) for g, _ in ribs[:count]]}
            glb_tools.write_glb(dest / f'LOD{i}.glb', out, buf)
            report['lods'].append(dict(target=budget, faces=faces, fronds=count))
        args.out.mkdir(parents=True)
        for file in sorted(dest.iterdir()):
            (args.out / file.name).write_bytes(file.read_bytes())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in', dest='source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--faces', required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--uv', help='u0,v0,u1,v1')
    group.add_argument('--material')
    parser.add_argument('--fymesher', default=os.environ.get('FYMESHER_BIN', 'fymesher'))
    args = parser.parse_args()
    try:
        print(json.dumps(generate(args)))
    except (ValueError, KeyError, TypeError, IndexError, OSError, struct.error, zlib.error,
            subprocess.TimeoutExpired) as e:
        parser.error(f'no fronds exported: {e}')


if __name__ == '__main__':
    main()
