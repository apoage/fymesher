# The owner's acceptance scene (FYM-FS5)

A reproducible stand-in for the scene the owner described on 2026-12-13 (design decisions, entries 22:20 and
22:30): a cube, a bevelled cube, a ball, a squashed canister and a human face, boolean-merged, plus a random
polygon-soup blob with no function behind it; subdivided, lightly sculpted, voxel-remeshed to a high-poly and
un-subdivided. The result is ONE fused skin with no structure left: THE INPUT. Every part has known parameters (the
ground truth), so an arm can be scored on what it recovers, not only on how close its surface is.

What the tool should do with it: find the cube, the bevelled cube (a box at low levels), the ball, the squashed
canister and the face; decline the soup and remesh it by voxel; give each part the topology its function implies; and
return ONE connected watertight object with welded joins (no T-junctions, no double walls).

## Rebuild

Python packages (own venv, not the repo venv): numpy, scipy, manifold3d 4.0.0 (Apache-2.0), trimesh (for the arms).
The face is USC-ICT ICT-FaceKit (MIT), cached by `scripts/spikes/template/fetch_templates.py`; the scene uses
`identity005.obj` (a PCA identity, not the generic neutral mesh the head template was built from). Blender 5.3.

```
OUT=<out dir>; V=v2                                       # variants v1 clean, v2 as described, v3 harder
python build_parts.py --variant $V --head-obj <cache>/raw/ict/identity005.obj --out $OUT/$V
orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 \
    blender -b --factory-startup -P build_blender.py -- --step hi --dir $OUT/$V      # subsurf, sculpt, voxel remesh
orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 \
    blender -b --factory-startup -P build_blender.py -- --step input --dir $OUT/$V   # un-subdivide (+ collapse)
python scene_score.py label $OUT/$V                       # labels.npz: nearest true part per input triangle
```

| step | tool | what |
|---|---|---|
| parts | numpy | cube (sharp), bevelled cube (4 vertical edges, radius 0.12, 8 segments; rotated 20 deg), UV sphere, canister (capped cylinder, then squash scale (1.3, 0.75, 0.85) -> Gaussian dent -> 14 deg bend), ICT head (largest body, holes closed by fans, scaled to 0.8 tall), soup (4 noisy open blobs with flipped + duplicate faces, 3 crumpled strips, a 3-way non-manifold fin) |
| union | manifold3d (exact) | cube + bevelled cube + ball + canister + head -> one genus-0 solid; the soup is concatenated, not unioned (real soup cannot be) |
| subdivide | Blender Subdivision Surface, SIMPLE, level 2 | density only: Catmull-Clark would round the boxes away and the ground truth would no longer hold |
| little sculpt | numpy in Blender | displacement along the vertex normal by 8 random Fourier modes (wavelengths 8-25 % of the diagonal); RMS amplitude 0 / 0.3 % / 1 % of the diagonal (v1 / v2 / v3) |
| high-poly | Blender voxel remesh | voxel size from the surface area for about 600k triangles (measured 728k-796k) |
| the input | Blender Decimate Un-Subdivide x1, then Collapse | un-subdivide alone stops at 405k-518k triangles on a voxel grid, so a collapse finishes at 150k (brief: 100k-200k) |

Seeds: v1 1501, v2 1502, v3 1503 (soup draws); the sculpt uses seed + 7. `gt/<variant>.json` is the committed copy of
each variant's `gt.json` (every parameter, transform, seed, licence and build setting).

## Score

- `scene_score.py label`: each input triangle's nearest true part (60k area-uniform samples per part) -> region truth.
- `scene_score.py stats <mesh> --ref <variant dir>`: components, watertight (every edge used by exactly two faces,
  consistently oriented), quad share, irregular vertices, T-junctions (a vertex on the interior of a boundary edge),
  double walls (a face with an opposite-facing face within 0.4 % of the diagonal that shares no vertex), and the
  output triangles nearest each true part (the soup's share).
- `scene_score.param_errors`: relative errors of a found term against the ground truth (box half extents sorted, so
  any axis order matches; centres relative to the part's largest half extent / radius; the canister's radius against
  the mean semi-axis of its elliptic section).
- `run_arms.py`: every arm at budgets 300 / 1,500 / 6,000 (function search FS1 terms + spike, FS3 families, the head
  template on the whole input and on the head crop, fymesher decimate / quad / voxel, the router default and
  `--purpose low_poly`, Blender collapse / QuadriFlow / voxel + quads), scored as above plus `fymesher bench-score`
  against the input.
- `crop_parts.py` + `oracle.py`: the ORACLE split (each true part handed to the function arms on its own) for
  parameter recovery while the fused scene is still declined.
- `sheets.py`: one contact sheet per variant.

Test: `test_owner_scene_score.py` (the scorer on `fixture/owner_v1_3k.obj`, the v1 input voxel-remeshed to 3,000
triangles, and its labels; no Blender).
