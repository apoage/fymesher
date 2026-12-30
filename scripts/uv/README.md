# scripts/uv - clean UV layer for a low-poly GLB (FYM-X1b; opt-in, no texture baking)

```
python3 scripts/uv/unwrap.py --in low.glb --out low_uv.glb                 # TEXCOORD_0 with the default method
python3 scripts/uv/unwrap.py --in low.glb --out low_uv.glb --set 1         # TEXCOORD_1, an existing UV0 untouched
python3 scripts/uv/unwrap.py --in low.glb --out low_uv.glb --method xatlas-tuned
```

Needs: python3 with numpy, scipy (+ trimesh only for the tests / comparison); the unwrapper package of the chosen
method: `uvunwrap` (PyPI, MIT) or `xatlas` (PyPI, MIT) - not in the repo venv, install them in your own venv
(`pip install uvunwrap xatlas`). Without it: one-line error naming the package, exit 2. The Blender methods (and the
fallback) need `blender` on PATH (5.3.0 tested) or `$FYMESHER_BLENDER`; `$UV_BLENDER_PREFIX` wraps the call (e.g.
`orch-res run blender --`).

What it does: welds the GLB's primitives by position (world space), unwraps with the method, MEASURES the result with
`uv_metrics.py`, and writes the UV into a copy of the GLB (vertices split only where the new UV needs it; every
other vertex attribute, incl. an existing TEXCOORD_0, is carried; materials, images, nodes untouched). Check: 0
flipped and 0 overlapping UV triangles. A method that fails it falls back to the baseline (Blender Smart UV 66 deg,
what scripts/bake does) with a warning; if the baseline fails too, nothing is written (exit 3). A JSON report
(method used, fallback, metrics) goes to stdout.

Limits: no Draco / meshopt-compressed GLBs, no sparse accessors, no external buffers (clear error); morph targets
are dropped from rewritten primitives; a mesh used by several nodes is unwrapped in its first node's space; the
rewritten primitives' old accessors stay in the binary chunk (valid file, a little larger).

## Files

| file | what |
|---|---|
| `unwrap.py` | the opt-in step (CLI) |
| `methods.py` | the arms: Blender Smart UV 66 / 80+pack / 89+pack, xatlas defaults / tuned, uvunwrap, Blender sharp-edge seams + ABF / Minimum Stretch, farthing (`$FARTHING_BIN`) raw / V-flipped |
| `seams.py` | seams from sharp edges (> 30 deg) + cut-to-disk (Seamster-style first cut, Gu et al. 2002 cut graph) for Blender's `uv.unwrap` |
| `blender_unwrap.py` | Blender worker: one mesh, one setting per process |
| `uv_metrics.py` | UV quality, one implementation for every arm (Sander 2001 stretch, Shay 2022 angle distortion, packing, density spread, flips, exact overlaps, readability proxies) |
| `glb_io.py` | minimal GLB reader / writer (no glTF package needed) |
| `compare/` | the X1b comparison: `make_inputs.py`, `run_compare.py`, `rank.py`, `sheets.py` |

Tests: `pytest scripts/uv` (pure python, fakes for the unwrappers); `-m uvdeps` real xatlas / uvunwrap (own venv);
`-m blender` real Blender baseline.

## Measured (FYM-X1b, 2026-12-13)

Inputs: 16 meshes = 6 public models (hard-surface khr-boombox, khr-lantern; organic arena-spar3d-fox, obja-diane-iv;
multi-part khr-chair-damask, khr-traffic-cone) x 500 / 2,000 triangles (fymesher `clean.t210` + `decimate.qem`) + 4 synthetic
(box, cylinder, bevelled box, L-pipe). Same gutter for every arm (4 px at 1024). Ranking rule fixed before any run
(flips or overlaps = disqualified on that mesh; rank on islands, single-triangle islands, stretch L2, straight-border
share x2, angle distortion, seam ratio, packing, density spread x1). Raw data: `out/unwrap_v01/` (rows.json, table.md,
sheets/*.jpg) - not tracked.

| arm | mean score (lower = better) | qualified meshes | median islands | median single-tri islands | median stretch L2 | median packing | median straight share | median s |
|---|---|---|---|---|---|---|---|---|
| uvunwrap | 28.1 | 16/16 | 47.5 | 12.5 | 1.002 | 0.69 | 0.83 | 0.04 |
| farthing-vflip (post-hoc) | 40.3 | 14/16 | 31.0 | 2.5 | 1.002 | 0.67 | 0.78 | 0.18 |
| xatlas-tuned | 50.1 | 14/16 | 49.5 | 9.5 | 1.012 | 0.60 | 0.85 | 4.29 |
| blender-sharp-minstretch | 88.2 | 7/16 | 127.5 | 47.5 | 1.011 | 0.53 | 0.81 | 4.86 |
| blender-smart80-pack | 90.0 | 7/16 | 106.0 | 44.5 | 1.018 | 0.62 | 0.86 | 14.89 |
| blender-smart66 | 94.0 | 6/16 | 125.0 | 48.0 | 1.011 | 0.47 | 0.88 | 0.00 |
| blender-smart89-pack | 94.2 | 6/16 | 66.5 | 28.5 | 1.540 | 0.62 | 0.84 | 11.15 |
| blender-sharp-abf | 102.4 | 4/16 | 127.5 | 47.5 | 1.000 | 0.58 | 0.79 | 8.09 |
| xatlas | 120.0 | 0/16 | 48.5 | 11.5 | 1.004 | 0.58 | 0.84 | 0.08 |
| farthing | 120.0 | 0/16 | 31.0 | 2.5 | 1.002 | 0.67 | 0.78 | 0.14 |

**Winner: uvunwrap 0.3.0** (default of `unwrap.py`): the only arm with 0 flips and 0 overlaps on all 16 meshes, best mesh
score on 13 / 16 among the pre-registered arms (7 / 16 once the post-hoc farthing-vflip is added), about 0.04 s per mesh. Where it loses: (1) border straightness / axis alignment on the primitives
(it rotates islands freely: L-pipe axis share 0.57 vs 0.90 for Smart UV 66; 4th of 8 on syn-box and syn-bevel-box,
where every arm is near-perfect); (2) single-triangle islands: median 12.5 vs 9.5 for xatlas-tuned (2nd on
arena-spar3d-fox_500); (3) the cylinder: 5 islands where sharp-edge seams + ABF give the ideal 3 (2nd). Its maps are
"good machine atlases" (few islands, no stretch), not artist UV0s: the public meshes still get 36-236 islands (fox 45-50, Diane 96-207, lantern 150-236).
Other findings: Smart UV 66 (today's baseline) overlaps triangles inside one island on 10 / 12 public meshes (2-59
faces); raw xatlas mirrors whole charts on 16 / 16 (its packer's free rotation mirrors again; `xatlas-tuned` =
`max_cost` 6, `straightness_weight` 12, `max_iterations` 4, `bruteForce`, then un-mirror + axis-only re-pack);
Blender `uv.unwrap` (ABF) after sharp-edge seams + cut-to-disk overlaps on 11 / 12 public meshes (3-831 faces; large
curved charts fold); Blender
seconds exclude Blender start-up and include `pack_islands` (10-25 s).
farthing-cli 0.24.0 (MIT-0, built from crates.io in < 3 min) writes its glTF UVs V-mirrored: all triangles flipped on 16 / 16
(disqualified as run). Post-hoc `farthing-vflip` (V flipped back, NOT in the pre-registered arm list): the most readable
maps (median 31 islands / 2.5 single-triangle islands vs 47.5 / 12.5 for uvunwrap; fox 21-25 islands), best mesh score on
9 / 16, but 5 overlapping triangles on khr-lantern_2000 and obja-diane-iv_500, so 14 / 16 < the 15 / 16 the rule needs.
It is the first candidate for a follow-up (owner question in the hand-back).

