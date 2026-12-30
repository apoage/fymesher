# Function-search term library (FYM-FS3)

These are the mathematical descriptions the function search can match against a shape. Each family is one file and implements the term contract (`propose(region)`, `fit(candidate, region)`, `emit(params, level) -> (mesh, guides)`, `describe(params)`; see `_fs3_core.py`). Every family is scored by the same loss (`_fs3_core.common_loss`):

- two-sided surface distance;
- silhouette IoU from 7 views;
- normal deviation against PCA-smoothed reference normals.

Each family also turns ONE fit into topology at every level of detail. At level `l` the resolution is `res_l = LEVEL_RES[l] x diag`, with `LEVEL_RES = (0.0005, 0.002, 0.006, 0.02, 0.06)`.

The table grows with every lane. Recovery means every parameter of the ground truth is within 2 %, using the per-family rules below. Numbers come from `out/functerms_v01/` (see the lane hand-back `review FYM-FS3-function-term-library`).

| family | math | parameters | emits per level | source | recovery (n0 / n1 / n2) | real models explained | known failures |
|---|---|---|---|---|---|---|---|
| `deformed.py` | rounded box / rounded cylinder (exact SDF) under taper -> twist -> bend | centre, rotation, half extents, bevel r, taper (tx, ty), twist, bend angle | bevel: r <= res gives the plain box / cylinder with the OUTER extents (a bevelled cube becomes a box); otherwise k bevel segments with sagitta <= res. Cylinder sides are a multiple of 4. Axial rings are added only for bend / twist | Barr 1981 (superquadrics), Barr 1984 (global deformations), Solina & Bajcsy 1990 (fitting by the inside-outside residual) | 5/5 / 5/5 / 3/5 (13/15; accepted 15/15) | wooden_crate 5 boxes, 76 % of area; barrel 0 (bulge); cord_spool 0; organic negatives 0/5 | elliptic sections and superquadric exponents are not in the vocabulary; one term per region (no union) |
| `horn.py` | circle swept along a cubic B-spline spine, r(s) quadratic, flat caps (canal surface) | control points (4-6, chosen by BIC), radius coefficients, caps | stations by Douglas-Peucker on (spine, radius) with outer-fibre deviation <= res; one extra ring on each elbow; sides use tolerance res/2, so rings drop first and sides second; rotation-minimising frames | Binford 1971 (generalised cylinder), Lazarus & Verroust 1999 (geodesic level-set skeleton), Wang et al. 2008 (RMF) | 4/5 / 4/5 / 4/5 (12/15; accepted 12/15) | metal_gutter 0 (open U channels); steel_shelves 0; dead_tree_trunk 0; organic negatives 0/5 | branching tubes; non-circular profiles; it can stall on a short spine (handle_arc n0) |
| `curves.py` | crease network: chains of edges with dihedral >= 35 deg on bilaterally filtered normals, each one an MDL curve (line, arc, circle, ellipse, composite, spline) | per curve: model, length, mean dihedral, silhouette flag | GUIDE strokes only (`kind: feature`, guide-file format). A curve survives when length >= 4 res and (silhouette or dihedral >= THETA_LEVEL[l]); each surviving curve is refit at tolerance res | Zheng et al. 2011 (bilateral normal filtering); the structure spike's MDL `curve_terms.fit_curve` | 5/5 / 0/5 / 0/5 (5/15); 0 false curves on all 15; n1 recall 0, n2 recall 0-0.25 | fandisk 30 curves; gopro_clamp 8 (of 222 candidates); counter_part 1 (coarse 1 k-face CAD); organic negatives 0/5 | noisy input (n1) and voxel staircases (n2): the raw-mesh support gate rejects their creases (chosen: 0 false creases on organic input); coarse or detailed CAD parts lose creases (sides not planar within 4 % diag)
| `repeat.py` | generator x transform set: radial / linear / lattice / free; fractal = IFS tiers of similarity maps; mirror plane | pattern (centre, axis, n, slots / step / steps), generator (a family-1 term or the prototype mesh), fractal maps + depth, mirror normal + offset | every copy emits the generator at the level; copies under 2 res are dropped; a fractal keeps only the tiers above 2 res; mirror gives a guide `symmetry` entry when the plane is a world axis | Hutchinson 1981 (IFS), Prusinkiewicz & Lindenmayer 1990 (L-systems); the spike's `widened.detect_repetitions` method (PCA + Procrustes ICP), ported | 4/5 / 1/5 / 0/5 (5/15); pattern right but generator not a recovered term: +2 at n1 | steel_shelves 5 terms, 100 % of area (5 shelves = bevelled-box generator x linear 5, plus lattices of posts); deltic_engine 6 instance groups, 29 %; planetary_gears 0 (teeth fused into one component per gear); organic negatives 0/5 | parts fused into one mesh component (voxelised input, studs welded to a plate) are not separated, so nothing is found |

## Recovery rules (2 %)

- **deformed**:
  - kind must match;
  - deformation axis within 1.15 deg (for an undeformed box any axis may be matched);
  - centre, half extents and bevel r within 2 % of the largest half extent;
  - taper within 0.02;
  - twist and bend within 2 % of a quarter turn.
- **horn**:
  - spine curves within 2 % of the spine length (both directions, either orientation);
  - radius within 2 % of the max radius at matched arc length;
  - length within 2 %.
- **curves**: every true feature edge must be at least 90 % covered by accepted curves within 2 % of the diag, with 0 false curves.
- **repeat**:
  - pattern type and count must be exact (and radial n);
  - axis within 1.15 deg;
  - centre / step within 2 %;
  - generator shape (sorted half extents, r) within 2 %;
  - fractal: depth and child count exact, scale within 2 %;
  - mirror: normal within 1.15 deg, offset within 2 % of the diag.

## Commands

```
python scripts/bench/gen/fs3_families.py <out>/gt                                  # ground truth: 5 objects x {n0 clean, n1 noise, n2 voxel} per family
FYMESHER_BIN=<cli> python scripts/structure/terms/bench_fs3.py recover <out>/gt <out> --family deformed
FYMESHER_BIN=<cli> python scripts/structure/terms/bench_fs3.py ladder  <out>/gt <out> --family deformed   # vs fymesher decimate / voxel
FYMESHER_BIN=<cli> python scripts/structure/terms/bench_fs3.py blender <out>/gt <out> --family deformed   # Blender collapse decimate, one process per model+setting
python scripts/structure/terms/bench_fs3.py sheets <out>/gt <out> --family deformed                       # contact sheets
FYMESHER_BIN=<cli> python scripts/structure/terms/bench_fs3.py real <mesh> <out> --family deformed --name <name>
```

`curves.py` imports `curve_terms` and `common` from `scripts/structure/` (FS1's promoted copies) or, if those are missing, from `scripts/spikes/structure/`.

# Term families (`scripts/structure/terms/`)

The contract is `terms/__init__.py` (FYM-FS1): `propose(region)`, `fit(candidate, region)` scored by the one
`common_loss` (units of the region step h; accept at <= 2.5 h), `emit(params, level)` -> `Emission` (mesh, strokes,
loops), `describe(params)`. Overview and command: `../README.md`.

| family | module | propose | fit / accept | emit per level | guides | engine default |
|---|---|---|---|---|---|---|
| box (+bevel r), cylinder, cone, sphere | `primitives.py` | PCA / extents | least squares, common loss | segments from the level budget | edges, loops | yes (`FAMILY_MODULES`) |
| csg_program | `csg_program.py` | spike program search | spike fit, common loss | spike budget allocation | curves | yes (`FAMILY_MODULES`) |
| **template** (FYM-FS4) | `template.py` | spike descriptor pre-filters over the template library (`scripts/spikes/template/templates/`: human head, human body, hand, foot, stylized head, animal head, quadruped body) | spike fit + fit gates, then the common loss; partial fits are trimmed to their 3 h support (report: `support_share`, `partial`) | LOD ladder: largest LOD at or under the level count; above the finest LOD Catmull-Clark steps (<= 2) re-projected onto the input; below the coarsest LOD a stated reduction (`decimate --controls`) by `purpose` | feature loops (eyes, mouth, joints) as exact edge rings + open feature strokes | no: import `terms.template` (FS1b) |
| **rings** (FYM-FS4) | `rings.py` | K1/K3 landmark detection (`scripts/spikes/rings/`; spike prefilter, curvature + symmetry fields) | guide-only: loss is `inf`, never accepted as geometry; report `curve_dist_h`, landmarks found | none (no mesh); a ring is kept at a level when its perimeter >= `RING_MIN_SEGMENTS` (8) x the level resolution and it is >= one resolution from the previous kept ring; `deforming` all kept rings exact, `general` innermost exact, `low_poly` only rings >= 16 x resolution, all soft; `info['loops_suggested']` | `guides.json` v1 `EdgeLoop` per kept ring | no: import `terms.rings` |

## Purpose (template levels, until RT6 `--purpose`)

`template.emit(params, level, purpose=...)`, `characters.py --purpose`:

- `general` (default): LOD ladder as is; below the coarsest LOD, edges of the feature rings get a higher collapse cost
  by rank (eye / mouth 5, elbow / knee / wrist / ankle / fingers 4, nose / neck / shoulder 3, waist / chest 2,
  brow / jaw 1).
- `deforming`: rank >= 4 rings are protected curves (`curve_tol` 0: their vertices never move) at every budget; their
  guides are exact loops.
- `low_poly`: reduce down to 5 % of LOD0 (>= 12 faces) with no ring protection; loops are dropped and listed in
  `Emission.dropped`.

## Partial coverage, join (`characters.py`)

When a template explains only part of a region (bust with base, mask, clothed body), the region is split: the template
on the faces it explains (its own sub-region loss must pass), the FS1 `search` on the rest; the template patch and the
rest are stitched (`scripts/spikes/template/stitch.py`) and every new hole is sealed by a minimum-area fill, so a closed
input gives a closed output. Levels below the coarsest LOD reduce the joined mesh.

## Tools

- `characters.py --in M --out DIR --levels a,b --purpose general|deforming|low_poly`: driver (writes `level_<n>.obj`,
  `level_<n>_quads.obj`, `level_<n>_joined.obj`, `guides_<n>.json`, `characters.json`).
- `loops_measure.py`: closed pure quad loops (valence-4 Alt+Click loops) around a feature centre.
- `bench_characters.py`, `bench_rings.py`, `sheets_characters.py`: FYM-FS4 evidence (needs `fymesher` release binary;
  rings and sheets need libigl / rtree / embreex / Pillow, not in the repo venv; `_igl_shim.py` covers the repo venv).
