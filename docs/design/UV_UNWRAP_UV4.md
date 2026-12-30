# UV unwrapper, FYM-UV4: developable charts, quad-loop charts, upright orientation, mirror stacking

Four opt-in switches of `fymesher uv` (flags and `--params` keys: docs/API.md, section "FYM-UV4"). None is on by
default: on the pre-registered held-out rule none of them qualified (section 5), so the default output stays
byte-identical to the FYM-UV2 unwrapper (checked on 48 inputs against main's CLI: 47 identical, 1 fails on both, see
section 6).

## 1. Developable charts (`--developable`, crates/fymesher-core/src/uv/dev.rs)

- Regions: flood fill across non-feature edges (dihedral <= `feature_deg` 30), i.e. seams on feature edges
  (feature-edge seams as in Lévy, Petitjean, Ray, Maillot, "Least Squares Conformal Maps for Automatic Texture Atlas
  Generation", SIGGRAPH 2002).
- Developability test per region: discrete Gaussian curvature = angle defect 2 pi - sum of the corner angles at each
  region-interior vertex (Meyer, Desbrun, Schröder, Barr, "Discrete Differential-Geometry Operators for Triangulated
  2-Manifolds", VisMath 2002 / Visualization and Mathematics III, 2003). Vertices with defect > `defect_deg` (1 degree)
  are curved; their faces go to the default pipeline, the rest splits into connected components.
- Kind (reported, not used for the cut): normal-cone fit as in D-Charts (Julius, Kraevoy, Sheffer, "D-Charts:
  Quasi-Developable Mesh Segmentation", Computer Graphics Forum 24(3), Eurographics 2005, pp. 581-590,
  doi 10.1111/j.1467-8659.2005.00883.x): all normals within `fit_deg` of one normal = plane; all normals within
  `fit_deg` of a great circle (perpendicular to one axis) = cylinder; of a small circle = cone; else other.
- Cut: a region that is not a disk but has genus 0 (chi = 2 - border loops) is cut along shortest paths (Dijkstra over
  interior edges) joining its border loops, the cut-graph construction of Gu, Gortler, Hoppe, "Geometry Images",
  SIGGRAPH 2002, restricted to genus 0: on a tube this is a ruling.
- Unroll: rigid breadth-first placement of each triangle by its 3D edge lengths (isometric unfolding of a developable
  disk; exact up to rounding when the region is developable). Accepted when the largest relative mismatch of a revisited
  vertex is <= 1e-6, no triangle flips, no edges cross and the chart's L2 / Linf stretch are inside the global bounds;
  otherwise ARAP on the same chart, then two halvings, then the default pipeline. Exact charts are frozen (no border
  straightening, no merge).

## 2. Quad-loop charts (`--quad-loops`, crates/fymesher-core/src/uv/quadloop.rs)

- Quads: triangle pairs re-joined. First the pairs a loader wrote for one quad, consecutive faces (a, b, c) then
  (a, c, d) or (c, d, a), within `consecutive_deg` 45 of right corners; then other neighbours within `pair_deg` 25 and
  only across the longest edge of both triangles (so icosphere-like triangle meshes do not pair). Below `min_share`
  0.5 quad area nothing changes.
- Patches: the motorcycle graph (Eppstein, Goodrich, Kim, Tamstorf, "Motorcycle Graphs: Canonical Quad Mesh
  Partitioning", Computer Graphics Forum 27(5), SGP 2008, pp. 1477-1486, doi 10.1111/j.1467-8659.2008.01288.x): from
  every extraordinary vertex (interior valence != 4, border valence > 2) a motorcycle leaves along each quad edge and
  goes straight (opposite edge of a valence-4 vertex) until it hits a border, an extraordinary vertex or an earlier
  trail; head-on meetings stop both, same-step arrivals let the lower index continue. The trails cut the quads into
  patches; a patch that is not a grid gets up to 6 rounds of extra straight cuts.
- Rectification: each patch gets integer grid coordinates; column widths and row heights are the mean 3D lengths of
  their edges (texel density by 3D edge length), so every edge loop is a straight axis-aligned line in UV. A patch
  over `max_linf` 1.25 is halved along its middle loop. Merging of neighbouring patches whose union still embeds in one
  grid (or, with `rect_only`, is a full rectangle): own greedy heuristic, no published basis claimed.

## 3. Orientation and stacking (crates/fymesher-core/src/uv/mod.rs, stack.rs)

- `--upright`: per chart the area-weighted gradient of the world height (`--up-axis`, default +Y) in UV; the chart is
  turned by the quarter turn that brings it closest to +V; the packer then uses one orientation only (rotations = 1),
  so every chart keeps 0 / 90-degree-snapped placement. Grid charts (quad loops) skip the minimum-area rotation.
- `--stack-symmetric` (BREAKS UNIQUE BAKING): candidate mirror planes = 3 coordinate planes + 3 principal planes of
  the vertex covariance, each through the area centroid, the vertex mean and the middle of the extent along its normal;
  a face pairs when its reflected corners are the corners of another face (within `tol` 1e-5 of the diagonal), the
  plane is the same reflect-and-compare idea as `metric.mirror_asym`. With paired area >= `min_paired` 0.3 the
  negative-side faces with a positive-side partner are left out of the unwrap and take their partner's corner UVs.

## 4. Measurement (out/unwrap_v05, CLI 4c8d153; developable / upright arms on 37cfba1, whose code paths are unchanged)

Sets: x1b16 (16), gen12 (12), pub6 (6, reporting only), hard10 (10 public CAD / prop models), quad10 (5 public models
x `fymesher quad --budgets 4000,1500`). Harness: scripts/uv/compare/run_compare.py (input centred, unit diagonal) +
scripts/uv/uv_metrics.py; an independent checker (exact rational orientation and crossing tests on the written f32 UVs,
no shared code) on every output. Medians:

| arm | set | n | qualified | islands | single | L2 | Linf | straight | axis | packing | td spread | s | indep fail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | x1b16 | 16 | 16 | 49 | 0.5 | 1.0001 | 1.097 | 0.815 | 0.428 | 0.681 | 1.005 | 0.153 | 0 |
| base | gen12 | 12 | 12 | 112.5 | 4.5 | 1.0004 | 1.099 | 0.545 | 0.124 | 0.648 | 1.030 | 1.025 | 0 |
| base | hard10 | 10 | 10 | 64 | 0 | 1.0001 | 1.094 | 0.548 | 0.345 | 0.647 | 1.010 | 0.933 | 0 |
| base | quad10 | 10 | 10 | 54.5 | 3 | 1.0005 | 1.098 | 0.551 | 0.120 | 0.676 | 1.041 | 0.349 | 0 |
| dev | x1b16 | 16 | 16 | 133 | 8.5 | 1.0000 | 1.090 | 0.903 | 0.557 | 0.690 | 1.001 | 0.323 | 0 |
| dev | gen12 | 12 | 12 | 375 | 63 | 1.0003 | 1.100 | 0.591 | 0.162 | 0.625 | 1.025 | 1.428 | 0 |
| dev | hard10 | 10 | 10 | 100.5 | 0 | 1.0000 | 1.096 | 0.638 | 0.559 | 0.734 | 1.000 | 0.531 | 0 |
| dev | quad10 | 10 | 10 | 141.5 | 14 | 1.0004 | 1.098 | 0.620 | 0.163 | 0.670 | 1.032 | 0.349 | 0 |
| quad-loops | x1b16 | 16 | 16 | 49 | 0.5 | 1.0001 | 1.098 | 0.815 | 0.428 | 0.654 | 1.007 | 0.195 | 0 |
| quad-loops | gen12 | 12 | 12 | 112.5 | 4.5 | 1.0004 | 1.099 | 0.545 | 0.124 | 0.648 | 1.030 | 0.967 | 0 |
| quad-loops | hard10 | 10 | 9 | 146 | 0 | 1.0002 | 1.100 | 0.598 | 0.551 | 0.700 | 1.005 | 1.049 | 1 |
| quad-loops | quad10 | 10 | 10 | 165.5 | 7.5 | 1.0089 | 1.259 | 0.779 | 0.570 | 0.676 | 1.157 | 0.280 | 0 |
| upright | x1b16 | 16 | 16 | 49 | 0.5 | 1.0001 | 1.097 | 0.815 | 0.428 | 0.613 | 1.005 | 0.057 | 0 |
| upright | gen12 | 12 | 12 | 112.5 | 4.5 | 1.0004 | 1.099 | 0.545 | 0.124 | 0.596 | 1.030 | 0.676 | 0 |
| upright | hard10 | 10 | 10 | 64 | 0 | 1.0001 | 1.094 | 0.548 | 0.345 | 0.595 | 1.010 | 0.489 | 0 |
| upright | quad10 | 10 | 10 | 54.5 | 3 | 1.0005 | 1.098 | 0.551 | 0.120 | 0.640 | 1.041 | 0.171 | 0 |
| stack | x1b16 | 16 | 16 | 49 | 0.5 | 1.0001 | 1.097 | 0.815 | 0.428 | 0.681 | 1.005 | 0.148 | 0 |
| stack | gen12 | 12 | 12 | 112.5 | 4.5 | 1.0004 | 1.099 | 0.545 | 0.124 | 0.648 | 1.030 | 2.514 | 0 |
| stack | hard10 | 10 | 10 | 64 | 0 | 1.0001 | 1.094 | 0.548 | 0.345 | 0.647 | 1.010 | 1.334 | 0 |
| stack | quad10 | 10 | 10 | 54.5 | 3 | 1.0005 | 1.098 | 0.551 | 0.120 | 0.676 | 1.041 | 0.328 | 0 |
| dev+quad+up | x1b16 | 16 | 16 | 133 | 8.5 | 1.0000 | 1.094 | 0.903 | 0.557 | 0.637 | 1.003 | 0.073 | 0 |
| dev+quad+up | gen12 | 12 | 12 | 375 | 63 | 1.0003 | 1.100 | 0.591 | 0.162 | 0.558 | 1.025 | 0.780 | 0 |
| dev+quad+up | hard10 | 10 | 10 | 234 | 7.5 | 1.0001 | 1.099 | 0.748 | 0.785 | 0.662 | 1.002 | 0.150 | 0 |
| dev+quad+up | quad10 | 10 | 10 | 275.5 | 36.5 | 1.0089 | 1.259 | 0.839 | 0.556 | 0.667 | 1.157 | 0.140 | 0 |
| uvunwrap | hard10 | 10 | 10 | 62.5 | 0 | 1.0001 | 1.219 | 0.751 | 0.697 | 0.618 | 1.000 | 0.116 | - |
| xatlas-tuned | hard10 | 10 | 6 | 70 | 2 | 1.0094 | 4.955 | 0.750 | 0.688 | 0.578 | 1.115 | 3.916 | - |
| uvunwrap | quad10 | 10 | 10 | 92 | 36 | 1.0014 | 1.675 | 0.500 | 0.157 | 0.656 | 1.044 | 0.042 | - |
| xatlas-tuned | quad10 | 10 | 2 | 84.5 | 37.5 | 1.0087 | 3.069 | 0.561 | 0.144 | 0.622 | 1.116 | 3.423 | - |

## 5. Default decision (pre-registered: held-out = even positions of the sorted names per set; W / T / L by the
weighted 2-arm rank score, tie band 1.0; no held-out cell more than 1 dB = factor 1.259 worse; 0 flips / overlaps;
median time <= 1.5x)

| arm | held-out W / T / L | cells > 1 dB worse | independent check | slow sets | default |
|---|---|---|---|---|---|
| developable | 13 / 8 / 3 | 22 (21 islands, 1 packing) | 0 fail | x1b16 (2.1x) | no |
| quad loops | 1 / 16 / 7 | 7 | 1 (hard10 kenney-firetruck: the CLI refuses, guarantee failed) | none | no |
| upright | 4 / 8 / 12 | 1 | 1 (pub6 crane-chiba-city: zero-area 3D triangle, UV area -130 x 2^-48) | none | no |
| stacking | 0 / 24 / 0 | 0 | 1 (pub6 kenney-kart-oobi, see below) | gen12 (2.5x) | no (opt-in by design) |
| all three (dev+quad+up) | 5 / 9 / 10 | 25 (21 islands, 4 packing) | 0 fail | none | no |

## 6. Known limits

- Stacking fires on 1 of 54 meshes (pub6 kenney-kart-oobi: 1191 mirrored copies). All 1191 carry
  their partner's exact UVs across one plane, but the kart is mirror-symmetric only within 5.2e-6 of the diagonal: the
  independent checker's 1e-6 mirror tolerance explains 1172 of them and counts 38 as unexplained flips (the stacker pairs within 1e-5).
- kenney-firetruck fails the unwrapper's own guarantee (refused, exit 2) at raw scale on main and on this branch with
  default flags, and with `--quad-loops` also at the harness's unit scale.
- Zero-area 3D triangles (area exactly 0) may come out with a UV area of a few 2^-48 of the wrong sign; check.rs
  ignores |area| <= 1e-12, the exact checker does not (quad-loops firetruck at 37cfba1, upright chiba).
- Developable and quad-loop charts multiply the island count (the cause of every 1 dB loss): straight, axis-aligned
  borders are bought with more seams.
