# Synthetic benchmark set with ground truth (FYM-L3, reworked in FYM-L3r and FYM-L3s)

Parametric shapes whose generating PROGRAM is known, so a module can be scored against the clean design, not only
against its (possibly degraded) input. Code: `scripts/bench/gen/` (Python, numpy + scipy, deterministic). Manifest:
`scripts/bench/manifest/synthetic_v3.json` (supersedes the v2 manifest of FYM-L3r, which the REV-FYM-L3r review failed
because its class labels came from which terms a program uses, not from the visible geometry). Meshes are generated on
demand, never committed.

## Build

```
python3 scripts/bench/gen/build_set.py [--dest DIR] [--class C] [--max-items N] [--quick] [--jobs J] [--label-rule R]
python3 scripts/bench/gen/build_set.py --plan                       # counts only, nothing built
python3 scripts/bench/gen/build_set.py --write-manifest             # full build + rewrite the committed manifest
python3 scripts/bench/gen/shapes.py --list                          # families and their (committed) labels
python3 scripts/bench/gen/shapes.py gear_05 --out g.glb --truth g.json
python3 scripts/bench/gen/degrade.py g.json --out g_gen.glb --log g_log.json --seed 1 [--ops ...] [--set op.key=v]
```

`--dest` defaults to `$FYMESHER_BENCH_DIR/synthetic`, else `~/.cache/fymesher-bench/synthetic`; a path inside the
repo is refused, as is any other git work tree or `.git` / bare repository, the home directory itself, `/`, an ancestor of the repo, and a drive root or anything under `/run/media`, `/media`, `/mnt` except mounts explicitly allowed by `FYMESHER_ALLOWED_DRIVES` (`scripts/bench/_safety.py`, allow in `scripts/fymesher_drives.py` / env `FYMESHER_ALLOWED_DRIVES`; symlinks and `..` are resolved first; one line, exit 2, nothing created; a symlink inside the destination that leads out of it is refused too). The full set (551 shapes, 1102 items) builds in about 5 minutes with 8 workers (measured 4 min 54 s wall, 33 min CPU) and takes about 0.8 GB (810 MB). Two builds give byte-identical files on the same host (pytest asserts it on `--quick`, built
twice with 4 and 2 workers). The manifest's sha256 values were measured on the build host; other CPUs or numpy builds
may differ in the last float bits.

Layout under `--dest`: `meshes/<item>.glb` (float32 positions, uint32 indices; `fymesher info` loads every one),
`truth/<shape>.truth.json`, `logs/<item>.log.json` (generated-like items), `manifest.json`.
To run and score arms against a built manifest (with `--design` automatically wired to each generated-like item's clean
twin), use the benchmark harness `scripts/bench/run.py` and `scripts/bench/score.py` (see `scripts/bench/README.md`).

## Class labels come from the visible surface

Every build MEASURES the visible-surface shares of each clean design (`scripts/bench/gen/surface.py`, stored as
`surface_shares` in the truth and the manifest):

1. 20,000 area-uniform samples on the clean construction shells of the design (hidden extras such as an inner copy or
   debris are not part of the design and are never sampled), seeded by the design key;
2. hidden area carries no weight: samples further than 0.002 x diag inside the solid (the internal part of an
   interpenetrating shell, a sunk leg end) and every sample of an enclosed cavity (a cavity shell that lies strictly
   inside the solid without it) are dropped;
3. every kept sample is attributed to its term (on a shell with holes / pockets cut in, the nearest of the base and its
   cuts) and typed by the term's local geometry. The types are geometric predicates; a sample can have several:

| type | the surface there is |
|---|---|
| planar | flat: box faces, extrusion caps and line walls, flat annuli of a revolve profile, pocket floors, rounded-box faces |
| revolved | a surface of revolution: every face of a revolved term INCLUDING its flat caps, drilled holes and their floors, cylindrical walls (arc walls of an extrusion), the caps of an extruded set of concentric circles, rounded-box fillets |
| prism | part of a right prism (walls and caps): box, untapered extrusion (with its holes and pockets), cylinder, straight cone, revolve of an axis-parallel rectangle |
| free | out-of-vocabulary free-form: stone, metaballs, blobs, sweeps, tube, noisy torus, pebble |

The same solid gets the same shares and labels however its program builds it (pytest: a box and a 4-gon prism, a
rotated square and a box, a cylinder, a straight cone, a rectangle revolve and an extruded circle).

**Label rule** (`design.classes_from_shares`, `LABEL_RULE = "v3"`; multi-label):

| label | rule |
|---|---|
| planar_hard | planar >= 0.5 |
| extrusion | prism >= 0.2 (a right prism of any cross-section, box and cylinder included) |
| revolution | revolved >= 0.2 |
| organic | free >= 0.5 |
| mixed | 0.1 <= free < 0.8 |
| assembly | more than one solid term is unioned (>= 2 add terms; a rod through a body counts) |
| thin_shell | the declared thinnest wall is <= 4 % of the (unposed) bounding-box diagonal |
| double_shell | the clean mesh carries hidden shells that are not part of the program (inner copy, debris); multi-label with the base's classes |
| oov_control | a rounded box (no fillet term in the vocabulary) |

The FYM-L3s brief asked for planar_hard = planar >= 0.5 AND free < 0.2, and organic = free >= 0.8 (`--label-rule
brief` builds that). Measured on this set, that rule breaks the coverage property below: 16 mixed shapes are >= 0.5
planar without being planar_hard, 25 mixed shapes are >= 0.5 free-form without being organic, so a correct plane or
free-form module would be charged with false claims there. "v3" lets those classes overlap (planar_hard + mixed,
organic + mixed). Which rule to keep is an owner decision (FYM-L3s hand-back).

**Coverage property** (pytest `test_coverage_property_per_surface_class`, ROUTER_v02 5.5 rule 2 + the abstain gate),
over distinct designs, for every surface class (planar_hard: planar, extrusion: prism, revolution: revolved, organic:
free): >= 90 % of the in-class designs have >= 0.2 of their visible area of that type, and no out-of-class design has
>= 0.5 of it.

| class | surface type | in-class designs | share >= 0.2 | median share | out-of-class designs | max out-of-class share |
|---|---|---|---|---|---|---|
| planar_hard | planar | 231 | 100 % | 1.00 | 217 | 0.50 (just below: < 0.5) |
| extrusion | prism | 260 | 100 % | 1.00 | 188 | 0.19 |
| revolution | revolved | 171 | 100 % | 1.00 | 277 | 0.19 |
| organic | free | 108 | 100 % | 1.00 | 340 | 0.48 |

mixed has no single surface type (it is the mixture) and is not part of the property. On the v2 labels every surface
class violated it (e.g. revolution: 121 of 161 designs with >= 0.2 revolved area; curved panels 87-97 % cylindrical
but out of class).

The review's 100-row area-based label sample is the pytest fixture (`REVIEWER_LABELS`, the reviewer's column). The rule
disagrees on 20 rows; each one is listed in the test (`DISAGREEMENTS`) with its shares and the reason (mostly: flat
caps of a revolved term count as planar AND revolved; a tapered extrusion is not a right prism; a prism term under 0.2
of the visible area does not make a design an extrusion; the review's sampler dropped about half of the cone / revolve
/ extrude surface points of multi-term shapes because its inside test returns +-1 for those types).

## Design identity (the sign-test unit)

Every item carries `shape_id` (one program + pose), `design_key` and `design_id`. Two shapes are the SAME DESIGN when
- they share the explicit design key: the family's parameters without its noise / rounding / hidden-extras parameters
  (stone noise frequency and amplitude, metaball blend, fillet radius, double_shell inner copy vs debris), or
- the clustering test cannot tell them apart: equal program signature and every proportion within 10 % (or 0.02
  absolute; single linkage, so near-duplicates chain).

The signature is the sorted multiset of CANONICAL term kinds: one solid has one kind however the program builds it (an
untapered rectangle extrusion is `box`; a full-circle extrusion, a straight cone and an axis-rectangle revolve are
`cylinder`; two concentric circles and an off-axis rectangle revolve are `tube`), plus the term's structure (profile
loops / segments / arcs, taper, number of blended primitives). The proportions are rotation-invariant moments of the
design's construction shells (C = the area-weighted second-moment tensor, l1 >= l2 >= l3 its eigenvalues), so a
degenerate inertia (a cube, a square or n-gon prism) never picks an arbitrary basis: `s2 = sqrt(l2/l1)`,
`s3 = sqrt(l3/l1)`, `fill = V / sqrt(l1 l2 l3)`, `a_v23 = A / V^(2/3)`. Thin shells (the thin_shell label) are measured on
their mid-surface (`C - (t/2)^2 <n n^T>`, half the area) with `s2`, `s3` and `area = A_mid / sqrt(l1 l2)`, so pure
wall-thickness variants are one design. pytest: one solid under 5 random poses x 3 scales is one design (box_02,
prism_04, cylinder_00, gear_01); the 4:1:1 cuboid as box_02 and box_04, and as a box and an extruded rectangle in another
frame, is one design; bowl_00 / bowl_01 and panel_00 / panel_01 (thickness only) are one design.

Limit (not fixed): proportions are compared only within one signature, so a small structural change that changes the
signature is a distinct design even when the proportions agree: drafted_04 vs prism_07 (a 10 % draft), barrel_00 vs
barrel_01 (2 vs 4 hoops). An independent count with the REV-FYM-L3r reviewer's method
(merge equal coarse signatures whose symmetric Chamfer distance of the visible surface is <= tau, single linkage; tau
0.042 = a 15 % one-axis stretch) on this build gives at tau 0.042: planar_hard 235, extrusion 263, revolution 152,
assembly 136, organic 112, thin_shell 76, double_shell 44, mixed 51 distinct designs.

`design_id` is the smallest shape id of the joined component (`scripts/bench/gen/design.py`). Count designs, not
shapes or items, for sign tests and per-class N. A full build computes the ids; a partial build copies them from the
committed manifest. pytest recomputes the partition from the stored signatures and proportions and checks that a fresh
build reproduces them.

Distinct designs per class (manifest `classes.*.distinct_designs`):

| class | shapes | items | distinct designs |
|---|---|---|---|
| assembly | 140 | 280 | 130 |
| double_shell | 88 | 176 | 43 |
| extrusion | 303 | 606 | 260 |
| mixed | 52 | 104 | 46 |
| oov_control | 11 | 22 | 6 |
| organic | 143 | 286 | 108 |
| planar_hard | 275 | 550 | 231 |
| revolution | 204 | 408 | 171 |
| thin_shell | 101 | 202 | 93 |

## Families

Each shape is a family variant on a fixed parameter lattice, posed by a seeded yaw 10-35 deg + tilt 0-8 deg + offset.

| written for | families |
|---|---|
| planar_hard | box, bracket (L/T/U), plate_pockets, chamfer_block, stepped_block, wedge, stacked_boxes, blind_pocket_box, crate, angle_bracket_holes, panel, open_box, tray |
| extrusion | prism, star, gear (exact arcs, optional bore), beam (I, C, Z, T, angle, box and rounded tubes), drafted (taper), arc_profile, curved_panel |
| revolution | cylinder, cone, capsule, sphere/dome, torus, bottle, barrel (with hoops), wheel, lathe, spool, flange, bowl, cup, pipe |
| assembly (CSG) | box_bosses (flush or sunk), plate_holes, crate, pipe_junction, cavity_block (hidden cavities), table, flange, angle_bracket_holes, occluded_cyl, plate_pockets, stacked_boxes, blind_pocket_box, rod_through |
| organic | stone, lumpy_sphere, metaballs, bent_tube; lobed (multi-lobe ellipsoid blends), ellipsoid_blend (flattened / elongated ellipsoids), bone (bones, dumbbells), branch (branching tubes), tapered_tube (horn, tusk, claw...), twisted_tube (coils), torus_blob (noisy tori), pebble (flat-sided stones) |
| thin_shell | bowl, panel, curved_panel, open_box, cup, tray, pipe; FYM-L3s: funnel, lampshade (open frustum), saucer, vase, washer, perforated_panel, corrugated (trapezoid sheet), folded_sheet (V / hat / Z / W / step), traffic_cone (on a plate), drawer (open box + front) |
| double_shell | 44 NEW base parameter sets drawn from the other classes' families x {inner copy, internal debris} |
| mixed | stone_plinth, mace, mushroom, blob_box, banded_rock, stump, sack_crate, pillar_rubble, tree, potted_plant, bolted_rock; FYM-L3s: lamp, sword_stone, mossy_barrel, signpost |
| oov_control | fillet_block (rounded box: no fillet term in the vocabulary) |

The "written for" column is documentation only: the labels are measured (above), so e.g. blob_box_00/04 (free-form under
0.1 of the visible area) are not mixed, and tree / bolted_rock (free-form 0.70-0.96) are organic.

Item labels (multi-label): `classes` (measured geometry, above), `provenance` (`synthetic-clean` |
`synthetic-generated-like`), `defects` (MEASURED, see below).

## Ground truth (`truth/<shape>.truth.json`)

- `program.terms`: the generating program, ordered CSG on occupancy (`add` = union, `sub` = subtract), the S1b
  spike's `{op, solid}` format extended with a frame `(o, u, v, w)` and typed parameters (box, cylinder, cone, sphere,
  capsule, torus, revolve profile, extrude with holes / taper, and the out-of-vocabulary stone, metaballs, tube, rbox,
  blobs (ellipsoid blends), sweep (round-cone tubes), ntorus (noisy torus), pebble (flat-cut stone)).
  `program.exact = false` marks shapes the structure vocabulary cannot express.
- `construction`: how the clean mesh realises the program without mesh booleans (one closed shell per term,
  through-holes and top pockets cut into an extrusion, hidden cavities as inward-facing shells; overlapping union
  terms are interpenetrating shells, as artists build props). Every clean mesh is a closed 2-manifold under
  `fymesher info` (exact-position weld); shells that only touched (flange hub, box table legs, the angle bracket's
  plates, the elbow's caps) were offset or rotated so they share no edge, with the union unchanged.
- `classes` and `surface_shares` (above); `design`: `key`, `signature` and the proportions of the design identity.
- `curves`: sharp feature curves as polylines typed `line` / `arc` / `circle` (centre, normal, radius, ends), kept
  where they lie on the final surface (`on_surface` fraction); sunk-part and touching-part junctions are declared.
- `relations` that hold by construction: parallel, orthogonal, coaxial, equal (radius / size), symmetric (plane),
  pattern_linear, pattern_circular, profile_mirror, profile_rotational. pytest checks every one on every shape to 1e-6.
- `volume`: `value` (program volume: analytic, sphere quadrature for stones, or Monte Carlo for free-form / mixed /
  interpenetrating shapes), `clean_mesh_expected` (what the clean mesh's signed volume is: the sum of the shell volumes,
  free-form shells by stratified jittered-grid sampling of the term alone over a box that bounds it: a metaball term's
  box is c +- (r + (n - 1) k/4), since every smooth-min of n balls bulges up to k/4), and an independent Monte Carlo
  (`mc`, `mc_se`).
- `thin`: the thinnest declared wall (bounds the remesh spacing of the generated-like copy).
- `clean.topology`: the measured topology of the clean mesh (see below) and `defects` derived from it.

The clean mesh is the exact construction (curved surfaces polygonised, 48-128 segments per turn; hidden debris 16),
midpoint-subdivided (geometry unchanged) up to at least 2k triangles; free-form terms are surface nets projected onto
the SDF (the grid origin is shifted until the net is a closed 2-manifold).

## Defect labels are measured

After every op the output is measured (`scripts/bench/gen/topology.py`, like `fymesher info`: exact-position weld,
edge-connected components): components per part (main surface, double skin, inner copy, junk, debris, fragments),
boundary edges split into closed loops and open chains, non-manifold edges and vertices, crumbs (components under
1e-3 of their part's area) and the main surface's major components in excess of the degraded design's own surface
components (computed from every jittered term's own shell and the cavities). The log stores it as
`output.topology`; clean meshes store it in the truth. Labels:

| label | measured condition |
|---|---|
| holes | a closed loop of boundary edges |
| nonmanifold | non-manifold edges > 0 (only the explicit fins: the remesh is 2-manifold, see below) |
| remesh_crumbs | a surface part has crumbs |
| thin_wall_under_resolved | the main surface or the inner copy has more major components than the design has surfaces (a double skin is an offset level set: thin features legitimately split it, only its crumbs count) |
| floating_fragments / hidden_junk / double_skin / double_shell | the fragment / junk or debris / double-skin / inner-copy part has components in the output |
| interpenetrating | clean meshes: two union terms' shells cross |
| relation_jitter, fused_parts, wobble, lumpy_rounding, isotropic_remesh, surface_noise | the op ran and changed the geometry (relation_jitter: only when it moved a term) |

Measured defect counts of the built set (manifest `defects`):

| label | clean | generated-like |
|---|---|---|
| double_shell | 44 | 44 |
| double_skin | 0 | 56 |
| floating_fragments | 0 | 172 |
| fused_parts | 0 | 179 |
| hidden_junk | 44 | 63 |
| holes | 0 | 189 |
| interpenetrating | 120 | 0 |
| isotropic_remesh | 0 | 551 |
| lumpy_rounding | 0 | 551 |
| nonmanifold | 0 | 157 |
| relation_jitter | 0 | 124 |
| remesh_crumbs | 0 | 26 |
| surface_noise | 0 | 551 |
| thin_wall_under_resolved | 0 | 3 |
| wobble | 0 | 551 |

## The degrader (`degrade.py`) - partly calibrated (L14); `synthetic_v3` is not

Clean design (truth JSON) -> generated-like mesh + log JSON. Each operation is separately switchable, seeded and logged
with its magnitude: relation jitter (tilt 0.5-3 deg, radius / length mismatch 1-5 %, part shifts that break symmetry
and patterns; every declared relation's residual before / after is logged; only terms of relations between terms
move, a shape without one is skipped), fused parts (smooth union), hidden junk, double skin, floating fragments (1-20
remesh crumbs: tiny closed octahedra of 0.1-0.3 % diag just outside the surface, 30 % of them inverted bubbles just
inside it), low-frequency wobble (displacement up to 2 A, `peak_bound`), lumpy rounding (blur radius varying along the
surface), isotropic surface-nets re-triangulation on a randomly rotated grid with staircase residue, surface noise,
holes, non-manifold fins (a closed two-sided flap on an edge: 4 faces, no boundary). `degrade.py --list-ops` prints
the defaults. The log's `max_displacement_bound` bounds the distance of the degraded main surface from the design (sum
of the per-op bounds; fused blends excluded).

The remesh is 2-manifold: naive surface nets puts one vertex per cell, so two sheets touching diagonally in a cell
meet on edges with 4 faces; those faces are paired into sheets by angle and orientation and the shared vertices split
(`geom.split_nonmanifold`, logged as `nets_vertices_split`). Non-manifold edges therefore come only from the explicit
op (pytest checks it on every generated-like item). The generated-like triangle target is log-uniform in
[10k, 200k] (>= 2 x the largest ROUTER_v02 budget of 5000, so every item can be reduced at every budget); when the
remesh undershoots it (double skin, thin walls) the target is raised until the output has >= 10k triangles
(`remesh_target_used` in the manifest).

The `generated` preset always applies relation jitter, wobble, lumpy rounding, remesh and surface noise, and each other
op with its own probability (fused parts 0.35, hidden junk 0.06, double skin 0.10, floating fragments 0.28, holes 0.35,
non-manifold fins 0.30). These probabilities were tuned so the topology of the generated-like items is near the 17 real
generated meshes of `scripts/bench/models.json` (class double-shell-generated: 14 arena + unirig-tripo-carrot + step1x3d
+ trellis2; real column measured by the REV-FYM-L3r review; whole mesh as one part, crumbs = components under 1e-3 of
the mesh area):

| share of items with | real (17) | synthetic generated-like (551) |
|---|---|---|
| non-manifold edges | 29 % (median 3 edges) | 28.5 % (median 2) |
| boundary edges | 35 % | 34.3 % |
| closed boundary loops (holes) | 35 % | 34.3 % |
| > 1 component | 47 % | 52.5 % |
| crumbs (< 1e-3 area) | 41 % | 36.5 % |
| > 1 major component | 24 % | 27.9 % |
| median triangles | 200k | 53k (10.0k-260k) |

Every row is within 10 points of the real share. The triangle counts are not matched (the set keeps 10k-200k targets
so the build stays at minutes).

**Calibration (L14).** The default magnitudes are invented, not measured. `calibrate.py` measures the artefact
statistics of real generated meshes (those listed, with provenance `generated`, in the untracked
`gen/models.local.json`; schema: `gen/models.example.json`) and writes the committed `gen/degrader_calibration.json`
(quantiles and counts only). With that file present and well-formed, `degrade.py` samples the quartiles for surface
noise, lumpy rounding, double-skin offset, part shift and radius mismatch (and wobble amplitude when its >= 0.2 d band
was measured; the committed file has no sample there, so it stays invented) and logs `degrader_calibrated: true`,
naming the calibrated and the invented parameters. All other magnitudes stay invented. The committed file comes from
17 public generated meshes (class double-shell-generated); several statistics rest on few of them (see the counts in
the file).

`build_set.py` deliberately ignores the file: `synthetic_v3` is frozen, so its items and every result scored on them
remain "degrader uncalibrated". Only topology rates were matched there (to 17 meshes).

Thin walls: a field shift thins a wall from both sides, so wobble (peak 2A <= 0.05 t) and the lumpy blur
(sigma <= 0.1 t) are capped by the declared wall t, and when the wall left after them is under 2 voxels (+ room for a
resolvable double skin) the field is dilated by `thicken` (logged in the remesh op with `wall_after_thicken`) instead of
letting the surface shatter (FYM-L3 built open boxes and trays whose walls broke into up to 224 pieces).

pytest checks the log against the change measured on the output mesh: a 2 deg tilt is measured as 2 deg by rigid
registration of the part's shell, a 3 % radius change as 3 %, the double skin offset, the noise RMS, holes and fins,
and every stored topology against a re-measurement of the GLB.

## Not covered

- Calibration of the degrader magnitudes (later lane); no TRELLIS-resolution (768^3) remesh: the grid is capped at 320
  per axis (the 34 generated-like remeshes that hit the cap output 33k-255k triangles; the largest item has 260k); thin walls are thickened rather than resolved.
- Intersection curves between non-coplanar terms (pipe junctions, rods through bodies) are not emitted as feature
  curves; per-term hidden extents are not computed.
- The label vocabulary is this set's own (planar_hard, revolution, ...), not ROUTER_v02 5.2's names (review N7).
- Hand labels written from renders by someone who has not seen the rule (the review's sample is the seed).
- The 2 M triangle size (ROUTER_v01 5.2) is not generated (FYM-A1 review B2: drop it from quality runs).
- Clean free-form meshes come from surface nets (no exact construction); free-form / mixed volumes are Monte Carlo.
