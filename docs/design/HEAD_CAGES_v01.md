# Head cage ladder and the budget by need (FYM-FS9, scene mode, opt-in)

Scope: `scripts/structure/run.py --split parts` (scene mode) only. Default mode is untouched.

## Why

Review of FS8's scene at 6,000 triangles (2026-12-14) found that the head received too few triangles. The face used FS4's `human_head` term
(USC-ICT ICT-FaceKit topology, MIT): its finest LOD was masked to the face, reduced at run time by poly-chord collapse and
stitched into the voxel residual; the rest of the head was cooked. Two changes:

1. a LADDER of authored low-resolution heads placed at low budgets, instead of a run-time reduction of the finest;
2. the level budget given to the parts by NEED, so simple primitives stop hoarding triangles the head needs.

## 1. The cage ladder (`scripts/structure/terms/head_cages.py`, data in `templates/human_head/cages/`)

Built offline by `python scripts/structure/terms/head_cages.py build` (committed data, generated, never edited by
hand; MIT, derived from ICT-FaceKit, see `cages.json` `licence_note`).

- **Closed fine head** from ICT LOD2 (11,144 quads, an open mask with 4 openings):
  - inner lips: the quad rings at the mouth opening whose area-weighted mean normal points into the head
    (normal . opening normal < 0.5: the lips that face each other once zipped) are removed ring by ring (9 rings); the mouth slit is then ZIPPED along the lip
    line (upper and lower lip vertices merged pairwise between the two corners; the two corner doublets dissolved:
    Daniels et al. 2008's doublet removal): the closed-mouth line of a game head, no new faces;
  - eyes: only the fold behind the lid margin is removed (1 ring, normal . opening normal < 0); the inner lid ring is
    KEPT and the opening is closed by a flat CAP (an inset ring at half the radius + a centre fan paired into quads).
    With the cap strip the inner lid ring is a pure valence-4 loop: two loops around each eye (lid margin + lid),
    no opening ring, no double walls by construction;
  - the neck ring is capped the same way: ONE closed all-quad solid, genus 0 (10,599 quads in `cages.npz` `fine_Q`; tested).
- **Ladder**: the closed fine head reduced to 3,000, that to 1,000, that to 250, that to 60 quads. Each step:
  poly-chord collapse (Daniels, Silva, Shepherd & Cohen 2008, `terms/chord_lod.py`) while chords can go, then quad
  (diagonal) collapses (Daniels et al. 2008's local operation; Tarini et al. 2010 call it diagonal collapse), cheapest
  first (diagonal length x the valence irregularity added x 6 near a protected feature). Every accepted step keeps
  the loops of its level (FS4's strict counter, `terms/loops_measure.py`): eye / mouth >= 2 closed loops (>= 1 at
  60 quads), the jaw line and the nasolabial folds on edges at 250, plus nose / brows at 1,000 and 3,000 (>= 80 % of
  each stroke on mesh edges). The loops that carry a feature's floor are kept out of the quad-collapse candidates.
  Each cage is a collapse of the previous one: nested, a coarse vertex has a parent in the next finer cage.
- **Data**: each cage vertex is linear weights over the ICT LOD2 vertices (its closest point on the closed fine head,
  through the zip / cap rules, which are linear), so a cage follows any template fit exactly: `V = W @ V_lod2_fitted`
  (`place_cage`; the weights are affine: a similarity transform of the fit moves the cage identically, tested).

## 2. Placement by level (`scripts/structure/scene_head.py`, `scene_engine.emit_scene_level`)

The engine places every cage on the template fit the term already holds (FS4's fitter: landmarks + PCA + non-rigid
ICP) and draws the cage the allocation picks as a SOLID in the exact union (manifold3d), one face id per quad so its
quads come back whole. No mask, no stitch: the cranium and the neck are cheap loops of the same cage, and the union's
cut at the neck / where the head enters the cube is exact. Rule (`PLANES_MIN_QUADS`): when the smallest cage
(2 x 60 triangles) does not fit next to the other parts' cheapest options, the head is PLANES (cooked with the voxel
residual, as FS6 / FS8 did at 300). The fit error per cage (input head region <-> cage, x diag) is in program.json
`levels[].head.fit`.

## 3. The budget by need

Each part gets an error-vs-triangles curve (error = area-weighted mean distance of its emission to its own reference):

| part | options | reference |
|---|---|---|
| curved term (sphere, cylinder, revolve, ...) | emission at the level resolution x 2^(k/2), k = -8..8 | its emission at the finest / 2 |
| box, sharp | 12 triangles, error 0 | exact |
| box, edge-class bevel | bevel segments 1..16 on the coarsest lattice | 32 segments |
| head | the cage ladder | the fitted closed fine head |
| voxel residual | err = A n^-p through two trial cooks (6 % and 40 % of the budget) | the residual solid |

The budget minus a seam reserve (12 %) is split by ONE COMMON ERROR LEVEL lambda: each part takes its cheapest option
with error <= lambda, lambda bisected until the parts fill the budget. This is the min-max form of the LOD selection
problem of Funkhouser & Sequin 1993 ("Adaptive display algorithm for interactive frame rates during visualization of
complex virtual environments", SIGGRAPH 93: choose a level per object under a cost budget; they maximise a summed
benefit with a greedy benefit / cost rule, we equalise the error, the screen-space-error criterion of later LOD
selectors). The union's seams and the budget secant then land the total as before (2 % band).

## Switches

`scene_head.HEAD_CAGE` (cage head; off: FS8's face patch), `scene_head.NEED_BUDGET` (allocation; off: FS8's area
shares), `scene_head.PLANES_MIN_QUADS`, `scene_head.SEAM_RESERVE`.

## FYM-FS9b: the low rungs laid out again (2026-12-18)

The collapses of section 1 stopped at 325 / 635 quads for the 60 / 250 targets and caved (39 % / 54 % of the fine
volume); the collapsed cage_1000 had 73 double-wall faces at the scene gap (eye sockets and nostrils, not the ears)
and a larger mean distance to the fine head than the new cage_250 (0.0079 vs 0.0033), so the budget never chose it.

Searched first: `fymesher quad --guides` (route A: exact eye / mouth loops, flow strokes, mirror symmetry) on the closed
fine head keeps the volume (95 % at 118 triangles) but its eye loops do not exist at any LOD and it leaves triangles
(docs/API.md: route A does not turn landmark rings into edge loops). So `terms/head_relayout.py`:

- **cage_60 / cage_250**: the boundary of a box grid (a one-cube polycube, Tarini et al. 2004) with its cuts moved
  onto the eye columns / rows, the mouth row, the nose base and the brow; each eye / mouth cell replaced by a SOCKET
  (concentric quad rings + a centre quad: each ring a straight-through edge loop, the cell corners valence-5 poles);
  the layout put on the fine head along rays from its centre of mass (first hit: the ears are dropped); refit with
  fixed connectivity (Hoppe et al. 1993, distance + spring energy) against the fine-head samples the centre sees;
  the socket rings placed flat and concentric on the feature's own plane (the ray hits fold under the lid overhang).
- **cage_1000**: cage_250 split once (every quad into 4, one Catmull-Clark step's topology) and refit with the socket
  region pinned: exactly nested over cage_250, its loops are cage_250's plus the ring midlines.
- Vertices: affine weights over the fine head (the closest point's barycentric weights + the least-norm correction
  over a spread subset for the distance off the surface), composed with the fine head's LOD2 weights.

| cage | quads | volume vs fine | loops eye R / L, mouth | double walls (scorer) | error vs fine (x template) |
|---|---|---|---|---|---|
| cage_60 | 56 | 90 % | 1 / 1, 1 | 0 | 0.0106 |
| cage_250 | 246 | 94 % | 2 / 2, 2 | 0 | 0.0032 |
| cage_1000 | 984 | 95.5 % | 4 / 5, 5 | 0 | 0.0018 |
| cage_3000 (collapse, unchanged) | 3,000 | 95 % | 2 / 2, 2 | 46 | 0.0022 |

Open: cage_3000 is now LESS accurate than cage_1000 by this error, so the budget would never choose it (it does not
fit at the owner's levels anyway: 6,000 triangles); the strokes at 250 / 1,000 sit less on edges than the collapsed
cages' (the box rows are straight, the nasolabial folds diagonal).

## Results

See docs/status/FYM-FS9.md and the hand-back review FYM-FS9-face-template-lods-and-head-budget.md.
