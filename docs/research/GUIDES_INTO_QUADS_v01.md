# FYM-G1q: why guide rings do not become edge loops in the quad arm (`GUIDES_INTO_QUADS_v01`)

Lane FYM-G1q, base main 202439d. Tools: `scripts/guides_quads/` (loop counter `loops.py`, synthetic cases `synth.py`,
bench `bench.py`, per-stage measurement `stages.py` (needs a CLI that has the `FYM_DEBUG_STAGES` dumps), field /
integer check `fieldcheck.py` (reads a `FYM_DEBUG_DIR` dump), contact sheets `sheets.py`). Result:
**negative**. The guided quad path puts edges on the guide rings, but it does not make them edge loops. The fix tried
here (hard integer alignment, `guide.align_integer`) makes the parametrisation follow each ring exactly, but it does not
change the output loops.

## 1. The loop counter (`loops.py`)
h = the mean edge length of the measured mesh, tol = 0.2 h.
- **on-curve edge**: both end points and the mid point within tol of the guide polyline C. **edge-on-curve share**: the
  arc length of C covered by on-curve edges divided by the length of C.
- **regular vertex**: valence 4, all incident faces quads, not on a boundary; anything else is a **pole**.
- **edge loop** (the opposite-edge rule): at a regular vertex continue on the one edge that shares no face with the
  incoming edge; at a pole continue on the straightest such edge (cos > 0.5), counted as a pole pass. Closed = back on
  the first edge.
- **loop on C**: a closed loop with >= 90 % on-curve edges that covers C with no gap > 10 % of C; `loop_poles` = its pole
  passes; `loop_on_curve` = `loop_poles <= 2`.
- **chain turns**: vertices of the on-curve edge set whose two on-curve edges share a face (a staircase corner).
  **chain poles**: irregular vertices on the on-curve set.
- **concentric loops**: closed loops (<= 2 poles) within 4 h of C that do not touch it and follow it (distance
  std <= 0.35 x mean).
Validation (`scripts/guides_quads/test_loops.py`, pytest, 2 passed): on a UV sphere (24 x 32) it finds exactly the 21
latitude loops that avoid the pole fans; a latitude guide has share 1.0, 0 turns, a loop with 0 poles and 8 concentric
loops; a circle halfway between two latitudes has share 0.0. On a flat 8 x 8 grid a square chain around a 2 x 2 block
has share 1.0, 4 turns and no loop. Why FS4's counter gave 0 everywhere: its strict counter accepts loops only through
regular vertices. On these meshes even the unguided output has no such loop around a landmark.

## 2. Cases
Synthetic (isotropic remesh to ~20k triangles of a trimesh primitive, so the input carries no loop structure; keep=exact
rings): `sphere` (one circle at latitude 30 deg), `capsule` (radius 0.3, 3 cross-section rings), `puck` (flat disc
r = 1, rings r = 0.3 and 0.45 on the top). FS4's 7 models (its ring guides, purpose `deforming`, all keep=exact; work
meshes regenerated with FS4's scripts from branch tip 0d00c7d). Eye/mouth rings = FS4's `sock` (socket) rings;
nerdy_bear has none, because FS4 missed its eyes and mouth.

## 3. Root cause by stage (greedy route A, budget 5000, guides as given)
Per-stage dumps (`FYM_DEBUG_STAGES`): mean edge-on-curve share / chain turns / chain poles / loops with any poles.

| case | s1 extract | s2 cleanup | s3 imprint | s4 LOD reduce | s5 refit | s6 final |
|---|---|---|---|---|---|---|
| sphere | 0.78 / 0 / 5 / 0 of 1 | 0.76 | 1.00 / 0 / 7 / 1 | 1.00 | 1.00 | 1.00 / 0 / 7 / 1 |
| capsule | 0.80 / 0 / 0 / 0 of 3 | 0.80 | 1.00 / 0 / 0 / 3 | 1.00 | 1.00 | 1.00 / 0 / 0 / 3 |
| puck | 0.35 / 0 / 22 / 0 of 2 | 0.32 | 1.00 / 10 / 57 / 0 | 1.00 | 1.00 | 1.00 / 19 / 44 / 0 |
| synth_face | 0.26 / 3 / 34 / 0 of 11 | 0.26 | 0.94 / 36 / 97 / 0 | 0.94 | 0.96 | 0.96 / 35 / 89 / 0 |
| crane_spot | 0.11 / 2 / 24 / 0 of 14 | 0.08 | 0.79 / 41 / 97 / 0 | 0.79 | 0.81 | 0.81 / 43 / 85 / 0 |
| spar3d_fox | 0.29 / 4 / 41 / 0 of 13 | 0.29 | 0.87 / 27 / 94 / 0 | 0.90 | 0.93 | 0.93 / 30 / 70 / 0 |

Before the extraction (`fieldcheck.py` on the `FYM_DEBUG_DIR` dump; work vertices within 0.5 work edges of a ring):
- **cross field**: aligned. The mean angle between the 4-RoSy direction and the ring tangent is 0.2-0.5 deg (sphere,
  puck), 0.9-6.1 deg (synth_face), 1.6-7.5 deg (crane_spot). 59-94 % of the ring's work vertices are line-snapped
  (sphere 154/163, puck 166/178, synth_face 220/247, crane_spot 96/162).
- **integer offsets** (share of ring work edges whose integer step across the ring is 0): sphere 0.99, puck 0.83 / 0.87
  (net crossings 10 / 6), synth_face 0.33-1.0, crane_spot 0.5-1.0. The Instant-Meshes line snap is a local constraint;
  the offset repair moves dislocations onto the ring.

Where the ring is lost: (1) partly in the integer stage; (2) mainly in the **extraction**: with the integer steps pinned
(section 4) the parametrisation is exact (iso share 1.0, net crossings 0 on puck and on 10 of 11 synth_face rings), yet
the extracted lattice still covers only 0.41 (puck) / 0.25 (synth_face) / 0.07 (crane_spot) of the rings; (3) the
**imprint** then snaps the nearest edge path onto the ring. This raises the share to 0.8-1.0, but the snapped chain has
staircase turns and poles (10-43 turns, 44-97 chain poles per model), so it is a chain, not a loop. (4) LOD reduce and
refit keep the chain; they are not where the ring is lost. The landmark rings are 9-27 h around (radius 1.4-4 quads). A
closed regular loop around a disc needs singularities of total index +1 inside it (and the opposite outside), placed
within ~1.5 quads of the ring. The extraction cannot resolve that.

## 4. Fix tried: hard integer alignment (Bommes, Zimmer, Kobbelt 2009, alignment constraints), opt-in
`guide.align_integer: true` (default false; greedy route A only): `offsets::lock_across` sets, on every edge of an exact
line's edge path on the working copy, the integer step across the edge to 0 and pins it. `offsets::repair` treats a
pinned component as infinite cost, so charges are routed around the guide. `extract::pair_triangles_keep` never pairs two
triangles across an edge between clusters that a pinned edge joins.
Result (`out/guides_v03/step4_table.md`, `bench.py --budgets 2500,5000 --arms none,g,g_align --score`): the pass line was
edge-on-curve share >= 0.9 on every synthetic guide, >= 0.7 on the eye/mouth rings of >= 5 of 7 models, mean_vis <=
1.5 x unguided, no closed input opened. Results:

| arm | synthetic 2500 | synthetic 5000 | FS4 models 2500 | FS4 models 5000 |
|---|---|---|---|---|
| guides as on main (`g`) | 3/3 | 3/3 | 1/7 | 2/7 (synth_face, armadillo) |
| `g` + `align_integer` | 2/3 (puck mean_vis 1.86x) | 3/3 | 0/7 | 2/7 (synth_face, armadillo) |

Loops on the ring with <= 2 poles: 0 on every FS4 ring in every arm. The capsule rings are loops in both guided arms; the
sphere ring is a loop with 3-9 poles. No output opened (0 open edges everywhere). **Neither arm passes.** The integer
constraint is not the missing piece. The extraction (and the scale: rings of 1.4-4 quads radius) is.

## 5. What is left (not built here)
- Option (c) of the brief: concentric loops need the ring's interior and a band around it laid out as a polar patch:
  the singularities go inside the disc, and loop vertices get 2 faces on each side. Candidates: pattern-based patch
  filling (Takayama, Panozzo, Sorkine-Hornung 2014) of the ring interior and of the annulus between the ring and the
  lattice; or the ring-pattern mesher of docs/research/RINGS_MESHER_v03.md (K4: 6/10-14/14 pure loops around r0 at
  5k). This is a new extraction for the ring regions, not a parameter of route A.
- Integer alignment for `integer_solver: "flow"` (not done; its guided runs have the same turn / pole picture:
  `out/guides_v03/step1_rows.json`).
