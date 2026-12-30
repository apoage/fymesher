# The T210 shell clean, ingested for M1 (S1)

Source (read 2026-12-02, read-only, from the game repo): `git -C ~/game_props show ext/T210:<path>`, branch head `1e2929d7`
(2026-12-02 08:49, T210-rework-1 in progress):
- `tools/asset_bench/SHELL_CLEAN_v01.md`: the method's measured record (Step 0 diagnosis, gate run #3, rework-1 notes).
- `tools/asset_bench/core/shell_clean_v01.py`: the implementation (Python + numpy + open3d/Embree ray casts, 1,700 lines).
- `tools/asset_bench/judge/shell_clean_gate_v01.py`: the gate (probe grid 384, one-sided renders, idempotence re-run).
- `PROGRESS.md` (T210 + T210-rework-1 sections).

T210 is the project’s own work. Decision Q528, 2026-12-01: remove hidden faces and seal open edges. The game and fymesher may
share code and ideas (the project’s leak rule was lifted 2026-11-29). fymesher still **re-implements** it in Rust: the Python is
the reference for behaviour and numbers, not a source to translate line by line. Its numbers are **BEFORE REVIEW** in
game (T210 is not merged at the time of writing).

## Why our inputs need it (measured in T210 Step 0)

The generated HIGHs are double shells: an outer skin plus an inner skin 1.6-2.7 mm behind it. Some props stack several
such shells. Visibility keeps 50.4 % of the barrel's faces (exactly one skin of two) and 27-30 % of the cooler's and
crate's faces (nested layers: 77-93 % of their kept faces see 6 or more surfaces below). Missed outer faces are
negligible (3-138 of 400 k dropped faces see out along their own normal).

## The method, as we will rebuild it (stage S1 in `docs/DESIGN.md`)

1. **Weld** at 1e-6 m. Compute normals and drop degenerate faces.
2. **Visibility, per face** (ambient-occlusion style): offset the centroid by eps = 2e-4 m along +n. Cast k1 = 8
   hemisphere rays, then k2 = 56 more for undecided faces. Do the same from -n. A face escapes with >= 1 ray to infinity
   (`min_escapes = 1`). Kept = seen from either side. Seen from the back only = kept and flipped.
   **Deterministic rays** (rework-1): one stratified direction set per ray count, rotated about the normal by an angle
   hashed from the face's welded vertex positions. A face then gets the same rays whatever its index or the call order.
   That fixed T210's idempotence misses. fymesher: the same rule on our BVH (rayon, no RNG state).
3. **Strip the confetti first**: drop every kept component except the largest when its signed volume is <= 0 or it has
   <= 64 triangles. Measured: 78-98 % of the open edges after the drop sit on such components. Even with the strip,
   the guarded repairs and the <= 64-edge planar seal, run #3 left 3,471 (cooler) and 46,530 (crate, 31.6 M) open
   edges in loops above 64 edges. So the strip, the guarded repairs, the big-loop filler and the second pass are all
   needed; none of them is optional.
4. **Repair the edges the drop opened**, each rule a switch with a hard cap:
   - (a) k3 = 192 more rays per side for dropped faces next to a kept face, at most 6 rounds;
   - (b) a **bounded partner test** (crevices): cast along -n up to slab_max = 0.03 m. If the hit is a kept face, the face
     is an inner skin and stays dropped. Otherwise, if +n is blocked within slab_max by a face facing it, the face is an
     outer face in a narrow gap and comes back. **Guard**: the facing face must not itself be a hidden inner skin (a
     dropped face with a kept face right behind it). Without the guard, T210 measured a flood on the 31.6 M crate:
     ~10 k faces per round, 32 rounds, share_odd 13.5 %. At most 32 rounds; never iterate to a free fixed point;
   - (c) **enclosed patches**: an edge-connected patch of dropped faces (<= 4,096 faces) whose outside neighbours are all
     kept comes back, oriented like its kept neighbours. It must touch a kept face and must not reach past its border.
5. **Seal**: trace boundary loops by walking the face fan, so a figure-eight vertex splits into two loops.
   - **small planar loops**: <= 64 edges and max plane distance <= 0.25 x the loop diameter -> ear clip in the fitted
     plane (a fan for convex loops as the fallback), wound against the loop's boundary edges;
   - **big loops** (rework-1, up to 20,000 edges): 2D ear clipping of ONE loop (never a bridge between loops) along
     the first candidate normal whose projection is a simple polygon. Fairness check: no fill face folded over or
     edge-on, and fill area <= 2x its projection. Safety check: no kept edge pierces the fill, and no other loop lies
     inside it. A greedy 3D fill with DP closing (<= 160) covers the rest. A refused loop stays open and is reported.
     This is where Liepa 2003 (`docs/PAPERS.md` #28) replaces the ear clip in fymesher.
6. **Second pass** (rework-1): run steps 2-5 again on the output (up to 2 passes, stopping when a pass drops nothing).
   Faces seen only through a hole the seal then closed are hidden now and go.

Outputs fymesher must report per run, like T210's JSON: kept share, flipped, boundary edges after the drop, then edges
after each step (strip, k3, partner, patches, seal), the loops left open with reasons (`too_many_edges`, `not_planar`,
`ear_clip_failed`, `not_closed`), seconds and peak RSS.

## The gate numbers (T210's gate; the M1 gate in `docs/ROADMAP.md` uses them)

Per prop, original vs cleaned, probe grid 384:
- **skin band share <= 1 %**: rays whose first wall lies inside the skin band. Band = max(5 mm, 2 x the original's pooled
  first-wall median). Share = those rays / rays that hit, x/y/z pooled.
- **share_odd <= 1 %** (rays with an odd hit count = a see-through or open shell);
- **triangles in negative-volume components <= 0.1 %**;
- **back-hit share, worst of 6 one-sided views <= before + 0.02 points** (a back face seen first = see-through when
  drawn one-sided);
- **idempotence: a second clean on the output drops <= 0.1 %** of its faces;
- run cost: <= 10 min and <= 16 GB in T210 (fymesher's own M1 cap is stricter: 12 GB at 19 M tris).

## T210's measured state (BEFORE REVIEW)

Gate run #3 (2026-12-02 01:03-01:36, code `5520e0e8`), no big-loop filler and no second pass:

| prop | tris in | boundary edges after drop | open edges left | open / after drop | gates |
|---|---|---|---|---|---|
| oil_barrel | 8,809,230 | 14,465 | 60 (30 three-edge loops) | 0.41 % | all PASS |
| cooler_box | 19,196,116 | 695,466 | 3,471 (44 loops, up to 335 edges) | 0.50 % | FAIL back-hit 0.11 %, idempotence 0.32 % |
| wooden_crate 16 M | 15,999,996 | 1,100,386 | 37,363 (159 loops) | 3.4 % | FAIL share_odd 11.6 %, back-hit, idempotence |
| wooden_crate 31.6 M | 31,575,630 | 1,784,821 | 46,530 (176 loops, up to 3,937 edges) | 2.6 % | FAIL share_odd 10.6 %, back-hit, idempotence |

The loops above 64 edges stayed open by design. That is what the big-loop filler and the second pass of rework-1
target. Rework-1, 08:34-08:41: lamp_r4 and bench_r4 pass every gate. The r4 runs of the barrel, cooler and crates were
queued at 08:48 and are not read here.

## What fymesher does differently (and why)

- Rust + rayon on our own BVH instead of open3d/Embree in Python. The goal is the same verdicts inside 12 GB at 19 M tris.
- The visibility verdict and the seal are separate stages with their own tests. Each T210 rule is a switch with the
  same defaults, so a T210 ablation can be replayed.
- The gate tooling calls the project’s probe/judge scripts (they are the project’s scorers and are not copied); fymesher's own `clean`
  JSON carries the counts above.
- Winding-number solidify (`docs/PAPERS.md` #26-27) stays an option for inputs the visibility clean cannot fix. It is not
  in the default path.

## GM1 (2026-12-13): generated-mesh consolidation around `clean.t210`

Census of the 12 public generated models (FYM-GM1 hand-back): all 12 are one glTF primitive coloured by texture, so
colour-split patches with coincident borders occur on 0 of 12; the common defects are hidden / double walls (hidden area
share up to 52 %), many separate parts (up to 145) and interpenetrating parts (3 models). `clean.t210` alone leaves 10 of 12
watertight; the two trellis2 models keep refused seal loops (836 and 1094 boundary edges). New, opt-in: `weld.components`
(border zippering after Turk and Levoy 1994, for colour / material splits) before `clean.t210` in
`recipes/gallery/generated_consolidate.json`. FYM-GM1b (2026-12-14) adds, opt-in: the winding-number outer skin
`skin.outer` (docs/PAPERS.md 26-27; exact cuts + generalized winding number), the zipper's clip step (Turk-Levoy
redundant-triangle removal) and `keep_closed` for this clean: every loop the seal refused on the two trellis2 models is
`big_pierced`; on the trellis2 bowl the refused loops (632 + 462 edges) border ONE dropped region of 91,192 faces, i.e.
a hole the visibility drop made in a wall whose removal opens the mesh; `keep_closed` puts such a region back (bowl:
closed, 1 component); on the trellis2 hat the region next to the 829-edge loop also borders 335 sealed / kept edges and
the input is not watertight (6 open, 3,387 non-manifold edges after the weld), so it stays open and is reported.
Where each is expected to do better: visibility (this clean) needs no closed input and keeps thin open sheets such as
cloth; the generalized winding number separates inside from outside for interpenetrating CLOSED parts, where
visibility keeps both parts' visible surfaces and their buried intersections stay as internal faces.
