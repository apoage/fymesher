# HOLE_FILL v01 - refine + fair the patches the seal makes (FYM-H1)

Status: opt-in (`clean.t210` param `fill`, default `minimal` = the bytes of main before FYM-H1). `fair` is crease-aware since FYM-H2 (method 6); the default stays `minimal` (`docs/status/FYM-H2.md`). Code:
`crates/fymesher-core/src/fill.rs`; `clean::clean_welded_once` calls `fill::refine_fair` once, after the cleaning passes and the optional close (not inside `clean::clean_pass`), only when `fill` is not `minimal` and there are fill faces; attributes in `attrs::clean::harmonic_fill`.
Measurements: `scripts/holefill/` (results under the lead's `out/holefill_v01/`, numbers in the FYM-H1 hand-back).

## Why

`clean.t210` closes boundary loops with Liepa's minimum-weight triangulation (plus chord splits for big loops and a
centroid fan as a fallback). That is stage 1 of Liepa 2003 only: a big loop becomes a flat fan of long thin triangles.
Lane GM1b measured the cost downstream: after consolidation the quad arm got worse on two generated models (quad share
0.88 -> 0.74 and 0.84 -> 0.66) because the seal fills are slivers (fill edge-length CV 0.31 -> 0.72).

## Fill sites on main (2026-12-14)

| site | what it does | FYM-H1 |
|---|---|---|
| `clean.rs` `seal_loop` / `fill_polygon` / `liepa_dp` / `fill_fan` | Liepa DP (worst dihedral, then area: Liepa's weight), chord split above `seal_dp_max`, centroid fan fallback | `fill: refine / fair` post-process + slit zip |
| `quad/flow_extract.rs` `close_holes_fallback` (+ `fill_holes_dp`, `zip_slit_loops`) | tears of the quad extraction: pure-quad DP fill <= 64 edges, fan of quads around a centre projected ONTO THE WORKING SURFACE, slit zip | not wired (see below) |
| `quad/cleanup.rs` (`close new holes ... fan from the loop's first vertex`) | small holes after quad cleanup | not wired |
| `fair.rs` `refill_max` caps | S1b defect fairing: a cap of rings around a fin is replaced by a centroid fan + smoothing | not wired (a defect repair, not a hole) |

The quad sites fill holes in a QUAD mesh whose true surface is known (the closed working copy: the fan centre is
projected onto it). Liepa refinement there would add triangles to a quad mesh (it lowers the quad share it is meant
to protect) and fairing would pull the centre OFF the known surface; neither is the right tool there. The fix for
the GM1b regression is upstream: the quad arm meshes the cleaned surface, so the clean's fills are what it sees.

## Where it runs

Once, after the clean's last pass, over every fill face that survived the passes (the face-origin map the attribute
carry uses tells which). A first version refined inside every pass: the next pass's visibility test then dropped
many of the small refined fill faces and could not re-seal the loops they re-opened (hi3dgen-ornate-harp: closed with
`minimal`, 261 open edges with in-pass `refine`; a torus hole: 12 open edges with in-pass `fair`). After the passes,
refinement only subdivides closed patches and fairing only moves interior vertices, so the topology the seal reached
is kept. The slit zip stays inside the pass (it is a topological repair the later passes should see).

## Method (published; nothing invented)

1. **Triangulation** - Liepa 2003 §3, existing `clean::liepa_dp`: O(n^3) DP over the loop, weight = (largest dihedral
   angle, area) compared lexicographically (Liepa's weight; T210 behaviour). Unchanged.
2. **Refinement** - Liepa 2003 §4. sigma(v) at a loop vertex = mean length of its kept edges. A fill triangle (i, j, k)
   with centroid c, sigma_c = mean of the three, is split at c when for EVERY m in {i, j, k}
   `alpha |c - v_m| > sigma_c` and `alpha |c - v_m| > sigma_m`, alpha = sqrt 2. The three edges of each split are
   relaxed; after a round, all interior fill edges are relaxed until no swap. Relaxation = Liepa's circumsphere test:
   edge (a, b) of faces (a, b, c), (b, a, d) is swapped when d lies strictly inside the smallest sphere through a, b, c.
   A swap is refused when the new edge exists anywhere in the mesh, a new face is degenerate, or the two new faces fold
   against the old pair. Rounds end when nothing splits (bounded: 64 rounds, 64 relax sweeps,
   `bounds::MAX_FILL_NEW_VERTS_PER_HOLE` = 200,000 and `bounds::MAX_FILL_NEW_VERTS` = 5,000,000 per pass).
   Fan centres (the seal's fallback vertices) take the mean sigma of their loop neighbours.
3. **Fairing** - Liepa 2003 §5 with the uniform umbrella U(v) = mean(N(v)) - v: solve U^2(v) = 0 at every interior
   fill vertex. U at a loop vertex uses its WHOLE one-ring (kept neighbours included), so the patch continues the
   surrounding surface (tangent-continuous at the loop). Row-scaling by the valence gives the symmetric positive
   definite system L D^-1 L x_I = -(L D^-1 L x_fixed)_I (L = A - D), solved for x, y, z at once
   by faer's sparse Cholesky (the solver `quad::pos_solve` and `field` already use; Jacobi-preconditioned CG, max
   4,000 iterations, only as the fallback when the factorisation fails). Connectivity is not changed by the fairing.
   Fold and pierce guard: a patch whose fairing ADDS a fold (an edge inside the patch or on its loop whose two faces are
   more than 120 degrees apart) or ADDS a non-adjacent triangle-triangle intersection against kept or fill faces
   (compacted local BVH over the patch neighbourhood, FYM-H1v) is put back to its refined positions
   (`fair_reverted_patches`). A first guard compared each
   faired face with its flat refined normal (> 90 degrees = revert); it reverted every hole that wraps a strong curve
   (a torus tube, a cap larger than a hemisphere), where the true surface does turn that far from the flat fill.
4. **Collinear slit zip** - Borodin, Novotni & Klein 2002 ("Progressive gap closing for mesh repairing", vertex-edge
   contraction). A loop whose vertices are collinear (within 1e-6 x its length; typically a zero-area stitch triangle
   the clean dropped as degenerate) cannot be triangulated. The kept face across the loop's longest edge is split at
   the chain vertices: (w, c1, x), (c1, c2, x), .., (ck, u, x). No vertex moves, none is added. Only with `fill`
   refine / fair; a slit that fails the checks is reported as `open_reasons.slit_unzipped`.
5. **Attributes** (`--attributes`, `fill` refine / fair): corners on loop vertices keep the existing donor rule
   (lowest-numbered kept face); corners on interior fill vertices get the harmonic (uniform Laplace, Gauss-Seidel,
   <= 2,000 sweeps) interpolation of the loop's donor values (uv0, extra UV sets, colour0); every fill face of a
   patch takes the patch's dominant donor material. Known limit: a loop crossing a UV seam interpolates between the
   donors' values on both sides of the seam (as the copy rule did, the fill is not seam-aware).

6. **Crease-aware fairing (FYM-H2, `fair` only)** - piecewise hole filling after Jun 2005 ("A piecewise hole filling
   algorithm in reverse engineering", CAD 37(2)): a hole that a feature curve crosses is split along that curve and each
   piece is filled on its own. Per fill patch (its boundary must be one simple loop, <= `CREASE_MAX_LOOP` = 1,500 edges):
   - crease ends: a loop vertex a with a kept edge (x, a) of dihedral > `CREASE_DEG` = 30 degrees (the classic dihedral
     threshold of `features::detect_features`) continued by a second crease edge (y, x) of the same sign running the same
     way (within 35 degrees): a feature LINE, not one noisy edge. Direction into the hole = 3a - 4x + y (second-order
     backward difference: exact on a line, second order on a curve).
   - pairing across the hole: both directions within `CREASE_PAIR_DEG` = 35 degrees of the chord, same dihedral sign,
     dihedrals within 30 degrees, >= 2 loop edges on each side, not crossing an already chosen pair; best alignment first.
   - the crease polyline: cubic Hermite between the two ends with the arriving directions as end tangents (x chord
     length), spacing = the loop density sigma (straight creases are reproduced exactly).
   - corner: no pair and exactly three crease ends whose lines meet ahead of them (least-squares meeting point, off
     every line by <= 15 % of the mean run): three straight legs to that corner (the corner restoration of Attene,
     Falcidieno, Rossignac and Spagnuolo, "Edge-Sharpener", SGP 2003: a sharp corner lies where the extrapolated features
     meet). Four or more unpaired ends, or a rejected corner: no constraint (the patch is faired as before).
   - unpaired crease ends end smoothly (no constraint).
   - each sub-loop is triangulated by a minimum-area DP (faces towards the sub-loop's Newell normal, no duplicate edge),
     refined (stage 2) as its own patch (crease edges are patch borders, so relaxation never swaps them), and faired with
     the crease vertices HELD and their own umbrella rows left out of the energy: no smoothness is asked across the
     crease, each side meets its kept surface tangent-continuously (same as before) and the crease only positionally.
   - the fold / pierce guard (FYM-H1v) still runs per original patch (all its sub-patches revert together).
   - not used: Zhao, Gao & Lin 2007 ("A robust hole-filling algorithm for triangular mesh", Visual Computer 23(12):
     advancing front + normal-guided Poisson position solve) - a different fill pipeline, not a crease constraint;
     Attene & Falcidieno 2006 (ReMESH, SMI 2006) is the tool that ships Edge-Sharpener; Harary, Tal & Grinspun 2014
     ("Context-based coherent surface completion", ACM TOG 33(1)) synthesises geometry from elsewhere on the mesh: out
     of scope.
   Report: `fill.crease_patches`, `crease_lines`, `crease_corners`, `crease_vertices` (only when > 0).

## Report

top-level `fill` (only when `fill` is not `minimal`): `mode`, `patches`, `fill_faces_in`, `fill_faces`,
`fill_vertices`, `refine_new_vertices`, `relax_swaps`, `capped_patches`, `faired_vertices`, `cg_iters`,
`cg_rel_residual`, `solver`, `fair_reverted_patches`; `passes[i].seal.zipped_slits` / `slit_zip_failed` (only when > 0). `params.fill` is only written
when it is not `minimal`, so default reports are byte-identical to main.

## Known limits

- Fairing checks post-solve per patch for new non-adjacent triangle-triangle intersections against kept and fill faces
  via a compacted local BVH (FYM-H1v) and reverts offending patches to their flat refined positions (no partial clamped
  displacement). FYM-H1v measured that `U^2 = 0` rounds across 90-degree CAD creases (+27.7 % fill-to-reference distance on
  `BracketInches` cut holes); FYM-H2 adds the crease-aware piecewise fill (method 6). `minimal` stays the global `clean.t210` default and
  `fair` stays opt-in (decision in `docs/status/FYM-H2.md`).
- Crease detection needs a crease LINE of >= 2 sharp edges arriving at the loop; a crease that is one edge long, a corner
  of four or more creases, a loop longer than 1,500 edges or a sub-loop longer than 400 is filled in one piece.
- The squirrel / abandoned-boat loops (WT1v) are refused as `big_pierced`, not as slits: the zip does not close them.
- The minimal DP is O(n^3) per chord-split piece (unchanged); refinement is O(new vertices x rounds).
