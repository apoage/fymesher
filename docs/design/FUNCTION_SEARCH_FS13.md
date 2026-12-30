# FUNCTION_SEARCH_FS13: primitive regions inside one welded component (`run.py --regions partial`)

Status: opt-in switch on the terms engine (FYM-FS13, 2026-12-17). Default (`--regions whole`) unchanged.
Code: `scripts/structure/region_partial.py`, hooks in `terms_engine.py` (`analyse(regions_mode=...)`,
`_partial_cook`) and `run.py` (`--regions`). Study: `scripts/structure/fs13/` (pre-registration `FS13_PREREG.md`).

## Problem (measured before this lane)

The terms engine explains a component as a WHOLE or cooks it (`terms_engine.py`, COMPONENT_RESIDUAL_MAX = 3 %).
A generated prop is one welded shell, so one bad part (a free-form top, a bird, a board) sends the whole shell to the
cook. FYM-KL2 measured on game prop A: one revolve term at loss 14.8 h against the 2.5 h line, explained share 0,
while a hand fit of the post was a cylinder (r 1.4 % of the diagonal, mean residual 0.36 h, 4.1 % of the area).

## Prior art used (research rule: published methods where they fit)

| # | Source | What is used | Verified |
|---|---|---|---|
| 1 | Schnabel, Wahl, Klein, *Efficient RANSAC for Point-Cloud Shape Detection*, CGF 26(2):214-226, 2007 | minimal sets with normals (plane 1 point, cylinder / sphere 2, cone 3 points + normals); score = inlier count within (eps, alpha); largest CONNECTED inlier component (their bitmap connectivity step; here the mesh face graph); least-squares refit; shapes removed one by one; left-over points stay unexplained | entry P1 of docs/research/STRUCTURE_PRIOR_ART.md (opened there, URL given); not re-opened in this lane |
| 2 | Kaiser, Ybanez Zepeda, Boubekeur, *A Survey of Simple Geometric Primitives Detection Methods for Captured 3D Data*, CGF 38(1), 2019 | taxonomy: RANSAC + region growing; evaluation by detection recall / precision and parameter error | STRUCTURE_PRIOR_ART.md P2 (opened there) |
| 3 | Cohen-Steiner, Alliez, Desbrun, *Variational Shape Approximation*, SIGGRAPH 2004 | region growing with a fitted proxy and a per-face error (the regrow step after the refit) | STRUCTURE_PRIOR_ART.md R1 (opened there) |
| 4 | Fuchs, Kedem, Uselton, *Optimal surface reconstruction from planar contours*, CACM 20(10), 1977 | triangle strip between two closed contours; here the greedy angular-advance variant (no dynamic programme) | not verified (cited from memory) |
| 5 | Meisters, *Polygons have ears*, Amer. Math. Monthly 82, 1975 (ear clipping) | triangulation of one boundary loop without new points | not verified (cited from memory) |
| 6 | Kasa, *A circle fitting procedure and its error analysis*, IEEE Trans. Instr. Meas. 25(1), 1976 | algebraic circle fit as the start of the cylinder least-squares fit | not verified (cited from memory) |

What is NOT from the literature (own choices, stated as such):
- the systematic-error test (BIAS_H): the region is cut into 16 farthest-point patches; the area-weighted RMS of
  the per-patch MEAN signed residual must be <= 0.25 h (noise averages out inside a patch; a free-form bulge does not).
  The line was set on the FS13 synthetic props (true primitives <= 0.15 h at noise 0.3 h, free-form bands
  0.22-0.58 h), not on held-out data;
- the emission rule "a ruled region is redrawn from its own boundary loops on the cooked mesh" (below).

## Method

1. **Proposals** (`region_partial.propose`, per component that is not explained whole). Detection normals are the
   face normals averaged over 5 face rings (noise 0.3 h makes raw face normals useless; RANSAC on point clouds also
   uses neighbourhood normals). Inliers: centroid within 1.5 h of the surface, smoothed normal within 25 degrees.
   Candidates per round: 160 seed faces x {plane, cylinder, sphere, cone}; the 4 best by sampled inlier area get the
   connected-component + refit + regrow (2 passes). The refit lets plane / cylinder / cone compete by mean residual
   + 0.05 h per parameter (terms.PRICE); the axis of a cylinder / cone comes from the least-variance direction of the
   normals and the meeting point of the normal lines. A region must hold >= 1 % of the component's area and >= 40
   faces; at most 12 regions; 3 empty rounds stop the search. Deterministic (fixed seed).
2. **Acceptance** per region: loss = mean |d| + 2 x normal deviation (units of h) <= terms.ACCEPT_LOSS (2.5 h), 90th
   percentile <= terms.MDL_COVER_H (3 h), systematic error <= BIAS_H (0.25 h). Spheres are detected and reported but
   not drawn (a sphere patch is not defined by its boundary).
3. **Emission** (`terms_engine._partial_cook` + `region_partial.apply_to_mesh`). The residual is cooked exactly as
   today (decimate; voxel when decimate stalls / opens). On the cooked mesh a face belongs to region k when the
   nearest input face carries label k, its centroid lies within max(3 h, 0.25 x level resolution) of the surface, all
   three vertices lie within 3 h of the surface, and its normal is within 35 degrees. Clean-up: small enclosed holes
   join (every vertex within 3 h of the surface and area-weighted mean |cos| >= 0.3), faces at pinch vertices leave.
   Each connected piece is then REDRAWN from its own boundary loops:
   plane: ear clipping (one loop) or a Delaunay triangulation of the loop vertices that keeps every boundary edge
   (several loops; no new point, else dropped); cylinder / cone: two rings around the axis -> strip (#4); one loop not
   around the axis -> ear clipping in the unrolled (r theta, z) plane; non-monotone rings -> cut open + ear clipping.
   The interior vertices vanish; the new triangles use only the old boundary vertices, so the stitch has no gap, no
   T-junction and adds no vertex. A piece is DROPPED (mesh kept there) when the boundary is not simple, the topology
   is not one of the above, the new boundary half-edges differ from the old ones, a new edge exists in the rest
   (non-manifold), a new triangle is degenerate, leaves the surface by more than max(tolerance, the old faces'
   deviation), folds (> 60 degrees from the surface normal), or there is no saving. After all pieces the result is
   checked again (a redraw that would add boundary edges is undone as a whole).
4. **Budget.** The freed faces go back to the cook: cook at round(b x rb / n) and redraw again, at most 3 cooks; the
   last result within the residual budget is kept (the hard budget of FS1b stays). The FS12 output guard still
   judges every level.

## What it does not do (limits)

- A cylinder region with a hole (a bracket on a pole) or more than two rings is dropped, not split.
- Spheres, tori, revolves and free-form patches are not drawn by this path (the whole-component search still has
  them); only ruled surfaces whose boundary defines them.
- The redraw keeps the cook's boundary vertices where they are (no projection onto the surface), so the boundary
  keeps the cook's error; only the interior becomes exact.
- No self-intersection test beyond the fold / deviation checks.
