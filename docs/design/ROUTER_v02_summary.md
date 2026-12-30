# ROUTER v02.1 in plain words (owner summary; full design: ROUTER_v02.md)

**What fymesher becomes (unchanged).** A box of separate tools ("modules"), each from one paper, plus a "router"
that runs them in an order written in a small JSON file (a "recipe"). Parts a module can explain (box, cylinder,
extruded outline) get clean, known-good triangles; the rest is rebuilt by the fallback; the pieces are joined.
**Fallback (v02.1):** the voxel ladder, then a triangle refit onto the clean shape, sharp-edge dual contouring, and
visibility-weighted simplification. **Joining:** by a shared seam (default) or, later, by a solid union of closed pieces.
**Five pipelines** (solid fallback, planar hard-surface, revolution, organic, assembly / double shell) are ready-made recipes.

**What the review changed, in short.**
- **Each module hands back a piece, not a whole mesh.** A region solver returns a "patch" plus a list saying which of
  its edge vertices sit on which shared seam. The joiner glues patches by those seam IDs, never by position, so two
  touching parts cannot get fused by accident.
- **The router owns the triangle budget.** Every solver says "for this region I need N triangles to stay within
  error e". The router finds one error level for the whole object that fits the budget and gives each region its
  share. No global decimation afterwards, so solved parts keep their clean layout.
- **Inputs are named, never guessed.** A step says which earlier step's result it uses. A step that was skipped is
  never run behind the recipe's back; you get a clear error that names it.
- **Memory stays at today's level:** meshes shared, results dropped after their last user; gate: <= +3 % peak.
- **Loading is not a module:** one checked loader, four weld modes, a list of file readers/writers (PLY/STL: L13).
- **Quads:** the wrapper uses the CLI's own entry point, so the symmetry modes stay byte-identical.
- **Big or external modules** (learned, GPU) declare it, get a timeout and a weights hash, skip the normal tests.

**Decisions taken (reversible).** The old commands stay as they are and call the same core functions; the router is
a second path that must give byte-identical files (`run builtin:X` = `X`). The first quality work is the voxel
ladder plus visibility weights (L4a -> L5), next to the framework; the structure/template chain comes after.
**Decided by you (2026-12-06):** generated meshes, game-derived ones included, may calibrate the fake-AI-mesh generator (read-only copies). The professional reference set comes from Unreal packs and raw + LOD scan pairs; game outputs are a second, "crafted" set. The project is local-only (publishing items are notes).

**How a module proves itself (stricter now).** It is run THROUGH the router on every item of its class: router with
it vs router without it vs the best plain method. It must win on at least 70 % of at least 40 different shapes,
pass a sign test and a bootstrap check, cover at least half of the visible area on a typical shape (no cherry
picking), and never be more than 10 % worse. Outside its class it must stay quiet on at least 60 shapes.
Errors count where you can SEE them (judged by the original's visibility); distances are relative to object size.

**AI-mesh honesty.** A module that straightens an AI mesh may not move the surface (adding or deleting) much more
than the same recipe without straightening; until the fake-AI generator is calibrated, results say "uncalibrated". (Since L14 it is calibrated in part, from real
generated meshes; the frozen `synthetic_v3` set is not.)

**Test sets.** Synthetic shapes (40+ per class), 120 public models, your scans, the Unreal packs (good topology),
Megascans raw + pro LOD pairs: our output at THEIR triangle count vs their LOD, both measured to the raw.

**Joining (the risky part).** Seven named test cases (pinched regions, touching twins, T-pipes, matching cylinder
rims, short seams, open rims, straightened parts). The voxel side is cut back near a seam and bridged to the fixed
seam with a simple strip, exact by construction.

**Build order.** 25 lanes (L5b tri refit, L8r revolution added; route B left parked) with the exact files each may touch, one owner for shared spots (decimate settings: L5;
metrics: L2a; region types frozen in L1b-1). Not in scope yet: UVs and textures (the loader drops them); that is the
first thing a game pipeline needs next. Paper catalogue: docs/CATALOGUE.json (already on main); modules name their rows.
