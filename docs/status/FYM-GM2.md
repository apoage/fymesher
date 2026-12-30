<!-- status-fragment: id=FYM-GM2; date=2026-12-14; title=FYM-GM2 why quads get worse after consolidation; opt-in recipe generated_consolidate_quad (no Rust change) -->
## FYM-GM2 why quads get worse after consolidation; opt-in recipe `generated_consolidate_quad` (2026-12-14)

Added by FYM-GM2m from the lane's hand-back "DOC SENTENCES FOR THE LEAD" and result tables; every number in the first
block below is the lane's own (hand-back FYM-GM2; write-up `docs/research/QUADS_AFTER_CONSOLIDATION_v01.md`), except the
FYM-GM2m re-run line and the **FYM-GM1v** validation block at the bottom (see [`FYM-GM1v`](FYM-GM1v.md)).

- Cause (measured by stage): `quad`'s S1c handle closing (mode auto) fires on any open boundary edge. On the raw harp (4 open
  edges) and butterfly (466) it voxel-closed about 30 sub-quad tunnels the generators left (main-part genus 37 / 28).
  Consolidation seals those edges; the budget-aware genus trigger (handles x 40 triangles > budget: 30 x 40 = 1,200 < 5,000)
  stays off, so the tunnels reach the cross field (singularities 698 / 679 vs 427 / 332). Consolidation creates no handles.
  The loss is in the field and integer stage and is complete at extract.
- This replaces GM1b's "quad quality cause = sliver seal fills" (refuted by FYM-H1, see [`FYM-H1`](FYM-H1.md)) with: the S1c
  handle closer fired on the raw meshes' open edges only.
- Opt-in recipe `recipes/gallery/generated_consolidate_quad.json`: `generated_consolidate` then `quad.route_a` with
  `close: {tris_per_handle: 0}` (plain genus trigger) then `quad.lod_dir`. Quad share / irregular share at 5,000 triangles
  (lane's numbers): harp 0.74 / 0.53 -> 0.90 / 0.27; butterfly 0.66 / 0.55 -> 0.83 / 0.26 (raw input: 0.88 / 0.36 and
  0.84 / 0.25). Other models of the table (bear, bowl, hat, fox): unchanged or small effect.
- Not applied: the default is NOT changed. Next lane: a size-aware S1c trigger on a held-out set under the DEFAULT RULE
  (always-close as default would close designed handles: synthetic shape 20-70x worse). QuadriFlow upstream is not affected.
- Re-run on main `72fdadd` CLI by lane FYM-GM2m: harp 0.912 / 0.271, butterfly 0.828 / 0.264, rc 0, watertight (0 boundary edges).
- Test `scripts/quads_after_consolidation/test_gm2_recipe.py` (red without the recipe and without the close override).
- Docs/code inconsistency found by the lane: the `close.rs` module doc and QuadParams doc say S1c runs on `|chi - 2c| >
  chi_trigger` or open boundary edges; the code uses the budget-aware trigger whenever a budget is passed.
- Counts: gallery now holds one more JSON (`docs/QUADS.md` line "26 gallery JSONs" is stale; `generated_consolidate.json` was already missing from it).

### Validated by FYM-GM1v (2026-12-15; validator's own build)

- **Reproduced quad numbers at 5,000 triangles** (`FYM-GM1v` numbers): `hi3dgen-ornate-harp` `0.9120 / 0.2709` (`lod0_v01.glb`
  watertight, matching GM2m's `0.912 / 0.271`), `triposg-monarch-butterfly` `0.8285 / 0.2641` (matching `0.828 / 0.264`),
  `instantmesh-nerdy-bear` `0.9039 / 0.2633`. Plain `quad` on raw `hi3dgen-ornate-harp` writes a watertight `PolyMesh` and
  `lod0_v01.glb` (`0` non-manifold edges), while `fymesher info lod0_quads_v01.obj` reports `1` non-manifold edge because
  `io::load_obj` ear-clips each quad without `PolyMesh::triangulate_with_map`'s existing-diagonal check.
- **Multi-save watertight bug found & fixed (`router/exec.rs`)**: on `triposg-fox` (watertight input),
  `generated_consolidate_quad.json` wrote a non-watertight `quad/lod0_v01.glb` (`0.8466 / 0.4583`) yet exited `0` with
  `meshes_checked: 1, watertight: true` because `exec.rs` skipped `artefact:quad_lod_dir` after `SaveTarget::Surface`.
  Fixed in `FYM-GM1v` (`meshes_checked: 2`, `opened: true`, exit `3`).
- **Real-handle & genus-50 sponge verdict (`FYM-GM1v` measurements)**: clean genus-1 shapes (`torus`, `cup_handle`:
  `|chi - 2c| = 2 <= 6`) do NOT trigger `S1c` and keep their handles (`quad_share = 1.0000` / `0.9516`). However, on a
  clean closed genus-50 sponge with real through-holes of width `0.024 * diag` (larger than the 5k-budget quad edge
  `~0.015 * diag`, where plain `quad` keeps all 50 holes at `quad_share = 0.8850`), `tris_per_handle: 0` fires `S1c` at
  `r = 2` and **destroys all 50 real holes (`genus: 50 -> 0`)**; on larger holes (`0.048 * diag`), `S1c` fires at `r = 1`
  without closing holes yet voxel-degrades `quad_share` `0.9687 -> 0.6787` and `mean_vis` `0.000051 -> 0.004577` (`90x`
  worse). Verdict: **`generated_consolidate_quad.json` is NOT safe as a general default** and must stay opt-in until a
  size-aware S1c trigger lands.
