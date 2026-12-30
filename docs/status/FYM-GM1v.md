<!-- status-fragment: id=FYM-GM1v; date=2026-12-15; title=FYM-GM1v validate generated-mesh consolidation (GM1 + GM1b + GM2): 6 defects fixed, 4/4 mutants killed, 14/14 defaults byte-identical -->
## FYM-GM1v validate generated-mesh consolidation (`GM1` + `GM1b` + `GM2`, 2026-12-15)

Second-model validation of `weld.components`, `skin.outer`, `clean.t210` `keep_closed`,
`recipes/gallery/generated_consolidate.json`, and `recipes/gallery/generated_consolidate_quad.json` (hand-back
`review FYM-GM1v`; `docs/API.md` §FYM-GM1v; updated
[`FYM-GM1b`](FYM-GM1b.md) and [`FYM-GM2`](FYM-GM2.md)).

- **12 public generated models reproduced + standalone C++17 independent checks (zero shared code)**: `10/10` non-WebP raw
  `.glb` models watertight after `generated_consolidate.json` (`11/12` including stripped/attributed `trellis2-bowl`;
  `trellis2-baseball-hat` stays open `rc=0` on open input; plain `io::load` refuses `EXT_texture_webp` `rc=2`, lane IO1).
  20k `out -> in` + 20k outside-visible `in -> out` + multipole GWN `< 0.5`, double-wall, BVH self-intersection, GWN/flood
  voxel volume, and `f32`-welded manifold/T-junction checks run across all consolidated outputs.
- **Defects found red-first and fixed**:
  1. `router/exec.rs`: `SaveTarget::Artefact` skipped `quad_lod_dir` (`quad.lod_dir`) after an earlier `SaveTarget::Surface`
     save, causing `generated_consolidate_quad.json` to exit `0` (`meshes_checked: 1`) when `quad/lod0_v01.glb` opened a
     watertight input (caught live on `triposg-fox`; now checks all `quad_lod_dir` LODs and exits `3`).
  2. `clean.rs`: `keep_closed: true` collapsed watertight thin solids thinner than `weld = 1e-6` before snapshotting
     `keep0` (now falls back to exact bit-weld when `weld_grid` breaks input watertightness).
  3. `zip.rs`: `clip_overlap` lacked a same-facing normal check (`dot > 0`) and vertex-snap/T-split welded across
     opposite-facing thin open plates (`dot < -0.7`), eating faces and creating non-manifold edges.
  4. `zip.rs`: T-junction `egrid` filled an $O(L^3)$ 3D AABB and skipped tilted coarse edges exceeding `4,096` cells (plus
     a fixed `0.02` endpoint dead zone on high-ratio edges); replaced with 1D segment stepping + scaled endpoint margin.
  5. `skin.rs` + `clean.rs`: `1e4`+ world-offset failures — uncentered `signed_volume` cancellation in `skin.outer` and
     `f32` ray-origin backward rounding (`1 ULP > eps = 2e-4`) self-occluding 33% of visible outer faces in `clean.t210`.
  6. `skin.rs`: closed 2-manifold solids sharing a single pinch vertex were merged into one vertex-component and skipped,
     and inside-out closed solids crossing outward solids were left uncut (`156` self-intersections); both now separated /
     flipped outward and unioned cleanly.
- **Hostile attacks, mutants, quad handle safety, router & texture carry**: `22` hostile/handle fixtures tested; `4/4`
  required mutants killed singly (`rc=101`); `generated_consolidate_quad.json` confirmed **unsafe as a general default**
  (destroys `50/50` real `0.024*diag` holes on a genus-50 sponge and degrades `mean_vis` `90x` on `0.048*diag` holes);
  `router_v1.json` / `route.py` has no consolidation arm (`0/3` generated models); `--attributes` texture proof passes on
  `sf3d-tshirt` (`100.0%` texel match) and `trellis-sweatshirt` (`99.94%` on-input texel match).
- **Default byte identity**: `14 / 14` default CLI invocations `cmp`-identical to `main`.
