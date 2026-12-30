<!-- status-fragment: id=FYM-GM1b; date=2026-12-14; title=FYM-GM1 / FYM-GM1b / FYM-I12 generated meshes consolidated into one closed skin, opt-in (main 6d7177b) -->
## FYM-GM1 / FYM-GM1b / FYM-I12 generated-mesh consolidation, opt-in (main `6d7177b`, 2026-12-14)

Added by FYM-D9 from the hand-backs FYM-GM1b and FYM-I12 (bullets below are the lanes' own numbers from
`out/genmesh_v02/`; validator numbers and fixes from **FYM-GM1v**, 2026-12-15, are marked in the validation block at the
bottom and in [`FYM-GM1v`](FYM-GM1v.md)).

- Recipe `recipes/gallery/generated_consolidate.json`: `weld.components` (Turk-Levoy 1994 border zipper with a clip
  step) -> `skin.outer` (one outer skin of interpenetrating closed parts: exact orient3d cuts, CDT, generalized winding
  number; buried parts dropped; crates robust 1.2 + spade 2.15, MIT OR Apache-2.0) -> `clean.t210` with `keep_closed`
  (a dropped wall whose removal opens the mesh is put back). `docs/API.md` sections "FYM-GM1" / "FYM-GM1b".
- 11 of 12 public generated models watertight after the recipe (the trellis2 hat stays open: 837 boundary edges from 6
  at input, exit 0 because the input is open); decimate at 5 %: fail -> pass on 2 models, pass -> fail 0.
- The run-level watertight record is WT1's `watertight_check` (FYM-I12); the GM1b fields `input_watertight` /
  `output_watertight` are step detail only. `keep_closed` repairs 3 of the 4 WT1 clean cells (squirrel stays open).
- Quads after consolidation get worse (harp quad share 0.88 -> 0.74, butterfly 0.84 -> 0.66): `clean.t210`'s big-loop
  seal fills are unrefined long slivers. Router arm and texture colour check: NOT DONE.
- triposg fox: 4 closed parts stay 4 (the 3 small parts lie fully outside the body; a union cannot join them).
- Default outputs byte-identical to main (9 of 9 mesh files).

### Validated by FYM-GM1v (2026-12-15; validator's own build & standalone C++17 checker)

- **Reproduced 12 public generated models** (`FYM-GM1v` numbers): all 10 non-WebP `.glb` inputs match GM1b's watertight
  outcomes (`10/10` watertight, `rc=0`; `hi3dgen-ornate-harp` `8 -> 1` comp, `4 -> 0` boundary edges; `instantmesh-nerdy-bear`
  `19 -> 1` comp; `trellis-sweatshirt` `1 -> 0` non-manifold edges; `triposg-fox` `11 -> 4` comp; `triposg-monarch-butterfly`
  `12 -> 1` comp, `466 -> 0` boundary edges). The 2 `trellis2-*` `.glb` files require `EXT_texture_webp` (`rc=2` on plain
  `io::load`, handled by lane IO1); under `--attributes` and on stripped `.obj` geometry, `trellis2-bowl` is watertight
  (`1` comp, `0` boundary edges) and `trellis2-baseball-hat` stays open (`837` boundary edges on geometry-only `.obj`,
  `865` under `--attributes`, `rc=0` because input is open) — confirming GM1b's `11 of 12` watertight count.
- **What GM1b left (measured by FYM-GM1v)**:
  - **Router arm**: `recipes/tree/router_v1.json` (34-arm pool) has NO consolidation arm; `scripts/router/route.py --budget 5000`
    on `hi3dgen-ornate-harp`, `triposg-monarch-butterfly`, and `trellis-sweatshirt` (`rc=0`) tries `0` consolidation arms
    (choosing `multipart_coverage.json`, `vis_qem_mild.json`, and `vis_qem_mild.json`).
  - **Texture / UV / colour carry (`run generated_consolidate.json --attributes`)**: on `sf3d-tshirt` (`29,504` faces, 2
    textures), `100.0%` exact texel match at $1024^2$ (`max_uv_err = 4.8e-13`); on `trellis-sweatshirt` (`50,802 -> 48,832`
    faces, `N -> Y` watertight), embedded texture bytes are identical and `99.94%` of sampled on-input faces match exact
    texels at $1024^2$.
- **Defects found and fixed by FYM-GM1v** (`docs/API.md` §FYM-GM1v): sub-weld closed thin-plate collapse under
  `keep_closed`, opposite-facing open thin-plate clipping/welding in `weld.components`, 3D tilted coarse-edge T-junction
  skips in `weld.components`, `1e4`+ world-offset `signed_volume` cancellation in `skin.outer` and `f32` BVH self-occlusion
  in `clean.t210`, pinched closed solids and crossing inside-out solids in `skin.outer`, and multi-save `quad.lod_dir`
  watertight checking in `router::exec`. Default commands remain `14 / 14` `cmp`-identical to `main`.
