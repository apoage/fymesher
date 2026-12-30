<!-- status-fragment: id=FYM-R5v; date=2026-12-15; title=FYM-R5v validate router generated-mesh consolidation arm: default flipped to off, +1 dB watertight bound, 3 defects fixed -->
## FYM-R5v: second-model validation of the router generated-mesh consolidation arm (2026-12-15)

Validated `R5` (`8b529da`) on a pre-registered fresh 36-model set disjoint from
R5's 36 (`12` generated: all `5` remaining public generated models in `scripts/bench/models.json` + `7`
`synthetic_v3` `synthetic-generated-like` meshes; `24` non-generated: `8` CAD, `6` scans, `10` game props including
multi-component assemblies with hidden inner parts) and merged onto `main` with `FYM-GM1v` on board:

- **Fresh held-out generated (`FYM-GM1v` `611ecd3` on board)**: `--want tris` **`1 W / 11 T / 0 L`** (`max 0.000 dB`,
  `0` losses `> 1 dB`; `5` public real generated `0 W / 5 T / 0 L`, `arena-triposr-baby-penguin` `-0.132 dB` open 2-comp
  -> watertight 1-comp; `chamfer_block_00__gen` `W -1.287 dB`); `--want quads` **`3 W / 9 T / 0 L`** (`max 0.000 dB`,
  `0` losses `> 1 dB`; `arena-triposr-baby-penguin` `W -1.145 dB`, `sphere_00__gen` `W -0.630 dB`, `torus_00__gen`
  `W -2.262 dB`). Re-measuring R5's fired held-out cells (`nerdy-bear`, `monarch-butterfly`, tris + quads) and all `6`
  fresh fired tris cells pre- vs post-`GM1v` (`f728af5` vs `611ecd3`) gave `10/10` byte-identical `routed.<ext>` outputs.
  Real handles kept by `generated_consolidate_quad_noise.json` (`close.noise_quad_edges: 2`): `8/8` handles on
  `q_chain_genus8`, `9/9` on `q_basket_genus9`, `28/28` on `q_sponge_genus20`, `1/1` real tail handle on `gso-squirrel`
  (`98 -> 1`, closing 97 scan-noise pinholes `< 2` quad edges), while `t10k-44950-mk7-extruder-part` (`7 -> 3` at
  budget 1320) closes 4 sub-2-quad-edge M3 screw holes and keeps 3 larger through-holes.
- **False fires on fresh non-generated (`8/24` = `33.3%`, vs `0/24` on R5's census-inspected set)**: `4/18` real public
  non-generated models (`khr-barn-lamp`, `obja-gas-stove-056ccf`, `si-apollo11-cm-exterior` [`+102%` route time:
  `48.5 s -> 98.1 s`], `si-shuttle-discovery`) and `4/6` clean/synthetic hidden-part assemblies (`cavity_block_00__clean`,
  `synth-cad-housing-screws`, `synth-prop-head-eyeballs`, `synth-prop-stacked-crates`) false-fire
  `buried_under_main_body`. On `--want quads`, `synth-prop-head-eyeballs` (`3 -> 1` components: eyeballs behind lids
  destroyed) and `synth-prop-stacked-crates` (`3 -> 2`: enclosed inner box destroyed) make non-generated outputs wrong,
  and an open-mouthed vessel on a pedestal (`p3b_open_vessel_quads`) is capped shut flat (`haus_vis = 0.093`).
- **Default decision & red-first fixes (`6/6` mutants killed)**: flipped `route.DEFAULT_CONSOLIDATE` to `"off"`
  (`--consolidate auto` is opt-in); bounded `apply_watertight_preference` to `WT_MAX_LOSS_DB = 1.0` (`+1.0 dB`);
  prevented `measure_consolidation` from crashing the router with `rc=2` when `info --weld 1e-5*diag` collapses a
  2-component mesh to 0 faces; skipped `apply_watertight_preference` when `--purpose` excludes family `consolidate`;
  reported `largest_component_area_share = None` on 0-component info records.
