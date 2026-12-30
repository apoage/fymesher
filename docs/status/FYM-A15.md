<!-- status-fragment: id=FYM-A15; date=2026-12-15; title=FYM-A15 keep-UV decimation floor: where it comes from, what crosses it without a re-bake, and the CLI naming it -->
## FYM-A15 keep-UV decimation floor (`run --attributes`, 2026-12-15)

- **New (report + stderr only; output meshes byte-identical to main f728af5 on 13/13 invocations).** When a keep-UV
  `decimate.qem` run stops above its budget, the step's attribute report gains `keep_uv_floor` (charts, chart corners,
  the UV-layout floor, this run's lock floor, output vertices by lock reason, the dominant `cause`) and `run --attributes`
  prints one line on stderr: `decimate: keep-UV floor: stopped at N faces (target T), cause C; UV layout floor F faces
  (K charts, J chart corners): below it only a re-bake (new UV layout) reaches the target`. Exit code unchanged.
  Reports of reached budgets keep their bytes. Formula: `attrs::floor::patch_floor` (docs/API.md, FYM-A15).
- **Where the floor comes from** (6 public textured models, `docs/perf/study/a15_keep_uv_floor_20261215.csv`): the
  locked chart corners (seam junctions and seam ends) of the input UV layout. With the error bound off the default path
  stops 1 % to 15 % above the per-model layout lower bound (hat 40,292 vs 35,105; bowl 23,804 vs 20,929; boat 11,438 vs
  11,091; Helen 2,101 vs 1,945; Lincoln 2,884 vs 2,657); the error bound adds 0.1 % to 8 %. UV stretch / flip refusals
  are not the floor (`relax_max_stretch: 16` gains <= 8 % faces and loses up to 3.6 dB).
- **Crossing it without a re-bake** (24 cells x 3 existing opt-in arms vs default, `docs/perf/study/a15_keep_uv_cells_20261215.csv`,
  texture PSNR of scripts/attrs/tex_err.py): `seam_mode: "free"` (FYM-X3b, charts may vanish) reaches 22/24 budgets
  (default 15/24) but is 3W/6T/3L on the pre-registered held-out half (Helen 1 % / 4 % add 3-4 boundary edges, carrot
  10 % -0.42 dB) and opens 1-9 seams on the hat; `slide` 2W/9T/1L (15/24 budgets); `relax_max_stretch: 16`
  1W/10T/1L (worst -1.81 dB). No default changes. A texel-error-gated tiny-chart removal was NOT built.
