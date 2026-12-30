<!-- status-fragment: id=FYM-R5-consolidate-arm; date=2026-12-15; title=FYM-R5 router arm for generated meshes: signal-gated consolidation (opt-in --consolidate auto after FYM-R5v) -->
## FYM-R5 router arm for generated meshes: signal-gated consolidation (2026-12-15)

Lane GM1v found that `scripts/router/route.py` had no consolidation arm (three generated models were routed to plain
decimation recipes). New: family `consolidate` (`route.FAMILY_BY_MODULE`, first module `weld.components`), arm
`recipes/gallery/generated_consolidate_decimate.json` (generated_consolidate, then the global rank-1 decimation
`qem_balanced` parameters) for `--want tris`, and `recipes/gallery/generated_consolidate_quad_noise.json` for
`--want quads` (consolidation, then quads with the FYM-Q4 size rule `close.noise_quad_edges: 2`; NOT the
`tris_per_handle: 0` recipe that closes real holes, GM1v H17b). The arm is added next to the leaf picks (like an opt-in
family: it never replaces a leaf pick, never suppresses widening or the second try) when `--consolidate auto` is set and
the input signal fires:

- rule `buried_under_main_body`: components >= 2, `components_fully_hidden` >= 1 (`fymesher visibility`), largest
  component >= 0.5 of the area;
- rule `split_patches_of_one_body`: components >= 2 and `fymesher info --weld 1e-5 x diag` gives 1 component.

Watertight rule: before R5 a closed input made "watertight lost" / "opened" a hard guard; an open input accepted any
output. Now, on a fired input only, when some guard-passing candidate is watertight, every passing non-watertight
candidate fails `not watertight (FYM-R5 ...)`. Signal cost: none on 1-component inputs (the `info` already run);
2+ components: one `info --weld` + one `visibility` (0.04-1.2 s on the held-out non-generated cells, 27.7 s on the
1.5 M-face triposg fox).

Pre-registered split (`scripts/router/data/r5_split.json`, committed before tuning): 12 public generated + 24
non-generated (8 CAD, 8 scans, 8 game props), half of each class by sorted id. Signal: tune half 3/3 positives,
0/12 negatives; held-out 2/4 positives (misses: the single-shell double-walled trellis-sweatshirt and trellis2-bowl),
0/12 negatives; 0/5 already-clean generated (`scripts/router/data/r5_signals.json`). Held-out routes, `--consolidate
off` vs `auto` (`scripts/router/data/r5_eval_held_tris.json`): generated 0 W / 6 T / 0 L (3 % band; worst +0.15 dB on
the butterfly, which now routes to the watertight 1-component consolidated mesh instead of an open 12-component one);
the 12 non-generated route byte-identically (same arms, same sha256 of routed.glb), seconds 129.0 -> 130.8 total.
FYM-R5v second-model validation (`docs/status/FYM-R5v.md`) found 8/24 false fires of `buried_under_main_body` on a
fresh pre-registered 24-model non-generated set (destroying enclosed eyeballs / cargo parts on `--want quads` and
doubling route time on `si-apollo11-cm-exterior`), so `--consolidate` defaults to `off` (`--consolidate auto` is
opt-in), watertight preference is bounded to `+1.0 dB` (`WT_MAX_LOSS_DB`), and weld-to-0-faces / purpose-skip defects
are fixed. Details: `docs/API.md` "FYM-R5 / FYM-R5v additions"; scripts `scripts/router/r5_{signals,table,eval}.py`.
