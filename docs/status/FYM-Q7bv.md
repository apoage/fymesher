<!-- status-fragment: id=FYM-Q7bv; date=2026-12-17; title=FYM-Q7bv validate FYM-Q7 + FYM-Q7b: 16 unseen models (SI 10W/22T/0L, vis 15W/11T/6L), buddha 10000 exit-3 + winding/near-zero edge cases fixed -->
## FYM-Q7bv validate FYM-Q7 + FYM-Q7b (2026-12-17)

Second-model validation and hardening of `FYM-Q7` (oriented sheet projection in route-A greedy `fymesher quad`) and
`FYM-Q7b` (sheet-aware LOD fold guard, short-edge topology guard + face-sharing separation, thin-wall stderr hint).

### Pre-registered 16-model holdout (32 cells x 3 vertex renumberings)

- **Self-intersecting face share (`0.005` band):** `10 W / 22 T / 0 L` (`0` watertight regressions on `14/14` closed inputs,
  `0/0/0` exits on all `32` cells; thin-wall stderr hint `0/9` false positives on single-walled closed models).
- **Visible error (`mean_vis`, `0.2 dB` band):** `15 W / 11 T / 6 L` (`wins >= losses` holds). Against pre-D4v `main`
  (`0e9a1907`), the strict `<= +1.0 dB` (`1.122x`) worst-cell bound fails on 4 of 32 cells (`ph-anthurium-botany-01 @ 1500`
  `+4.61 dB`, `t10k-34785-spiral-bevel-gear @ 5000` `+2.32 dB`, and overlapping-range Route-A permutation cells
  `arena-trellis-bowl @ 5000` `+1.34 dB` and `quadwild300-bracketinches @ 1500` `+1.34 dB`). Isolating
  `extract.oriented_projection` (`true` vs `false`) on post-D4v `main` shows `oriented_projection: true` improves
  `t10k-34785-spiral-bevel-gear @ 5000` (`0.00230 -> 0.00211`, `-0.72 dB`), leaving `0` non-overlapping `> 1 dB` losses
  on closed models and `1` open shelled-foliage cell (`ph-anthurium-botany-01 @ 1500`, where SI drops `0.317 -> 0.069`
  and `quad_share` rises `0.514 -> 0.674`). Switch: `--params '{"extract":{"oriented_projection":false}}'`.

### Hardening fixes landed in FYM-Q7bv

- **LOD topological non-increase (`quad::lod::StepCounts::keeps_topology`, `quad::cleanup::keeps_topology_check`):**
  ring collapses, diagonal collapses, doublet dissolution, and strip-walk pairing refuse any step that grows
  `nonmanifold_edges`, `inconsistent_edges`, `tri_nonmanifold_edges`, or `boundary_edges`, closing the zero-area-for-NM
  trade that left cleaned `stanford-happy-buddha` at `10,000` triangles (`0/3/0` -> `0/0/0` watertight across
  renumberings `17/42/7`), with zero extra face visits (`q6_ring_work` / `q6_walk_work` unchanged).
- **Cancelled normal hint guard (`quad::extract::MIN_SHEET_HINT_NORM = 1e-6`, LE2-3):** opposing unit normals that
  cancel to floating-point rounding noise fall back to the nearest point instead of normalising noise across a wall.
- **Inconsistent-winding fallback (`quad::has_consistent_winding`, LE2-2):** inputs whose working copy or reference
  mesh has `> 5 %` inconsistently wound shared edges fall back automatically to unoriented nearest-point projection
  (`checkerboard_sphere` `+9.74 dB` degradation restored to `main` byte-for-byte).
- **Route-B merged report `chain_order` (`fymesher_quadwild::driver::remesh_lods_raw`, LE1-2):** keeps route A's
  `chain_order` when the route-A guard or fallback chain reordered out-of-order budgets.
- **Documentation fixes (`LE2-1` + `separate_face_sharing`):** corrected `docs/API.md` and `extract.rs` on
  self-approaching single-sheet fold-backs within 2 spacings (`fandisk` @ 1,500 triangles), guided-mode scope, and the
  `10..160 x tol` face-sharing separation step ladder.

### Verification artefacts

- `10 / 10` new mutants killed; viewing file `out/quads_v05/view/Q7bv.blend` and contact sheet
  `out/quads_v05/sheets/Q7bv_contact_sheet.png`; full tables in `review FYM-Q7bv`.
