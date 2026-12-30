<!-- status-fragment: id=FYM-FSL; date=2026-12-15; title=FYM-FS1..FS8 + FYM-FSL + FYM-FSv the function search, opt-in (main ad29be9; validated & patched FYM-FSv) -->
## FYM-FS1 .. FS8 + FYM-FSL + FYM-FSv the function search, opt-in (main `ad29be9`, 2026-12-14; validated & patched `FYM-FSv`, 2026-12-15)

Added by FYM-D9 from the merge commit and the hand-backs FYM-FSL, FYM-FS6, FYM-FS7 (lane numbers marked by lane;
independent validation numbers marked `FYM-FSv`). Lanes FS1 / FS1b, FS3, FS4, FS5, FS6, FS7, FS8;
validation FS1bv (3 of 7 steps) + FYM-FSv (steps 4-7 + first-look re-score + 5 targeted fixes);
integration FYM-FSL.

- `scripts/structure/run.py`: an open library of term families (primitives with bevels, CSG programs, revolve,
  extrusion, planar proxy, deformed, horn, animation templates with landmark rings, subtractive cuts) matched to the
  input by ONE common loss; `program.json` and `guides.json` per level; a hard triangle budget; a watertight join;
  exit 10 when it declines. `scripts/structure/README.md`.
- Router family `structure` is opt-in (`route.py --families +structure`), not in the default pool (lead decision
  2026-12-14): on 16 held-out routes 0 W / 16 T / 0 L with winners byte-identical at +60 to +230 s per route (FS1bv).
  Default routes unchanged: 12/12 winner, winner sha256 and `route.json` equal main vs branch (FS1bv).
- Scene mode `run.py --split parts` (FS6 / FS8, needs manifold3d for the exact union): on the owner's acceptance scene v2
  4 of 5 parts found (was 0), soup declined and voxel-remeshed, ONE welded watertight object at 300 / 1,500 / 6,000
  within 2 % of the budget; pass line NOT met (canister missing, bevel r 16.6 % > 3 %, head IoU 0.847 < 0.9,
  double-wall faces 3/2/8, silhouette IoU at 1,500 0.947 < 0.984, box faces are sliver fans after the union) (FS6).
  Independent 3-metric re-score across 3 runs each on `v1 / v2 / v3` (`FYM-FSv`, `--timeout 1800` for `v3`): parts
  found at `IoU >= 0.5` = `5/5`, `4/5` (canister `0.019`), `0/5`; watertight + 1 component = `3/3` levels on all three;
  budget within 2 % = `1/3` on `v1` (`286 / 1142 / 5974`), `3/3` on `v2` (`298 / 1500 / 5922`), `3/3` on `v3`
  (`300 / 1500 / 5978`); emitted `.obj` meshes, `scene_parts.npz` and non-timing `program.json` fields are `3/3`
  byte-identical run-to-run on `v1`, `v2` and `v3`. Scene mode stays opt-in.
- Subtractive terms (FS7, family `cut`): a host minus holes, counterbores, pockets, slots, dimples and chamfer /
  V-groove wedges, found by primitive detection on concave regions with a boolean sign from the normal orientation; on
  the lane's 20 CAD-boolean parts x clean / 1D-normal-noise / voxel all 60 are recovered (`53 / 60` with visibility
  weights) (FS7). On 20 independent pure-NumPy marching-tetrahedra SDF parts (`FYM-FSv`, `h ~ diag/160`, 3D isotropic
  0.2 % vertex noise): `20/20` clean, `19/20` voxel (`chamfer4` 2 of 4 wedges), `11/20` 3D noise (`18/20`, `17/20`,
  `10/20` with visibility weights); 3-level ladder (`min,300,3000`) `20/20` monotone and watertight (`0` boundary edges
  via `fymesher info`) after fixing 2-point degenerate closed arc profiles (`D2`).
- UVs from the function search: `scripts/structure_uv/unwrap.py` (FS2, `fa67117`, opt-in).
- Second-model validation & surgical fixes (`FYM-FSv`):
  - Independent pure-NumPy ground truth (import-guarded, 40 shapes across all 11 non-template families x `clean` /
    `0.2 % noise` / `fymesher voxel` = 120 runs): after 5 red-first fixes (`D1` negative-normal planar extrusion flip,
    `D2` `< 3`-vertex closed arc profile floor at coarse levels, `D3` `_clean_cad_s1_result` curved-strip plane filter
    eliminating >300 s hangs on smooth bent solids, `D4` `csg_program` skipping 1-term additive duplicates and pricing
    extrusion profiles, `D5` empty-face guard in `_fs3_core.py`), `120/120` exit 0, `120/120` level-ladder monotone,
    `120/120` within hard budget, `120/120` closed-input watertight (`0` boundary edges); exact family `35/40` clean
    (`87.5 %`), `33/40` voxel (`82.5 %`), `22/40` 3D noise (`55.0 %`, plus `12` noisy `box`/`cylinder`/`cone` fitted as
    zero-deform `deformed` `rbox` / tapered `rcyl`), overall `90/120` exact (`102/120` incl. geometrically equivalent
    `deformed` `rbox`/`rcyl` and 2-box CSG L/T-prisms). Owner's `2,114,028`-face bevelled cube (`bevel=0.10`): exit 0 in
    `78.0 s`, recovers `box` (`bevel=0.1009`, `+0.89 %`) and emits a watertight `12`-tri plain box at `min..3000` (`92`
    tris at `10000`).
  - Negatives (`FYM-FSv`, 20 organic / character / cloth / rock / foliage / noise-blob models): default `--split none`
    accepts `0 / 20` models (`0 / 128` regions, lowest loss `3.541 h`). In `--split parts` with FS8's `0.25` rule
    disabled, only `stanford-armadillo` accepts local terms (2 real barrel-shaped limb `revolve` segments, `loss_h =
    2.124, 2.316`, `8.63 %` body share), both declined by `COMPONENT_MIN_EXPLAINED = 0.25` (`0 / 10` scene negatives
    retained).
  - Non-circular mutants & held-out constants re-fit (`FYM-FSv`): 5 named analytical tests in
    `scripts/structure/tests/test_fsv_validation.py` catch flipped normal sign, `PRICE = 0`, `ACCEPT_LOSS = 5.0`, soft
    budget, and partial-cut/raw concatenation (`R12-P1`). On a 50/50 DEV / HELD-OUT split of `40x3 + 20`, shipped
    `(ACCEPT_LOSS=2.5, PRICE=0.05)` ties the DEV re-fit `(3.0, 0.05)` at `0.8917` held-out balanced accuracy (`47/60`
    positive, `10/10` negative, flat across `[2.25..3.25] x [0.03..0.08]`), and `COMPONENT_MIN_EXPLAINED = 0.25` sits
    inside the `1.0000` held-out plateau `[0.10, 0.65]` (no constant changed). Default mode is `3/3` byte-identical on
    `4/4` public models (`ph-barrel-03` unchanged vs `main`; `crane-snakeboard` changed only at `level_300` where `D2`
    replaces two 4-tri zero-volume wheel-hub flaps with 12-tri prisms; `ph-wooden-crate-01` and `ph-metal-office-desk`
    changed only where `D1` recovers negative-normal planar panels).
- Still not validated by a second model: FS3 unregistered families `curves` / `repeat`; FS4 `template` family
  independent ground-truth accuracy (exercised only on `owner_scene` head in `FYM-FSv`); FS2 `scripts/structure_uv/`;
  parallel lanes FS9 / FS10.
