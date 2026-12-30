<!-- status-fragment: id=FYM-FS10; date=2026-12-14; title=FYM-FS10 function search: CAD-like shapes as analytic patches bounded by feature curves (opt-in family brep_patches) -->
## FYM-FS10 patches bounded by feature curves (experiment `FS10`, 2026-12-14)

- New opt-in family `brep_patches` (`scripts/structure/terms/patches.py`): feature curves (dihedral + hysteresis, open
  creases inside a patch from the fit residual), patches fitted as plane / sphere / cylinder / cone / torus / general
  extrusion (else free-form), GlobFit-style snapping, corners; emitted at a level with curves sampled first and shared
  (welded, watertight by construction, edge loops on the curves, quad-dominant). Entry
  `scripts/structure/patch_bench/run_patches.py`; method and sources `docs/research/FS10_BREP_PATCHES_v01.md`;
  interface docs/API.md "FYM-FS10 additions".
- Measured on fandisk + 9 CAD parts + 4 organic negatives (`out/funcpatch_v01/table.md`, research doc section 3):
  fandisk 18 patches / 59 curves, 300/1500/6000 -> 296/1460/5816 triangles, closed, silhouette IoU 0.993-0.996,
  edges on 99-100 % of the curve length (`fymesher quad`: 280 triangles at every level, IoU 0.94-0.97, 39-56 %).
  Declines rocker-arm, 1 t10k part, 2 non-manifold parts and all 4 organics; 300 is not reachable on 3 parts with
  many small features. View: `out/funcpatch_v01/view/FS10.blend`.
- Not wired into `terms.search` (its MDL price per parameter never picks a 20-50 patch description; the engine diff is
  in the hand-back). Non-manifold inputs are declined.
