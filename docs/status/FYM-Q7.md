<!-- status-fragment: id=FYM-Q7; date=2026-12-16; title=FYM-Q7 quad output on thin walls: quad vertices stay on their own sheet (route A default changes) -->
## FYM-Q7 quad output on thin walls: quad vertices stay on their own sheet (2026-12-16)

**Default output of `fymesher quad` (route A, greedy) changes on thin walls and nested shells; single-sheet inputs keep
their bytes in most cells (rocker-arm 2500 / 10000, fandisk 2500 / 10000, hub 10000 identical).**

The quad surface folded through itself on the scanned bust (si-helen-keller-bust, 150k) and the generated sweatshirt
(arena-trellis-sweatshirt). 19.3 % (bust, 2500) and 50.9 % (sweatshirt, 2500)
of the output triangles intersected other triangles (`diagnose --self-intersections`); the rocker arm had 0.
Both working copies are thin walls: the sweatshirt is a closed garment whose inner skin follows the outer one (diagnose:
offset_shell, double-shell area share 0.905); the bust is one OPEN sheet that quad's own close stage voxel-closes into
a thin shell (the outside flood enters through the open bottom; work copy double-wall share 0.427).
Stage dumps (`FYM_DEBUG_STAGES`): the intersections appear in the EXTRACTION (bust 0.1 % -> 43.5 %, sweatshirt
0.1 % -> 41.6 %). Cause: every quad vertex (its cluster's mean lattice point) was projected onto the NEAREST point of the
working copy, which for 11.0 % (bust) / 12.3 % (sweatshirt) of the lattice points is on the other sheet (rocker arm 0 %);
the extraction's flip test, the cleanup relaxation and the LOD untangle used the same nearest point.

Fix (`extract.oriented_projection`, default true; false = the old projection): `quad::extract::closest_on_sheet` /
`sheet_closest` keep the nearest point unless its face turns away from the sheet normal (the cluster's summed vertex
normals; `OTHER_SHEET_COS` 0), then take the nearest face that agrees within 2 lattice spacings
(`Bvh::closest_oriented`). Used for the cluster positions, the untangle moves and the flip test of `extract::extract`,
the relaxation of `cleanup::cleanup_with` and the inversion test + moves of `cleanup::untangle_against_with` (greedy
solver only; `integer_solver: "flow"` outputs are unchanged).

| case | SI share main -> FYM-Q7 | quad share | flipped vs input |
|---|---|---|---|
| bust 2500 | 0.193 -> 0.100 | 0.725 -> 0.825 | 482 -> 349 |
| bust 10000 | 0.092 -> 0.042 | 0.847 -> 0.911 | 799 -> 629 |
| sweatshirt 2500 | 0.509 -> 0.273 | 0.568 -> 0.743 | 456 -> 296 |
| sweatshirt 10000 | 0.213 -> 0.020 | 0.762 -> 0.857 | 543 -> 134 |
| rocker arm 2500 / 10000 | 0 -> 0 | 0.914 -> 0.913 / identical | 0 -> 1 / identical |

Not solved: (1) the sweatshirt at 2500 keeps 27 % self-intersecting faces: its wall (median gap 0.0089) is 7x thinner
than the lattice spacing (0.061); meshing both skins at that spacing cannot avoid crossings: the next step is routing
(collapse the double skin into one sheet first). (2) The bust routed through `fymesher clean` first (seals its one
open loop, so the close stage never runs) gives 1.1 % (FYM-Q7) / 1.4 % (main) at 2500: the close stage's thin shell
from an open sheet is the bust's real cause (a routing / close-stage lane). (3) On the sweatshirt at 10000 the ladder now
picks a finer rung and `lod::reduce` spends 127 s refusing folds (its fold test still reads the nearest sheet): 26 s ->
144 s. (4) held-out squirrel at 5000 triangles and the happy buddha (cleaned, 1.08 M faces) at 50,000 quads exit 3
(1 / 3 non-manifold edges after the refit's short-edge collapse; main exit 0); buddha self-intersecting faces 332 -> 360
(50,000) and 331 -> 425 (10,000, exit 3 on main too). (5) `gm1v_d1_exec_multi_save_checks_quad_lod_dir_after_surface_save`
fails: on its 180-face opened box the coarse quad (budget 120) now closes the small opening (0 boundary edges). Feature lines on CAD ('losing edges'): lost in the extraction, unchanged by this lane; the patch family's curves
as `--guides` keep 0.97-1.00 of fandisk's curve length (next lane).

'No quad there': `quad` writes lod<k>_v01.glb TRIANGULATED (glTF has no polygons) next to lod<k>_quads_v01.obj; the
RD harness (scripts/rd/run_rd.py arm c) baked the GLB, so its output showed triangles. Arm c now bakes the polygon OBJ
and records it (`quads_obj`); the baked GLB is still triangles by format.

Tests: `crates/fymesher-core/tests/q7_thin_wall_quads.rs` (5). Scripts: `scripts/quads_q7/` (sheets, viewing file,
feature-edge measurement). Sheets and the viewing file: `out/quads_v04/`.
