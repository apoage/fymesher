## 5. Plain answer (FYM-M7d, 2026-12-14; numbers from the tables above, `BENCH_m7_v02.md` and the lane hand-back)

**Can fymesher replace the project’s VC lane for a prop class today with the new attribute path? No.** The 4 new arms reach 0/5 props and 0/15 prop-LODs. They reach the budget on 1/15 cells: `lod_auto` shotgun L0 via the bake route, 2652/3200 tris, which fails IoU, raking (-57x), F1 and colour. The oracle with the v03 arms is unchanged at **2/5 props, 7/15 prop-LODs**.

| class (prop) | usable today | exact command (per prop-LOD; colour from the project’s re-bake) |
|---|---|---|
| moulded (barrel, cooler) | LOD chain 6/6 cells (v02 oracle), only with a per-cell recipe pick | `fymesher run recipes/game/<recipe>.json clean_v01.glb -o OUT --set budget.tris=<B>`, then the project’s xatlas + bake. Recipes: barrel `vis_qem_mild` / `qem_open_boundary` / `voxel_smooth_decimate`; cooler `voxel_hi_decimate` / `voxel_nostall_decimate` / `voxel_proxy` |
| weapon (shotgun) | LOD0 only (1/3) | same command with `vis_qem_balanced`, B = 3200 |
| hard board (crate), character (shambler) | nothing (0/3 each) | - |

**What blocks the attribute (keep-UV) path, ranked by cells (A1 of 15):**
1. **Budget: 15/15.** The stall guard stops decimation at 25,150 to 212,492 faces, which is 7.9x to 1,180x the budget. the project’s textured `bakeref_v01.glb` carries 84,329 to 514,216 UV-seam edges, and 3,650 to 86,594 locked junctions remain.
   - A2 (`normal_weight` 0.03) and A3 (`normal_creases` cost) move the stall point by at most 1.4 % (crate 110,491 -> 109,008).
   - `make_lods --route auto` cannot fix it: `route.py` returns rc 3 on every cell, and the fallback `fymesher decimate` also stalls (592 to 7,777 faces). Rule R7 therefore delivers the over-budget keep-UV mesh on 14/15 cells.
2. Colour: 7/15.
3. Raking: 3/15.
4. Joint loops: 3/15 (shambler).
5. IoU: 2/15.
6. F1: 2/15.

**What the keep-UV path does well (info, over budget):** the original texture beats the project’s re-baked reference colour on 8/15 cells. That covers barrel and crate on all 3 LODs plus cooler L2 and shambler L2. Barrel MAD is 0.0104 vs refs 0.0124/0.0141/0.0231; crate is 0.0107 vs 0.0234/0.0280/0.0362. On barrel and crate, budget is the ONLY failing metric.

**Next lane (not measured here):** two levers.
- Make keep-UV reach the budget on dense-seam atlases. Orch lane FYM-X3b works on this; it is not on main.
- Or score the v02 passing meshes with `scripts/bake/bake.py` from `bakeref_v01.glb` instead of the project’s bake. Colour is then fymesher's own and the geometry is already known to pass.

Contact sheets (LOD1, best v03 arm | game VC_L1, same cameras): `out/m7_v03/<prop>_sheet_LOD1_v03.jpg`.
