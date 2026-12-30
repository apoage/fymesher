## 8. Plain answer (FYM-M7b, 2026-12-13; hand-written from the tables above, appended by `m7_table_v01.py --extra-md`)

**Question:** is fymesher usable for game_props asset work today? Scope: LOD chains (3 budgets per prop) against the project’s voxel + COLLAPSE lane, M6 gate, frozen binary `out/m7_v01/bin/fymesher_m7` (main `9613979`).

**Gate line (>= 3 of 5 props, all 3 LODs):**
- **No single arm meets it.** Best single arms reach 1/5 props: `game_voxel_nostall_decimate` and `game_voxel_smooth_decimate` strict; `game_voxel_hi_decimate` at +0.005.
- The deployable arm (router k=3) passes **0/5 props and 2/15 prop-LODs**.
- The per-cell post-hoc best recipe (oracle) passes **2/5 props and 7/15 prop-LODs** on measured data.

The crate is now scored (FYM-M7c, 2026-12-13, game drive mounted): its only at-budget arm `builtin:game-multipart` fails IoU, raking, crease F1 and colour on 3/3 LODs, so **the oracle stays at 2/5 props and 7/15 prop-LODs** and the gate line (>= 3/5) is not reached.

**Oracle caveat:** the oracle picks the best of up to 35 arms per prop-LOD (29 router-pool recipes, 4 extras, 2 router settings) *on the same metrics it is judged by*. It is a ceiling, not a tool behaviour. It used 6 different recipes for the 6 moulded prop-LODs it passes.

**Change since M6 (raking light, tie margin 0.001):**
- M6 best arm lost all 15/15 prop-LODs, by -4.9x to -42.8x the tie margin.
- Now the oracle is within the tie on 9/15: best +8.2x, median +1.4x, worst -25.9x (shambler L1).
- Router k=3: best +2.7x, median -1.9x, worst -26.0x.

| class (prop) | router k=3 | oracle | usable today for |
|---|---|---|---|
| moulded (oil_barrel, cooler_box) | 2/6 (barrel L0, L1) | **6/6** | LOD chain, only when a person (or a scorer) picks the recipe per prop-LOD. The router picks a recipe that passes on 2/6. On cooler L1/L2 it finds no candidate (rc 3, 902 / 910 s). |
| weapon (wpn_boat_shotgun_pump) | 0/3 | 1/3 (L0) | LOD0 only. L1 / L2 fail raking by -1.8x / -6.6x. L2 colour fails strict and passes at +0.005. |
| character (shambler) | 0/3 | 0/3 | nothing. Joint loops are not produced and skin weights are not carried by any arm (3/3). Colour fails strict 3/3 (L0 passes at +0.005); IoU fails on L1/L2. |
| hard board (wooden_crate) | 0/3 (no candidate passed, 921-1006 s) | 0/3 | nothing. 63 of the 66 crate meshes stall at 1,043-50,485 tris (>= 3.9x budget). `builtin:game-multipart` reaches budget on 3/3 (264 / 188 / 94 tris) and fails IoU (-9.6x / -9.8x / -11.8x the 0.01 margin), raking (-41.8x / -39.0x / -34.2x), crease F1 and colour (-10.4x / -9.8x / -11.0x the 0.005 floor) on all 3 (scored FYM-M7c). |

**Jobs not measured by this bench:** hero mesh cleanup and collision proxy. This bench only measures LOD chains.

**What is missing, ranked by oracle prop-LODs blocked (strict / +0.005 colour; one prop-LOD can have several blockers):**
1. **Colour after the project’s bake:** 7/15 strict, 5/15 at +0.005 (4 / 2 without the crate). Colour reaches our meshes only through the project’s xatlas + Cycles bake; no arm carries colour itself.
2. **Raking-light smoothness (normals / shading):** 6/15 (shotgun L1, L2; shambler L1; crate L0-2).
3. **Joint loops / skinning for rigged characters:** 3/15 (all shambler LODs; not supported at all).
4. **S1 IoU:** 5/15 (shambler L1, L2; crate L0-2).
5. **Crease F1:** 4/15 (shambler L2; crate L0-2).
(The crate row was 'not scorable, 3/15' before FYM-M7c scored it.)

**Separate from the oracle: router selection.** The router failed to deliver on 13/15 prop-LODs:
- 6/15 have no candidate that passed its guards (rc 3): cooler L1/L2, crate L0-2, shambler L2.
- 7/15 got a candidate that fails the gate where a passing recipe existed in the pool on 3 of them (barrel L2, cooler L0, shotgun L0).
