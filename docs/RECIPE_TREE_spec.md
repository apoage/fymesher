# Practitioner Spec Search Tree (`FYM-R4a`)

> Local evidence (`spec_bench.csv`, `manifest.json`, and the 8 comparison sheets under `out/FYM-R4a_v01/`, referenced below and in `recipes/tree/spec_tree.json`) lives locally under `out/FYM-R4a_v01/` and is not tracked in the repo.

Source: `owner_router_spec_2026.md` (46 cards: **38 runnable & tested**, **8 blocked**, **862 scored rows** = 838 ok + 24 quad timeouts >60s on >6k tris; 10 FYM-B1 public models x 3 budgets 25%/5%/1%, baselines `fymesher decimate` + Blender Collapse). Full data: `recipes/tree/spec_tree.json`, `recipes/tree/budgets.json`, `out/FYM-R4a_v01/spec_bench.csv`.

## 1. Search Tree Outline (source_type -> class/deform -> properties -> budget)
- **source_type == 'scan'** (`scan`)
  - **static_scan** (`scan.static`)
    - **tris > 20M (raw photogrammetry pre-pass)** (`scan.static.huge`)
      - **100M-200M -> 8-16M (stepped 50% QEM) or >20M -> <=20M** -> R20[BEST], R22[OK]
    - **target_topology == 'tri'** (`scan.static.tri`)
      - **high_25pct_or_mid_5pct (LOD0-LOD2)** -> R35[BEST], R17[BEST], R20[BEST], R10[BEST], R19[BEST], R12[OK], R14[BAD]
      - **low_1pct (LOD3)** -> R35[BEST], R10[BEST], R20[BEST], R17[BEST], R19[OK]
    - **target_topology == 'quad'** (`scan.static.quad`)
      - **mid_5pct_or_low_1pct (budget <= 6k tris)** -> R21[OK], R22[OK], R23[OK], R28[OK], R25[OK], R24[OK]
      - **high_25pct (budget > 6k tris)** -> R21[BAD], R22[BAD], R28[BAD]
- **source_type == 'sculpt'** (`sculpt`)
  - **deforming_character (has_skin_weights == true)** (`sculpt.deforming`)
    - **LOD0 (animation retopo with joint loops)** -> R46[BLOCKED:needs anatomical_guide_detector, edge_loop_unsubdivide, symmetry_collapse]
    - **LOD1-3 (halving ladder)** -> R45[BEST]
  - **static_organic_sculpt** (`sculpt.static`)
    - **hidden_area_share >= 0.10 (AI double-shell / hollow interior)** (`sculpt.static.hidden`)
      - **all budgets (25% / 5% / 1%)** -> R11[BEST], R32[BEST], R20[BEST], R17[BEST], R30[BEST]
    - **hidden_area_share < 0.10 & target_topology == 'tri'** (`sculpt.static.tri`)
      - **mirror_asym < 0.01 (symmetric) or general smooth organic** -> R09[BEST], R17[BEST], R02[OK], R26[BAD], R27[BAD]
    - **target_topology == 'quad'** (`sculpt.static.quad`)
      - **mid_5pct_or_low_1pct (<= 6k tris; quad topology)** -> R28[OK], R23[OK], R25[OK], R24[OK]
      - **high_25pct (> 6k tris on 50k+ sculpt)** -> R23[BAD], R24[BAD], R28[BAD]
- **source_type == 'cad'** (`cad`)
  - **nurbs_source (pre-tessellation)** -> R33[BAD]
  - **static_cad_or_arch** (`cad.props`)
    - **planarity_share >= 0.50 (CAD / architecture)** (`cad.planar`)
      - **all budgets (25% / 5% / 1%)** -> R02[BEST], R01[OK], R05[OK], R09[BEST], R16[BAD], R34[BAD]
    - **sliver_tri_share > 0.05 (anti-sliver pass)** (`cad.slivers`)
      - **25% / 5% / 1%** -> R27[BAD], R26[BAD]
    - **cylinder_primitive == true** -> R42[BLOCKED:needs primitive_cylinder_fitting, per_part_segmentation]
    - **hard_edges_outside_uv_seams == true** -> R43[BLOCKED:needs uv_seam_awareness, gpu_vertex_count_metric]
- **source_type == 'kitbash-multipart'** (`kitbash`)
  - **static_kitbash_or_hlod** (`kitbash.props`)
    - **thin_feature_share high or genus >= 10 (e.g. spoked wheel rim: DO NOT VOXEL)** -> R09[BEST], R02[BEST], R05[BEST]
    - **nonmanifold_edges > 0 & has_uvs == true (UVs must survive)** -> R10[BEST], R34[BAD]
    - **hidden_area_share >= 0.10 or components >= 20** (`kitbash.hidden`)
      - **high_25pct (LOD1)** -> R11[BEST], R10[BEST], R32[BEST], R09[OK]
      - **mid_5pct (LOD2)** -> R11[BEST], R09[OK], R32[OK], R31[OK], R15[BAD], R30[BAD]
      - **low_1pct_or_far_hlod (LOD3 / proxy)** -> R31[BEST], R11[BAD], R30[BAD], R15[BAD], R44[BAD], R38[BLOCKED:needs impostor_billboard, uv_bake]
- **source_type == 'thin-sheet'** (`thin`)
  - **hair_cards** -> R40[BLOCKED:needs hair_card_reduction, per_part_segmentation], R41[BLOCKED:needs hair_card_reduction]
  - **foliage_tree_plant (open thin sheets: boundary_edge_share > 0.02, NEVER clean.t210 or voxel)** (`thin.foliage`)
    - **mesh_lods (25% / 5% / 1%)** -> R35[BEST], R36[BEST], R10[BEST], R13[BEST], R37[BAD], R01[BAD]
    - **far_billboard_impostor (<= 12 tris)** -> R38[BLOCKED:needs impostor_billboard, uv_bake], R39[BLOCKED:needs impostor_billboard, uv_bake]
- **source_type == 'authored-low-poly'** (`authored`)
  - **trivial_simple (tris <= 50, Rule 25)** -> SKIP(R04)[BEST]
  - **subdivided_grid** -> R18[BLOCKED:needs edge_loop_unsubdivide]
  - **modular_or_terrain_chunk / multi_material** -> R10[BEST], R34[OK]
  - **faceted_hard_surface (crease_share > 0.20, QEM stalls)** -> R09[BEST]
  - **nanite_static_opaque (UE5)** -> R12[BAD], R14[BAD]
  - **generic_static_prop** (`authored.static`)
    - **standard_lods_or_screen_space (25% / 5% / 1% from LOD0)** -> R02[BEST], R05[OK], R07[OK], R06[OK], R04[OK], R03[BAD], R01[OK], R08[BAD], R29[BAD]
    - **last_lod (~100 tris)** -> R44[BEST]

Properties computed today (`metric.info`, `analysis.visibility`, `features.*`, `metric.mirror_asym`): tris, components, boundary share, non-manifold, Euler/genus, bbox_diag, slivers, hidden_area_share, crease_share, mirror_asym. **Missing today**: planarity_share, scan_noise, thin_feature_share, bbox_aspect, self_intersections, UVs/seams/GPU verts, skin weights, material count, alpha/hair flags, cylinder fit, provenance/target.

## 2. Routing Rules Validation (Section 3, vs default `fymesher decimate`)
| # | Rule (short) | Cards | Cells | Right | Wrong | Tie | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| 1 | Screen-size/distance target -> error-targeted QEM (R04/R06/R07), ratio as cap | R04,R06,R07 | 63 | 11 | 15 | 37 | PARTIAL(missing stop) |
| 2 | LOD k>1 -> reduce from LOD0, not LOD k-1 (R03) | R03 | 20 | 13 | 3 | 4 | HELD |
| 3 | Scan tris > 20M -> pre-simplify before retopo (R22) | R22 | 0 | 0 | 0 | 0 | UNTESTED(scale<20M) |
| 4 | Raw scan -> stepped 50% QEM iterations (R20) | R20 | 6 | 4 | 1 | 1 | HELD(scans only) |
| 5 | Has skin weights -> R46 keep topology; LODs R45 w/ weight locks | R45,R46 | 9 | 7 | 1 | 1 | PARTIAL(no skin weights) |
| 6 | High hidden-area / kitbash -> VOX wrap (R30/R31) or vis-remesh (R32/R11) | R11,R30,R31,R32 | 12 | 9 | 3 | 0 | HELD |
| 7 | Non-manifold / self-intersecting, no UVs -> VOX (R31) | R31 | 6 | 2 | 4 | 0 | MIXED(budget-dependent) |
| 8 | Non-manifold + UVs survive -> seam-locked QEM (R34) | R34 | 9 | 4 | 5 | 0 | MIXED(high crease stalls) |
| 9 | High planarity (CAD/arch) -> planar dissolve 5 deg (R16) | R16 | 12 | 4 | 8 | 0 | FAILED(needs planar block) |
| 10 | Source NURBS/CAD -> tessellate chord/normal tol (R33) | R33 | 12 | 4 | 8 | 0 | FAILED(needs NURBS+planar) |
| 11 | CAD slivers -> max edge length or ISO (R27) | R27 | 6 | 1 | 5 | 0 | FAILED(fidelity+stall) |
| 12 | Faceted mesh where QEM stalls -> weld + permissive QEM (R09) | R09 | 12 | 6 | 5 | 1 | HELD |
| 13 | Multi-material -> per-material split + lock border (R10) | R10 | 12 | 9 | 3 | 0 | HELD(border core) |
| 14 | Terrain/modular chunk shared borders -> lock border (R10) | R10 | 12 | 9 | 3 | 0 | HELD |
| 15 | Quad output required -> QUAD with feature groups (R23/R28) | R23,R28 | 18 | 4 | 14 | 0 | MIXED(<=5k ok, >6k TO) |
| 16 | QUAD misses target count -> adaptivity 0 (R24 vs R23) | R24 | 7 | 1 | 6 | 0 | FAILED(not needed in route_a) |
| 17 | QEM output shows slivers -> edge-length w (R26) or ISO (R27) | R26,R27 | 27 | 6 | 21 | 0 | FAILED(hard-angle stalls) |
| 18 | Foliage/tree -> border-safe mesh LODs + billboard last (R35-R39) | R35,R36,R37,R38,R39 | 9 | 9 | 0 | 0 | HELD(mesh LODs; far blocked) |
| 19 | Foliage under Nanite -> preserve area (R13) | R13 | 3 | 2 | 1 | 0 | PARTIAL(needs preserve-area) |
| 20 | UE5 Nanite opaque static -> R12; small prop -> classic | R12,R14 | 18 | 3 | 10 | 5 | FAILED(clean.t210 hurts) |
| 21 | Multi-actor cluster seen far -> proxy merge (R15) | R15 | 12 | 5 | 7 | 0 | MIXED(needs voxel module) |
| 22 | Hair -> card ladder (R40/R41), not QEM | R40,R41 | 0 | 0 | 0 | 0 | BLOCKED |
| 23 | Cylinder/round primitive -> side count by diameter (R42) | R42 | 0 | 0 | 0 | 0 | BLOCKED |
| 24 | Hard edges outside UV seams -> align to seams (R43) | R43 | 0 | 0 | 0 | 0 | BLOCKED |
| 25 | Simple mesh (<= tens of tris) -> skip LOD (R04) | R04 | 2 | 2 | 0 | 0 | HELD |
| 26 | LOD error < threshold vs prev LOD -> dedupe LOD (R04) | R04 | 10 | 7 | 0 | 3 | HELD(measured; needs L9) |
| 27 | Last LOD > ~100 tris -> push to ~100 / impostor (R44) | R44 | 15 | 10 | 4 | 1 | HELD(simple) / STALL(complex) |
| 28 | Symmetric (mirror check) -> symmetric collapse (R17) | R17 | 12 | 11 | 0 | 1 | PARTIAL(needs sym collapse) |

## 3. Missing Blocks Ranked by Tested Cells Impacted (Section 5 + Discovered)
| Rank | Missing Block | Sec5 | Tested Cells | Cards | Empirical Impact |
|---:|---|---:|---:|---|---|
| 1 | **Screen-space / max-deviation stopping condition in QEM (target_error + dedupe)** | new | 183 | R02,R03,R04,R05,R06,R07,R12 | Without error-bounded stopping, R07 reduces to plain QEM (30/30 ties), R03/R04/R06 rely on normal-turn guards that stall over budget (28 over-budget cells), 7/10 models could dedupe 25% LOD, and 12-tri cubes collapse (Rule 25). |
| 2 | **UV preservation + normal/AO/colour baking** | 1 | 150 | R14,R20,R21,R22,R23,R28,R29,R30,R32,R38,R39,R43 | Every scan/sculpt/proxy card (9 tested + 3 blocked) discards UVs because TriMesh strips TEXCOORD/NORMAL; required for textured game delivery. |
| 3 | **Fast/scalable pure-quad remeshing above ~6k tris (quad.route_a high-budget timeouts)** | 7 | 105 | R21,R22,R23,R24,R25,R28,R31 | 24/105 tested quad cells timed out (>60s; measured 301-807s on bust/trunk 25%) whenever budget > 6,000 tris; all <=5k tris cells finished in 5-72s. |
| 4 | **voxel.remesh + topo.drop_hidden router modules (and intersection-free kitbash wrap)** | 6 | 87 | R11,R15,R30,R31,R32 | 5 kitbash/HLOD cards lack a router voxel module (CLI fymesher voxel exists); CLI voxel cut hidden_area_share by >5% on 9/12 kitbash/double-shell cells (down to 0-1%) and hit budget on building 1% where QEM stalled 12.2x. |
| 5 | **Impostors / billboards / octahedral bakers / billboard clouds** | 2 | 72 | R15,R35,R36,R37,R38,R39,R44 | Blocks R38 & R39 completely and caps R35/R36/R37/R15/R44 at far LODs (building/helmet stall >1000 tris at 100-tri last LOD target). |
| 6 | **Per-part / per-material segmentation + hard per-vertex lock mask** | 3 | 57 | R08,R10,R34,R40,R42 | 3 tested cards (57 cells) + 2 blocked cards need hard border/seam vertex locks and per-material splitting without cross-seam drift. |
| 7 | **Exact n-gon planar dissolve + re-triangulation (CAD/arch 5 deg)** | new | 36 | R16,R33 | QEM crease approximations (R16 5 deg, R33 20 deg) stalled over budget on 29/36 tested cells because crease locks freeze curved CAD fillets. |
| 8 | **Symmetric QEM collapse + edge-loop-aware reduction / un-subdivide** | 4 | 33 | R17,R18,R45,R46 | Blocks R18 & R46 completely; on symmetric crane-blub (asym 0.00064), R17/QEM degraded mirror symmetry 20x to 0.01276 at 1%. |
| 9 | **Soft edge-length regulariser inside QEM cost (PolyReduce Equalize) + area-preserving collapse (Nanite foliage)** | 8 | 30 | R13,R26 | Hard min_angle_deg=10 in R26 stalled over budget on 15/21 cells; plain QEM leaves >2% slivers on 9/30 baseline cells (10% on CAD clamp, 17% on building). R13 needs area-preserving collapse. |
| 10 | **Specialized asset blocks: skin-weight preservation (R45/R46), hair-card reduction (R40/R41), cylinder fitting (R42), NURBS tessellator (R33)** | 5 | 15 | R33,R40,R41,R42,R45,R46 | 4 fully blocked cards (hair cards, cylinder primitive fitting, anatomical deforming character) + skin-weight tracking on R45. |
