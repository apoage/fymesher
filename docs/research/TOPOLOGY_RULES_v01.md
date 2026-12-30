# Modeller's Quad-Topology Rules & Underlying Laws (`FYM-R5`)

Machine-readable rule set: [`recipes/tree/topology_rules.json`](../../recipes/tree/topology_rules.json) (`fymesher.topology_rules/1`).
Written entirely in our own words from primary practitioner guides, tool manuals, and geometry-processing papers; no text or images copied.

**Counts:** **69** pages/papers read (all **29** content pages + **53** diagrams of `topologyguides.com` [33 HTML pages incl. index/archive]; **35** external practitioner/manual pages across 7 sources: Polycount Wiki via Wayback [8], Blender 5.3/4.1 Manual [13], Pixar OpenSubdiv [2], CG Cookie [1], RetopoFlow v4 [5], SideFX Houdini [4], Wikipedia [2]; **3** academic papers read in full + **2** abstract-only project pages) -> **45** rules across 8 kinds -> **38** exact combinatorial patterns (**35** pure-quad + **3** mixed-arity parity/anti-pattern demonstrations) + **7** non-combinatorial geometric/workflow rules. All 38 meshes are verified manifold, consistently CCW-oriented, positive-area/non-intersecting in 2D, and satisfy exact Euler characteristic and generalized Discrete Gauss-Bonnet. Machine-checked in lane `V1` by [`scripts/spikes/bridge_patterns/check_patterns.py`](../../scripts/spikes/bridge_patterns/check_patterns.py) (one line per card; per-card record in the `verified` field of each rule) and cross-checked with `trimesh`; the one embedding defect found (`POLE_SLIDE_LOOP_SHIFT`) is repaired. See the verification note at the end of section 1.

---

## 1. The Eight Underlying Laws

Nearly all artist topology charts are specific instances of **six discrete-topology theorems** plus **two subdivision/geometric rules**:

1. **Boundary Parity Law:** In a manifold pure-quad patch, $4F = 2E_{\text{int}} + E_{\text{bnd}}$, so **$E_{\text{bnd}} = \sum l_i \equiv 0 \pmod 2$**. Pure-quad filling is impossible on odd perimeters (`2-to-1` on `[1,1,2,1]=5`, `4-to-1` on `[1,1,4,1]=7`): you must either emit an odd-arity polygon (tri/pentagon) or add `+1` to an adjacent side (`[1,2,2,1]=6`).
2. **Discrete Gauss-Bonnet / Euler Pole-Budget Law:** For any manifold mesh with Euler characteristic $\chi = V - E + F = 2 - 2g - b$:
   $$\sum_{v \in \text{int}}(4 - \deg(v)) + \sum_{v \in \text{bnd}}(3 - \deg(v)) + \sum_f (4 - k_f) = 4\chi$$
   For pure quads ($k_f=4$) on an $N$-sided disk ($\chi=1$) with $N$ regular 90-degree corners ($\deg=2$) and regular sides ($\deg=3$), $\sum_{v\in\text{int}}(4-\deg(v)) = 4 - N$. Every shape has an unavoidable pole budget: **sphere** ($g=0 \Rightarrow +8$, e.g. eight `v3`), **cylinder cap disk** ($+4 \Rightarrow$ four `v3`), **hole in a flat grid** (annulus $\chi=0$ minus 4 outer corners $\Rightarrow -4$, four `v5`), **3-way T-pipe/branch** ($b=3, \chi=-1 \Rightarrow -4$, four `v5`), **digon** ($+2$), **triangle** ($+1$), **quad** ($0$), **pentagon** ($-1$), **hexagon** ($-2$).
3. **Zero-Sum 3-5 Pole-Pair Conservation:** Inside any 4-sided regular region ($4 - 4 = 0$) or genus-preserving local edit, $\Delta\sum(4-v)=0$, so N-poles (`v3`, $+1$) and E-poles (`v5`, $-1$) arise in balanced pairs (as long as no other valence is created; a `v6` split into two `v5` conserves the index sum with no new `v3`): **1 pair** for a 90-degree L-turn, 4-to-2 kite, or asymmetric 3-to-1; **2 pairs** for any symmetric $(k+2)\text{-to-}k$ U-turn; **$k$ pairs** when extruding or insetting a $k$-gon face.
4. **Valence-3/5 Sufficiency & High-Valence Decomposition:** Doublets (`v2`) collapse to two `v3` via quad-collapse, and stars (`v_k`, $k\ge 6$) split into $(k-4)$ `v5` vertices via edge-splits (Peng 2011 Fig. 5), conserving curvature $(4-v)$. Thus `v3` and `v5` are topologically complete for all valid $N$-sided patches ($2\le N\le 6$, Takayama 2014); stars ($v\ge 6$) are never required and cause Catmull-Clark rippling and GPU shader limits (OpenSubdiv).
5. **Single-Pole Immobility vs. Pair Translation (Locality Law):** Inside a fixed convex boundary, an isolated irregular vertex ($v\not\equiv 0\pmod 4$) **cannot move** without adding new poles (Peng 2011 Thm. 7.1), and a single `3-5` pair translates rigidly with fixed separatrix offset $(d_1,d_2)$ and **cannot self-cancel** (Thm. 7.4). Sliding a lone pole one step always shifts boundary loop counts by `+1 / -1`; canceling a `3-5` pair locally requires boundary edits or a third pole.
6. **Canonical Trimming/Padding Reduction (Finite Basis):** Whenever $l_{k-1}, l_{k+1} > 1$ on an $N$-sided boundary, stripping $d=\min(l_{k-1},l_{k+1})-1$ regular quad rows along side $k$ preserves internal poles. Every valid boundary ($2\le N\le 6$) reduces to **17 base patterns** (2, 2, 5, 4, 4 for $N=2..6$) parameterized by non-negative integer padding/flow variables solving a tiny ILP $Ax=b$ (Takayama 2014).
7. **Catmull-Clark Stencil & Curvature-Isolation Law:** Regular `v4` quads yield $C^2$ bicubic B-splines; poles drop to $C^1$; one Sub-D step converts any $k$-gon into $k$ quads around a $k$-pole. Because the stencil spans 1-2 rings, flanking creases with holding loops at $\pm\epsilon$ confines bevel width to $\approx 2\epsilon$, and 1-2 regular `v4` buffer rings push mandatory poles off rims, grooves, and joints onto flat or low-curvature zones.
8. **Principal-Flow & Axis-Aligned Planarity Law:** Quads bent obliquely across a diagonal turn non-planar and split into opposing render triangles (ribbing). Aligning loops with principal curvature (static) or hinge axes and muscle lines (deforming), adding extensor-side loops without flexor crowding, and keeping quads near-square ($|e|\approx\mu$, $|d|\approx\sqrt{2}\mu$; Tarini 2010) preserves silhouette, UV stability, and deformation fairness.

**Verification note (`V1`, corrections only; the status of each law is in `underlying_laws[*].verified.status` of the JSON):**
- **Theorems:** Law 2 (discrete Gauss–Bonnet; the JSON formula lacked the face term $\sum_f (4-k_f)$ and failed on the 3 mixed-arity cards; its interior-only form $4-N$ needs every boundary vertex regular). Law 1 is a theorem for the *necessity* only (Takayama 2014 §2). Even sums are also sufficient for a single loop (every even cycle from 4 edges up is spanned by quads) and, with irregular vertices allowed on the boundary, for every $2\le N\le 6$ patch (Takayama 2014); with several loops only the total has to be even (a `3+3` band is pure quad), and with regular corners and sides an even sum is *not* sufficient (`[1,1,1,3]`, sum 6) — so the JSON's "if and only if" was an overclaim. Law 5 (Peng 2011 Thm. 7.1 / 7.4; Thm. 7.1 is about valence *not a multiple of 4*, the JSON had `v != 4`) and Law 7's smoothness part (regular `v4` $\to C^2$, extraordinary $\to C^1$; $k$-gon $\to k$ quads checked in Blender 5.3.0).
- **Corollary:** Law 3 follows from Law 2 only when no valence other than 3/5 appears.
- **Paper-backed constructions (checked against the papers):** Law 4 (Peng 2011 Fig. 5: `v2` $\to$ two `v3` by one quad collapse, `v6` $\to$ two `v5` by one edge split; $v_k\to(k-4)$ `v5` for $k>6$ is index arithmetic plus repeated splits; $2\le N\le 6$ is Takayama 2014's scope, not a theorem bound), Law 6 (Takayama 2014 §2.1–2.3, Table 1: 17 core patterns; trimming shortens the two *neighbouring* sides $l_{k-1}, l_{k+1}$ by $d$ each and leaves $l_k$ alone; padding preserves pole counts, also checked numerically).
- **Rules of thumb / conventions:** the `+1 / -1` boundary shift quoted in Law 5 (not part of Peng 2011), Law 7's holding-loop and buffer-ring widths, Law 8 (homeometry, Tarini 2010).
- **One table cell contradicted section 4 and OpenSubdiv:** the `SUPP_SEMISHARP_CREASES` row said sharpness $s\in[0,5]$; OpenSubdiv's range is 0–10 (10 = fully sharp), with values above 5 rarely needed.
- **Prose of two cards was wrong and is corrected in the JSON:** `FILL_CYL_CAP_POLAR_WARNING` (an N-gon cap after one Catmull–Clark step is an all-quad fan, not the stored 8Q+8T fan, which is Inset + Poke) and `DENS_UNSUBDIVIDE_45_ROTATE` (Blender's Un-Subdivide on the open 8x4 cylinder gives the stored 12 diamonds **plus 8 boundary triangles**, 32 $\to$ 20 faces; face halving holds on periodic grids only).

---

## 2. Rule Catalogue (45 Rules across 8 Kinds)

Conventions in `recipes/tree/topology_rules.json`: unit-square sides ordered CCW `[bottom, right, top, left]`; `embedded_valence` = `deg` (interior), `deg+1` (side/smooth boundary), `deg+2` (90-degree corner). `Poles` lists embedded irregular vertex counts.

| ID | Kind | Sides -> Faces (Q/F) | Poles | Core Use / Precondition | Primary Sources |
|---|---|---|---:|---|---|
| `RED_3_TO_1_UTURN` | `edge_count_reducer` | `[1,1,3,1]` -> 4/4 | 2v3, 2v5 | Symmetric 3->1 U-turn; generalizes to `(k+2)->k` | [TG-lr](https://topologyguides.com/loop-reduction), [T14](https://igl.ethz.ch/projects/patch-quad/) |
| `RED_4_TO_2_UTURN` | `edge_count_reducer` | `[2,1,4,1]` -> 6/6 | 2v3, 2v5 | Symmetric 4->2 keeping center symmetry edge | [TG-lr](https://topologyguides.com/loop-reduction), [TG-ft](https://topologyguides.com/human-foot) |
| `RED_5_TO_3_UTURN` | `edge_count_reducer` | `[3,1,5,1]` -> 8/8 | 2v3, 2v5 | Gradual 5->3 transition across limbs/panels | [TG-lr](https://topologyguides.com/loop-reduction), [TG-hd](https://topologyguides.com/human-hand) |
| `RED_4_TO_2_KITE` | `edge_count_reducer` | `[2,1,4,1]` -> 3/3 | 1v3, 1v5 | Pixar 5->3-loop kite; half the poles of U-turn | [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst), [T14](https://igl.ethz.ch/projects/patch-quad/) |
| `RED_3_TO_1_ASYM` | `edge_count_reducer` | `[1,1,3,1]` -> 2/2 | 1v3, 1v5 | Minimal-pole asymmetric 3->1 (Takayama 4-P2) | [T14](https://igl.ethz.ch/projects/patch-quad/), [RF-p](https://docs.retopoflow.com/v4/patches.html) |
| `RED_5_TO_1_DOUBLE_UTURN` | `edge_count_reducer` | `[1,1,5,1]` -> 7/7 | 2v3, 2v5 | Nested `(3+2x)->1` with fixed 4 poles (4-P3) | [T14](https://igl.ethz.ch/projects/patch-quad/), [TG-lr](https://topologyguides.com/loop-reduction) |
| `RED_2_TO_1_PURE_QUAD_CORNER` | `edge_count_reducer` | `[1,2,2,1]` -> 3/3 | 1v3, 1v5 | Pure-quad 2->1 by exiting 1 loop sideways (4-P1) | [T14](https://igl.ethz.ch/projects/patch-quad/), [TG-rf](https://topologyguides.com/redirecting-edge-flows) |
| `RED_2_TO_1_MIXED_TRI` | `edge_count_reducer` | `[1,1,2,1]` -> 3Q+1T | 2v3, 3v5 | Odd sum=5 forces 1 tri; flat/hidden only | [TG-lr](https://topologyguides.com/loop-reduction), [CGC](https://cgcookie.com/posts/guide-to-clean-topology) |
| `RED_4_TO_1_MIXED_PENT` | `edge_count_reducer` | `[1,1,4,1]` -> 3Q+1P | 3v3, 2v5 | Odd sum=7 forces 1 pentagon; planar only | [TG-lr](https://topologyguides.com/loop-reduction), [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst) |
| `TURN_90_REDIRECT_PAIR` | `corner_turn` | `[3,2,2,3]` -> 6/6 | 1v3, 1v5 | Interior 90-deg flow redirect via diagonal `3-5` | [TG-rf](https://topologyguides.com/redirecting-edge-flows), [P11](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf) |
| `TURN_CURVED_CORNER_3POLE` | `corner_turn` | `[3,2,2,3]` -> 8/8 | 1v3, 1v5 | 3-corner merge routes holding loops around fillet | [TG-cc](https://topologyguides.com/creating-curved-corner-edge-flows) |
| `CORNER_SUBD_CROSSING_LOOPS` | `corner_turn` | L `[3,2,2,2,3]` -> 8/8 | 1v5 | Crisp L-corner with crossing support loops (Type 4) | [TG-ct](https://topologyguides.com/sub-d-corner-types), [TG-eb](https://topologyguides.com/types-of-edge-bevels) |
| `CORNER_SUBD_MITER_DIAGONAL` | `corner_turn` | L `[2,1,4,1,2]` -> 4/4 | 1v5 | Miter L-corner decoupling inner/outer sharpness | [TG-ct](https://topologyguides.com/sub-d-corner-types) |
| `POLE_N_CONVEX_CORNER` | `pole_placement` | 3D `[2,2,2]` -> 3/3 | 1v3 | Convex cube corner (+pi/2 curvature; 8 on sphere) | [TG-ep](https://topologyguides.com/manipulating-edge-poles), [OSD-s](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/subdivision_surfaces.rst) |
| `POLE_E_CONCAVE_EXTRUDE` | `pole_placement` | `[3,3,3,3]` -> 13/13 | 4v3, 4v5 | Quad inset/extrude creates 4 base `v5` + 4 top `v3` | [TG-ep](https://topologyguides.com/manipulating-edge-poles), [BL-in](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/face/inset_faces.html) |
| `POLE_HIGH_VALENCE_SPLIT` | `pole_placement` | hex `[2]*6` -> 7/7 | 2v5 | Peng Fig. 5b edge-split decomposes `v6 -> 2*v5` | [P11](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf), [TG-ep](https://topologyguides.com/manipulating-edge-poles) |
| `POLE_SLIDE_LOOP_SHIFT` | `pole_placement` | tri `[3,3,2]` -> 5/5 | 1v3 | Sliding 1 pole trades `+1/-1` boundary loops | [TG-ep](https://topologyguides.com/manipulating-edge-poles), [P11](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf) |
| `POLE_CURVATURE_ISOLATION` | `pole_placement` | *non-combinatorial* | policy | Keep poles off glossy fillets/hinges; check MatCaps | [TG-ep](https://topologyguides.com/manipulating-edge-poles), [TG-ar](https://topologyguides.com/artifacts), [PC-t](https://web.archive.org/web/20250119233835/http://wiki.polycount.com/wiki/Topology) |
| `FILL_DIGON_2_SIDED` | `ngon_fill` | digon `[3,3]` -> 4/4 | 2v3 | 2-sided lens/eyelid fill without `v2` doublets | [T14](https://igl.ethz.ch/projects/patch-quad/), [P11](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf) |
| `FILL_TRI_3QUAD` | `ngon_fill` | tri `[2,2,2]` -> 3/3 | 1v3 | Canonical 3-quad triangle fill (1 center `v3`) | [T14](https://igl.ethz.ch/projects/patch-quad/), [RF-p](https://docs.retopoflow.com/v4/patches.html) |
| `FILL_PENT_5QUAD` | `ngon_fill` | pent `[2]*5` -> 5/5 | 1v5 | Canonical 5-quad pentagon fill (1 center `v5`) | [T14](https://igl.ethz.ch/projects/patch-quad/), [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst) |
| `FILL_HEX_MINIMAL` | `ngon_fill` | hex `[1]*6` -> 2/2 | 2v5 | Minimal 2-quad hexagon / 6-gon cap (no `v6`) | [T14](https://igl.ethz.ch/projects/patch-quad/), [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst) |
| `FILL_CYL_CAP_GRID` | `ngon_fill` | disk `[8]` -> 4/4 | 4v3 | Direct `m x n` grid fill on `2(m+n)`-gon rim | [TG-ccap](https://topologyguides.com/types-of-cylinder-caps), [BL-gf](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/face/grid_fill.html) |
| `FILL_CYL_CAP_INSET_GRID` | `ngon_fill` | disk `[8]` -> 12/12 | 4v3 | Best Sub-D cap: 1 inset ring moves `4v3` off rim | [TG-ccap](https://topologyguides.com/types-of-cylinder-caps), [BL-in](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/face/inset_faces.html) |
| `FILL_CYL_CAP_POLAR_WARNING` | `ngon_fill` | disk `[8]` -> 8Q+8T | 1v8 | Polar fan / N-gon cap: planar static only; `vN` pinches | [TG-ccap](https://topologyguides.com/types-of-cylinder-caps), [BL-pk](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/face/poke_faces.html) |
| `FILL_DOME_QUADSPHERE` | `ngon_fill` | 3D dome `[8]` -> 12/12 | 4v3 | Quad-sphere-topology hemisphere (stored embedding hand-placed, not the literal cube projection); no apex star | [TG-rcap](https://topologyguides.com/rounded-cylinder-caps), [PC-sp](https://web.archive.org/web/20250212030743/http://wiki.polycount.com/wiki/SphereTopology) |
| `FILL_HOLE_FLAT_GRID` | `ngon_fill` | `[4]*4`+`O8` -> 20/20 | 4v5 | Circular 8-gon hole in grid + concentric holding ring | [TG-hf](https://topologyguides.com/adding-holes-to-a-flat-surface), [BL-lt](https://docs.blender.org/manual/en/4.1/addons/mesh/looptools.html) |
| `FILL_HOLE_CURVED_SURFACE` | `ngon_fill` | *non-combinatorial* | 4v5+ | Shrinkwrap-project loop + match host vert counts | [TG-hc](https://topologyguides.com/circular-holes-curved-surfaces), [TG-cs](https://topologyguides.com/cutting-custom-shapes) |
| `FILL_T_JOINT_PIPE` | `ngon_fill` | 3D `[8,8,8]` -> 36/36 | 4v5 | Equal T-pipe / 3-way branch ($\chi=-1 \Rightarrow 4\text{v}5$) | [TG-tj](https://topologyguides.com/modeling-a-t-joint-pipe), [BL-br](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/edge/bridge_edge_loops.html) |
| `TERM_INSET_PANEL_CONTAINMENT` | `loop_redirect_terminate` | `[3,3,3,3]` -> 17/17 | 4v3, 4v5 | Double inset keeps groove lip `v4` with zero leak | [TG-sp](https://topologyguides.com/square-panel-lines), [TG-gr](https://topologyguides.com/modeling-grip-ridges), [TG-cl](https://topologyguides.com/classic-shape) |
| `TERM_BEVEL_WIDTH_TRANSITION` | `loop_redirect_terminate` | `[2,3,4,3]` -> 9/9 | 1v3, 1v5 | Kite taper blending sharp crease into wide bevel | [TG-bw](https://topologyguides.com/bevel-width-transitions), [BL-bv](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/edge/bevel.html) |
| `TERM_PARTIAL_CHAMFER_END` | `loop_redirect_terminate` | `[2,5,2,5]` -> 14/14 | 2v3, 2v5 | Dual-end kite quad caps for bounded edge chamfer | [TG-ch](https://topologyguides.com/creating-chamfered-cuts), [TG-as](https://topologyguides.com/another-short-tutorial), [HD-pb](https://www.sidefx.com/docs/houdini/nodes/sop/polybevel.html) |
| `TERM_ATOMIC_EDGE_ROTATE_DOUBLET` | `loop_redirect_terminate` | hex `[1]*6` -> 2/2 | 2v5 | Local CW/CCW edge-rotate + `v2` doublet dissolve (stored pattern: the edge-rotate only) | [TR10](https://vcgdata.isti.cnr.it/Publications/2010/TPCPP10/Tarini%20Pietroni%20Cignoni%20Panozzo%20Puppo%20-%20Practical%20Quad%20Semplification%20-%20EG%202010.pdf), [P11](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf), [BL-re](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/edge/rotate_edge.html) |
| `SUPP_TIGHT_HOLDING_LOOPS` | `support_holding_loops` | 3D `[4,2,4,2]` -> 8/8 | 0 | 3-edge crease ($\pm\epsilon$ flanking loops, all `v4`) | [TG-eb](https://topologyguides.com/types-of-edge-bevels), [BL-lc](https://docs.blender.org/manual/en/latest/modeling/meshes/tools/loop.html) |
| `SUPP_CHAMFER_VS_ROUND_BEVEL` | `support_holding_loops` | 3D `[7,2,7,2]` -> 14/14 | 0 | Double-bracketed flat chamfer vs. even round fillet | [TG-eb](https://topologyguides.com/types-of-edge-bevels), [TG-ccir](https://topologyguides.com/creating-chamfered-circle), [HD-pb](https://www.sidefx.com/docs/houdini/nodes/sop/polybevel.html) |
| `SUPP_SEMISHARP_CREASES` | `support_holding_loops` | *non-combinatorial* | attr | OpenSubdiv sharpness $s\in[0,10]$ (above 5 rarely needed) vs. exportable loops | [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst), [TG-ar](https://topologyguides.com/artifacts), [PC-sd](https://web.archive.org/web/20250109044344/http://wiki.polycount.com/wiki/Subdivision_Surface_Modeling) |
| `SUPP_CURVATURE_DEFER_DECAL` | `support_holding_loops` | *non-combinatorial* | workflow | Apply 1-2x Sub-D before sharp cuts, or normal-transfer decal | [TG-ar](https://topologyguides.com/artifacts), [TG-dc](https://topologyguides.com/decals) |
| `JOINT_BENDY_STRAW_3LOOP` | `joint_deformation_loops` | 3D `[8,8]` -> 32/32 | 0 | 3 tight parallel loops at limb hinge for clean bend | [PC-lb](https://web.archive.org/web/20230929204406/http://wiki.polycount.com/wiki/Limb_Topology), [PC-sh](https://web.archive.org/web/20250216093629/http://wiki.polycount.com/wiki/ShoulderTopology) |
| `JOINT_OUTSET_KNUCKLE_LOOP` | `joint_deformation_loops` | `[4,3,4,3]` -> 18/18 | 4v3, 4v5 | Extensor outset ring adds stretch without inner crunch | [TG-hd](https://topologyguides.com/human-hand), [TG-an](https://topologyguides.com/modeling-for-animation) |
| `JOINT_ORBITAL_CONCENTRIC_LOOPS` | `joint_deformation_loops` | `[4]*4`+`O8` -> 28/28 | 4v5 | 2+ concentric rings around eyes/mouth/limb sockets | [TG-an](https://topologyguides.com/modeling-for-animation), [PC-fc](https://web.archive.org/web/20241203210026/http://wiki.polycount.com/wiki/FaceTopology) |
| `JOINT_AXIS_ALIGNMENT` | `joint_deformation_loops` | *non-combinatorial* | kinematic | Align loops to bend axes/muscles to avoid tri ribbing | [TG-an](https://topologyguides.com/modeling-for-animation), [TG-ft](https://topologyguides.com/human-foot) |
| `DENS_STAGGERED_HALF_CASCADE` | `density_transition` | `[4,1,8,1]` -> 6/6 | 2v3, 2v5 | Tiled `4->2` kites halve density (`4m->2m`, `m` pairs) | [OSD-m](https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst), [TG-hd](https://topologyguides.com/human-hand) |
| `DENS_UNSUBDIVIDE_45_ROTATE` | `density_transition` | 3D `[8,8]` -> 12/12 | 0 int* | 1x Un-Subdivide rotates flow 45 deg; +Poke = knurling | [TG-sq](https://topologyguides.com/spiral-quads-and), [BL-dc](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/decimate.html) |
| `DENS_RADIAL_MULT4_BUDGET` | `density_transition` | *non-combinatorial* | budget | Use `4k` spans (8 digit, 16/24 wrist) for parity/symmetry | [TG-hd](https://topologyguides.com/human-hand), [TG-ft](https://topologyguides.com/human-foot), [TG-6t](https://topologyguides.com/6-tips-for-subdivision-modeling) |
| `DENS_KEEP_QUADS_SQUARE_SPARSE` | `density_transition` | *non-combinatorial* | metric | Keep cages sparse and homeometric ($|e|\approx\mu$) | [TG-6t](https://topologyguides.com/6-tips-for-subdivision-modeling), [TR10](https://vcgdata.isti.cnr.it/Publications/2010/TPCPP10/Tarini%20Pietroni%20Cignoni%20Panozzo%20Puppo%20-%20Practical%20Quad%20Semplification%20-%20EG%202010.pdf) |

*\*`DENS_UNSUBDIVIDE_45_ROTATE` has zero interior poles; its sawtooth top/bottom boundaries alternate `deg=2` and `deg=4`.*

---

## 3. Core Visual Primitives (ASCII Reference)

```text
3-to-1 U-turn (2v3,2v5)    4-to-2 Kite (1v3,1v5)      90-deg L-Turn (1v3,1v5)    Inset-Grid Cap (4v3 in)
+---+---+---+              +---+---+---+---+          +-----+---+                .---+---.
|   |   |   |              |    \  v3 /    |          |     |   |              / v3--+--v3 \
|   +---+   |              |     \   /     |          +----v5---+             +--+---+---+--+
|  /     \  |              |      \ /      |          |  /  |   |              \ v3--+--v3 /
+-----------+              +-------v5------+          +-v3  |   |                '---+---'
                                                      +-----+---+
Flat Grid Hole (4v5)       Triangle (1v3)             Pentagon (1v5)             v6 -> 2*v5 Split
+--+----+----+--+               +                          +                        +---+
|  v5---+---v5  |              / \                       /   \                     /|   |\
|  | /    \ |   |             +   +                     +  |  +                  v5-+---+-v5
+--+(  O   )+---+            / \ / \                   /  v5   \                   \|   |/
|  | \    / |   |           /  v3   \                 +--/   \--+                   +---+
|  v5---+---v5  |          +----+----+                 \---+---/
+--+----+----+--+
```

---

## 4. What Could Not Be Stated as Exact Combinatorial Data

Seven rules (`exact_pattern: null`) are inherently geometric, kinematic, or attribute-level and cannot be reduced to a fixed vertex/face template:
- **Curvature & reflection pole placement** (`POLE_CURVATURE_ISOLATION`): depends on continuous surface curvature, specular highlights, and visibility, not just graph degree.
- **Curved-surface hole projection** (`FILL_HOLE_CURVED_SURFACE`): local connectivity matches `FILL_HOLE_FLAT_GRID`, but required host density and projection axis depend on host radius vs. hole diameter.
- **Semi-sharp edge creases** (`SUPP_SEMISHARP_CREASES`): real-valued OpenSubdiv sharpness weights ($s \in [0, 10]$) attached to edges/vertices without changing connectivity.
- **Deferred curvature contradictions & floating decals** (`SUPP_CURVATURE_DEFER_DECAL`): multi-stage subdivision + shrinkwrap + normal-transfer workflow.
- **Skeletal/muscle axis alignment** (`JOINT_AXIS_ALIGNMENT`): orientation of loops relative to 3D rig hinge axes and skinning weights.
- **Radial multiple-of-4 budgeting** (`DENS_RADIAL_MULT4_BUDGET`) and **homeometric quad sparsity** (`DENS_KEEP_QUADS_SQUARE_SPARSE`): global integer/continuous quality objectives rather than local topological cells.

---

## 5. Published Algorithms Encoding These Laws (Read in Full vs. Abstract Only)

| Algorithm / Tool | Evidence Read | Underlying Laws Encoded | Relevance to `fymesher` |
|---|---|---|---|
| **Takayama et al. 2014** (*Pattern-Based Quadrangulation for N-Sided Patches*, SGP 2014) | **Read in full** ([PDF](https://igl.ethz.ch/projects/patch-quad/pattern-based-quadrangulation.pdf)) | Laws 1, 2, 4, 6 | Exact 17-pattern basis + tiny ILP ($Ax=b$) fills any even $2\le N\le 6$ patch in ~30 ms; clean blueprint for patch filling (note US 9,349,216 patent check in `docs/research/PATENT_TAKAYAMA2013_v01.md` on 2013 stroke-to-layout UI, distinct from pure patch filling). |
| **Peng et al. 2011** (*Connectivity Editing for Quadrilateral Meshes*, SIGGRAPH Asia 2011) | **Read in full** ([PDF](https://pengchihan.co/papers/connectivity/ConnectivityEditingForQuadrilateralMeshes.pdf)) | Laws 2, 3, 4, 5 | Formal proof of Thm 7.1 (single-pole immobility) & Thms 7.2-7.4 (pair movement); atomic quad-collapse + edge-split + edge-flip engine for post-extraction pole cleanup, `v6->2*v5` splits, and `3-5` cancellation. |
| **Tarini et al. 2010** (*Practical Quad Mesh Simplification*, EG 2010) | **Read in full** ([PDF](https://vcgdata.isti.cnr.it/Publications/2010/TPCPP10/Tarini%20Pietroni%20Cignoni%20Panozzo%20Puppo%20-%20Practical%20Quad%20Semplification%20-%20EG%202010.pdf)) | Laws 4, 8 | Strictly local quad coarsening (diagonal/edge collapse, edge/vertex rotate, doublet/singlet cleaning) driven by homeometry energy + tangent smoothing + feature snapping. |
| **Bessmeltsev et al. 2012** (*Design-Driven Quadrangulation of Closed 3D Curves*, SIGGRAPH Asia 2012) | **Abstract + project page only** ([UBC](https://www.cs.ubc.ca/labs/imager/tr/2012/Quadrangulation/); 51 MB PDF not downloaded) | Laws 1, 8 | Segments closed 3D curves into opposing flow-aligned pairs to synthesize artist-intended quad cycle networks directly from curves. |
| **Bommes et al. 2013** (*Quad-Mesh Generation and Processing: A Survey*, CGF 2013) | **Abstract + project page only** ([CNR](http://vcg.isti.cnr.it/publication/2013/BLPPSTZ13a/); HAL hit bot check, skipped) | Laws 2, 8 | Taxonomy of quad-mesh singularity structures, parameterization, feature alignment, and coarsening. |
| **Blender Grid Fill / Bridge / Poke / LoopTools** (+ RetopoFlow Patches) | **Official manuals only** ([Grid Fill](https://docs.blender.org/manual/en/latest/modeling/meshes/editing/face/grid_fill.html), [RF Patches](https://docs.retopoflow.com/v4/patches.html); GPL C++ source not read) | Laws 1, 2, 6 | Blender Grid Fill handles regular $m\times n$ grids on even $2(m+n)$ loops (Span/Offset, 4 boundary `v3`); RetopoFlow Patches exposes Takayama-style multi-solution fills with draggable pole handles. |

---

## 6. Source Coverage Note

All 27 guide posts + Encyclopedia + About of `topologyguides.com` were fetched and read (with all 53 diagrams visually inspected; post `retopologize-3d-scans` is an Instant Meshes scan-retopo pointer rather than a local topology pattern, hence noted here rather than given a rule card). Live `wiki.polycount.com` refused HTTPS and timed out on HTTP on 2026-12-10, so all 8 Polycount Wiki topology pages were read from archived Internet Archive snapshots (2023-2025).
