# Topology rules BY PURPOSE (FYM-TQ6, research + design, v0.1)

Status: research note + design. Nothing here changes the CLI, the router or a default. New code: two pure-python
measurement scripts under `scripts/topo_purpose/` (not in `pytest.ini` testpaths). Rule catalogue it builds on:
[`TOPOLOGY_RULES_v01.md`](TOPOLOGY_RULES_v01.md) (ids reused below). Sources: every external rule below cites a page
that was fetched and read on 2026-12-13 (key table in section 8); a card without such a page is marked
**OWNER-STATED** (the owner's statements of 2026-12-13, `design decisions` FYM-OQ-15) or **UNSOURCED**.

## 0. Design goals and current capabilities

Decision FYM-OQ-15, 2026-12-13: the router must choose methods and parameters according to intended use
(general modelling, animation or low poly), since each purpose has different topology rules. Manual optimisation
under these rules need not be optimal, so automated search may improve on it. At very low budgets, geometry
approximates the shape while textures carry detail. Power-of-two loop counts simplify connections between parts,
and subdivision models can be reduced to their base cages.
Maintainer reference images (local, untracked, `out/topo_refs_owner/`): four spheres at 224 / 192 / 160 / 128
triangles with one silhouette; a 381-triangle hand; foot and torso with loops coloured by role; a limb joint with
extra edges on the outer side of the bend; a 667-triangle character whose 256 px texture carries the detail; a face
with eye / mouth / nasolabial loop regions. Polycount's `File:Topo_shoulder-williamson.png` is a still from
Jonathan Williamson's shoulder topology review video, used only on the wiki's ShoulderTopology page [PC-SHFILE].

**What exists, and what it misses about purpose.** The rule catalogue (`TOPOLOGY_RULES_v01.md`, 45 cards + 8 laws,
`recipes/tree/topology_rules.json`) describes *how* to build local patterns (reducers, caps, poles, holding loops,
joint loops) but never says *for which use* a card applies: a holding loop is mandatory on a subdivision cage and
waste on a low-poly prop. The three scores (TOPOLOGY_SCORE v1.0 / v1.1 / v1.2) mixed all cards into one number for
every model and failed out of sample (10-12 / 34); TQ4 showed the grading set was generator names, not judgements,
and that the error band and generator failures decided 24 of 34 cases before topology was looked at
(`TOPOLOGY_PREFERENCE_DESIGN_v01.md` §1). The pair page of TQ5 (`out/topo_pairs_v01/label.html`) asks one
unconditional A / B question, which the owner's statement makes unanswerable as posed (the answer depends on the
use). The router (`scripts/router/route.py`, `recipes/tree/router_v1.json`) takes `--budget` and
`--want tris|quads` and 9 measured input properties; it has **no purpose input**; its tree note says levels 1-2 of
ROUTER_v03 (source type, deforming-or-static) "are not measurable today". The loader reads no skin weights
(`JOINTS_0` / `WEIGHTS_0` are not read anywhere in `crates/`; `spec_tree.json` lists skin weights as a missing
property), so "deforming" cannot be detected from the input today: it has to be stated by the user.

## 1. Purposes (the targets the tool should take)

| purpose | what it is for | allowed | forbidden / avoided | main sources |
|---|---|---|---|---|
| `static_prop` | general / render use of a static object: games with LODs, offline render, viewer. Quality = error + silhouette + clean shading; topology is secondary | triangles; any valence; poles anywhere they do not shade badly | non-manifold junk, hidden faces in game export, sliver triangles | [PC-TOPO], [BYF1], [BYF2], [UE-AUTOLOD], [UNITY-SMR] |
| `deforming` | skinned / morphed meshes: characters, creatures, faces, anything with joints | mostly quads in deformation zones; well-placed triangles and poles OUTSIDE them (practitioners disagree on how strict) | poles and n-gons inside joint windows / face rings; loops across the bend axis; overlapping cloth shells; > 4 (portable) or > 8 (UE) bone influences | [PC-TOPO], [TG-ANIM], [TG-HAND], [TG-FOOT], [SI-FACE], [RL-FACE], [KILA], [BA-KNEE], [UNITY-SMR], [UE-SKPATH] |
| `low_poly` | hundreds to a few thousand triangles; silhouette first; the modeller interprets the shape, relief goes into the texture / normal map | triangles everywhere; vertices off the true surface (interpretation); detail removed into texture; holes capped | edges with no reason; triangles that buy no silhouette; slivers; needless vertex splits (UV / hard-edge / material boundaries that do not coincide) | [PC-TOPO], [PC-POLY], [BYF2], [GD-LP], [KILA], [MARMO], [PC-VN], OWNER-STATED |
| `subdiv_base` | reduce the model to a base cage for Catmull-Clark subdivision or sculpting | quads; valence 3 and 5 poles on flat / low-curvature areas; rare pentagons at saddles | triangle fans / high-valence poles (>= 6); triangles that break loops; non-manifold; dense cages | [PC-BASE], [OSD-MOD], [OSD-SUB], [TG-6T], [TG-EP], [TG-LR] |
| `hard_surface` | machined / CAD-like objects, either as subdivision cages with support loops or as baked game low poly | support (holding) loops; N-poles at convex and E-poles at concave corners; hard edges on UV seams | creases relied on for export; all edges hard; poles leaking out of panels | [TG-6T], [TG-EP], [PC-SUBD], [MARMO], [ADB-TRI], [ADB-FACET], [OSD-MOD] |
| `lod_far` | the far levels of a LOD chain: only screen error and cost count | anything: decimated or remeshed proxy topology, billboards for foliage | > 1 px screen error at the switch size; vanishing thin parts | [PC-LOD], [UE-AUTOLOD], [GODOT-LOD], [UNITY-MLOD], [SG-RED], [SG-REMESH], [SG-IMP] |

Notes: polycount's Topology page opens with exactly this split: sculpt bases, low-poly game meshes and subdivision
cages "have different needs in terms of topology" [PC-TOPO]. A model can carry two purposes (a deforming low-poly
character = `deforming` + `low_poly`); the router takes a list and the cards of all named purposes apply, the
stricter card wins where two conflict (section 6). `hard_surface` is a shape class more than a use: as cage it
inherits `subdiv_base`, as game asset it inherits `low_poly`.

## 2. Rule cards per purpose

Columns: **id** (catalogue id from `TOPOLOGY_RULES_v01.md` where the rule exists there, otherwise a new id) |
**rule** | **why** (mechanism) | **check** (how a program measures it on a mesh) | **H/P** (hard rule or preference) |
**src** (keys, section 8; O = OWNER-STATED, U = UNSOURCED) | **today** (what in fymesher measures it now).
Abbreviations of "today": `R1..R9` = `scripts/spikes/toposcore/rulecards_tq4.py:check`; `A2:ring|flow|pole` =
`rulecards_a2.py:rule_ring_landmark_loops | rule_feature_curve_flow | rule_pole_placement_curvature`; `SUBD` =
`subdivision_proxy.py:evaluate_subdivision_proxy`; `BS:x` = field `x` of `fymesher bench-score`
(`crates/fymesher-core/src/metrics.rs`); `INFO` = `fymesher info`; `LOOPS` =
`loops_and_patches_v12.py:decompose_quad_edge_loops`; `TUBE` = `toposcore_v12.py:_detect_tube_stations_v12` +
`score.py:_loop_matches_tube_station`; `GB` = `mesh_io.py:compute_euler_pole_budget`; `M1`/`M2`/`LC` =
`scripts/topo_purpose/silhouette_budget.py` (IoU / `silhouette_free_collapses`) / `loop_counts.py` (this lane);
`ATTR` = report of the attribute-preserving decimation (`crates/fymesher-core/src/attrs/decimate.rs`). All spike
code is python under `scripts/spikes/`, not in the CLI.

### 2.0 All purposes

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `G_PURPOSE_FIRST` | decide the use before choosing topology | sculpt base, game low poly and subdivision cage need different topology | none on the mesh: an input of the router (`--purpose`) | H | [PC-TOPO] | NO (router has no purpose) |
| `G_CLEAN_MANIFOLD` | no T-vertices, doubled / flipped faces, gaps, floating vertices | T-vertices give gaps and seams; renderers and bakers assume a clean surface | non-manifold edges, boundary edges vs input, pinch vertices, duplicate faces | H | [PC-TOPO], [PC-GRT] | yes: `INFO`, `BS:pinch_vertices`, `BS:boundary_edges` |
| `G_DENSITY_ON_CURVATURE` | more vertices where the surface curves, fewer where it is flat | flat regions are fill-bound, vertices there are wasted; curvature needs samples | rank correlation between local edge length and 1 / curvature; share of vertices inside planar patches | P | [PC-TOPO], [BYF1] | partial: v1.2 component C10 density fit (spike) |
| `G_FIXED_TRIANGULATION` | the triangulation that was baked is the one shipped | quads / n-gons have no canonical split; another split decodes the normal map wrongly (X-shaped artefacts) | output is triangles, or the quad diagonals are recorded with the output | H (baked assets) | [PC-POLY], [MARMO], [ADB-TRI] | partial: tri output default; quad OBJ records no diagonal |

### 2.1 `static_prop` (7)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `SP_ERROR_FIRST` | primary objective is visible geometric error and silhouette; topology cards only break ties | an engine collapses "the edge with the least amount of visual impact"; nobody edits a static prop's loops | `BS:mean_vis`, `BS:haus_vis`, `BS:sil_iou_min` inside the error band, then topology | H | [UE-AUTOLOD] | yes (`route.py` guards + lowest `mean_vis`) |
| `SP_DELETE_HIDDEN` | faces the viewer never sees are removed in game export | hidden and back faces still cost transform / fill | `BS:hidden_area_share` of output vs input | P | [BYF2], [KILA] | yes |
| `SP_NO_SLIVERS` | no sliver triangles, no very high-valence vertices (8+ triangles) | slivers render slowly and break vertex-cache / strip efficiency; shading artefacts | `BS:sliver_tri_share`, max valence share | P | [BYF2], [PC-GRT] | yes (`BS:sliver_*`; valence via `R2` >= 6) |
| `POLE_CURVATURE_ISOLATION` | poles off glossy curved areas | poles dimple the shading where highlights move | share of irregular vertices in the top-quartile curvature zone | P | [TG-EP], [PC-TOPO] | yes: `R7`, `A2:pole` |
| `SP_UNIFORM_TEXEL` | texel density roughly uniform: UV area proportional to surface area | uneven density gives artefacts and texture-cache misses | coefficient of variation of (UV area / 3D area) per face | P | [BYF2] | NO (UVs carried by `--attributes`, no metric) |
| `SP_STATIC_NOT_SKINNED` | a mesh without bind pose, skin weights or blend shapes is a plain static mesh | skinned rendering adds per-frame deformation cost a static object does not need | input glTF has `skin` / `JOINTS_0`: then not static | H | [UNITY-SMR] | NO (skins not read) |
| `SP_NANITE_KEEP_DENSE` | for an opaque / masked static prop rendered with Nanite, keep the dense geometry; no LOD chain, no normal-map bake | Nanite scales triangles with screen resolution itself | router rule: purpose `static_prop` + platform `nanite` -> do not decimate | P | [UE-NANITE] | NO |

### 2.2 `deforming` (14)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `JOINT_BENDY_STRAW_3LOOP` | at mid / high resolution, at least 3 closed loops across every hinge joint (elbow, knee, finger) | a bend needs vertices to compress on the inside and stretch on the outside; density rises at knee / ankle | joint windows (skeleton joints, or `TUBE` stations with a kink in the axis) of width ~1 limb radius: count closed loops whose plane normal is within 20 deg of the limb axis; >= 3 | H | [TG-ANIM], [PC-LIMB] | partial: `TUBE` + `LOOPS`; no joint positions |
| `DEF_LOWPOLY_JOINT` | in a LOW-POLY deforming mesh a one-pivot joint gets one loop (often a diagonal cut) at the pivot plus one extra vertex on the extensor side; skin weights (about 90 / 10, 95 / 5) do the rest | the 3-loop card is for mid / high resolution; at a few hundred triangles the weights carry the bend; single-pivot joints hold their form with simple topology | joint window: >= 1 loop, extensor side vertex count > flexor side | P | O (image 04, image 02); [KILA] | NO (no joint windows) |
| `JOINT_OUTSET_KNUCKLE_LOOP` | extra geometry on the OUTER (extensor) side of a joint, not inside the bend | stretch happens outside; loops added inside the bend have to compress | in a joint window, ratio of mean edge length on the extensor half to the flexor half < 1 (needs bend direction from a skeleton or user hint) | P | [TG-HAND], [TG-ANIM]; owner image 04 | NO |
| `JOINT_AXIS_ALIGNMENT` | loops follow the bend axis and the muscles; edges parallel to motion where the skin stretches | faces deformed against the loop flow turn non-planar and shade as ribbing | angle between closed-loop plane normal and `TUBE` axis; for faces: loop direction vs principal curvature | P | [TG-ANIM], [WP-EL], [SI-FACE] | partial: `TUBE`, `A2:flow` |
| `DEF_POLES_OFF_JOINTS` | poles (valence != 4) and loop reductions sit on flat / neutral areas, never in a joint window | poles dimple or bump when the surface bends or subdivides | share of irregular vertices inside deformation zones (joint windows + face rings) | H | [PC-TOPO], [TG-ANIM], [TG-FOOT] | partial: `A2:pole` uses curvature, not deformation zones |
| `JOINT_ORBITAL_CONCENTRIC_LOOPS` | concentric closed loops all the way around eyes and mouth | they follow orbicularis oculi / oris, the muscles that open and close them | >= 2 closed loops encircling each eye / mouth landmark | H | [SI-FACE], [WP-EL], [PC-FACE]; owner image 07 | yes (spike): `A2:ring` |
| `DEF_NASOLABIAL_LOOP` | a loop runs from the nose wings round the mouth corners; lip vertices evenly spread | the fold creases there; uneven lips make the mouth corners intersect | a loop passing within r of both alar and both mouth-corner landmarks | P | [RL-FACE], [SI-FACE] | NO (no nose / mouth-corner landmarks) |
| `DEF_DENSITY_AT_BENDS` | higher resolution at eyelids, lips, mouth corners, folds and joints; lighter elsewhere via loop reductions | creasing needs vertices; budget stays low elsewhere | median edge length inside deformation zones / outside < 1 | P | [TG-ANIM], [SI-FACE] | NO (no zones) |
| `DEF_QUADS_IN_ZONES` | quad-dominant in deforming regions; triangles allowed where they do not deform (well-placed triangles may beat forced quads) | "triangles and n-sided polygons are bad for deformation"; practitioners accept placed triangles | non-quad share inside zones vs outside | P | [SI-FACE], [PC-POLY], [BA-KNEE] | partial: `R3` (global only) |
| `DEF_EVERY_LOOP_GOES_SOMEWHERE` | a loop added at a joint must continue or terminate (reducer) somewhere outside the joint | loops are conserved; a termination is a pole pair | terminated-loop end points (`LOOPS` `terminated`) located outside zones | P | [BA-KNEE], [TG-FOOT] | partial: `LOOPS`, `R8` |
| `DEF_LIMB_RING_MATCH` | ring (closed-loop) edge counts match where parts join: wrist ~16 to the arm, each finger the same count, ankle 16 or 24, multiples of 4 | parts are built separately and bridged; a mismatch forces triangles or poles at the junction | closed-loop lengths at `TUBE` stations on both sides of a junction equal; length mod 4 | P | [TG-HAND], [TG-FOOT]; O (powers of two) | partial: `LOOPS`, `LC` (section 4) |
| `DEF_SINGLE_SKIN` | a rigged game character is one welded skin; no overlapping cloth shells | overlapping surfaces clip through each other when joints bend | `components == 1` per character, no intersecting shells | H | [KILA] | yes: `INFO` components; intersection test NO |
| `DEF_MAX_INFLUENCES` | at most 4 bone influences per vertex (portable), 8 on UE's fixed path, weights sum to 1 | skinning cost and engine limits (UE caps at 12) | non-zero weights per vertex <= 4 / 8, sum = 1 | H | [UNITY-SMR], [UE-SKPATH], [MAYA-BIND] | NO (no skin weights in or out) |
| `DEF_REDUCE_WITH_WEIGHTS` | a simplifier for skinned / morphed meshes must include weights and blend-shape deltas in its error, or not run | vertices unimportant at rest matter when deformed; Unity / Godot auto-LOD warn about skinned meshes | router guard: input has skin -> only weight-aware arms (none today) | H | [UNITY-MLOD], [UE-SKLOD], [GODOT-LOD] | NO |

### 2.3 `low_poly` (15)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `LP_SILHOUETTE_PER_TRIANGLE` | do not spend triangles that do not add to the silhouette; every edge there for a reason | at low budgets the outline is what reads; interior relief can be painted / baked | **M2**: share of triangles removable by collapses that change no pixel of K view masks at screen size R (section 3) | P (target: low) | [PC-TOPO], [GD-LP] | yes (new): `M2`; `BS:sil_iou_*` |
| `LP_INTERPRET_NOT_REPRESENT` | the modeller interprets the shape: vertices may leave the true surface, small parts and relief fall into the texture | the budget buys the read of the form, not the form; a normal map carries relief but cannot alter the silhouette | silhouette IoU after a best uniform / per-part offset (M1 with scale); relief lost by M2 collapses measured by the bake proxy | P | O; [KILA], [MARMO] | partial: `M1`, `BS:bake_normal_err_deg` |
| `LP_BUDGET_IN_TRIANGLES` | the budget is counted in triangles (2 for a billboard to 40,000+ for a character), set before modelling | GPUs see triangles; modeller "polys" mislead | `tris_out <= budget` | H | [PC-POLY], [KILA] | yes |
| `LP_VERTEX_SPLITS` | the real cost is render vertices: UV seams, hard edges and material changes split vertices; make those boundaries coincide, minimise them | every attribute break is a physical vertex split | render-vertex count / position count; share of split edges where UV, normal and material boundaries coincide | P | [PC-POLY], [BYF2] | NO (data in `--attributes` output, no metric) |
| `LP_ENOUGH_SIDES` | curved silhouettes get enough sides; geometry carries the outline | normal maps "can't alter the silhouette"; too few sides look wavy | `BS:sil_contour_px_max` at the target screen size | H | [MARMO], [KILA] | yes: `BS:sil_contour_px_*` |
| `LP_NO_SLIVERS` | avoid slivers and vertices with 8+ triangles; keep density even | slivers and fans render slowly and shade badly | `BS:sliver_tri_share`, valence >= 8 share | P | [BYF2], [PC-GRT] | yes |
| `LP_DELETE_HIDDEN` | delete faces the player never sees; no large double-sided walls | hidden faces still cost | `BS:hidden_area_share` | P | [BYF2], [KILA] | yes |
| `LP_TRIANGULATE_FOR_BAKE` | choose each quad's diagonal (ridge / valley) on purpose and bake with that triangulation | tools split quads differently and change the shape and the bake | for each quad of a quad output: the diagonal with the lower distance to the input; output triangles | H (baked) | [PC-POLY], [MARMO] | partial: tri output; diagonal choice NO |
| `LP_BEVEL_OR_TEXTURE` | small bevels go into the normal map; parallel faces meeting at a hard corner need a small bevel to bake; bevels below one texel are lost, exaggerate them on distant objects | the baker records only changes of direction; detail under a texel vanishes | hard edges (dihedral > 60 deg) without a chamfer face vs texel size of the target texture | P | [MARMO] | NO |
| `LP_CAP_HOLES` | on tight budgets close holes in the low poly and keep them in the high poly / texture | saves triangles and baker errors | genus / boundary loops of output < input is ALLOWED for this purpose (guard policy, not a measure) | P | [MARMO] | conflict: router guards forbid some topology changes (section 6) |
| `LP_FACE_WEIGHTED_NORMALS` | on bevelled low poly, face-weighted normals: large faces shade flat, thin bevels absorb the transition | avoids the gradient a normal map would have to cancel | normal deviation of large faces from their face normal | P | [PC-VN] | partial: `normals: rederive` knob (attrs) |
| `LP_RING_MATCH_POW2` | loops in powers of two bridge parts: rings at part junctions have equal counts, preferably 4 / 8 / 16 | equal rings bridge without triangles; halving steps (16 -> 8 -> 4) are clean 2-to-1 reductions | closed-loop lengths at junctions equal; length in {4, 8, 16, 32} | P | O; [TG-HAND] (multiples of 4) | partial: `LC` |
| `LP_PRIMITIVE_BY_EFFICIENCY` | pick the primitive topology that gives the same outline with the fewest triangles (geosphere / cube-sphere / hand-reduced sphere over UV sphere) | UV spheres waste triangles in pole fans that change no outline | `M1` IoU per triangle; `M2` free triangles (sphere result, section 3) | P | O (image 01); [PC-SPHERE] (gallery) | yes (new): `M1`, `M2` |
| `LP_ALPHA_CARDS` | thin, fringed or layered parts (cloth tails, straps, hair) become alpha-tested cards / planes; the alpha texture carries the outline | an outline painted in alpha costs 2 triangles instead of dozens | share of output faces that are open single-sided planes with alpha material; not measurable without materials | P | O (image 05: 667 triangles, 256 px diffuse + 256 px alpha); far-LOD analogue [SG-IMP] | NO |
| `LP_OVERLAP_OK_STATIC` | on a static low-poly prop separate intersecting shells are acceptable (no welding needed) | welding intersecting parts costs triangles and buys nothing visible | `components_out > components_in` allowed; self-intersection allowed | P | **U** (the only fetched statement, [KILA], forbids overlap for RIGGED characters) | conflict: guard `components_out <= in` |

### 2.4 `subdiv_base` (11)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `SB_ALL_QUADS` | as close to 100 % quads as possible; an occasional triangle / n-gon only where it does not break the flow | Catmull-Clark's regular case is the quad; triangles and poles pinch when sculpting | non-quad share; n-gon share | H | [PC-BASE], [OSD-MOD], [TG-6T] | yes: `R3`, `R4` |
| `SB_FEW_EXTRAORDINARY` | few extraordinary vertices | irregular regions need special evaluation and may show artefacts | irregular-vertex share; poles above the Gauss-Bonnet minimum | P | [OSD-MOD], [OSD-SUB] | yes: `R1`, `GB` |
| `POLE_HIGH_VALENCE_SPLIT` / `FILL_CYL_CAP_POLAR_WARNING` | no valence >= 6, no triangle-fan caps (use quad grid caps) | a pole surrounded by triangles gives a wavy limit surface; GPU shaders cap valence | valence >= 6 share; fan caps | H | [OSD-MOD], [TG-EP] | yes: `R2` |
| `POLE_CURVATURE_ISOLATION` | poles on flat or gently curved, less visible areas | poles that change curvature pinch under subdivision | poles in top-quartile curvature | P | [TG-EP] | yes: `R7`, `A2:pole` |
| `DENS_KEEP_QUADS_SQUARE_SPARSE` | quads square-ish, the cage sparse (a 6-sided cylinder, not 32); delete polygons with no task | subdivision supplies the smoothness; long quads subdivide unevenly | `R5` squareness; `SUBD` deviation per cage face | P | [TG-6T] | yes: `R5`, `SUBD` |
| `RED_4_TO_2_KITE` / `RED_3_TO_1_UTURN` (reducers) | change loop density with valence-5 / 3 pole pairs (3->5 loops with one valence-5 vertex), not with triangles | keeps faces quads across a density change | density changes located at 3-5 pole pairs, not at triangles (pattern detection in meshes: not built) | P | [OSD-MOD], [TG-LR] | partial: `GB`, `R1`; `check_patterns.py` checks the stored patterns only |
| `SB_MANIFOLD_CAGE` | the cage is 2-manifold; an open cage states its boundary interpolation | subdivision rules assume manifold neighbourhoods | non-manifold edges = 0 | H | [OSD-MOD], [OSD-SUB] | yes: `INFO` |
| `SUPP_SEMISHARP_CREASES` | where the target supports them, crease tags (sharpness 0-10, rarely > 5) instead of support loops | cheaper than extra rows of vertices | output carries crease attributes | P | [OSD-MOD], [OSD-SUB] | NO (no crease output) |
| `SB_LIMIT_FIDELITY` | the subdivided limit stays close to the input and does not pinch | subdivision "tends to highlight every deficiency" | `SUBD` mean / p95 deviation, pinch count after 1 Catmull-Clark step | H | [PC-TOPO], [OSD-SUB] | yes: `SUBD` |
| `SB_UV_EARLY` | UV the base mesh before sculpting | much easier than later | output has UVs | P | [PC-BASE] | partial (`--attributes` carries input UVs) |
| `SB_BASE_MESH_FLOOR` | the coarsest acceptable mesh is a base mesh: the smallest cage whose 2-step limit keeps the silhouette | the base cage sets the lower bound on simplification | smallest budget where `SUBD` deviation and silhouette after 2 steps pass | P | O; [PC-BASE] | partial: `SUBD` (1 step) |

### 2.5 `hard_surface` (9)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `SUPP_TIGHT_HOLDING_LOOPS` | real support loops at every crease of an exported / baked model (creases often do not export) | holding loops confine the bevel width under subdivision | for each crease edge (dihedral > 35 deg) a parallel loop within epsilon on both sides | H (cage) | [TG-6T], [PC-SUBD] | partial: `fymesher features` + `LOOPS`; no direct check |
| `POLE_N_CONVEX_CORNER` / `POLE_E_CONCAVE_EXTRUDE` | valence-3 poles at convex corners, valence-5 at concave corners | that is how a quad surface turns a corner | at corners where 3 feature curves meet: valence 3 if convex, 5 if concave | P | [TG-EP] | partial: features + valence; NO direct |
| `HS_FEATURE_FLOW` | edges run along feature curves (sharp edges are edges of the mesh) | a feature crossed diagonally is lost or shades as a zig-zag | share of feature-curve length covered by mesh edges | H | [TG-6T] (blocking + support) | yes: `A2:flow` |
| `HS_HARD_EDGE_IS_UV_SEAM` | every hard edge (normal split) is also a UV-island border | otherwise faces bake onto the hard edge: seam artefacts | normal-split edges that are not UV seams = 0 | H (baked) | [MARMO] | NO metric (data in `ATTR` output) |
| `HS_HARD_AT_90` | hard edges at about 90 deg corners on UV seams | removes the gradient the normal map would have to cancel; helps mips and LODs | dihedral > 70 deg edges that are normal splits | P | [MARMO] | partial: `normals: rederive` (30 deg) |
| `HS_NOT_ALL_HARD` | do not make every edge hard | the bake ignores neighbours: seams and unreliable normal data | hard-edge share below a cap | P | [ADB-FACET] | NO |
| `TERM_INSET_PANEL_CONTAINMENT` | panel lines / grooves contained by inset loops so poles do not leak | the groove's lip stays valence 4 | poles within 1 ring of a groove region | P | catalogue (topologyguides) | NO |
| `HS_FLAT_NO_INTERIOR` | planar regions carry no interior vertices (beyond what holding loops need) | flat regions are fill-bound; vertices there are wasted | interior vertices of planar feature-bounded patches; `M2` on planar patches | P | [BYF1] | partial (new): `M2` |
| `SUPP_SEMISHARP_CREASES` (sets) | group crease edges into named sets that share one sharpness | consistent fillets, debuggable | crease sets in output | P | [OSD-MOD] | NO |

### 2.6 `lod_far` (9)

| id | rule | why | check | H/P | src | today |
|---|---|---|---|---|---|---|
| `LF_HALF_PER_STEP` | each LOD about 50 % of the previous (UE presets: 4 LODs at 50 %, 6 for hero; manual example 75 / 25 / 12 %) | swapped in when detail is no longer visible | triangle ratio per step | P | [PC-LOD], [UE-AUTOLOD], [UNITY-MLOD] | yes: `scripts/lod/make_lods.py` rule file |
| `LF_SCREEN_ERROR_1PX` | target <= 1 px screen error at the switch size, switch by projected size | 1 px is tuned to be perceptually lossless | `BS:sil_contour_px_max` (512 px frame) scaled to the switch screen size | H | [GODOT-LOD], [SG-REMESH], [SG-RED] | partial: `BS:sil_contour_px_*` |
| `LF_SWITCH_FROM_ERROR` | compute switch distances from the measured error | the collapse error tells when the LOD is invisible | per-LOD screen size from `BS` error | P | [UE-AUTOLOD] | partial (LOD rule file) |
| `LF_REMESH_PROXY` | the farthest LOD is a remeshed proxy (new topology), not the decimated original | drops interiors, fills sub-pixel gaps, accepts broken input | router choice: voxel / proxy family at very small `budget_ratio` | P | [SG-REMESH] | yes: `voxel` family arms |
| `LF_CUT_MATERIALS` | far LODs reduce materials / submeshes too | draw calls, not only triangles | material count per LOD non-increasing | P | [UNITY-LOD] | NO (materials passed through) |
| `LF_THIN_PARTS` | thin, disconnected or foliage parts: cap LOD depth, billboards, or hand LOD | auto simplification deletes them | `BS:component_coverage` guard | H | [UNITY-MLODT], [SG-IMP] | yes (guard; multipart family) |
| `LF_NORMALS` | recompute or carry normals on simplified LODs | lighting otherwise stops matching the geometry | `BS:normal_dev_vis_deg` | H | [UNITY-MLODT] | yes (+ `normals: rederive` knob) |
| `LF_TOPOLOGY_FREE` | LOD2+ are usually auto-decimated: quad / loop / pole cards do not apply | an algorithm decides; nobody edits far LODs | weight 0 for all topology cards | P | [PC-LOD] | n/a (current default behaviour) |
| `LF_SKINNED_BONES` | on far LODs of skinned meshes lower the bone-influence limit and drop minor bones | performance and memory | influences per vertex per LOD | P | [UE-SKPATH], [UE-SKLOD] | NO |

**Card counts.** 69 cards: all-purpose 4, static_prop 7, deforming 14, low_poly 15, subdiv_base 11, hard_surface
9, lod_far 9. Sourced (a fetched page states the rule): 66, of which 5 are also owner statements
(`DEF_LOWPOLY_JOINT`, `DEF_LIMB_RING_MATCH`, `LP_INTERPRET_NOT_REPRESENT`, `LP_RING_MATCH_POW2`, `SB_BASE_MESH_FLOOR`)
and 1 rests on the catalogue's earlier-fetched topologyguides pages (`TERM_INSET_PANEL_CONTAINMENT`);
OWNER-STATED only (no fetched page states it; the owner's images show it): 2 (`LP_PRIMITIVE_BY_EFFICIENCY`,
`LP_ALPHA_CARDS`); UNSOURCED: 1 (`LP_OVERLAP_OK_STATIC`). Checkable today ("today" column, counted by script):
yes 25, partial 21, NO 20, n/a 1, and 2 rows (`LP_CAP_HOLES`, `LP_OVERLAP_OK_STATIC`) that are guard POLICIES in
conflict with the current router guards. The owner's images map to cards: 01 spheres -> `LP_PRIMITIVE_BY_EFFICIENCY`;
02 hand (381 triangles, triangles used freely, simple knuckle loops) and 04 joint (one diagonal cut, extra vertex
outside, weights 95 / 5 and 90 / 10) -> `DEF_LOWPOLY_JOINT`, `JOINT_OUTSET_KNUCKLE_LOOP`; 03 foot (ankle rings,
reductions as triangles on the flat top of the foot) -> `DEF_LIMB_RING_MATCH`, `DEF_POLES_OFF_JOINTS`; 05 character
(667 triangles, 256 px diffuse + alpha) -> `LP_INTERPRET_NOT_REPRESENT`, `LP_ALPHA_CARDS`; 06 torso and 07 face
(loops coloured by role: eye / mouth rings, nasolabial band, forehead band) -> `JOINT_ORBITAL_CONCENTRIC_LOOPS`,
`DEF_NASOLABIAL_LOOP`, `JOINT_AXIS_ALIGNMENT`.

## 3. Low poly: measuring shape approximation and detail transferred to textures

Three candidate measures (code in `scripts/topo_purpose/silhouette_budget.py`):

- **M1: silhouette IoU per triangle.** Orthographic masks from K view directions, IoU against a fine reference.
  Meshes with the same outline are compared by triangle count. A variant searches for the best uniform scale, so
  vertices may sit off the true surface ("interpretation"). It is cheap and needs no texture. It says nothing about
  relief inside the outline.
- **M2: triangles that buy no silhouette.** Greedy half-edge collapses (link condition, no face flip) that change
  **zero pixels** of every one of K masks at resolution R, where R is the object's size on screen. Result: the
  share of triangles that can be removed this way, i.e. budget spent on relief inside the outline. The measure
  depends on screen size on purpose, because low poly is judged at its screen size. Limits: it is a greedy order
  (a lower bound for that order, not the maximum removable set), and the view count matters. With 26 lattice
  directions (13 distinct masks) the UV sphere's pole fans slip through; with 128 Fibonacci directions every
  sphere has 0 free triangles. **Use 128 directions.** M2 also ignores shading; M3 prices that.
- **M3: the price of the relief that moves into the texture.** Score the M2-reduced mesh with the CLI against the
  input and compare with the unreduced output: `BS:mean_vis`, `BS:normal_dev_vis_deg` and the bake proxy
  `BS:bake_normal_err_deg`. These show how much shading the removed triangles carried, which a normal map would
  then have to carry. The full test is our PBR bake (`scripts/bake`, lit PSNR); it was not run here.

**Sphere example** (`spheres --free`, rc=0). Vertices are on the unit sphere. Reference: icosphere L4. Resolution
512 px, 26 lattice directions (13 masks). The 160-triangle "optimised" sphere is **my reconstruction** of the idea
(16 segments, 16 -> 8 reductions toward the poles, 8-triangle pole fans). It is not the owner's mesh.

| sphere | tris | IoU mean | IoU min | IoU at best scale (scale) | (1 - IoU) x tris | M2 free, 26 dirs / 128 dirs (R 256) |
|---|---:|---:|---:|---:|---:|---:|
| UV sphere 16 x 8 | 224 | 0.971 | 0.967 | 0.988 (1.015) | 6.50 | 32 / 0 |
| subdivided cube 4 x 4 | 192 | 0.968 | 0.964 | 0.983 (1.015) | **6.13** | 0 / 0 |
| hand-style reduced (reconstruction) | 160 | 0.959 | 0.910 | 0.979 (1.020) | 6.55 | 0 / 0 |
| octahedral geosphere | 128 | 0.951 | 0.936 | 0.976 (1.025) | 6.29 | 0 / 0 |

**Does the ranking match the picture? Partly.** All four outlines lie within 2 % IoU of each other (0.951 to
0.971), so the picture's claim of the same silhouette at fewer triangles holds at a normal screen size. Per
triangle, the subdivided cube and the geosphere are the most efficient, and the UV sphere is the least efficient.
The UV sphere's pole-fan triangles change no outline pixel in 13 of 13 lattice views; they buy outline only near
the pole direction. **Interpretation measurably pays:** pushing the vertices out by 2.5 % lifts the 128-triangle
geosphere to 0.976, above the 224-triangle UV sphere left on the surface (0.971). My reduced sphere does NOT beat
the cube per triangle: its 8-segment polar cap shows from oblique views (IoU min 0.910). Whether the owner's
160-triangle mesh does is open, because that mesh is not available.

**Our stored 4 % outputs** (`out/attrs_v09/cells/<model>_4_slide_carry/out.glb`; default `seam_mode: slide`,
carried normals; public models). M2 settings: R = 256, 128 directions; also shown with 26 directions. The CLI
scores are from `fymesher-699c6b2 bench-score <in> <out>` (32 views, 512 px). The "after M2" columns score the
reduced mesh against the input (M3).

| model | tris | CLI sil IoU min | M2 free, 26 dirs | **M2 free, 128 dirs** | sil IoU min after M2 | mean_vis before -> after | normal dev (deg) before -> after | bake normal err (deg) before -> after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| arena-spar3d-fox | 1328 | 0.900 | 784 (0.59) | **586 (0.44)** | 0.900 | 0.00447 -> 0.00455 | 17.2 -> 17.3 | 2.02 -> 2.15 |
| khr-boombox | 343 | 0.487 | 64 (0.19) | **20 (0.06)** | 0.487 | 0.0465 -> 0.0468 | 53.8 -> 53.8 | 2.34 -> 2.33 |
| khr-chair-damask | 1010 | 0.826 | 528 (0.52) | **284 (0.28)** | 0.826 | 0.01081 -> 0.01081 | 24.4 -> 24.5 | 4.12 -> 4.02 |
| khr-lantern | 1102 | 0.935 | 689 (0.63) | **534 (0.48)** | 0.935 | 0.00099 -> 0.00106 | 3.8 -> 4.4 | 0.77 -> 0.86 |
| khr-traffic-cone | 687 | 0.995 | 556 (0.81) | **462 (0.67)** | 0.988 | 0.00002 -> 0.00011 | 0.5 -> 4.7 | 0.26 -> 0.45 |
| obja-diane (Louvre) | 1241 | 0.943 | 539 (0.43) | **342 (0.28)** | 0.943 | 0.00319 -> 0.00355 | 26.4 -> 29.1 | 6.55 -> 7.44 |

**Answer: at a 256 px screen size, 6 % to 67 % of the triangles in our 4 % outputs buy no silhouette (median
0.36 of 6 cells; 0.43 to 0.81 with only 26 directions).** Removing them leaves the CLI's 512 px silhouettes
unchanged on 5 of 6 cells; the traffic cone's IoU min drops from 0.995 to 0.988. Geometric error rises by 0 % to
+11 % on five cells. The cone's is about 5x, but stays tiny in absolute terms (0.00011). The price is shading:
normal deviation on the cone goes from 0.5 to 4.7 deg, and on diane from 26.4 to 29.1 deg. That is relief a
normal map would now have to carry.

The boombox is the outlier: its 4 % output is already broken (CLI sil IoU 0.64), so almost all of its triangles sit
on the outline that is left. In short, QEM at 4 % spends a third or more of the budget on interior relief. That
budget is what the re-spend experiment (section 5) moves to the outline.

Limits: this is one recipe family (attribute-preserving QEM) on 6 cells and one screen size. M2's greedy order
gives a lower bound. "Buys no silhouette" is not "useless": the shading price above is part of the result.

## 4. Powers of two and part bridging

**The rule, precisely.** Where two separately built parts are joined (finger to hand, wrist to forearm, limb to
torso, pipe to pipe, cylinder to cap), the closed edge loops on the two sides of the seam have the same number of
edges N, so the seam is bridged by one ring of quads with no triangle and no pole (catalogue `FILL_T_JOINT_PIPE`,
`FILL_CYL_CAP_*`). Practitioners choose N as a multiple of 4: "Sticking to multiple of 4 for loops is also general
good practice", with about 16 loops round the wrist so the hand fits the arm, the same count on every finger
[TG-HAND], and 16 or 24 at the top of the ankle so the foot fits a full character [TG-FOOT] (catalogue
`DENS_RADIAL_MULT4_BUDGET`). **Powers of two** (4 / 8 / 16 / 32) is the owner's statement; no fetched page says
"powers of two" (24 in [TG-FOOT] is a multiple of 4, not a power of two), and the cylinder side counts 6 / 8 / 12 / 16
for low-poly props were not found on a readable page (the polycount forum thread on barrel sides refused the fetch).
A subdivision cage may use 6 sides [TG-6T]: N mod 4 is a preference, equal N across a seam is the hard part.

**Why these numbers (mechanism, from the catalogue's laws).** (1) Parity: a pure-quad patch needs an even boundary
(Law 1), so an odd ring forces a triangle or pentagon at the cap or the next reduction. (2) Symmetry: N = 4k puts
vertices on both mirror planes of a limb (front / back, left / right), so mirrored modelling and symmetric caps
work, and an N-gon cap is filled by a square grid (`FILL_CYL_CAP_GRID`: N = 2(m + n), square when m = n, i.e.
N = 4m). (3) Halving: a 2-to-1 reduction row (`RED_4_TO_2_KITE`, tiled as `DENS_STAGGERED_HALF_CASCADE`: 4m -> 2m with
m pole pairs) maps 16 -> 8 -> 4 with quads only; a power of two can be halved repeatedly down to a single quad cap
(4), so two parts whose rings are both powers of two can always be connected through halving cascades.
Reducers 3-to-1 (`RED_3_TO_1_UTURN`,
`RED_3_TO_1_ASYM`) change a ring by 2 and keep parity; `RED_2_TO_1_MIXED_TRI` / `RED_4_TO_1_MIXED_PENT` (odd sums)
force a non-quad and are for flat, hidden spots only.

**How to check it on our quad outputs (the repo already has the parts; do not design twice).** Ring detection
exists: `loops_and_patches_v12.decompose_quad_edge_loops` traces every straight-through edge loop and reports closed
loops with `n_edges` and a spiral severity; `toposcore_v12._detect_tube_stations_v12` finds limb / tube
cross-sections on the INPUT, and `score._loop_matches_tube_station` matches an output loop to a station;
`rulecards_a2.detect_ring_landmarks` and `scripts/spikes/rings/quad_metrics.measure_ring_encirclement` handle
eye / mouth style rings. Missing: (a) pairing stations across a part junction (stations on two branches meeting at
one node of the tube graph), (b) the count rule. Proposed card measures: `ring_match_share` = share of junction
station pairs whose matched loops have equal `n_edges`; `ring_mult4_share` / `ring_pow2_share` over station loops.

**Measured now (`scripts/topo_purpose/loop_counts.py`, all 67 stored quad outputs of the TQ5 pool with quad share
> 0.95, closed interior non-spiral loops; command and exit code in the hand-back).** Rough chance level for even
lengths: about 0.50 for multiple of 4, 0.25 for multiple of 8.

| arm family | meshes | closed loops | even | multiple of 4 | multiple of 8 | power of two |
|---|---:|---:|---:|---:|---:|---:|
| template (stitched library meshes with authored loops) | 7 | 147 | 1.00 | 0.64 | **0.54** | 0.16 |
| rings (K1 / K3 / K4 spike) | 19 | 896 | 1.00 | 0.54 | 0.32 | 0.25 |
| field (QuadriFlow, QF3 flow, quad-dominant) | 41 | 403 | 0.93 | 0.53 | 0.23 | 0.22 |
| all | 67 | 1446 | 0.98 | 0.54 | 0.31 | 0.23 |

Reading: field-based outputs are at chance (their ring counts are whatever the integer solve gives; 7 % of their
closed loops are odd); the template meshes, whose loops were authored, are above chance on multiples of 8 (0.54 vs
0.25) but not on powers of two (0.16). Caveat: the 7 template meshes come from one library built by an earlier lane,
so this is evidence that authored loops carry count discipline, not a sample of artist practice. A purpose-aware quad
arm could enforce N = 4k on tube stations as an integer constraint (the quad route's integer solve already places
singularities; a ring-count constraint per station is a small addition to that solve, not designed here).

## 5. Search: prior art, and three ways to build ours

Prior art (fetched pages; licences as stated on the repository page; "n.v." = not verified). Every learned
generator below SAMPLES the input into a point cloud and writes a new mesh: none edits an existing mesh's topology,
except ARMesh, whose tokens are local refinement steps.

| work | year | optimises | size | rule objective could... | code / licence |
|---|---|---|---|---|---|
| PolyGen [AR-POLYGEN] | 2020 | likelihood of vertex + face sequences | n.s. | filter samples | Apache-2.0 (deepmind-research) |
| MeshGPT [AR-MESHGPT] | 2023 | next-token likelihood of learned triangle tokens; partial completion | n.s. | filter; seed completion with kept regions | non-commercial |
| MeshXL [AR-MESHXL] | 2024 | coordinate-sequence models | 800 tris | filter / fine-tune | MIT |
| MeshAnything / V2 [AR-MA], [AR-MA2] | 2024 | shape-conditioned "artist mesh" extraction | 800 / 1,600 faces | filter | non-commercial (S-Lab) |
| EdgeRunner [AR-EDGERUNNER] | 2024 | compressed triangle sequences, fixed latent | 4,000 faces | filter | no code found |
| BPT [AR-BPT] | 2024 | blocked / patchified tokens | > 8k faces | filter; DPO reward | Hunyuan community licence (excludes EU, UK, South Korea) |
| Meshtron [AR-MESHTRON] | 2024 | scale: 64k faces, 1024-level coordinates | 64k | filter | no code found |
| TreeMeshGPT [AR-TREE] | 2025 | tree sequencing from adjacent edges, 2 tokens / triangle | 5,500 / 11,000 | filter / fine-tune | MIT |
| DeepMesh [AR-DEEPMESH] | 2025 | pretrain + DPO on preference pairs (human + 3D metrics) | n.s. | **reward**: rule-scored DPO pairs replace human pairs | Apache-2.0 (DPO code TODO) |
| Nautilus [AR-NAUTILUS] | 2025 | locality-aware tokens | 5,000 | filter | n.v.; full weights withheld |
| iFlame [AR-IFLAME] | 2025 | efficient attention | 4k (training) | filter | MIT |
| Mesh Silksong [AR-SILKSONG] | 2025 | manifold, watertight, consistent normals by tokenisation | n.s. | filter | MIT |
| QuadGPT [AR-QUADGPT] | 2025 | native quad-dominant generation; truncated DPO **rewarding long edge loops** | ~3k faces | the closest precedent for a loop-based rule reward; quad-ratio conditioning scalar | code not released |
| Mesh-RFT [AR-RFT] | 2025 | masked DPO with face-level quality masks | n.s. | per-face rule violations drive the mask | n.v. |
| Mesh-Pro [AR-MESHPRO] | 2026 | online RL (ARPO) + geometric-integrity reward | n.s. | any scalar rule score as reward | n.v. |
| ARMesh [AR-ARMESH] | 2025 | next level-of-detail: learned reverse of simplification, local refinement tokens | n.s. | per-step reward / filter on each refinement | MIT |
| Daniels et al. 2008 [QS-DANIELS] | 2008 | quad simplification by dual-mesh unit operations, extended quadric | any | the rule score as the collapse cost | no code |
| Tarini et al. 2010 [QS-TARINI] | 2010 | local quad ops (diagonal collapse, edge / vertex rotate, doublet / singlet cleaning) + smoothing | any | replace the operation priority by the rule cost | n.v. |
| Bozzo et al. 2010 [QS-BOZZO] | 2010 | Tarini + shape-adaptive density | any | cost / priority | n.v. |
| Peng et al. 2011 (catalogue [P11]) / Q-zip | 2011 / 2021 | move / cancel singularity pairs by compound local ops | any | pole placement as macro moves | n.v. (Q-zip from search snippets only) |
| QuadWild [QS-QUADWILD] | 2021 | feature-line driven patch layout + ILP | any | parameters only | GPL-3.0, needs Gurobi |
| Neural mesh simplification [LS-POTAMIAS] | 2022 | one-pass differentiable simplification | any | differentiable rule loss | unofficial port only |
| FreeMesh-RL [RL-FREEMESH] | 2022 | 2D quad meshing as an MDP (SAC) | 2D | reward | no code |
| Narayanan, Pan, Persson [RL-NPP] | 2023 | PPO over local flips / splits / collapses minimising valence deviation | 2D | **the template** for a rule-reward agent over local ops | no code |
| Low-poly building models [LP-GAO22] | 2022 | carve + edge collapse / flip; Pareto front of count vs visual similarity | any | pick from the Pareto set by rule score | executable only |
| Robust low-poly meshing [LP-CHEN23] | 2023 | offset surface + progressive simplification to a screen-size visual tolerance | any | rule filter per step | proprietary executable |

No paper was found that runs MCTS or a genetic search over edge flips / collapses for surface retopology (two
searches; the closest are the PPO agent of [RL-NPP] and the deterministic pair moves of Peng / Q-zip).

**Three ways to build our search.**

| | (a) local-operator search from our output | (b) autoregressive generator + rule rejection | (c) recipe-parameter search (today) |
|---|---|---|---|
| what | start from the current best output; moves: half-edge collapse, edge flip (tris), Tarini quad ops, pole-pair moves (Peng / Q-zip), vertex relocation (interpretation: move off the true surface for the silhouette); objective = per-purpose card cost under the error band; greedy priority + small beam, deterministic | sample N meshes from a permissive-licence model (TreeMeshGPT / MeshXL / Silksong, MIT) conditioned on the input points and a budget, score every sample with the purpose's cards, keep the best that passes the band; later rule-scored DPO pairs (DeepMesh recipe) | `route.py`: tree over 34 arms + measured best-of-k, guards, second try |
| cost | python prototype on <= 5k faces: days; Rust later reuses `decimate` / `attrs` collapse machinery | GPU + PyTorch + weights; 800-11k face ceilings; several licences unusable (MeshGPT, MeshAnything, BPT); not deterministic | exists |
| can reach | better use of a fixed budget: silhouette-free triangles re-spent on the outline; poles moved out of joint windows; diagonal choice; ring parity fixes | global artist-like layouts and genuine "interpretation" of shape | only what some arm already produces |
| cannot reach | new global loop layouts (a lone pole cannot move without creating others: catalogue Law 5); concentric face loops that are absent | guaranteed error band; meshes above ~10k faces; standalone tool without a GPU stack | anything outside the arm pool |

**Recommendation: (a) first, on low poly**, because section 3 shows the budget is the lever there: on the six 4 %
outputs a large share of triangles buys no silhouette. First experiment: "re-spend" = take each 4 % output; remove the
triangles M2 marks silhouette-free (128 directions, R = 256); spend the freed triangles on the views with the largest
contour error (split the contour edges with the largest `sil_contour_px`); same final triangle count. **Pass line**
(stated before running): on >= 4 of the 6 cells `BS:sil_contour_px_max` improves by >= 10 % and `BS:sil_iou_min`
does not drop, at equal triangle count (+- 2 %), with `BS:mean_vis` <= 1.1 x and `BS:bake_normal_err_deg` <= 1.2 x of
the original (the relief that moved into the texture is paid for in the bake proxy, not hidden). Second experiment
(deforming): pole-pair moves out of joint windows on the stored quad outputs of the synthetic bodies / hands, pass
line: irregular vertices inside joint windows -50 % with `SUBD` pinch count not worse. (b) stays an offline study
(rejection sampling with the cards on 10 public models, one GPU job) after (a) has a result; (c) stays the outer loop
that picks which start mesh (a) refines.

## 6. Router: how `--purpose` enters (design; `static_prop` + `low_poly` built in FYM-RT6, `structure` added in FYM-FS1b)

**Inputs (`scripts/router/route.py`).** `--purpose static_prop|deforming|low_poly|subdiv_base|hard_surface|lod_far`,
repeatable (a deforming low-poly character = `--purpose deforming --purpose low_poly`). Default `static_prop` =
exactly today's behaviour (byte-identical `route.json` apart from a new `purpose` field). `--purpose` sets the default
of `--want` (`subdiv_base`, `deforming`, `hard_surface` as cage -> quads; others -> tris; an explicit `--want` wins).
New optional `--screen-px N` (the object's size on screen at its switch distance; default 256) feeds M2 and the
1 px rule; `--skeleton file.json` (joint positions) until the loader reads glTF skins, else joint windows come from
`TUBE` kinks and are marked "guessed" in `route.json`.

**Rule files `recipes/tree/purpose/<purpose>.json`** (schema `fymesher.purpose_rules/1`, hand-written, readable):
`want`; `guards` (added / relaxed / removed relative to `score.py`'s, e.g. `low_poly` relaxes `components_out <= in`
and genus decrease when `LP_OVERLAP_OK_STATIC` / `LP_CAP_HOLES` are accepted by the owner); `families` allowed /
preferred; `cards` = list of {card id, measure, threshold, hard | weight}; `select` = `lowest_mean_vis` (today) or
`lexicographic`: hard cards pass -> inside the error band -> lowest weighted card cost -> lowest `mean_vis`. Cards with
no measure today are listed with `measure: null` and ignored (and reported as such) so the file shows the gap. The
selection is explicit and readable; weights may be ORDERED by the owner's purpose-pair labels (below), never fitted
as an opaque model.

**Which recipes fit which purpose today.**

| recipe / family | purposes | evidence |
|---|---|---|
| `qem` family (`recipes/game/qem_*.json`, `builtin:decimate`) | static_prop, low_poly, lod_far | router set v1 / v2 W/T/L vs Blender (`scripts/router/README.md`, `docs/BEAT_BLENDER.md` §4) |
| `qem_vis` / `vis_drop_*` (hidden-face aware) | static_prop, low_poly (`SP_DELETE_HIDDEN`, `LP_DELETE_HIDDEN`) | same tables |
| `voxel` family (`voxel_*_decimate`, `voxel_proxy`) | lod_far (`LF_REMESH_PROXY`), low_poly on broken input | v2 wins via `voxel_hi_decimate` (RT4) |
| `multipart` family | static_prop / low_poly / lod_far multi-part props (`LF_THIN_PARTS`) | MP1 / MP1v |
| `structure` family (`scripts/structure/run.py`, opt-in: `--families +structure`) | low_poly (`LP_INTERPRET_NOT_REPRESENT`, `LP_PRIMITIVE_BY_EFFICIENCY`), static_prop | FYM-FS1 / FYM-FS1b (`recipes/tree/purpose/low_poly.json` allowed families: `qem`, `qem_vis`, `voxel`, `multipart`, `structure`) |
| `work_tuned`, `clean_remesh_decimate` | static_prop | router pool rows |
| `run ... --attributes` (+ `scripts/lod/make_lods.py`) | low_poly textured, lod_far chains (UVs, normals, materials kept) | A5-A9 validation hand-backs; LOD1 / LOD1v |
| builtin `remesh-quad` / `remesh-quad-dominant`, gallery `q01`-`q20`, `ours_pick` | subdiv_base (fidelity), hard_surface (`quad_hardsurface`, `q06`, `q20`) | `docs/QUADS_VS_BLENDER_v01.md`: fidelity 89 / 90 arm-cells, but loses quad regularity to QuadriFlow 3 / 0 / 27 |
| QuadriFlow route (QF3 Rust re-implementation; Blender QuadriFlow as baseline) | subdiv_base, deforming (weak: no joint awareness) | QF3, Q2 tables |
| rings spike (K1 / K3 / K4) | deforming faces (`JOINT_ORBITAL_CONCENTRIC_LOOPS`) | `docs/research/RINGS_SPIKE_v01.md` (spike; K2 negative) |
| template spike | deforming characters (authored loops, `DEF_LIMB_RING_MATCH`) | TEMPLATE_LIBRARY_v0 (spike) |
| none | `deforming` with skin weights (`DEF_MAX_INFLUENCES`, `DEF_REDUCE_WITH_WEIGHTS`) | gap: no arm reads or writes skins |

**Guards per purpose.** `static_prop`: today's guards. `low_poly`: today's minus the topology-preserving ones the
owner relaxes (overlap, capped holes), plus M2 free share reported (not a guard until the re-spend experiment has a
result) and `sil_contour_px_max` at `--screen-px`. `lod_far`: screen error <= 1 px at the switch size, component
coverage, normals; topology cards weight 0. `subdiv_base`: `SUBD` pinch / deviation, valence >= 6 = 0, manifold.
`deforming`: refuse (exit with a reason) when the input has skin weights and no weight-aware arm exists; else quads,
`DEF_POLES_OFF_JOINTS` as a hard card on (guessed) joint windows. `hard_surface`: `A2:flow` threshold, holding-loop
check for cages.

**Label page (TQ5) per purpose.** The built page must not be labelled in its unconditional form. Change: each sheet
states the purpose in a banner ("Judge for ANIMATION: this mesh will be skinned and bent at the joints"); pairs are
drawn per purpose from arms that serve it (table above): `low_poly` 30 pairs (tri outputs at 1-5 % budgets; sheet
adds a flat-shaded silhouette at 128 px and the textured view where UVs exist), `deforming` 30 (quad outputs on
synth bodies / hands / faces / animal models; joint windows outlined), `subdiv_base` 30 (quad outputs; sheet adds one
Catmull-Clark step), `static_prop` 30 (tri outputs at 5-25 %): 120 pairs + 20 mirrored repeats, about 25 minutes in
two sittings. Reason tags per purpose (keys 1-5): low_poly = silhouette / wasted triangles / shading / interpretation
/ other; deforming = poles in joints / loops at joints / face rings / density at bends / other; subdiv_base = poles /
pinch after subdivision / even quads / loop flow / other; static_prop = shape error / shading / triangles / other.
New key `N` = "neither is usable for this purpose" (counts against both). `fit_order.py` runs per purpose and orders
only that purpose's cards. The 120 sheets already rendered are reusable for `static_prop` / `subdiv_base` pairs.

## 7. Files and reproduce

- `scripts/topo_purpose/silhouette_budget.py` (M1 sphere example, M2 `silhouette_free_collapses`), test
  `scripts/topo_purpose/test_silhouette_budget.py` (known answers: sphere triangle counts, closed / oriented spheres,
  IoU = 1 against itself, a flat plate's interior is removable and a tetrahedron is not, silhouettes unchanged after
  M2). Run: `timeout -s KILL 300 setsid -w .venv/bin/python -m pytest -q scripts/topo_purpose < /dev/null`.
  **Not** in `pytest.ini` testpaths (the landing lane decides; adding it changes the README test-count facts).
- `scripts/topo_purpose/loop_counts.py` (section 4 table; reads `out/topo_pairs_v01/pairs_manifest.json`).
- Sphere: `python scripts/topo_purpose/silhouette_budget.py spheres --free --json spheres.json` (about 40 s).
  Stored outputs: `python scripts/topo_purpose/silhouette_budget.py mesh <out.glb> --ref <in.glb> --views 128`.

## 8. Sources (all fetched and read 2026-12-13)

Polycount wiki pages were read from the live site over plain http (https refused; Internet Archive copies were not
reachable from this machine). Quotes are at most 15 words; everything else is paraphrased.

| key | URL |
|---|---|
| PC-TOPO | http://wiki.polycount.com/wiki/Topology |
| PC-SHOULDER | http://wiki.polycount.com/wiki/ShoulderTopology |
| PC-SHFILE | http://wiki.polycount.com/wiki/File:Topo_shoulder-williamson.png |
| PC-LIMB | http://wiki.polycount.com/wiki/Limb_Topology (image gallery) |
| PC-FACE | http://wiki.polycount.com/wiki/FaceTopology (image gallery) |
| PC-SPHERE | http://wiki.polycount.com/wiki/SphereTopology (image gallery) |
| PC-BASE | http://wiki.polycount.com/wiki/BaseMesh |
| PC-POLY | http://wiki.polycount.com/wiki/Polygon_Count |
| PC-LOD | http://wiki.polycount.com/wiki/LOD |
| PC-GRT | http://wiki.polycount.com/wiki/GameRenderingTerminology |
| PC-SUBD | http://wiki.polycount.com/wiki/SubdivisionSurfaceModeling |
| PC-VN | http://wiki.polycount.com/wiki/VertexNormal |
| TG-ANIM | https://topologyguides.com/modeling-for-animation |
| TG-HAND | https://topologyguides.com/human-hand |
| TG-FOOT | https://topologyguides.com/human-foot |
| TG-LR | https://topologyguides.com/loop-reduction |
| TG-6T | https://topologyguides.com/6-tips-for-subdivision-modeling |
| TG-EP | https://topologyguides.com/manipulating-edge-poles |
| BYF1 / BYF2 | http://www.ericchadwick.com/examples/provost/byf1.html , http://www.ericchadwick.com/examples/provost/byf2.html (G. Provost, "Beautiful, Yet Friendly", Game Developer 2003) |
| GD-LP | https://www.gamedeveloper.com/design/the-basics-of-designing-and-creating-low-polygon-models |
| KILA | https://design.tutsplus.com/articles/game-character-creation-series-kila-chapter-2-low-resolution-modeling--cg-25788 |
| MARMO | https://docs.marmoset.co/?p=1383 |
| WP-EL | https://en.wikipedia.org/wiki/Edge_loop |
| SI-FACE | https://download.autodesk.com/global/docs/softimage2014/en_us/files/face_modeling_ModelingtheHead.htm |
| RL-FACE | https://wiki.reallusion.com/Content_Dev:CC_Face_Topology_Guide |
| BA-KNEE | https://blenderartists.org/t/how-do-i-fix-this-knee-topology/1653202 (forum, practitioner opinion) |
| OSD-MOD | https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/mod_notes.rst |
| OSD-SUB | https://raw.githubusercontent.com/PixarAnimationStudios/OpenSubdiv/release/documentation/subdivision_surfaces.rst |
| UE-AUTOLOD | https://dev.epicgames.com/documentation/en-us/unreal-engine/static-mesh-automatic-lod-generation-in-unreal-engine |
| UE-SKLOD | https://dev.epicgames.com/documentation/en-us/unreal-engine/skeletal-mesh-lods-in-unreal-engine |
| UE-SKPATH | https://dev.epicgames.com/documentation/en-us/unreal-engine/skeletal-mesh-rendering-paths-in-unreal-engine |
| UE-NANITE | https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine |
| UNITY-LOD | https://docs.unity.com/en-us/engine/current/manual/analysis/graphics-performance-profiling/lod/level-of-detail |
| UNITY-SMR | https://docs.unity.com/en-us/engine/current/manual/assets-and-media/asset-types/mesh/components-reference/class-skinned-mesh-renderer |
| UNITY-MLOD | https://docs.unity.com/en-us/engine/current/manual/analysis/graphics-performance-profiling/lod/mesh-lod/mesh-lod-introduction |
| UNITY-MLODT | https://docs.unity.com/en-us/engine/current/manual/analysis/graphics-performance-profiling/lod/mesh-lod/mesh-lod-troubleshooting |
| GODOT-LOD | https://docs.godotengine.org/en/stable/tutorials/3d/mesh_lod.html |
| SG-RED | https://documentation.simplygon.com/overview/concepts/reduction.html |
| SG-REMESH | https://documentation.simplygon.com/overview/concepts/remeshing.html |
| SG-IMP | https://documentation.simplygon.com/overview/concepts/impostor.html |
| MAYA-BIND | https://help.autodesk.com/cloudhelp/2019/ENU/Maya-CharacterAnimation/files/GUID-CF2C698A-44BB-4CA0-BCB9-DB36500DA812.htm |
| ADB-TRI | https://experienceleague.adobe.com/en/docs/substance-3d/bakers/guides/triangulating-before-baking |
| ADB-FACET | https://experienceleague.adobe.com/en/docs/substance-3d/bakers/common-issues/normal-texture-looks-faceted |
| AR-POLYGEN | https://arxiv.org/abs/2002.10880 ; https://github.com/google-deepmind/deepmind-research/tree/master/polygen |
| AR-MESHGPT | https://arxiv.org/abs/2311.15475 ; https://github.com/audi/MeshGPT |
| AR-MESHXL | https://arxiv.org/abs/2405.20853 ; https://github.com/OpenMeshLab/MeshXL |
| AR-MA / AR-MA2 | https://arxiv.org/abs/2406.10163 ; https://arxiv.org/abs/2408.02555 |
| AR-EDGERUNNER | https://arxiv.org/abs/2409.18114 |
| AR-BPT | https://arxiv.org/abs/2411.07025 ; https://github.com/Tencent-Hunyuan/bpt |
| AR-MESHTRON | https://arxiv.org/abs/2412.09548 |
| AR-TREE | https://arxiv.org/abs/2503.11629 ; https://github.com/sail-sg/TreeMeshGPT |
| AR-DEEPMESH | https://arxiv.org/abs/2503.15265 ; https://github.com/zhaorw02/DeepMesh |
| AR-NAUTILUS | https://arxiv.org/abs/2501.14317 |
| AR-IFLAME | https://arxiv.org/abs/2503.16653 |
| AR-SILKSONG | https://arxiv.org/abs/2507.02477 ; https://github.com/gaochao-s/Mesh-Silksong |
| AR-QUADGPT | https://arxiv.org/abs/2509.21420 |
| AR-RFT | https://arxiv.org/abs/2505.16761 |
| AR-MESHPRO | https://arxiv.org/abs/2603.00526 |
| AR-ARMESH | https://arxiv.org/abs/2509.20824 ; https://github.com/Karbo123/armesh |
| QS-DANIELS | https://history.siggraph.org/?p=195178 |
| QS-TARINI | http://vcg.isti.cnr.it/publication/2010/TPCPP10/ |
| QS-BOZZO | http://vcg.isti.cnr.it/publication/2010/BPPPR10/ |
| QS-QUADWILD | https://www.github.com/nicopietroni/quadwild |
| LS-POTAMIAS | https://mlanthology.org/cvpr/2022/potamias2022cvpr-neural |
| RL-FREEMESH | https://arxiv.org/abs/2203.11203 |
| RL-NPP | https://arxiv.org/abs/2309.06484 |
| LP-GAO22 | https://lowpoly-modeling.github.io |
| LP-CHEN23 | https://robust-low-poly-meshing.github.io/ |

Catalogue ids (`RED_*`, `FILL_*`, `POLE_*`, `JOINT_*`, `DENS_*`, `SUPP_*`, `TERM_*`) carry the sources of
`TOPOLOGY_RULES_v01.md` in addition. Peng 2011 is cited through the catalogue (its PDF was too large to re-fetch here);
Q-zip (Feng, Tong, Desbrun 2021) is known from search snippets only and is not used as a source for any card.
