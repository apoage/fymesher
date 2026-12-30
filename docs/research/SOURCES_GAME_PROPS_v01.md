# SOURCES_GAME_PROPS_v01: lessons from a game asset pipeline

Digest, 2026-12-02, read-only research. Paths are relative to ~/game_props unless absolute. Q numbers refer to game project decisions.
"M" = measured in the cited file; "I" = the source itself marks it inference; "UNREV" = source says BEFORE REVIEW.
Citation form `file:line`. Where a number came from a command run by me on the files, it says "(checked)".
No mesh was loaded by me; I read GLB JSON headers only.

## 1. What the input meshes look like

### 1.1 Sources and generation
- Pipeline: Z-Image-Turbo picture -> BiRefNet cut-out -> TRELLIS.2 (image-to-3D, ComfyUI on the remote box); HIGH exported with
  no QEM (`docs/fable/F01-mesh-line-heavy.md:171`; `docs/research/envgen/R8-ai-retopology.md:69-71`).
- TRELLIS.2 run params (checked, `<storage>/game_hi-res/props_high_v02/out/oil_barrel_v01/run.json`):
  SHAPE_RES 1536, REMESH_RES 768, DECIMATE_FACES 50,000,000, TEX_RES 2048, NORMAL_RES 2048, AO_RES 1024, seed 1, ~357 s on the box.
- Weights: trellis_2_bf16 on card 0, int8_convrot on the 3090s (`tools/prop_pipeline/stages/02_image_3d.md:60`).
- Other image-to-3D families were surveyed (TripoSR, SF3D, Hunyuan, Step1X) but the production input is TRELLIS.2 only
  (`docs/research/envgen/R3-diffusion-3d-asset-kits.md:22-32`; R3 values there are partly "prior knowledge, UNVERIFIED").
- Kit (fence/wall run) originals are cut by a voxel-SDF cutter into modules that carry NO UV and NO texture
  (`tools/prop_pipeline/stages/07_other_lanes.md:48`).

### 1.2 Triangle counts and sizes
- Props: 1-31.6 M tris. Examples from `assets_staging/mesh_search_v01/inventory_v01.json` (checked, key `tris`): wooden_crate
  31,575,630; cooler_box 19,196,116; oil_barrel 8,809,230; lifeguard_tower 14,658,986; beach_hut 23,004,346; food_cart 15,988,444;
  cult_altar 21,351,718; driftwood_totem 11,756,060; lava_rock_cluster 25,225,670; weapons 1.2-11.3 M (shotgun_pump 1,239,172,
  nailboard_pallet 11,315,132); characters 2.6-8.4 M (game_props 3,624,346, shambler 3,865,200, spitter 4,435,642, brute 8,409,830).
- Kit/board props: board_burnt 2,194,626, stele 14,378,908, basalt_boulder 14,689,556, graffiti_wall 14,671,480, jetski 9,241,614
  (`tools/asset_bench/DOUBLEWALL_v01.md:105-111`, M).
- Storage: 118 GLBs / 38 GB at 2026-11-22 (`F01:172`); now `props_gen_v03` is 250 id folders, 199 GB (checked `du`).
  Full-res originals live ONLY on `<storage>/game_hi-res/` (owner rule 2026-11-26; staging holds symlinks)
  (`tools/prop_pipeline/stages/02_image_3d.md:34,97`).
- Crate scale facts (M): the 2/4/8/16 M copies differ from the 31.6 M full bake by 1.83/1.36/0.81/0.36 deg mean normal; bake peak
  3.0/4.3/6.9/11.9 GB; the full bake 390 s and 20 GB on the box (`F01:146-147`).

### 1.3 Folders and file kinds (checked unless cited)
- `game_hi-res/props_high_v02/out/<id>_v01/<id>_textured_00001_.glb` + `_vcol_00001_.glb` + basecolor PNG 2048^2 + uvatlas PNG 1024^2.
- `game_hi-res/bakeref_full_v01/<id>/bakeref_full_v01.glb` (186 folders, 55 GB): the HIGH re-framed (offset+scale into the bench
  frame, e.g. barrel scale 0.898, `error_rel` 0.0, "meshoptimizer not needed" when target above HIGH); `bakeref_16M_v01/` (50 folders,
  25 GB) = the pipeline's own reference above 24 M tris (`T210:30-32`).
- `game_hi-res/props_gen_v03/<id>/` (250 ids), `enemy_bodies_v01/` (21), `kit_tiles_v01/`, `kit_grid_v01..3`, `shellclean_v01/` (T210 outputs).
- Bake reference ~2 M copy built with meshoptimizer (`bakeref.py`, `core/prep_light.py`), 130 B per HIGH tri + 0.3 GB peak estimate
  (`tools/asset_bench/MESH_LINE_CONVENTIONS.md:263-275`).

### 1.4 Format, units, frames
- Input = GLB, one mesh, one primitive, triangles (mode 4), one material, no scene hierarchy (checked on barrel).
- Attributes (checked): original has POSITION, NORMAL, TANGENT, TEXCOORD_0, 32-bit indices; 8.81 M tris use 4.94 M vertices
  (UV seams split vertices; T210 welds to 4.40 M, `T210`/`clean_v01.json`: `welded_verts` 4,403,975).
- Material (checked): PBR metallicFactor 1, roughness 1, baseColor + metallicRoughness (also bound as occlusion, same image
  index 1) + normal texture, `doubleSided: true`. T210's cleaned GLB writes `doubleSided: false` and carries a `_FILL` attribute.
- Frames: GLB is glTF Y-up; the bench frame is Z up, front -Y, metres; conversion (x,y,z) -> (x,-z,y)
  (`DOUBLEWALL_v01.md:63-64`, `PRIM_SCORE_v01.md:1-5`). TRELLIS normalises the longest side to 1.0 and the fit stage rescales
  (`docs/research/envgen/R6c-practitioner-modular-pipelines.md:70`); real height comes from the asset list `height_m`/`size_m`
  (inventory). Some originals have wrong orientation/size (board_cult_painted "stands on end", READY height 5.929 m; `DOUBLEWALL:144`).
- Scale policy: ONE uniform factor to the desired size is OK; per-axis stretch is not (owner 2026-11-28, memory note `assets-modular-own-size`; cited in `tools/prop_pipeline/stages/07_other_lanes.md:118`).

### 1.5 Topology defects (the core of fymesher's input problem)
1. **Double shell (M).** All 6 originals probed are thin, connected, two-sided shells around an empty inside: 91.7-98.3 % of hitting
   rays cross >= 4 surfaces; 99.95-100 % of exact-4-hit rays read `-+-+`; skin 4-13 mm (median first wall) in bench frame; 98.6-100 %
   of the inner hits belong to the outer skin's own component (`DOUBLEWALL_v01.md:12-22`, table `:103-111`).
2. **Stacked slabs (M).** Stele, boulder, wall rays mostly cross 6-8+ surfaces (`-+-+-+-+`, 82-88 % on several axes); second skin pair
   12-25 mm deeper (`DOUBLEWALL:123-131,146-148`). Why the generator does it: not isolated; I: an unsigned-distance/thin-band field
   extraction looks like this (`:149-150`).
3. **Thick hollow boards (M).** board_burnt thin axis: first wall 10.9 mm + gap 149.9 mm of 168.6 mm total (`:26-28`). The thickness is the
   shape, not the double wall; no cleanup makes it thin.
4. **Separable cavity components are rare (M).** 539 of 1,549,717 tris (0.035 %) of joined LODs sit in negative-volume components
   (`:29-31,213-246`). Closed-only strip (T187): 29 of 189 builds had a closed negative component; none gets through the gate
   (`:24,182-196`). So the inner skin is JOINED to the outer one in practice.
5. **Open edges / loose parts.** Originals are near-closed: 0-18 boundary edges before the T210 pass (`T210:30-34`); the main component of probed originals has 0-18 (`DOUBLEWALL:20-21`). The ladder builds carry many more (186 joined rows: 133
   with boundary edges; refused rows 15/15, `:70-93`). Voxel LODs show many small closed parts that each keep a few triangles
   (crumbs), which blocks COLLAPSE to budget (`MESH_LINE_CONVENTIONS.md:195-199`, `SHARP_REMESH_v01.md:154-157`).
6. **Fused/loose extras (M, counts).** Generator adds or fuses extra objects (fountain water, log grass); text/mask/component checks
   catch 0-6 of 8 (`tools/asset_bench/LOOSE_PARTS_v01.md:7-25`; UNREV, C1 in-sample).
7. **Non-manifold edges.** Voxel/surface-net outputs have edges on 4 faces (cutter "pinches", <= 2 mm) and the SHARP remesh output can be
   non-manifold on a crate (`SHARP_REMESH_v01.md:38-40`; `tools/prop_pipeline/scripts/builders.md:523-548`).
8. **Winding.** Kit cutter pieces are wound INWARD (signed volume negative) -> the gate counts every face as back face (back-face share 1.0)
   until `tile_ladder_v06+` flips it (`builders.md:514-515,546`). One voxel LOD (cult_altar V_v005_rL2) is inside-out (vol -0.0692 m^3,
   backface 64.65 %) (`BACKFACE_CALIB_v01.md:156-160`).
9. **Voxel-remesh facts (M).** TRELLIS already voxel-remeshes at 768 (I: a 768 grid over a unit-length object is ~1.3 mm cells; not measured); the 2 % voxel on a 2.5 m weapon
   is a 50 mm cell, which was the weapons' real problem (`SHARP_RESULT_v01.md` section 3, quoted via `F01:13-24`; file at
   `assets_staging/prim_w4_v01/sharp_v01/SHARP_RESULT_v01.md`). A voxel remesh of an OPEN sheet inflates it into a thin slab again
   (`T210:88-89`). Voxel remesh output carries no useful UV (`MESH_LINE_CONVENTIONS.md:119-122`).
10. **Erosion (M).** Every remesher output lies inside the original (low-poly is eroded) (`F01:338-343`; `PRIM_VOXEL_v01.md:19-21`).
11. **Thin features fuse/break** (railings, rope, fronds, thin lattice), backs and undersides hallucinated
    (`R3:32`; kit cutter rounds detail below 12.5 mm and closes gaps under two voxels, `07_other_lanes.md:115`).

### 1.6 UV and texture state
- Originals: one UV set (xatlas-like atlas from the generator: `uvatlas` PNG 1024^2); base colour 2048^2; metallic-roughness map is
  glued in with metallicFactor 1 (the maps' texture-wide metallic means: lava rock 0.51, brazier 0.24, cooler 0.20, hut 0.07, barrel 0.065;
  `BAKE_QUALITY_v01.md:11-13`) => Cycles diffuse bake darkens unless metallic zeroed (M, `:10-28`).
- Voxel/decimated LODs have NO usable UV; UV is re-made (xatlas, or Smart UV + pack fallback) and colour/normal baked from the HIGH
  (`MESH_LINE_CONVENTIONS.md:116-122`; `03_voxel_line.md:21,45-47,69`).

## 2. Target outputs

### 2.1 LOD budgets (tris)
- Size bands (longest side): small <= 0.5 m 1500/750/240; medium <= 3.0 m 3200/1600/500; large 12000/4000/1200; characters 5000/2000/1000
  (`F01:106-109`; `PRIM_VOXEL_v01.md:108-112`, from `assets_staging/mesh_search_v01/INVENTORY_v01.md`).
- Dev-prop working caps (primitive line, far below bands): crate 320/208/96, tower 486/374/220, hut 600/299/169, cart 800/520/240,
  totem 1100/616/330, altar 320/208/96 (`F01:107-109`). The T084 sweep used tighter numbers: crate 264/188/96, tower 426/370/220,
  hut 374/282/166, cart 794/520/236, altar 214/144/69, barrel 508/380/124, cooler 598/390/180, totem 771/485/305, shotgun and speargun
  3200/1600/500, flare pistol 1500/750/240, longboard 3200/1600/500, shambler 5000/2000/1000 (`tools/asset_bench/core/sharp_remesh.py:72-86`).
- Kit tiles: mid module 3200/1600/500, end pieces 800/400/150 (`07_other_lanes.md:88`).
- Enemy LOD0 3-6 k, LOD2 ~1 k (R4/R9 via inventory `source_note`; R9: 20 k quads draw as 32-39 k tris, 10 k target for triangle budgets,
  `docs/research/envgen/R9-procedural-humans.md:310`).
- LOD semantic: nested (a part at LOD k+1 exists at LOD k or is a declared replacement); LOD2 floor: LATO.2's 200-vertex floor (~400 tris)
  is above 240-500 tri LOD2 budgets (`R8:77`, `F01:142-143`).

### 2.2 Engine (Godot 4.7.2) and runtime constraints
- Imports triangles; no tessellation, so geometry carries the outline; height maps are parallax only (`F01:115-118`; `R8:84`).
- 60 fps at 1080p medium on 8 GB-class GPU; GPU <= 12 ms; CPU <= 8 ms; track both GPU draw calls and memory
  (Q324, `F01:110-112`); presets low/medium/high/Deck 1280x800 (`F01:115-117`).
- Props with volume draw ONE-SIDED (Q528, 2026-12-01; `T210:14-20`) => mesh must be closed, outward, hidden skin gone.
- LOD chain files: GLB per LOD + maps; `visibility_range` per LOD via `arena_prop_catalog.gd set_lod_range`; folder `lod_chain/v01`
  JSON (`tools/asset_bench/PRIM_LODCHAIN_v01.md:59-81`, `F01:149-150`). Collision from boxes/convex hulls, not the visual mesh (`R3:13`).

### 2.3 Bake targets and textures
- Normal (tangent), base colour, plus AO/ORM later; Cycles selected-to-active, 4 samples, CPU, cage extrusion 0.02 x size, max ray 0.06 x size,
  margin max(2, px/128) EXTEND, base colour = DIFFUSE colour-only with metallic and transmission zeroed
  (`MESH_LINE_CONVENTIONS.md:129-141`).
- Always bake from the HIGH (original or its full copy), never from a processed copy (owner 2026-11-15, 2026-11-26): `F01:144-147`.
- Texture sizes: medium/large 2048/1024/512; small band 1024/512/256; range 128-4096, clamp 256-2048 in the planner
  (`03_voxel_line.md:64`; `core/plan.py:19`). Target density 256 px/m LOD0, halved per LOD (spec_r03 `texel_density_px_per_m`: 256;
  hut achieved 140/71.8/42 vs target 256/128/64; `BAKE_QUALITY_v01.md:106-109`). Formula: LOD0 side = next pow2 of density x
  sqrt(area/0.6), UV_PACKING 0.6; fallbacks AREA_FALLBACK_RATIO 0.5, UV_USED_FALLBACK 0.4 (`core/plan.py:6-30`).

### 2.4 UV rules
- xatlas is the live path: padding = smallest of 4,5,6,8,10,12,16 texels giving an effective gap >= 4 texels; Smart UV + pack (gap 4 texels at
  bake size) only as fallback (`03_voxel_line.md:69`; `MESH_LINE_CONVENTIONS.md:116-119`). xatlas needs faces with area > float32 eps
  removed (xatlas_uv_v03: "vertices without a chart" failures otherwise, `03_voxel_line.md:46-47,86`).
- Overlap limit: 0.1 % of raster (mesh line judge); Smart UV rack LOD0 had 1.47 % shared vs xatlas 0.0006 % (`03_voxel_line.md:76`).
  Gate item `uv_overlap_pct`; `missed_texels_pct` limit 1.0 % (`BAKE_QUALITY:174-178`); far-texel drop rule 0.5/1.0/2.0 % LOD0/1/2
  (`03_voxel_line.md:68`, Q479 open).
- Primitive line UV: islands snap to an s-texel grid (s=4, 8 where mip 4 matters), gutter s texels, ONE atlas per LOD, integer-grid packer
  (skyline + max-rects); bleed oracle `mix_ii` = 0 through mip 3 at s=4 (`docs/agent-tasks/T047-prim-uv.md:4`). Shared tiles (tile groups
  share one atlas tile with the 8 square transforms) are OFF by default until E2/Q323 (`docs/history/handbacks/T047_PROGRESS.md:159`).
- Refit/UV order: refit BEFORE UVs; bake after refit; refit needs welded vertices (`PRIM_VOXEL_v01.md:142-146,159-161`).

### 2.5 Modular tile rules
- Tiles grid: 1 m grid, sockets whole metres, z multiple of 0.25 m; min feature max(0.10 m, 3 % of longest side) (R6c:37; owner design doc).
- Joints: one piece owns a post/pilaster, others cut flat inside it (owned/conform/overlap/tucked conform, `R6c:42-50`).
- Tile ladder (collapse-only): end-plane vertices never move; rim vertices merged only as a PAIR with their twin on the other end so both
  outlines are identical at every LOD; no vertex within 0.1 mm of an end plane; no side triangle laid into an end plane; each LOD continues from
  the previous (rims are subsets); pinch-edge merge for 4-face edges <= 2 mm (v08: `--pinch-max-mm 5.0`); winding fix; checks = closed
  manifold, planes exact, rims identical, distance both ways (`builders.md:523-537`, `07_other_lanes.md:65`).
- M (reviewer's own checker): railing mid 127,528 -> 3,200/1,600/500 tris; zero non-manifold; vertices on x=0 and x=2 exact; rims 65/49/34 per end;
  true-mid-to-LOD distance mean 0.23/0.45/1.40 mm, max 2.47/5.35/12.49 mm; area ratio 1.0014/1.0028/1.0082; genus 3 kept (`07_other_lanes.md:104`).
- Bake reference must be PERIODIC (band within post half-width of the end plane = copy of start band) so two tiles at a post show one original post
  (`07_other_lanes.md:67`); cut faces baked into a small patch (126/94/64 faces). Joint blind A/B: one reader read round three as one piece of wood
  (`:105`). Known: a 3 mm V-groove with 28 deg crease at joints from the cutter piece (`:107`).
- Modular design rule, 2026-11-28: place exactly one post at each joint (not verified in the repository documentation).

## 3. What was tried and measured

### 3.1 Lane comparison at equal triangle count (UNREV unless said)
- **Solid voxel + COLLAPSE (QEM) wins vs every remesher tried** (72 chains / 214 GLB-LODs, new views; `assets_staging/prim_w4_v01/retopo_v01/
  sweep_v01/RETOPO_TOOLS_v02.md`, quoted `F01:283-296`). Totem IoU3 vs VOX: ai-remesher QEM tie .974; Blender QuadriFlow -0.4 pt; Instant Meshes
  -0.6; FreeQuad -1.3; o03 -1.8; QuadWild -2.4; QuadriFlow standalone -3.5; DirectionalReMesher -3.7; Directional -4.5; AutoRemesher -13.4.
  Cooler colour .033 for VOX vs .045-.076 for every remesher. QEM "tie" = same algorithm 15-50x slower. Instant Meshes (BSD) kept on the shelf.
- **Sharp remesh / unsubdivide (T084 lane)**: chains U (voxel solved + UNSUBDIV), UD (voxel + UNSUBDIV + planar DISSOLVE + COLLAPSE), SH (Blender Remesh
  SHARP + clean + ...), VC (voxel + COLLAPSE, the reference); 32 settings/asset (`SHARP_REMESH_v01.md:42-64`). Verdict of the independent judge
  (`SHARP_RESULT_v01.md`, UNREV): un-subdivide adds nothing to voxel+COLLAPSE; pure chain U is last everywhere (crate IoU .929, F1 .061, raking .1235;
  tower IoU .760); UD is faceted like voxel (`F01:315-325`). VSA gives flat faces on the crate (raking .0636 vs .0663) but breaks frames (tower IoU .785,
  22 non-manifold edges).
- **Winner per class (new sharp score, J1 views, equal count; UNREV)**: board props (crate, tower, hut) -> primitives (H0/AUTO); moulded (cooler, barrel)
  -> voxel; mixed (cart, altar) -> voxel (AUTO best F1 on altar); organic (totem) -> solid voxel; weapons and character -> voxel 0.5-1 % + COLLAPSE
  (`F01:13-24`, `SHARP_RESULT_v01.md` section 2). Primitive-placement "10x" claim does NOT hold on likeness; voxel tris needed to match AUTO = 0.18-1.84x
  silhouette, median 0.59x (`F01:228-232`).
- **Voxel-size ladder (Q448)**: weapons+characters build LODs at 2/1/0.5 % of the longest side, pick by raking MAD with IoU guard best-0.01, tie to the
  coarser rung (`SHARP_REMESH_v01.md:138-170`). Gains (SHARP_RESULT): shotgun raking .0686 -> .0380, IoU .963 -> .995; speargun .1005 -> .0642; longboard
  .0538 -> .0369; shambler .1333 -> .0811; cooler (1 %) .0590 -> .0538; barrel no change. Stall guard: COLLAPSE result > 1.02 x budget = stall; retries
  `repass`, then `islands` (drop parts < 0.1 % area, <= 2 % total) (`SHARP_REMESH:152-157`). 0.5 % costs up to 64x voxels -> server only.
- **Refit (Hoppe 1993 fixed-connectivity, our implementation)**: +0.2 to +0.5 pt IoU, accuracy ~halved, E_rms 15.7 -> 9.6 mm (totem); table totem .979/9.3 mm ->
  .982/4.7; altar .969/4.9 -> .973/2.5; cooler .987/2.0 -> .991/1.0; 0 flipped faces (`F01:346-358`, `PRIM_VOXEL_v01.md:122-130`). Limits: dense solve, refuses > 6000
  movable vertices (12 k-tri LOD0 not refitted); needs welded verts; unsigned normal filter can pass two sides of a thin sheet through each other (`PRIM_VOXEL:134-153`).
- **Solid chain VS_v020** (voxel the CLOSED solid at 2 %) for stalled far LODs: totem S1 IoU .976/.969 at 484/304 tris where the ladder had no pick at 500 (`PRIM_VOXEL:79-101,122-129`).
- **QuadriFlow**: at 240-500 tris cannot hold fidelity (IoU 0.44-0.82), sometimes fails UV charts (`R6c:56`); holes (fill up to 64 edges), lost thin parts (`R9:231`);
  field-aligned 84-92 % regular quads; 12-14 s per character at 20 k (`R9:305,312`); input needs edges not shorter than 1e-6 x size, a "pillow" duplicate-face drop and hole
  fill after the call (`MESH_LINE_CONVENTIONS.md:169-175`). Voxel hut at q3000 colour MAD .136 (worst of lanes, `:343-344`).
- **LATO.2 (AI retopo, only released "dense in, low-poly out" model)**: planned, NEVER run; no numbers (`R8:18-31,87-156`).
- **Hut/prop game Mesh Line add-on** lane numbers (M): voxel 0.01 + decimate 12,000 tris colour MAD 0.0527 (gate 0.06), IoU min 0.973, chamfer 0.088 % (gate 0.5);
  Remesh modifier (no preserve volume) lost 2.7x more silhouette than the operator (`MESH_LINE_CONVENTIONS.md:106-114,338-351`). Voxel size latency: 0.24 s at
  0.03, 0.66 s at 0.01, 2.2 s at 0.005 on the 435 k proxy; collapse of 232 k tris ~1.4 s (`:324-326`).

### 3.2 UV: xatlas vs Smart UV (M, T045)
- `UV used ratio` (share of the texture under triangles), per LOD (`BAKE_QUALITY_v01.md:44-62`): xatlas is kept on 27 of 30 LOD rows; Smart UV + pack wins only the hut's three LOD0 variants (0.356-0.470 vs xatlas 0.241-0.366; 1,199-3,024 islands). Median xatlas used ratio over 30 rows 0.565 (lod0 0.542; range 0.340-0.803).
- Smart UV's own island margin 0.01 wastes the texture on many-island meshes: synthetic 1,024 quads pack 0.562 vs 0.108 (`:71-73`); hut LOD0 Smart UV left 2.2 % under triangles
  (37 px/m) vs xatlas 24 % (115 px/m) (`MESH_LINE_CONVENTIONS:119-122,349-350`).
- xatlas `uv_overlap_pct` 0.0006 % vs Smart UV rack 1.47 % (`03_voxel_line.md:76`); Smart UV islands overlapping themselves caused the wrong-colour patches (memory note, `prop-line-xatlas-uvs`).

### 3.3 Bake quality (M, T045 round 3)
- Four fixes (metallic zero, island margin, stale images, bake from 2 M copy) took hut LOD0 colour MAD 0.0979 -> 0.0527; the source split: bake fixes -0.0053 at
  fixed mesh level, bake reference a further -0.0112; floors: bake ref 0.0037 vs proxy 0.0352 (`BAKE_QUALITY:90-104,155-165`).
- Control barrel: 0.0201 -> 0.0123; baking caused none of the remaining failures (`:179-182`): what remains is mesh silhouette (hut LOD1/2 sil 0.06/0.1556, iou_min 0.9598/0.8872 at 4,000/1,200 tris)
  and detail loss (lava rock 3,200 tris inter 0.0735; doubling texture gained 0.0034). Cooler: collapse+relax lane 0.0638 vs relax twin 0.0451 (same bake): the sliver fix's geometry costs texture.
- Quad lanes: voxquad passes some, voxqf (QuadriFlow) fails hut at 0.0994/0.1512/0.2016 (shape; iou_min 0.9168) (`:98`).
- Bake costs: hut 3 LODs 12.4 s Blender bake, ~40 s wall, 3.5-3.8 GB; whole add-on hut run 227 s (`:189-191`, `MESH_LINE_CONVENTIONS:329-331`).

### 3.4 Shell cleanup (T210, UNREV; branch worktree `~/game_props-wt/T210`, not merged; `SHELL_CLEAN_v01.md` does not exist yet)

**Superseded 2026-12-02:** `SHELL_CLEAN_v01.md` and `shell_clean_v01.py` now exist on `ext/T210` and are ingested in
`docs/research/SHELL_CLEAN_T210_v01.md` (method, gate numbers, run #3 table). The notes below are the earlier digest.
- Scope prototype (face-centric ray visibility, Open3D Embree, k1=8, k2=56, eps 2e-4 m): kept share 50.4 % barrel, 26.9 % cooler, 29.6 % crate(16 M);
  boundary edges 0 -> 15,158 (barrel), 6 -> 686,633 (cooler), 18 -> 1,124,048 (crate); first-wall<5 mm share 89.5/91.4/94.7 % -> 0.25/0.13/1.04 %; >=4-hit share 99.1 % -> 4.9 %
  barrel (a legit single skin with hoops has 4+ crossings, so >=4 is context only) (`T210:23-56`, M by scope).
- Later runs (checked JSON in `game_hi-res/shellclean_v01/*/clean_v01.json`): params k3=192 (3 rounds), partner test slab_max 0.03 m, pinhole <= 16 faces, strip small components
  <= 64 tris, seal_max_edges 64, seal_planar_rel 0.25. Results: barrel r1 final boundary 572 edges (116 open loops; 104 sealed), r3 final 60 edges (30 open loops, 251 sealed), 1 component,
  94/72 s; cooler 244 s, final 2,577 open (95 loops); r3 3,471 / 44 loops; crate 31.6 M: 459 s, 53,221 boundary edges left / 191 loops; crate_r3 46,530 / 176; mosquito_lamp r4 final 2 edges,
  0 open loops (UNREV; I did not read their review verdicts).
- Gates (design): first-wall in pre-clean skin band <= 1 %, `share_odd <= 1 %`, tris in negative components <= 0.1 %, boundary after repair+seal <= 1 % of after-drop, idempotence <= 0.1 %,
  one-sided back-hit share <= original + 0.02 points, <= 10 min wall and <= 16 GB at <= 32 M tris (`T210:128-142,177-180`).
- UNVERIFIED per the brief (`T210:164-173`): whether repair closes the 25-30 k-edge cooler/crate loops; why 27-30 % kept not ~50 %; bake from a cleaned reference; crate full 31.6 M.

### 3.5 Back-face / gate calibration (M, T144 BACKFACE_CALIB)
- The two-sided z-buffer `backface_share` means opposite things per lane: voxel 99.98 % of flagged back-face px are covered by a front face under culling (only 404 px become holes);
  cpc/box 77-90 % become real holes; voxel AUC 0.519 at >=4 px, 0.676 at >=16 px (`BACKFACE_CALIB:8-30`).
- 5 refused voxel ladder picks: 3 hole-free, 2 small thatch/awning-edge holes (hut 16 px at 420, 98 px at 1080) (`:31-35,206-214`). Holes scale ~5-7x with pixel area 420 -> 1080; "any pixel" counts are
  unreliable (36 -> 73 builds) (`:169-199`). Inside-out closed shell can read hole_px 0 while the culled view shows the rear wall (45.86 % shade change) (`:35-36,156-160`).
- Voxel remeshes of the double shell: I (not isolated) decimation lets inward cavity triangles poke through the outer wall, esp. at 0.5 % rung (`:152-155`); T165/T187 measured that a negative-component strip
  does NOT remove the refusals (0 of 98 builds rescued; `DOUBLEWALL:186-205`). Remaining open: joined/open inner skin (`:264-274`). Q528 selected T210's visibility pass.

### 3.6 Blind judging and visual review
- Sharp score vs maintainer review: agrees on crate and tower on new views, 36 of 36 images; only two visual assessments, both board props; not yet checked on moulded props (`F01:87-95`, `SHARP_RESULT_v01.md` section 0). UNREV.
- The maintainer rated H0 (hand primitives) highly for hard surfaces; AUTO trailed H0 on 24 of 36 images on both props (`F01:243-244`, `SHARP_RESULT` section 1).
- Voxel (solid) closest to the original blind in a 7-of-8 band experiment; primitives lead at low counts on the tower only (memory note, `F01` handoff; not in a doc I read).
- Tile joint A/B, one reader (`07_other_lanes.md:105`). A one-reader judge is not a replication (memory note `blind-judge-rounds`).

## 4. Known failure modes and causes

| symptom | cause | status | source |
|---|---|---|---|
| back-face refusals on voxel LODs (`d_backface` > 1 %) | two-sided z-buffer reads hidden inner skin / poke-through; most pixels remain covered under culling | M for the coverage, I for the cause | `BACKFACE_CALIB:149-155` |
| wrong-colour patches in baked LODs | Smart UV islands overlapping themselves; metallic map darkening diffuse bake; stale same-name image; proxy as source | M (each isolated) | `BAKE_QUALITY:10-28`; `03_voxel_line.md:76` |
| LOD2 stuck over budget after COLLAPSE | many small closed parts each keep a few tris (hut LOD2 2,920 for 1,200) | M | `MESH_LINE_CONVENTIONS:196-199`, `SHARP_REMESH:152-157` |
| pinch edges | surface-net/cutter makes edges on 4 faces (<= 2 mm), SH remesh non-manifold | M | `builders.md:523-526`, `SHARP_REMESH:38-40` |
| inward winding | kit cutter pieces wound inward; voxel V_v005_rL2 inside-out | M | `builders.md:514-515`, `BACKFACE_CALIB:156-160` |
| inner skin remains after visibility drop; mesh opened | rays miss visible faces (grazing, crevices): holes of <= 8 edges ~90 %, but loops of 25-30 k edges on cooler/crate | M (loop sizes), I (cause unknown) | `T210:42-56,164-167` |
| holes > 64 edges left open | seal rule closes loops <= 64 edges and near-planar only; QuadriFlow fill also caps at 64 sides | design rule | `T210:73-78`, `MESH_LINE_CONVENTIONS:173-174` |
| thin parts vanish/fuse | min feature rule max(0.10 m, 3 %); voxel closes gaps < 2 voxels | M | `R6c:37`, `07_other_lanes.md:115` |
| QuadriFlow rejects input / makes pillows / holes | edges < 1e-6 x size; duplicate faces; holes | M | `MESH_LINE_CONVENTIONS:169-175` |
| refit passes a thin sheet through itself | unsigned normal filter + cut 5 % of size | M by tool author | `PRIM_VOXEL:147-153` |
| primitive placement fails off board props | round-16 recipe tuned to boards, no answer for rounded/moulded/revolution | M | `F01:211-226` |
| gate crash read as refusal | batch bug (missing samples) | M | `F01:254-263` |
| tile joint step / patchwork end faces | non-periodic bake reference; cut faces unbaked; step in vertex normals at joints | M (fixed by periodic ref + v13) | `07_other_lanes.md:67,107,116` |
| fixed-connectivity refit opens UV seams | seam-split vertices solved apart | M | `PRIM_VOXEL:142-146` |
| bake cage name > 63 bytes -> "No valid cage object" | Blender 5.3 operator field is 64 bytes | M | `SHARP_REMESH:9-29` |
| Python/numpy version changes mesh counts | parity: box 3,197/1,593/482 vs workstation 3,106/1,591/493 | M | `docs/ops/meshline_env_v01.md:2-3,18-23` |

## 5. Metrics and gates already used (reuse these in the fymesher bench)

Names -> script -> threshold. All in bench frame, metres, Z up unless noted.
- **S1 silhouette IoU** (judge r8 raster; mean/min over views; ORTHO+EYE 384 px). Pass bar (R6 G4): LOD0 >= 0.95, LOD1 >= 0.92 (`R8:144`); T084 rule: eligible if >= reference's S1 - 0.01 (`SHARP_REMESH:87-93`, `IOU_SLACK` in `core/sharp_remesh.py:39`).
  Bench gate IoU min 0.93 LOD0, chamfer 0.5 % (`MESH_LINE_CONVENTIONS:341`, hut 0.973/0.088 %).
- **Raking-light MAD** (`c_mad_flt`, filtered normals, 16 views x 2 lights; lower is better) = sharpness headline; **crease F1** (dihedral > 30 deg, match d = 0.01 S); **a2** normal angle/L2,1
  (`F01:87-95`; `score_sharp_v01.py` in `assets_staging/prim_w4_v01/sharp_v01/score_v01/scripts_v01/`; productised as `prim.py score --sharp`, T082). Tie within `MAD_TIE` 0.001 -> simpler chain.
- **Accuracy/coverage** (both directions, mm), `n5`, `slit` (`core/prim_score.py`, `PRIM_SCORE_v01.md`); completeness vs the 2 M copy (visible samples), region completeness (`RETOPO_TOOLS_v02.md`).
- **Colour MAD** after the 2048 px bake, 12 views (`bl_render_atlas.py`, `colour_mad_ratio`, plus `_inter_` texture-only and `_sil_` silhouette share). Limits LOD0/1/2 0.06/0.07/0.09 (`BAKE_QUALITY:30-36`).
- **Integrity gate `prim.py gate`** (`core/prim_gate.py`, frozen `edge_stats`/`basis`/`render`): `c0_nonmanifold` (edge on > 2 tris), `c0_same_direction` (directed edge run by > 1 tri), both after weld
  `--weld` 1e-6; `d_backface` (share of visible px over 16 views at 420 px, strict > `--bf-max` 0.01); reported: `open_edges`, `nonpositive_volume`, `zero_area_faces` (`PRIM_GATE_v01.md:36-51`). Thresholds
  provisional; use culled-pass hole count (`bl_backface_holes.py worst_view_largest_region_px`, Cycles CPU, 420 px, holes >= 4/16 px) for one-sided meshes (`BACKFACE_CALIB:257-264`).
- **Bake gates**: `uv_overlap_pct` <= 0.1, `missed_texels_pct` <= 1.0, flipped_faces 0, far-texel share 0.5/1.0/2.0 % (`BAKE_QUALITY`, `03_voxel_line.md:68`); `uv_used_ratio`; `sliver_pct` (min angle < 5 deg;
  pass slivers < 3 % per R8 `:144`, add-on stats box `MESH_LINE_CONVENTIONS:166-168`).
- **Shell probe** `doublewall_probe.py`: grid N=384 per axis, weld 1e-6, hit pattern signs, `first_wall`/`gap`/`total` mm; D2 verdict: >= 20 % rays >= 4 hits AND >= 80 % of 4-hit rays `-+-+`/`--++`;
  T210 gate: first-wall < max(5 mm, 2 x before_median) <= 1 %, `share_odd` <= 1 %, negative-component tris <= 0.1 % (`DOUBLEWALL:34-60,248-254`; `T210:177-180`).
- **Nested LOD check**: LOD k never scores below LOD k+1 by more than 0.005; no same-direction folds at 1 um (and 10 um) weld; back faces <= 1 % of visible px (`F01:96-99`).
- **Tile checks** (`tile_check_v01.py`): planes exact, rims identical, mean 8 mm / p95 20 mm module-to-source stop rule (`07_other_lanes.md:88,70`).
- **Budget rule**: at budget = <= 1.02 x budget (`BUDGET_TOL`, `core/sharp_remesh.py:32`); COLLAPSE corrections <= 3 within 0.5 % or 2 tris; `VOXEL_REL_MIN` 0.002 x S.
- **Review hygiene**: every headline "BEFORE REVIEW" until reviewed; held-out props frozen before building (`F01:100-103,210`); a gate crash needs its own exit code.
- **Cost bars**: offline processing must beat manual work at < 5 min per model (`F01:113-114`); T210 <= 10 min and <= 16 GB peak at <= 32 M tris.
- **Environment**: recipes run from pinned env (python 3.11, numpy 1.26.4, scipy 1.15.2, pillow 13.0.0; `docs/ops/meshline_env_v01.md:7-10`); T210 adds `open3d==0.19.0` (MIT, Embree Apache-2.0, offline only).

## 6. Retopology tools and papers already surveyed, with licence findings

From `R8-ai-retopology.md` (read at source 2026-11-08; no model was run there) and `R3`, `F01`:
- **GREEN**: LATO.2 (arXiv 2607.10623; MIT code + MIT weights, HF `0x4c48/LATO.2`, 200-5,000 vertices, ~8 GB VRAM, pickle `.pt`; its `setup.sh` runs `rm -rf` and builds nvdiffrast = NVIDIA research-only, so use the
  ComfyUI-LATO2 GPL-3.0 wrapper's NumPy path) (`R8:45-46,100-115`); ComfyUI-LATO2 (GPL-3.0, tool only); NeurCross (AGPL, cross-field per shape, no weights); AutoRemesher (MIT; but -13.4 pt on totem); QuadriFlow (BSD-style);
  Instant Meshes (BSD-style); QuadWild/QRemeshify (GPL-3.0); CurioMesh (GPL-3.0) (`R8:52-57`).
- **Parked (Q126), green on paper, BPT-code provenance problem**: DeepMesh (Apache/MIT, 42 min per mesh, no face target), Mesh-Silksong (MIT), MeshMosaic (AGPL; its PartField is NVIDIA NC) (`R8:47-49,170-188`);
  TreeMeshGPT (weights no licence), MeshRipple (no licence): owner call/leaning NO.
- **NO (licence)**: MeshAnything V1/V2, FastMesh (S-Lab 1.0 NC); BPT, Hunyuan3D-Omni/PolyGen (Tencent: "does not apply in the EU"); TriFlow (ADPNCL NC + proprietary MeshLib); EdgeRunner (NVIDIA NC, no weights); QuadGPT,
  QuadLink, TopGen, SQuadGen, CrossGen, SATO (no code/weights; watch SATO and QuadLink); Nautilus, Meshtron, iFlame, ARMesh, MeshXL, Mesh-RFT (`R8:59-64`).
- **Commercial**: Q127 prompted development of a remesher rather than adoption of Exoside Quad Remesher (Indie tier non-commercial).
  R9 lists R3DS/Faceform Wrap as a topology-transfer option (`R9:340-341`).
- **Other methods in use**: Hoppe et al. 1993 "Mesh Optimization" (refit, implemented from the paper, CREDITS.md), Cohen-Steiner/Alliez/Desbrun 2004 VSA (numpy staging `sharp_v01/vsa_v01/`, brief T083, never merged), Light-SQ (MIT, best automatic
  primitive placer 0.88-0.96 built IoU but 754-2294 tris), Hi-TOPS superquadrics, efficient RANSAC (T065 detect), xatlas (MIT), meshoptimizer (simplifier for the 2 M copy), Open3D (MIT) + Embree (Apache-2.0)
  (`F01:244-246`, `PRIM_VOXEL:23-26`, `T210:91-97`). Other tools in the sweep: ai-remesher, DirectionalReMesher, FreeQuad port, qremeshify ABI patch (`RETOPO_TOOLS_v02.md`, upstream offers prepared, NOT sent, owner OK needed).
- Papers-vs-code rule (owner 2026-11-08): code with unusable terms may be re-implemented clean-room from the paper (`CLAUDE.md`); offline tools may be any licence if outputs are commercially usable in the EU. Pickle weights: load only in own env from pinned revision (`R8:165-166`).

## 7. Five bench props (HIGH original paths, tris)

All under `<storage>/game_hi-res/`; read-only; the full copy `bakeref_full_v01/<id>/bakeref_full_v01.glb` has the same triangle count as the HIGH (checked for the barrel: 8,809,230).
1. **oil_barrel** (hard/moulded, lathe, easy case, 0.9 m): `props_high_v02/out/oil_barrel_v01/oil_barrel_textured_00001_.glb`, 8,809,230 tris (4,935,304 verts; 274 MB bakeref). Has T210 outputs `shellclean_v01/oil_barrel*/clean_v01.glb`
   (cleaned 4.43 M tris, 1 component) for before/after. Budget 508/380/124 (T084) or band 3200/1600/500.
2. **wooden_crate** (hard board prop, sharp edges, planks and brackets, 0.8 m): `props_high_v02/out/wooden_crate_v01/wooden_crate_textured_00001_.glb` (31,575,630 tris, 1.2 GB; the largest). Use `bakeref_16M_v01/wooden_crate/` (16.0 M) when RAM-limited. Hand primitive
   H0 reference exists (308 tris, raking .0467, F1 .509) = the sharpness bar; budget 264/188/96.
3. **cooler_box** (moulded hard, handles/latches/through-hole, 0.5 m): `props_high_v02/out/cooler_box_v01/cooler_box_textured_00001_.glb`, 19,196,116 tris (761 MB); T210 final open 2,577 edges; voxel+COLLAPSE VC 1 % raking .0538; budget 598/390/180.
4. **wpn_boat_shotgun_pump** (weapon, thin long parts, 0.9 m, the ladder's best win): `props_raw_v02/chains/wpn_boat_shotgun_pump_v01/3_trellis2/wpn_boat_shotgun_pump_textured_00001_.glb`, 1,239,172 tris (58 MB, the smallest input; fast iteration). VC 0.5 %: IoU .995, raking .0380, F1 .681 at 3200 tris.
5. **shambler** (character, organic, 1.8 m; the case where quad/edge-flow matters): `comfy_output_v01/gpu0/output/shambler_high_textured_00001_.glb`, 3,865,200 tris; ladder 0.5 % IoU .985 raking .0811; budget 5000/2000/1000. Alternatives: `driftwood_totem` 11,756,060 (organic relief; solid-voxel winner) and `board_burnt` 2,194,626 (thick hollow double shell, `props_gen_v03/board_burnt/board_burnt_textured_00001_.glb`) for the shell-pathology case; a kit tile (railing `kit_boardwalk_railing_run`, `kit_tiles_v01/`) for the exact-end-plane case.

## 8. Open questions (for fymesher's designer)

1. Does fymesher consume the CLEANED shell (T210 output; one-sided-safe, ~50 % of tris, loops left open) or the raw double-shell HIGH? T210 is unmerged and unreviewed; its repair rules are provisional.
2. What does fymesher own: remesh only (geo step), or also shell cleanup, UVs (xatlas stays the default?), and bake? R8 says remesher replaces only the geo step; UV, bake, judge stay (`R8:77`).
3. Target is tris, quads (rig/deform) or both? Props need only triangles (R8:84); characters need joint loops (R8:24-28, R9). No free quad lane beat voxel+COLLAPSE (RETOPO_TOOLS_v02).
4. The bar to beat is solid voxel + QEM at equal count on S1 IoU, accuracy, colour MAD and raking MAD/crease F1; sharp-aware simplification (QEM with crease/plane constraints, VSA proxies as hard constraints, refit with normal term) was named
   as the open candidate (`F01:330-334`). Which of these does the Rust core implement first?
5. LOD2 floors: 12-triangle hulls, 96-tri crate LOD2; do far LODs remain primitive/proxy (Q525: LOD3 primitive, LOD5+ simplified primitive, LOD6 card; `T210:176`)? How does fymesher interact with the voxel ladder and the stall guard?
6. Is the gate's `d_backface` (two-sided z-buffer) acceptable as the fymesher's integrity metric given its 99.98 % false signal on voxel lanes? Adopt the culled-hole metric?
7. Sharpness score is calibrated on two board props only; moulded and organic classes still need visual validation. Which cases require a verdict from the maintainer, who alone assesses visual quality?
8. Heavy compute: workstation caps (16-45 GB, one heavy job at a time), remote runs only with maintainer approval; 31 M tris peaks at 20 GB on the remote machine. Rust core + JAX: which device (remote GPUs not allowed for Blender; JAX on the 3090 is not covered by the rule I read)?
9. Licence: fymesher outputs are shipped; any imported weights (LATO.2 etc.) fall under the offline-tool rule + CREDITS/ai-content-log rows; VLM topology painter implies a model/service: service-terms rule (read and quote terms before running) applies.
10. Missing evidence: T084 Step S sweep results (RESULTS_v01.md) and the T086 ladder table were pending in `SHARP_REMESH_v01.md:6-8,177`; the SHARP_RESULT judge is the stand-in. LATO.2 never installed. T210 SHELL_CLEAN_v01.md not written. The hi-res originals have not been surveyed for
    UV island counts/non-manifold counts beyond the 6+3 probed.
