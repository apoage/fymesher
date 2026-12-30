# The UV problem: sources, reuse table and ranked build options (FYM-R3, 2026-12-13; RESEARCH, not a design)

Decision 2026-12-13: check for existing implementations before developing a new mechanism.
Section 0 lists the alternatives for each current or planned mechanism and recommends whether to REUSE or BUILD.

**Rules of this document.** Source ids: `G1-nn` .. `G6-nn` (incl. `G2b-nn`) = entries collected in this lane, `H` =
entry taken over from the parallel source survey (URL re-checked, 44 / 44 HTTP 200); all full entries with their
verification marks are in the tracked companion `docs/research/UV_PROBLEM_v02_SOURCES.md` (section 2 summarises it), `[U..]` / `[B..]` = sources of `docs/research/UV_AND_BAKE_SOTA_2026-12.md`. `[read]` = full text or
source file fetched and read; `[abstract]` = abstract / landing page only. Our own numbers cite the hand-back or file
they come from. No number in this file comes from model memory.

## 0. ALREADY EXISTS: reuse before building

Verdict key: **REUSE** = call / link / port an existing implementation; **BUILD** = nothing fits (reason given). Ids
point to `docs/research/UV_PROBLEM_v02_SOURCES.md`.

| # | mechanism (ours) | exists already? | closest existing implementation (name, URL, licence, language) | what it does that ours does not | verdict |
|---|---|---|---|---|---|
| 1 | wedge attribute quadric collapse, UV seams as protected curves (A3, `seam_mode: locked`) | yes: Hoppe 1999 wedges (G1-03), Garland-Heckbert 1998 (G1-05), meshoptimizer default mode (G1-01) | meshoptimizer `meshopt_simplifyWithAttributes`, github.com/zeux/meshoptimizer, MIT, C++ (Rust crate `meshopt` 0.7.0, MIT OR Apache-2.0); farthing `SeamMode::Strict`, github.com/Azazel-Labs/farthing, MIT-0, Rust (G6-06) | meshopt's default mode is the same rule set (vertex kinds, 3+ wedges = Locked) and its README says it "can get stuck" on many-seam meshes (G1-01): it does nothing better here; farthing carries any number of UV sets, skin weights, morphs | built; REUSE meshopt as a comparator arm, no rebuild |
| 2 | seam sliding (A5, `seam_mode: slide`) | yes: meshopt Seam kind collapses only along its seam loop with the twin wedge (G1-01); Cohen 1998 / Sander 2001 slide along chart boundaries (G1-06, G1-07); Seamless 2017 allows it only if UV-collinear on both sides (G1-08) | meshoptimizer (MIT, C++); SeamAwareDecimater, github.com/songrun/SeamAwareDecimater, MIT, C++ (G1-08) | Seamless: seam straightening pre-pass so more seam edges pass (G1-08). Ours already adds segment-optimum placement, which meshopt does not | built; nothing to replace it; Seamless straightening = optional study |
| 3 | collapse ACROSS a seam / at junctions (stall cause) | yes: Blender Collapse ignores seams and never locks a vertex (G1-02, source read); meshopt `meshopt_SimplifyPermissive` + `meshopt_SimplifyVertex_Protect` (G1-01, verified in meshoptimizer.h 1.3, l.479 / l.496); Hoppe 1996 PM: only junction-to-junction collapses along a curve forbidden, plus a penalty mode (G1-04); farthing `SeamMode::Permissive` + `Gutter::Priced` (G6-06); InstaLOD Optimize: UV boundaries unlocked by default with a Texture importance, "Lock Splits" (lock UV-boundary vertices) is opt-in (H); Unreal FMeshReductionSettings: TextureImportance weight, no seam lock field (H); Seamless seam erasure for the texture (G1-08, code MIT) | meshopt permissive (MIT, C++ / Rust crate); farthing (MIT-0, Rust) | moves junctions (all wedges to the matching target wedges, error summed over wedges); prices island-corner cuts and UV folds instead of refusing them | REUSE: meshopt permissive as arm + port Hoppe 1996's junction rule (experiment X3) |
| 4 | normal term in the collapse cost (A9, `normal_weight`) | yes: Hoppe 1999 (G1-03), Garland-Heckbert 1998 normals in R^(3+m) (G1-05), meshopt attribute weights (G1-01), Unreal reducer normal weight 16 (COMMERCIAL_PIPELINES §2.1) | meshopt `simplifyWithAttributes` (MIT) | per-attribute weights for any attribute stream | built (A9 = Hoppe 1999 as published); no rebuild |
| 5 | stall guard (E1: cost > 4 x median of last 32 AND > 50 % refused) | partly: error-bounded stops are standard; a refusal-rate rule was not found | meshopt `target_error` / `result_error` / `meshopt_SimplifyErrorAbsolute` + per-pass 1.5 x cost cutoff (G6-01, MIT); gltfpack fallback to the sloppy simplifier when "stuck" (G6-02); Godot importer stops the chain when a step removes < 25 % (G6-03, MIT); Simplygon ReductionSettings MaxDeviation / stop conditions (G6-04); farthing escalation (open all, re-rank, delete cheapest part) (G6-06) | a user error bound in model units with the reached error reported; Any / All target combination; escalation before stopping | keep ours (BUILD done) + REUSE an absolute error bound and `result_error` reporting |
| 6 | rule-based chooser keep-UV vs re-unwrap + bake per LOD (LOD1v rules R1-R7) | no automatic per-asset chooser found | farthing `lods --far-from N` (manual), MIT-0, Rust (G6-07); Simplygon pipelines, Unreal HLOD layer types, Unity Asset Transformer LOD guidelines: all chosen by hand (G6-11, G6-12, G6-13) | per-level switch distance from the measured error (farthing `switch_distance_1px`) | BUILD (nothing fits); REUSE farthing's 1-px switch-distance formula |
| 7 | texel-density rule for bake size (R4b: tex^2 / faces >= 64) | yes in other units (texels per metre, screen size), not per triangle | xatlas `texelsPerUnit` (MIT, G6-17); Unreal `TextureSizingType` / `target_texel_density_per_meter` (G6-16); Simplygon `UseAutomaticTextureSize` (G6-15); farthing `texels_per_unit` (G6-08); formula TD = N x sqrt(A_UV / A_3D) (G4-13) | screen-size / per-metre sizing, power-of-two rounding | REUSE the per-metre / screen-size modes; keep our per-triangle floor as a guard |
| 8 | re-unwrap low-poly into few large islands (bake layer) | yes, several with permissive code | xatlas (MIT, C++; PyPI `xatlas` 0.0.11 MIT; crate `xatlas-rs-v2` 0.1.4 MIT) (G2-06, G2-07); uvunwrap (MIT, pure Rust, 0.3.0, 2026-10) (G2-08); farthing `uv::parameterize` + snugly packer (MIT-0, Rust) (G2-09); UVAtlas / Iso-charts (MIT, archived) (G2-04); glTF-Transform `unwrap()` (MIT, TS, watlas = xatlas in WASM, writes any TEXCOORD index, texel density by geometry size; H); InstaLOD UV Unwrap with a post-pass that stitches tiny shells into larger ones (H); Blender Smart UV is what we call now and it fragments (G2-01; 3DCoat's docs say the same of planar automapping: "creates too many islands", H) | chart growing with merge of small charts + LSCM / ARAP + shape packing; self-reported chart counts: uvunwrap 63 charts on a 69K bunny in 0.20-0.56 s; farthing 277 vs xatlas 848 charts on DamagedHelmet (both self-reported) | REUSE: bake-off X1 (no rebuild) |
| 9 | inherit original UVs through the collapse map after free decimation (route C) | yes as a small prototype: Island-Preserving UV Transfer for Simplified Meshes (Hwang, Hong 2025; github.com/suil-hwang/island-preserving-uv-transfer, Python, NO licence file, 2 stars; per README: UV islands by BFS, each simplified face assigned to its nearest original island, barycentric UVs inside the island; H, repo verified via GitHub API); Texture Defragmentation (Maggiordomo, Cignoni, Tarini 2021, CGF; github.com/maggio-a/texture-defrag, GPL-3.0, C++) merges charts and resamples only where needed (H); further parts: successive mapping 1997 (within one patch, G3-02); Liu, Zhang, Yuksel 2025 decimate freely + keep the map, but re-bake (G3-08, no code); Blender Data Transfer modifier: per-face island vote, never splits (G3-10, GPL); xatlas `useInputMeshUvs` repacks input charts (G3-12) | island-preserving UV transfer (no licence = all rights reserved: run as a benchmark only, never copy); texture-defrag (GPL-3.0: study only) | per-face island vote (Blender, Hwang 2025), collapse-history projection (Liu 2025), resample only where needed (texture-defrag) | BUILD our own (no permissively licensed implementation; S on our BVH, experiment X4), benchmark against Hwang 2025's script |
| 10 | carry glTF materials / textures / several UV sets through simplification | yes | gltfpack (MIT, C++: TEXCOORD_1 carried index-only, UV-mirror split, Protect under `-sp`) (G6-02); glTF-Transform `simplify()` (MIT, TS, wraps meshopt) (G6-18); farthing (any number of UV sets, MIT-0, Rust) (G6-06); PMP `decimate()` texture-seam check (MIT, C++) (G6-20) | UV-mirror split before simplification; TEXCOORD_1 kept losslessly by not moving vertices | REUSE (port the UV-mirror split) |
| 11 | glTF LOD chain in one command | yes | Godot `ImporterMesh::generate_lods` (MIT, C++, automatic) (G6-03); Unity 6.2+ Mesh LOD (proprietary) (G6-26); farthing `lods` (MIT-0, Rust, switch distance per level) (G6-07); MSFT_lod extension + Babylon.js loader (G6-27); gltfpack: one ratio per call, no chain (G6-02) | error-derived switch distances; MSFT_lod packaging | REUSE (formula + MSFT_lod output); our chain + chooser stays |
| 12 | PBR bake high-to-low outside Blender | yes, few permissive standalone | farthing `bake_with_host` / `bake_flattened` (MIT-0, Rust: base colour, MikkT normal, ORM) (G6-08); NormalBake (MIT, C#: normal / AO / curvature only) (G6-28); xNormal (free, closed, Windows); Marmoset / Substance (commercial) | in-process bake (no Blender start), correspondence cache, `bake_flattened` copies texels when source materials are images | REUSE: evaluate farthing's bake against our Blender bake before any own baker |

**One finding changes the reuse picture: farthing** (github.com/Azazel-Labs/farthing, MIT-0, pure Rust, crate 0.24.0;
verified via GitHub API in this lane: created 2026-11-13, last push 2026-12-07, 1 star, 1,217 crate downloads) does
UV-aware reduction with strict / permissive seams, priced island cuts, stall escalation, LOD chains, re-unwrap and bake
(G2-09, G6-06..08). It is one month old, one organisation, its benchmarks are self-reported, and its README says "far
levels baked" while its CLI writes far levels without a bake (G6-07). It is a comparator and a source to port from
(MIT-0 needs no attribution), not a dependency to adopt blind.

## 1. The problem, with our numbers

### 1.1 Route A: keep the input UVs while decimating (`run --attributes`)

Mechanism on main (`docs/design/ATTRIBUTES_v01.md` steps 3-3d): per-wedge 5-D Garland-Heckbert quadric over (position,
s x UV) (Hoppe 1999 wedges), UV / colour / material seams are protected curves; in `seam_mode: "slide"` a seam vertex
may slide along its seam, but **junctions (3+ wedges) and seam endpoints are fixed and a collapse with both ends fixed
is refused**; UV flip / stretch guards; 60 deg normal-turn guard; default `normal_fix: "repair"`, `normals: "carry"`.

| measurement (8 textured GLBs x 25 / 10 / 4 %, 6-view lit PSNR @768, 0.2 dB band) | result | source |
|---|---|---|
| main default (`repair + carry`, slide) vs Blender Decimate Collapse (keeps UVs) | **7 W / 2 T / 15 L**, mean 23.92 vs 26.67 dB | FYM-A8v hand-back §6 |
| + Hoppe normal-field wedge quadric, `normal_weight 0.03` (validated on branch, not on main) | **11 W / 1 T / 12 L**, mean 25.73 vs 26.67 dB | FYM-A9 hand-back §(c) |
| budget reached (slide) | 7/8 @25 %, 5/8 @10 %, 3/8 @4 % | FYM-A8v §6 |
| khr-lantern 10 % / 4 % (target 539 / 215) | stalls at 1,102 faces, 20.48 dB vs Blender 31.73 dB at 1,112 | FYM-A8v §6 |
| khr-lantern stall tail | last 38 faces of the refuse arm cost 5.49 dB; last collapse 1,772x the pre-stall marginal error | FYM-A8v §7 |
| si-shuttle-discovery (150k faces, 8,350-chart atlas) | 45,744 faces at EVERY budget (targets 37,500 / 15,000 / 6,000), 22.49 vs 31.44 dB | FYM-A8v §6; ATTRIBUTES_v01 step 3c |
| khr-chair-damask 10 % / 4 % | 1,010 faces (targets 998 / 399), 14.31 vs 20.27 dB | FYM-A8v §6 |
| khr-boombox 4 % | 343 faces (target 241), 10.27 vs 16.75 dB | FYM-A8v §6 |
| what still stalls after normal-only creases go by cost | UV-seam junctions: lantern 170, shuttle 14,865 | ATTRIBUTES_v01 step 3c |
| stall guard (FYM-E1, branch): stops on cost jump + refused share | lantern 1,212 -> 1,290 faces, 20.49 -> 27.33 dB; still L vs 32.27 dB | FYM-E1 hand-back §4 |
| our cracks vs Blender | 0 opened seams on 24/24; Blender opens seams on 22/24 (e.g. 3,331 open 3D edges on fox) | ATTRIBUTES_v01 step 3b |

Reading: where the budget is reached we are near Blender (most W / T cells); the 12-15 losses concentrate on cells
where seams + junctions stall the collapse (lantern, shuttle, chair, boombox @4 %) or where support-loop normals are
collapsed (cone, lantern @25 %; fixed by the normal quadric in A9). Blender reaches the budget because it does not
keep seams closed (22/24 cells open seams).

### 1.2 Route B: re-unwrap the low mesh and bake (`scripts/bake/`)

Mechanism: Blender `smart_project(angle_limit = 66 deg, island_margin = max(0.002, 2 x margin_px / size))`
(`scripts/bake/_blender_bake.py:368-378`), margin 8 px, Cycles bake selected-to-active.

| measurement | result | source |
|---|---|---|
| Smart UV islands on router output | brief / FYM-LOD1v said 37,488 and 74,984 islands; **those count faces, not islands** (the counter unions glTF vertex indices and the baked GLB has one vertex triple per face). Recounted in this lane (weld by position + UV, union over shared edges, `$TMPDIR/islands.py`, rc 0): Lincoln @25 % 37,500 faces -> **2,252 islands, 1,187 of them single triangles**, largest 4,522; Shuttle @50 % 74,999 faces -> **18,127 islands, 9,417 single** (G2-01 found 2,252 / 18,136) | FYM-LOD1v §4; this lane |
| UV area used | 0.0543 / 0.0013 -> 1.5 / 0.018 active texels per triangle at 1024 px; at the SAME 2,252 islands Lincoln's area grows 0.054 / 0.137 / 0.271 at 1024 / 2048 / 4096 px while `island_margin = max(0.002, 16 / size)` falls 0.0156 / 0.0078 / 0.0039: the loss is fragmentation x a fixed 8 px margin | FYM-LOD1v §4; G2-20 |
| geometry is not the cause | router geometry beats keep-UV geometry on mean_vis (6.5e-5 vs 9.6e-5 Lincoln @25 %; 2.8e-5 vs 6.4e-5 Shuttle @50 %); keep-UV geometry stripped of its UVs and Smart-UV-baked follows the same curve ("kbake 30.63 -> 43.60 dB and 17.11 -> 30.20 dB") | FYM-LOD1v §4 |
| resolution needed | Lincoln: 1024 -> 34.20, 2048 -> 42.63, 4096 -> 44.26 dB; Shuttle: 18.77 / 25.15 / 32.66 dB (uv_area still 0.0175) | FYM-LOD1v §4 |
| router rule added | `R4b_texel_starved`: keep UVs if (tex^2 / target faces) < 64 | FYM-LOD1v §4 |
| mixed OPAQUE + BLEND materials | bake promotes the single baked material to BLEND: gas-stove 9.81 dB vs keep-UV 35.47 dB | FYM-LOD1v §8 |
| our own structure-to-UV spike (python) | fewer charts than Smart UV / xatlas 11/11, but 6-model PSNR 39.49 dB vs Smart UV 39.84 / xatlas 40.00 | UV_SPIKE_v01 §3 |
| game line (earlier) | xatlas kept on 27/30 LOD rows over Smart UV; Smart UV 1.47 % overlap vs xatlas 0.0006 % | UV_AND_BAKE_SOTA A.7 |

### 1.3 Also open

Second UV set (lightmap UV2) for engines; texel-density control per LOD; mixed opaque / blended materials in one atlas;
UVs on quad output (our quad recipes emit no UVs); rigged characters (seams at joints, skin weights as attributes).

### 1.4 What the earlier in-repo research covers and what it misses

`UV_AND_BAKE_SOTA_2026-12.md` (66 UV + 45 bake sources) covers unwrapping (Blender, xatlas, UVAtlas, LSCM / ABF++ /
SLIM / BFF, OptCuts, PartUV with its Blender table, learned seam models), packing (Box Cutter, AAAtlas, TABI), reuse /
stacking, the bake recipe and the claim that a bake is a BVH query; it names Hoppe 1999, Seamless 2017, Sander 2001 and
meshoptimizer only in one bullet as "UVs through decimation". `COMMERCIAL_PIPELINES_2026-12.md` read Unreal's reducer
(wedges, seams penalised not locked, pairs keyed by position), Nanite (group borders locked) and ProxyLOD / mesh
approximation (UVAtlas / xatlas + bake). `UV_SPIKE_v01.md` measured our python structure-to-UV unwrapper vs Smart UV and
xatlas (negative on PSNR). `PROTECTED_DECIMATION_v01.md` and `LIT_SWEEP_v01.md` are about geometry, not UVs. **Missed:**
(1) HOW the winning tools collapse at seams and junctions (Blender's collapse source, meshoptimizer's vertex-kind table
and its permissive mode, Seamless's legality conditions) — the question route A needs answered; (2) WHY Smart UV gives
one island per face on remeshed output, and the cheapest few-island unwrap; (3) route C (free decimation, then inherit
the input UVs through the collapse map: MAPS, successive mapping, successive self-parameterisation); (4) gutter-per-mip
rules, how engines make UV2, and atlas metrics with formulas; (5) public UV datasets; (6) existing tools for the
mechanisms we built (stall guard, keep-vs-bake chooser, glTF LOD chains, non-Blender bakers).

## 2. Annotated bibliography (by group)

Full entries (citation, URL, code + licence, what it does, input, numbers with table / page, route, cost) are in
`docs/research/UV_PROBLEM_v02_SOURCES.md`. Counts (entries / of which abstract or landing page only):

| group | entries | abstract only | key entries |
|---|---:|---:|---|
| 1 seam-aware simplification (route A) | 15 | 2 | G1-01 meshoptimizer vertex kinds + permissive mode (source read); G1-02 Blender Collapse (source read); G1-04 Hoppe 1996 junction rule; G1-08 Seamless + SeamAwareDecimater (MIT); G1-07 Sander 2001 |
| 2 unwrappers, segmentation, packing (route B) | 20 | 1 |
| 2b unwrappers in depth: commercial / DCC, learned 2024-2026, multi-layer UV practice | 25 | 0 (several fields from search snippets, marked) | G2-01 why Smart UV fragments (source read + recount); G2-06/07 xatlas + bindings; G2-08 uvunwrap; G2-09 farthing / snugly; G2-14..16 MeshTailor / MeshQuery / DreamUV (no code) |
| 3 UV transfer, atlas-free (route C) | 17 | 1 | G3-02 successive mappings; G3-05/06 successive self-parameterisation; G3-08 Liu-Zhang-Yuksel 2025; G3-10 Blender Data Transfer; G3-12 xatlas `useInputMeshUvs` |
| 4 texel density, gutter, lightmap UVs, metrics | 13 | 3 | G4-01/03/04 Unity / Godot / Unreal UV2; G4-07 Sander 2001 stretch formulas; G4-10 Shay 2022 artist-comparison metrics; G4-13 texel density |
| 5 datasets | 11 | 2 | G5-08 Shay-Solomon-Stein artist-UV set (18,391 meshes); G5-04 Poly Haven (CC0); G5-01 Khronos samples (per-model licences) |
| 6 existing tools for the owner-note mechanisms | 30 | 0 | G6-01/02 meshopt stop + gltfpack; G6-03 Godot LODs; G6-06..08 farthing; G6-15/16 auto texture size; G6-28 NormalBake |
| H taken over from the source survey (only entries not already in G1-G6) | see SOURCES §H | | Island-Preserving UV Transfer 2025 (route C prototype), Texture Defragmentation 2021, SeamFlow 2026, GraphSeam 2020, InstaLOD Optimize + UV docs, UE FMeshReductionSettings, glTF-Transform `unwrap()`, RWTT, TexVerse, The Witness lightmap post |

## 3. Candidate approaches compared

Failing cells (FYM-A8v §6, default `repair + carry`, slide; ours / Blender dB at our face count): lantern 10 % and 4 %
20.48 / 31.73 (stall 1,102 faces); shuttle 25 / 10 / 4 % 22.49 / 31.44 (stall 45,744); chair 10 % and 4 % 14.31 / 20.27
(stall 1,010); boombox 10 % 17.40 / 18.45 and 4 % 10.27 / 16.75 (stall 343); water-bottle 4 % 16.80 / 17.52; diane 4 %
21.05 / 21.35; cone 25 / 10 % and lantern 25 % (support-loop normals; A9 turns them into wins). The "upper bound" column
is the gap to Blender on the cells the approach addresses; no approach below has been measured on our cells yet.

| id | approach | route | addresses cells (why) | upper bound | build cost | reuses | licence | risk |
|---|---|---|---|---|---|---|---|---|
| A-j | movable junctions: a junction may collapse along one of its own seam edges onto a degree-2 seam neighbour when wedges map 1:1 (Hoppe 1996 rule; meshopt Complex collapse) | A | lantern, shuttle, chair, boombox @4 % (170 / 14,865 locked junctions are the floor, ATTRIBUTES step 3c) | lantern +11.25 dB, shuttle +8.95, chair +5.96, boombox +6.48 | M (3-5 worker-days, Rust, `attrs/decimate.rs`) | rule from G1-04; reference code meshopt `getComplexTarget` (MIT) | own code | chart corners move -> UV stretch at junctions; must keep 0 flips / 0 opened seams |
| A-p | penalty instead of refusal in an escalation pass after the queue stalls (Hoppe 1996 §4.6; Simplygon importance; farthing escalation) | A | same stalled cells; only after E1's guard fires | same as A-j | S-M (2-4 days) | G1-04, G6-06 | own | trades UV fidelity for budget; needs a UV-stretch bound |
| A-m | meshopt `simplifyWithAttributes` + `meshopt_SimplifyPermissive` (Protect only on chosen seams) as a comparator arm | A | all 24 cells | as A-j | S (1-2 days: crate `meshopt` 0.7.0 MIT OR Apache-2.0, or gltfpack binary) | meshopt (G1-01) | MIT | does not report opened seams; we score them ourselves |
| A-f | farthing reducer (`SeamMode::Permissive`, `Gutter::Priced`) as a comparator arm | A | all 24 cells | as A-j | S (1-2 days, Rust crate) | farthing (G6-06) | MIT-0 | young project, self-reported numbers |
| A-s | Seamless seam straightening pre-pass (changes the parameterisation so more seam collapses are legal) | A | shuttle (8,350 charts) | shuttle +8.95 dB | L (> 7 days; C++ reference) | SeamAwareDecimater (MIT) | MIT | changes UVs -> needs texture re-sampling (seam erasure) |
| B-x | replace Smart UV with xatlas / uvunwrap / farthing `parameterize` in `scripts/bake/` (bake onto given UVs with `--unwrap none`) | B | every bake-route cell; texel starvation on Lincoln / Shuttle (2,252 / 18,127 islands) | Lincoln @25 % 1024 px: 34.20 -> up to 44.26 dB (4096 px value, FYM-LOD1v §4) | S (1-2 days, python wheels) | G2-06/07/08/09 | MIT / MIT / MIT-0 | chart count on noisy remesh unknown until measured |
| B-m | gutter from the mip rule instead of a fixed 8 px: g = max(4, 2^(k+1)) texels for mips 0..k + full dilation | B | all bakes at 1024 px | Lincoln uv_area 0.054 (8 px) vs 0.137 at the 2048 margin (G2-20) | S (< 1 day) | G4-04..06 (rule derived in this lane, not cited) | n/a | bleeding at deep mips if k is set too low |
| B-p | part-based split with a stretch bound (PartUV recipe without its neural part model) | B / UV0 | readable UV0 on generated meshes | PartUV Table 1: 2.8-28x fewer charts than Blender (UV_AND_BAKE_SOTA [U17]) | M | OpenABF Apache-2.0, BFF MIT | Apache / MIT | needs our part tree |
| C-1 | free decimation, then per output face: closest input point at corners + interior samples, chart vote, inherit input UVs if one chart and texture deviation < tol; straddling faces baked into a small new atlas region | C | every stalled route-A cell (no seam constraint during collapse) and keeps the original texture | as A-j, minus straddler loss | S (2 days on `bvh.rs`) + S-M for the straddler bake | xatlas `AddUvMesh` repack (G3-12); APS deviation metric (G3-03) | own + MIT | share of straddling faces unknown (no published number, G3 key answer) |
| C-2 | as C-1 with collapse-history local projection instead of global closest point (Liu-Zhang-Yuksel 2025) | C | thin shells / concave regions where closest point picks the wrong side | as C-1 | M (3-5 days) | G3-08 (no code) | own | more code in the decimator |
| C-3 | cut straddling faces along the mapped seam polyline | C | removes the straddler bake | as C-1 | M (5-7 days) | G3-14 | own | robustness of the cut |

## 4. The unwrapper (research priority)

The project keeps its own UV-layer design: a human-readable artist-style **UV0** and, separately, a machine-efficient
packed **UV1** (bake / lightmap). This section ranks what to plug into each layer; it does not replace the design.

### 4.1 Why Smart UV fails on our meshes (source read, G2-01)

Smart UV assigns each face to the nearest of K projection directions by normal alone, projects without relaxation, and
an island is a connected run of same-direction faces. On curved or noisy remeshes the direction boundaries are ragged:
Lincoln @25 % -> 2,252 islands (1,187 single triangles), Shuttle @50 % -> 18,127 (9,417 single) (recount §1.2). With a
fixed 8 px gutter per island the used UV area is 5.4 % at 1024 px. Blender's `uv.unwrap` (ABF / LSCM / Minimum Stretch)
cannot replace it alone: on a watertight mesh with no marked seams the closed chart is dropped (G2-02).

### 4.2 Shortlist

| layer | candidate | seams | numbers (source's own) | code / licence | call or port |
|---|---|---|---|---|---|
| UV1 | xatlas | chart growing (normal deviation, roundness, straightness, seam weights), LSCM per chart | MeshQuery Table 1 (independent): 355.5 / 885.0 charts mean on Substance-50 / Toys4K-50 vs Smart UV 162.6 / 151.6; AssetGen: 4.70 s serial per asset (G2-06, G2-15, G2-18) | MIT; PyPI `xatlas` 0.0.11; crate `xatlas-rs-v2` 0.1.4 (C++ via cc) | CALL (S) |
| UV1 | uvunwrap | xatlas-style growth on smoothed normals + merge of small charts, LSCM + ARAP, split on flips / overlap / area distortion, shape packing | README (self-reported, M2 Pro, 1024², 2 px): bunny 69K tris 63 charts 0.20-0.56 s 62 %; Armadillo 100K 248 charts 60 %; Nefertiti 100K 459 charts 64 % (G2-08) | MIT, pure Rust, also PyPI wheel; 0.3.0, created 2026-10-18, 1 star | CALL (S); adopt as crate only after X1 |
| UV1 | farthing `uv::parameterize` + snugly | LSCM + ARAP, split / merge under stretch limits, exact overlap test | BENCHMARKS.md (self-reported): charts farthing / xatlas DamagedHelmet 277 / 848, Duck 12 / 42, Lantern 163 / 286; utilisation 0.697 / 0.457 on DamagedHelmet (G2-09) | MIT-0, Rust | CALL (S-M) |
| UV1 | Blender Smart UV 80-89 deg + `pack_islands(shape_method='CONCAVE', margin_method='FRACTION')` | normal clustering | none (G2 key answer: recovers gutter, not island count) | Blender (external GPL program) | fallback only |
| UV0 | PartUV recipe (part tree -> ABF++ per part -> split while area stretch > 1.25) | parts | Table 1 vs Blender Smart UV: 48.6 vs 1,360 charts (Common), 545 vs 1,509 (PartObjaverse-Tiny) [U17] | Apache-2.0 + NVIDIA non-commercial PartField | PORT the recipe (M) with our parts |
| UV0 | Unity Asset Transformer (ex-Pixyz) `segmentMesh` -> `unwrapUV` -> `repackUV` | documented step by step: sharp edges -> feature curves (DFS, kept if sharp on average and long enough) -> distance field to curves, local maxima = seeds -> grow clusters from seeds, merge when they meet near their seeds -> extra seed-to-border cut for low border/area ("sock") clusters; flatten ARAP or ABF++ | none (G2b-09) | commercial SDK; algorithm documented | PORT the algorithm (M) |
| UV0 | Unreal AutoUV PatchBuilder | over-segment into small patches, greedy region-merge under stretch, compactness and normal-deviation caps, optional group constraint; "supports large models, such as Nanite" | none (G2b-08; member list from a search snippet) | Unreal EULA | PORT the idea (M); our feature-line / material groups = the group constraint |
| UV0 | SideFX Labs Auto UV, C4D Automatic UV (licensed Ministry of Flat tech), RizomUV, Maya Auto Seams | AO-biased seam cost (Labs); cylinder / cone / strip recognition, stack identical + mirrored islands (C4D) | none (G2b-02, -03, -05, -06) | commercial / closed | STUDY ONLY: feature checklist |
| UV0 ref | Ministry of Flat CLI (Steenberg) | fully automatic, "more than 20 topology types", quad merge, island rotation; headless CLI, OBJ in | none published (G2b-01) | closed; free licence allows commercial unwraps, forbids redistribution / SaaS / AI training | benchmark arm only (owner-installed), never bundled |
| UV1 | learned near-rectangle super-patch packing (Yang et al., TOG 2023) | n/a (packer) | Table 1 avg packing ratio, General set: xatlas 0.688 vs 0.776; 784 charts: 4.68 s vs 278.87 s (G2b-15) | no code | STUDY; the non-learned grouping step is PORTable (M) |
| all | flip check + fallback | n/a | Blender Smart UV left 246 flipped triangles on 11 / 25 generated assets (arXiv 2606.10050, G2b-16) | n/a | BUILD (S): every UV layer is validated, failures fall back |
| UV0 | SeamFlow / MeshQuery / DreamUV / MeshTailor / SeamGPT / ArtUV (learned or agentic seams) | learned edge probabilities / agent programs / generated layouts | SeamFlow Table 1 (H): islands Blender 202.8 / xatlas 178.0 / PartUV 47.4 / SeamFlow 28.72 / artist GT 21.2, user study 61.0 % pick SeamFlow; MeshQuery Table 1: 19.6 charts vs artist 19.5 on Substance-50, ~11.8 min per mesh (G2-15) | no code for any of them | STUDY ONLY: they set the artist-level target |

Professional-artist study: Hunyuan3D Studio (arXiv 2509.12815, §7, Table 6): 20 professional artists, 5-point scale,
Boundary / Editability: xatlas 3.30 / 3.09, SeamGPT 4.00 / 4.02; on hard-surface Fandisk xatlas wins (4.42 / 4.42 vs
4.37 / 4.32); no artist-made arm, so it shows "better than xatlas", not "better than artists" (G2b-14). Gap no tool
fills (G2b key answer): artist-like seams + straightened, 90-degree-aligned islands + symmetry stacking + guaranteed
flip-free output + permissive headless licence + readable UV0 and packed UV1 in one step.

### 4.3 How UV quality is measured against artists (defines "superhuman")

Only one fetched source scores an unwrapper against artist UVs with a released dataset: Shay, Solomon, Stein 2022
(G4-10, G5-08): 11,913 cut + 6,478 uncut meshes from 337 artist sources, per-mesh licences in the supplement. Its
measures (mesh and UV scaled to area 1; σ1, σ2 = singular values of the per-triangle map): max area distortion
max (A/A_uv + A_uv/A - 2); max angle distortion max (σ1/σ2 + σ2/σ1 - 2); average angle discrepancy; symmetric Dirichlet
½(σ1² + σ2² + σ1⁻² + σ2⁻²) area-weighted; required resolution max_T max(1/σ1, 1/σ2) with the UV fit to the unit
square; flipped %; mesh cut length; artist cut-length excess max(0, C - C_artist); artist correlation. Add RWTT's scale-free atlas measures (Maggiordomo et al. 2020; tool TexMetro; H): UV occupancy (texels strictly inside a UV triangle / all texels) and atlas crumbliness (sum of chart perimeters / perimeter of one circle of the total chart area, lower bound 1), which measure exactly our fragmentation problem. Add Sander 2001's
L2 / L∞ stretch and stretch / packing / texture efficiency (G4-07), chart count, single-triangle charts, and texels per
triangle at the bake size. Other artist-referenced tables: SeamFlow (islands, angle distortion, seam dihedral, user
study; H), MeshQuery (charts, seam length vs artist on Substance-50; G2-15), DreamUV (vs artist on a Lightspeed test
set; G2-16). **Operational definition proposed for fymesher**: an unwrapper is "superhuman" on a set when, against the
artist UVs of the same meshes, it is at least equal on chart count and cut length AND better on max angle distortion
and required resolution on more than half of the meshes, with 0 flips and 0 overlap. No source reports that for an
open-code unwrapper today.

### 4.4 Multi-layer UV outputs (readable UV0 + packed UV1)

Engines already expect two layers: Unreal builds lightmap UVs by REPACKING the charts of an existing channel (FLayoutUV,
COMMERCIAL_PIPELINES §2.5; G4-04); Unity CUTS its own UV2 (Hard Angle 88 deg, Angle Error 8 %, Area Error 15 %, Pack
Margin 4 px at 1024; G4-01, G4-02); Godot cuts UV2 from scratch with xatlas (padding 1, block align, texel size 0.2;
G4-03). glTF carries TEXCOORD_1 and gltfpack keeps it untouched (G6-02). So UV1 can be: (a) xatlas / uvunwrap from
scratch (Godot / Unity style), or (b) UV0's charts repacked at fixed texel density (Unreal style; xatlas
`useInputMeshUvs` / `AddUvMesh`, uvunwrap `existing_uvs`). Option (b) keeps one seam set for both layers. The closest published version of our two-layer plan is Unity Asset Transformer's "Recommended UV Pipeline" (G2b-21): UV0 merged by visibility-weighted affine island merging with 90-degree rotation steps and sized to real-world units; UV1 repacked from the PRE-merge charts ("merged islands are elongated and pack poorly"), [0,1], no overlaps; AO / normals baked into UV1. Simplygon's ChartAggregator repacks source charts into a unique UV1 with `SeparateOverlappingCharts` / `SplitMirroredCharts` (G2b-10): the case of stacked or mirrored UV0 islands, which our opt-in `--fold` creates. Output contract: glTF TEXCOORD_0 = UV0, TEXCOORD_1 = UV1, baked maps with `texCoord: 1` (G2b-25).

## 5. The 5 experiments to run first (ranked by expected gain per cost)

**X1. Unwrapper bake-off for UV1 (S, 2 worker-days, python + Blender bake; reuses xatlas-python MIT, uvunwrap wheel
MIT, farthing MIT-0).** Inputs: the FYM-LOD1v step-3 router meshes (Lincoln @25 %, Shuttle @50 %) and the 6 held-out
LOD1v models at 25 / 10 %. Arms: Smart UV 66 deg (today), Smart UV 89 deg + concave pack, xatlas (`maxIterations` 4,
padding 8, resolution = size), uvunwrap defaults, farthing `parameterize`. Every arm passes a flip / overlap check first;
a failing arm is scored as failed (Smart UV leaves flips on generated assets, G2b-16). Write each arm's UVs into the low GLB and run
`scripts/bake/bake.py --unwrap none --size 1024`, lit 6-view PSNR with the LOD1v harness. Report per arm: islands,
single-triangle islands, Sander L2 / L∞, packing efficiency, texels per triangle, unwrap time, PSNR. **Pass:** one arm
reaches >= 40.2 dB on Lincoln @25 % at 1024 px (Smart UV 34.20; keep-UV 40.76) and loses <= 0.2 dB to Smart UV on no
other cell, unwrap <= 10 s per mesh; then it replaces Smart UV in `scripts/bake/` and `R4b_texel_starved` is re-fitted.

**X1 result (FYM-X1b, 2026-12-13; UV quality only, without baking or PSNR).** Run as a UV-quality comparison
instead of the bake-off above: 16 meshes (6 public models x 500 / 2,000 triangles + 4 primitives), 10 arms (Smart UV 66
/ 80+pack / 89+pack, xatlas defaults / tuned, uvunwrap, Blender sharp-edge seams + ABF / Minimum Stretch, farthing raw
and its post-hoc V-flipped variant), one metric
implementation (`scripts/uv/uv_metrics.py`), ranking rule fixed before the run. Winner **uvunwrap 0.3.0**: 0 flips and
0 overlaps on 16 / 16, best on 13 / 16, median 47.5 islands / 12.5 single-triangle islands / stretch L2 1.002 / packing
0.69, ~0.04 s; loses on border axis-alignment (free island rotation) and on single-triangle islands to xatlas-tuned
(median 9.5). Smart UV 66 overlaps inside islands on 10 / 12 public meshes; raw xatlas mirrors whole charts on 16 / 16.
farthing-cli 0.24.0 writes glTF UVs V-mirrored (all faces flipped, disqualified); V flipped back post hoc it has the fewest islands (median 31 vs 47.5) and wins 9 / 16 meshes but overlaps on 2. Wired in as the opt-in `scripts/uv/unwrap.py` (TEXCOORD_0 or `--set 1`, check + Smart UV
fallback); numbers and limits in `scripts/uv/README.md`. Not done here: the bake / PSNR pass criterion above, artist UVs
(X2).

**X2. Artist-comparison scorer + unwrapper table for UV0 (M, 3-4 worker-days, python; reuses the Shay 2022 measure
definitions, no code to port; datasets Poly Haven CC0 + Khronos CC0 / CC-BY subset, Shay set if its download is
reachable; TexVerse's CC0 + CC-BY part (705,214 Sketchfab objects with artist UVs, dataset card per-object licences, H) and RWTT (568 photo-reconstructed models, per-model permissive licences, H) for scale).** Build `scripts/uv/score_uv.py` with the §4.3 measures (closed form per triangle) and run artist UV0 vs
xatlas, uvunwrap, farthing, Blender Smart UV, Blender seams-by-angle + Minimum Stretch, our U4 spike and, if the owner
installs it, Ministry of Flat's CLI (benchmark only, licence forbids bundling) on >= 30 meshes with artist UVs. The
next UV0 lane after X2 ports the documented Pixyz `segmentMesh` scheme + PatchBuilder merge caps (G2b-08, G2b-09) and is
scored on this table. **Pass:** the scorer reproduces 3 hand-computed fixtures exactly (unit square, sheared triangle,
flipped triangle) and the table exists for >= 30 meshes; it states per arm W / T / L vs artist on every measure. This
table is the "superhuman" bar every later unwrapper lane must beat.

**X3. Route A comparator arms + movable junctions (S for the arms, M for our rule; reuses meshopt crate 0.7.0 MIT OR
Apache-2.0 with `meshopt_SimplifyPermissive`, farthing reducer MIT-0, Hoppe 1996 junction rule).** First run meshopt
permissive (Protect on no vertex / on UV-seam vertices) and farthing Permissive + `Gutter::Priced` on the 24 A8v cells
with the A8 harness, scoring PSNR, faces, opened seams, UV flips and Sander L∞ on the output UVs. Then, if a permissive
arm wins >= 3 of the 10 stalled cells, implement the junction rule (A-j) in `attrs/decimate.rs` behind
`seam_mode: "slide_junctions"`. **Pass:** >= 9 / 10 stalled cells reach budget within 2 %, 0 UV flips, 0 opened seams,
and the W / T / L vs Blender improves from A9's 11 / 1 / 12 with no cell losing > 0.2 dB vs A9.

**X3 result (2026-12-13, FYM-X3, `out/seamstall_v01/`, measurement only).** Run on the 24 cells with the A8 / E1v
harness plus seam-band PSNR and an independent flip / crack check; meshoptimizer v1.3 (tag `v1.3`, MIT) through a
ctypes driver over the C++ source, farthing not run. Stalled cells on current main: 8 (chair@10 % now ends at 1,016
for 998, inside 2 %). Arms vs Blender (W / T / L, budget reached): ours `7/2/15`, `16/24`; meshopt default `10/0/14`,
`18/24`; meshopt permissive `11/0/13`, `24/24` (UV flips on 23/24 cells, seams opened on 17/24; with Protect on all
UV-seam vertices `11/0/13`, `20/24`); meshopt with `target_error 0.01` stops far above budget (`6-7/24`); our existing
`protect_seams: false` `10/3/11`, `20/24`, 0 UV flips (no new mechanism was needed for the "movable junctions" arm);
Blender's real rule (its glTF import leaves every seam an open boundary: each chart decimates on its own) replayed as
`ours_split` `7/3/14`, `22/24`, seams opened on 24/24 cells. Pass line above not met by any arm (best stalled-cell
reach without UV flips: `4/8`). The seam lock is the stall cause, not the main loss cause: 8 of the 15 losses are at
equal face count, `protect_seams: false` recovers 4 losses (3 of them non-stalled), and lantern@10 / shuttle@25 reach
budget and still lose. Full tables: `out/seamstall_v01/table.md`, `verdict.md`, `rule_table.md`.

**X4. Route C prototype: inherit UVs after free decimation (S, 2 worker-days, python on the CLI's output + our BVH;
no permissively licensed implementation exists, §0 row 9: Hwang & Hong 2025 has no licence, texture-defrag is GPL-3.0).** Decimate the 10 stalled cells with `--attributes`
off (free), map output corners + 7 interior samples per face to the input by closest point with a normal check, vote
the chart, inherit UVs where all samples agree and the texture deviation (APS, G3-03) is < 1 texel at 1024 px; count
straddling faces; bake only the straddlers into a new region with xatlas `AddUvMesh` repack. Baseline arm: Hwang & Hong 2025's `uv_transfer.py` (nearest-island assignment) run locally on the same outputs (benchmark use only, the repo has no licence). **Pass (go / no-go):**
straddling faces <= 10 % of output faces on >= 7 / 10 cells and PSNR >= the A9 keep-UV value on >= 7 / 10 cells; else
record the straddler share as the negative result.

**X5. Mip-aware gutter + texel-density sizing in the bake script (S, 1 worker-day; reuses xatlas `texelsPerUnit`,
Unreal / Simplygon automatic-size ideas, formula TD = N x sqrt(A_uv / A_3D), G4-13).** Replace the fixed 8 px margin
with g = max(4, 2^(k+1)) texels for the declared mip count k and choose N from a px / m target, keeping R4b's
64 texels / triangle floor. **Pass:** on the X1 winner, uv_area rises >= 1.5x at 1024 px on Lincoln with 0 bleeding
texels at mip k in a rendered mip-chain check.

## 6. Open questions for the owner

1. **farthing** (MIT-0 Rust, one month old) overlaps fymesher's LOD / UV / bake scope. Benchmark it as a comparator
   (X1, X3) and port code from it (MIT-0 needs no attribution)? Recommended: yes to both, no dependency until it is
   older than 6 months.
2. **External dependencies for X1**: pip wheels `xatlas` (MIT, C++ inside) and `uvunwrap` (MIT) in a venv under
   $TMPDIR for the experiment; for the product, prefer a Rust crate (`xatlas-rs-v2` needs a C++ compiler at build time;
   `uvunwrap` is pure Rust). OK to add one of them to `Cargo.toml` after X1?
3. **Route A semantics**: movable junctions (X3) let chart corners move, which adds UV stretch at corners (meshopt and
   Blender accept that; Seamless / Sander do not). Accept bounded stretch (Sander L∞ <= a set value) in exchange for
   reaching the budget?
4. **Datasets**: the Shay 2022 artist-UV set has per-mesh licences (supplement not reached); PartObjaverse-Tiny is
   CC-BY-NC; ABO's page says CC BY 4.0 but the archive licence is unchecked (G5 entries). Use only CC0 / CC-BY meshes in
   committed tests, NC ones only for local measurement?
5. **Unlicensed / GPL references**: Island-Preserving UV Transfer (route C prototype) has no licence file; may a lane run
   it locally as a benchmark arm (no copying, no redistribution)? texture-defrag is GPL-3.0: study only?
6. **PartUV**: its PartField preprocessing is under an NVIDIA non-commercial licence; port the recipe only (our own
   part tree), never the code?

## 7. Not reached / blocked

InstaLOD docs (no public page found); Unreal `MeshSimplifier` source (licensee-only; COMMERCIAL_PIPELINES has an
earlier source read); Trettner 2020 body (403); Praun 2001 and Kraevoy 2004 papers; Castaño's lightmap blog (HTTP 500);
polycount "Edge padding" wiki (refused), so the gutter rule in B-m / X5 is DERIVED in this lane, not cited (the source survey reached The Witness post: 1-texel gutter for lightmaps because they are mostly magnified, "with mipmaps a larger gutter would be needed", no number; H); Yoshizawa
2004; Box Cutter PDF (404); Simplygon pipeline overview (404); Houdini LOD / Labs baker pages; Unreal Bake Textures
page; Shay 2022 supplement (per-mesh licences). Per-group lists: the "Blocked / not reached" sections in
`UV_PROBLEM_v02_SOURCES.md`.
