# UV mapping and baking: state of the art vs Blender (FYM-R2b, 2026-12-06; RESEARCH, not a design)

Research scope: keep Blender for UV mapping and baking unless published results show a better method, and
investigate whether function search can automate artist-quality UV layouts with texture reuse and per-LOD
texel density without building a rendering engine.

**Rules of this document.** Every outside claim carries a source number: [Un] = UV source list, [Bn] = bake source list,
both at the end; every listed source was fetched on 2026-12-06 (blocked pages are listed separately and never cited for
content). Numbers are the authors' own unless marked "third-party". Model knowledge is tagged **[unverified]**. Numbers
from our own measurements cite the hand-back or doc they come from. Companion: `docs/research/COMMERCIAL_PIPELINES_2026-12.md`
(what Unreal, Simplygon etc. do for UVs and bakes inside their LOD pipelines).

## 0. Short answers

- **(A) UV mapping.** Blender (4.3+: angle-based, conformal/LSCM, Minimum Stretch/SLIM unwrap; 3.6+ exact-shape packer)
  is enough for flattening and packing at normal density. Published methods clearly beat it in three places, all
  implementable: (1) **chart segmentation on generated / noisy meshes** (PartUV, SIGGRAPH Asia 2025: 2.8-28x fewer charts,
  31-63 % shorter median seams than Blender at about equal area distortion, third-party-measured Blender baseline in the
  same table [U17]); (2) **UVs that survive decimation and serve several LODs** (Hoppe 1999 wedges [U51], Seamless 2017
  [U50], Sander et al. 2001 shared atlas [U60], meshoptimizer attribute simplification [U53]); (3) **texel density as a
  target** (Blender has none; xatlas `texelsPerUnit` [U7]). Texture reuse takes two forms: stacking
  identical / mirrored islands is a solved tool feature (Houdini UV Layout [U37], UVPackmaster [U42], Zen UV [U45]);
  DETECTING repetition / symmetry on arbitrary meshes has papers without maintained official code (Mitra 2006 [U55]: two unofficial re-implementations, C++ MPL-2.0 with no push since 2017 and Python MIT from 2026-10 with 0 stars; Pauly 2008 [U56]: none found) and no
  unwrapper uses them; automatic trim-sheet assignment has tools but no paper (open research). For fymesher the cheapest
  exact route is the structure / function search: the program already knows which parts are instances or mirrors.
- **(B) Baking.** No source shows Substance, Marmoset,
  xNormal, Simplygon, Houdini or Unreal beating a carefully set Blender bake on a measured criterion; the one
  apples-to-apples re-render test has Substance and Simplygon 0.04 dB apart [B32]. The only measured quality gain over a
  tuned ray bake is joint optimisation of low-poly geometry + normal map by differentiable rendering: +1.19 dB PSNR on one
  asset after hours on a V100, research-only licence [B32][B33]; optimising the normal map alone was 0.9 dB WORSE than the
  conventional bake [B32]. The correction: **a bake needs no render engine**. Normal and colour transfer is a
  correspondence query (ray along the cage direction, or closest point) on a BVH plus interpolation into the tangent
  frame; AO needs occlusion rays only [B10][B38]. A GPU closest-point baker matched Blender's accuracy at 10.8x lower
  latency [B38] (one paper, not reproduced). Recommendation: standardise on a scripted Blender bake (recipe §B.9) and
  build only (a) a cage survey on our BVH that sets Extrusion / Max Ray Distance per asset and (b) a bake evaluator.

## A. UV mapping

### A.1 Baselines (what each tool does, verified)

| tool | segmentation | flattening | packing | reuse / density | source |
|---|---|---|---|---|---|
| Blender 4.3-5.1 | Smart UV Project: cut where face-normal angle > Angle Limit, project per group; no distortion bound | Angle Based (default), Conformal (LSCM), Minimum Stretch (SLIM, since 4.3, No Flip option); the geometry-nodes unwrap lacks Minimum Stretch | 3.6+ packer: exact / convex / bbox shapes, rotation methods, Merge Overlapping, Pack To custom region (5.0) | Copy / Paste UVs by island topology, Copy Mirrored UV (axis mirror), Average Island Scale; **no "find similar" and no texel-density target** | [U1]-[U6] |
| xatlas (MIT) | chart growing with normal / roundness / straightness / seam weights | LSCM-based | random or brute-force packer; `texelsPerUnit`, padding, block align | density target yes | [U7]; last commit 2022-07 |
| Microsoft UVAtlas (MIT) | isochart + signal-specialised stretch | | | | [U8]; **archived 2026-04** |
| Unreal AutoUV | PatchBuilder (default), UVAtlas (not on Linux), XAtlas | | Layout Transform / Stack / Repack | "Stack" overlaps normalised islands, no similarity test; lightmap UVs only repack existing charts | [U43][U44]; source-read: COMMERCIAL_PIPELINES §2.5 |
| Houdini | UV Auto Seam (doc 404) | UV Flatten: spectral (SCP) or ABF; Rectify for quad grids | UV Layout: raster packer, target regions | **"Stack identical islands", "Match Mirrored Islands", shape tolerance** | [U37][U38] |
| RizomUV | not on the reachable pages | | GPU packing ("over 500,000 islands ... under a minute") | stacked-island overlap fixes (press) | [U39]-[U41]; docs site TLS error |
| UVPackmaster 4 (paid, closed) | | | heuristic search, vendor 78 % -> 85 % coverage after 1 s | per-island density, density tiers, automatic stacking of similar islands | [U42]; TABI's harness (third-party): timeouts on 639 / 16,772 atlases, severe overlaps on 1,202 [U36] |

Correction to the brief: "Blender's xatlas-like packer in 3.6+" is not supported; the 3.6 notes describe Blender's own
packer [U3].

### A.2 Seam placement / chart segmentation

| method | year, venue | code, licence | measured vs Blender-class | reproduced? |
|---|---|---|---|---|
| Seamster (Sheffer, Hart) | 2002, IEEE Vis | none found | seams through high curvature, in low-visibility regions; no numbers | [unverified] |
| LSCM segmentation (Lévy et al.) | 2002, SIGGRAPH | in Blender, xatlas | feature-seeded chart growing | yes (shipped) [U31] |
| D-Charts (Julius, Kraevoy, Sheffer) | 2005, EG | none | "more isometric" charts at equal count, no numbers on page | cited by xatlas [U15][U7] |
| Autocuts (Poranne et al.) | 2017, TOG | github Roipo/Autocuts, MPL-2.0 (author's code; used by OptCuts) | interactive joint cut + distortion | compared in OptCuts [U16][U13] |
| OptCuts (Li et al.) | 2018, TOG | **MIT** | minimises seam length under a hard symmetric-Dirichlet bound; shorter seams than Autocuts on a 71-mesh benchmark (all but 2), than ZBrush / Unwrella in 8 / 10 comparisons; **no Blender comparison** | PartUV (third-party): OptCuts succeeded on only 9 / 24 "Common Shapes" [U12][U13][U17] |
| Variational Surface Cutting (Sharp, Crane) | 2018, TOG | research code, GPL-2.0; cuts across faces | length vs distortion trade-off, qualitative | unknown [U14] |
| Nuvo (Srinivasan et al.) | ECCV 2024 | **no code** | neural UV for unruly geometry; third-party (PartUV): 17 vs 24 charts but ~2,909 s vs 52 s, worse angular score | reproduced as baseline, worse [U21]-[U23][U17] |
| Flatten Anything / FlexPara | NeurIPS 2024 / TPAMI 2025 | repos exist, licences unread | per-model neural fitting; SeamCrafter table: thousands of seconds per model | baseline only [U28][U29][U27] |
| AUV-Net | CVPR 2022 | none linked | aligned UV across a shape CATEGORY (texture transfer), not an unwrapper | n/a [U30] |
| SeamGPT, ArtUV, SeamCrafter (Tencent) | 2025, arXiv | **no code** | learned artist-style seams; SeamCrafter vs xatlas on Toys4k: fragments 7.3 vs 44.7; no Blender numbers | not reproduced [U24]-[U27] |
| SeamGen | 2026, arXiv | no code | flow matching on per-edge seam labels from professional layouts | no [U20] |
| **PartUV** (Wang et al.) | **SIGGRAPH Asia 2025** | github EricWang12/PartUV (Apache-2.0; the bundled PartField preprocessing is under an NVIDIA non-commercial licence); needs a PartField checkpoint (GPU) and paid UVPackmaster for multi-atlas packing | **only source with Blender numbers** [U17] Table 1: mean charts vs Blender 48.6 vs 1,360 (Common), 569 vs 3,353 (Trellis-generated), 85 vs 305 (ABC CAD), 545 vs 1,509 (PartObjaverse-Tiny); median seam length 16.6 vs 44.7, 58.8 vs 94.5, 17.3 vs 25.0, 41.8 vs 70.2; median area distortion 1.28 vs 1.17, 1.37 vs 1.25, 1.19 vs 1.12, 1.31 vs 1.33 (slightly worse on 3 / 4); time 10-39 s vs 0.2-1.1 s; 100 % success. Method: part hierarchy -> ABF++ per part -> split recursively while area stretch > 1.25 -> pack per part | one dataset family re-used by later papers (snippet); baseline = Blender's Smart UV Project (stated in the paper) |

**Verdict A.2.** Clean hard-surface: **Blender is enough** (on ABC, PartUV's gain shrinks to seam 25 -> 17 at area
distortion 1.12 -> 1.19 [U17]). Generated / scanned / noisy meshes (fymesher's main input): **a published method clearly
beats Blender and is implementable**: PartUV's recipe without the neural part model = our own part tree (feature curves,
structure terms) + ABF / LSCM per part + split while stretch > 1.25. Cost **M**; licence: OpenABF (Apache-2.0) [U65] or
BFF (MIT) [U10] for the flattener, PartUV code only after its licence is read. Learned artist seams: **open research**
(no code, author-only numbers).

### A.3 Distortion-bounded / injective flattening

LSCM (2002) [U31], ABF++ (2005; OpenABF Apache-2.0 with injectivity check) [U32][U65], SLIM (2017; 25 M triangles in
80 min, locally injective) [U9] are all in Blender since 4.3 [U4]. BFF (2017, MIT; prescribed boundary, ~50x cheaper
amortised than earlier boundary-controlled conformal methods) [U10][U11]. Bijective / overlap-free optimisers: Smith &
Schaefer 2015 [U62], Simplex Assembly 2016 [U61], Progressive Parameterizations 2018 (20,712 meshes; vs SLIM on a 1.79 M
mesh: SLIM needs 144 more iterations / +314.6 s) [U33], Efficient Bijective Parameterizations 2020 ("about six times
faster") [U64]; mostly no permissive code.

**Verdict A.3: Blender is enough.** The missing piece is a bound-driven split loop ("split the chart until max stretch
< t"), which PartUV does with t = 1.25 [U17]: cost **S** on top of any flattener. Global bijective optimisers: not worth
porting (splitting + packing removes overlaps). If a Rust flattener is ever needed: libigl's `igl/slim.h` is MPL-2.0 (the reference SLIM repo is GPL-3.0).

### A.4 Packing

Blender's 3.6+ exact-shape packer is the same class as xatlas [U2][U3][U7]. Denser packing needs RE-CUTTING charts: Box
Cutter (2018; "+68 % packing efficiency on average with boundary length increase capped at 50 %"; Windows exe, MIT)
[U35]; AAAtlas (2019; guaranteed efficiency bound, at 80 %: boundary +78.7 %, distortion +0.05 %) [U34]; TABI (2026,
GPU interactive, ~464x faster than xatlas random, no code) [U36].

**Verdict A.4: Blender is enough** at production density. The lever that matters for games is margin in texels and
pixel-aligned islands (the project’s rules: gap >= 4 texels, `uv_overlap_pct` <= 0.1 %, docs/research/SOURCES_GAME_PROPS_v01.md §2.4),
not the last percent of density. Box Cutter-style void cuts: **M**, only if atlas space becomes the bottleneck.

### A.5 Texel density, per-LOD atlases, UVs through decimation

- **Texel density.** xatlas `texelsPerUnit` gives an exact world-to-texel scale [U7]; UVPackmaster has per-island density
  and tiers [U42]; Houdini scales islands to surface area [U37]; Blender only equalises scale [U2]. Unreal's proxy
  material default is 5 texels / m (`TargetTexelDensityPerMeter`, source-read, COMMERCIAL_PIPELINES §2.3). the project’s line
  uses 256 px / m at LOD0, halved per LOD, and measured how far real atlases miss it (hut 140 / 71.8 / 42 vs 256 / 128 / 64;
  SOURCES_GAME_PROPS §2.3). **Verdict: tools beat Blender, and the fix is trivial (S):** scale = target px / m from 3D area,
  pack at fixed scale.
- **One atlas for all LODs.** Sander, Snyder, Gortler, Hoppe 2001: chart first, simplify WITHOUT crossing chart
  boundaries, optimise the parametrisation over the whole LOD sequence, pack once [U60]. No public code; it maps directly
  onto "UV first, then chart-boundary-locked decimation".
- **UVs through decimation.** Hoppe 1999 attribute quadric with wedges for discontinuities [U51]; Garland-Heckbert 1998
  colour / texture quadrics [U52]; Seamless 2017: conditions for seam-preserving collapses down to ~1 % of the input,
  and the remark that MeshLab's QEM "do[es] not preserve seams precisely" while Maya "prevents decimation of seams
  entirely" [U50] (SeamAwareDecimater: MIT; C++11 + libigl + Eigen); meshoptimizer `simplifyWithAttributes` (UV weights: README "a weight of around 10-100"),
  seam protection, `LockBorder` [U53]; "Simplifying Textured Triangle Meshes in the Wild" re-computes texture
  correspondence instead of preserving UVs (SIGGRAPH Asia 2025, no code) [U54]. Unreal's reducer does exactly the Hoppe
  wedge version with seams penalised, not locked (source-read, COMMERCIAL_PIPELINES §2.1). **Verdict: a published method
  clearly beats what fymesher has (positions only; `io.rs:1-2`) and is implementable**: meshoptimizer as an S-cost arm,
  wedges + seam conditions in our own QEM at cost M.

### A.6 Reusable texture: repeated, symmetric, instanced parts sharing UV space

| need | state | sources |
|---|---|---|
| Stack islands that are already identical / mirrored | **solved in tools**: Houdini UV Layout (stack identical, match mirrored, shape tolerance); UVPackmaster 4 (similar-island stacking, orientation aware); Zen UV Stack (exact / topology+scale / topology-only matching); TexTools (equal counts + area ratio >= 0.7); Blender: Paste UVs by topology + Copy Mirrored UV + Pack Merge Overlapping, but no automatic "find similar" | [U37][U42][U45][U49][U2] |
| Detect partial symmetry / repetition in 3D | **papers, no official code** (unofficial Mitra 2006 re-implementations only): Mitra, Guibas, Pauly 2006 (signature pairs, transformation-space voting, symmetry graph) [U55]; Pauly et al. 2008 (lattices of repeated elements, tolerant to outliers) [U56]; Vallet & Lévy 2009 (seams through symmetry axes, both halves on one UV zone; page blocked, snippet only [unverified]) | |
| Reuse found AFTER texturing | Knodt & Gao 2025, TOG: automatically overlaps identical chart regions and folds mirrored ones, then carves redundant texels; 110 + 64 models, "1 to 3 dB higher PSNR" at the same texture size; no code found [U57]. Luo et al. 2023: repeated texture content removal, 81.41 % compression at PSNR 40.90 on 100 models; code with licence "to be updated" [U58] | |
| Category-level shared UV | AUV-Net (across shapes, not within an asset) | [U30] |
| Trim sheets / hotspotting | **tools, no paper**: Valve hotspot (rect file, match by size and aspect; wiki blocked, snippet only); Zen UV Hotspot (aspect / area / world size priority, radial trims, normal-directional matching) [U46][U47]; SideFX Labs Automatic Trim Texture (fit each shell to the best trim section within a texel-density threshold) [U66]; Trim Mapper [U48]; Blender 5.0 "Pack To: Custom Region" (manual) [U5] | |

**Verdicts A.6.** Stacking: **Blender is nearly enough**; an island-signature script (counts + sorted edge lengths,
mirrored test) -> Paste UVs -> Pack with Merge Overlapping is **S**. Detection on arbitrary meshes: **open research to
productionise** (no code; L on 1-31 M-triangle noisy input). Trim-sheet assignment: **open research** academically; the
tool heuristic (score island vs rect by aspect / area / normal) is **S-M**, but deciding WHICH faces should be trim is
unpublished.

### A.7 How this connects to fymesher's structure / function search and to the packs

- **Structure search gives reuse for free.** The S1b spike (`docs/research/STRUCTURE_SPIKE_v02.md`)
  recovers the generating PROGRAM (add / subtract terms: box, cylinder, sphere, cone, profile extrusion) on 48 / 55
  exact-program objects, and fits every feature curve as a simplest parametric term (97-98 % of matched curves equal the
  ground-truth description at rounding 0-2; real working copies 85-100 % lines + arcs + circles). A term has a known
  exact unwrap: a box face is a rectangle, a cylinder side unrolls to a rectangle of 2*pi*r x h, a cone to an annulus
  sector, an extrusion to its profile cap + a strip of perimeter x depth. Two terms of the same type and parameters are
  instances: same UV island, stacked. A mirrored pair (guide-file symmetry layer, `docs/API.md` guides) shares a flipped
  island. This is the exact, detection-free version of the papers above, and it only applies where structure is found:
  S1b gives 0 terms on amorphous stones (100 % voxel), so those regions go through the PartUV-style segmenter instead.
- **The packs say how many seams artists cut.** UV-seam split ratio (glTF vertices / welded positions) on the Unreal
  reference packs, LOD0: min / q1 / median / q3 / max = 1 / 1.28 / 1.68 / 2.19 / 4.65 (FYM-B0e hand-back, all packs);
  on the 23 pack-A props 1.43 / 1.50 / 1.68 / 1.98 / 2.18 (FYM-B0c hand-back). Caveat: glTF splits a vertex on ANY
  attribute (UV0, UV1 lightmap, normal), so this is an upper bound on UV-seam splitting, not a seam length; B0d found
  Blender also splits on UV1 (FYM-B0d hand-back Q3). A median of about 1.7 copies per position says professional
  low-poly game meshes carry many seams and hard edges, i.e. they are cut for packing and hard-edge normals, not for
  minimum seam length. A UV scorer must therefore report seam length and island count NEXT to distortion, never as a
  single "fewer seams is better" number.
- **the project’s measured UV facts** (SOURCES_GAME_PROPS §3.2): xatlas kept on 27 / 30 LOD rows over Smart UV + pack; median xatlas used
  ratio 0.565; Smart UV's island margin wasted texture on many-island meshes (1,024 quads 0.562 vs 0.108); Smart UV
  produced 1.47 % overlap vs xatlas 0.0006 % and caused wrong-colour bake patches. On our kind of input, "Blender is
  enough" holds only with xatlas-class packing settings, never with Smart UV defaults.

## B. Baking

### B.1 What Blender's baker actually does (manual + source)

From the manual [B1] and the source [B9]-[B12]: Selected-to-Active casts, per low-poly texel, a ray from the surface point
offset by `cage_extrusion` along a direction (no cage: interpolated normal on smooth faces, face normal on flat ones,
hence gaps at hard edges; **auto cage**: averaged per-vertex normals across hard edges; cage object: cage point -> low
point). The nearest hit wins, filtered by `max_ray_distance` measured FROM THE RAY ORIGIN, 0 = unlimited. There is no
back-face rejection, no separate front / rear distance, no skew map, no match-by-name [B10][B12] (inferred from code).
Tangent-space normal bakes interpolate T and N, build B = sign x cross(N, T) (the MikkTSpace convention [B14]) [B10].
Sample jitter stays inside each triangle ("the baking code currently doesn't support going to neighboring triangle"),
so edges need supersample-then-downscale [B9][B25]. Margin type Adjacent Faces (3.1+) "significantly reduces
discontinuities on UV seams" [B7], but the bake operator forces Extend for tangent-space normal bakes [B11]. GPU (OptiX)
baking since 3.0 [B8]. Since 4.1 there is no Auto Smooth; normals come from sharp edges / custom normals [B6][B2].

### B.2 Cage, ray distance, skew

Substance: max frontal / rear distance, average normals, ignore backfaces, match by mesh name, cage file, skew correction
with a skew map, 2x2-8x8 subsampling, dilation [B18]. Marmoset: cage min / max offset with a paintable offset map,
"Estimate Offset", Paint Skew, smooth cage ("recommended for most purposes because it avoids gaps along hard edges"),
ignore backfaces, name matching [B22]. Houdini Copernicus: surface-normal or cage tracing, ray offsets, "Add MikkT
Tangents if Needed", OptiX [B26]. **No source measures** a PSNR / FLIP benefit of skew maps, painted cages or back-face
rejection over a well-set averaged cage. Blender's auto cage IS the averaged projection the others recommend [B10][B18][B22].
**Verdict: Blender is enough for an automated pipeline;** what it lacks (local paint controls) is per-asset artist
fixing. The automatic equivalent is to SET Extrusion and Max Ray Distance from measured high-to-low distances.

### B.3 MikkTSpace consistency

`mikktspace.h` (2011, zlib-style) generates "the same tangent spaces, for a given mesh, in any tool", but the baker must
be the exact inverse of the shader, the triangulation must match ("beware of quad triangulations"), and per-pixel vs
per-vertex bitangent must agree [B14]. Substance: "compute tangent space per fragment" on = UE4 / Blender / Unity HDRP,
off = xNormal / Unity 5.3+ [B15]. Unity: Tangents "Calculate Mikktspace" [B16]. Marmoset: triangulation mismatch "is
essentially a type of tangent space mismatch" [B23]. **Nanite**: "Per-vertex tangents are not stored ... tangent space is
implicitly derived in the pixel shader" [B17]: no MikkTSpace bake is exactly synced to Nanite meshes (an engine limit).
Unreal's ProxyLOD bakes per-vertex tangents, not MikkT (source-read, COMMERCIAL_PIPELINES §2.3). **Verdict: nothing to
gain over Blender; discipline matters** (triangulate before baking and ship that triangulation, ship the baked normals).

### B.4 GPU / hardware ray tracing and speed

Vendor numbers only for Substance (GPU "usually ... a factor of 25 or more" over their CPU baker; AO 4096^2 in ~3 s on an
RTX 2060) [B19][B20][B21] and Marmoset (no numbers) [B22][B24]. The **only measured comparison with Blender**: AssetGen
(Meta, arXiv 2026) [B38]: Blender mean 2,920 ms / median 1,842 ms per 5k-face asset at 1024^2 (50 assets) vs a
GPU-resident closest-point baker mean 271 ms / median 188 ms (10.8x), mean angular error 9.66 deg vs Blender 9.89 deg,
median 7.14 vs 6.98 deg; part of Blender's time is export / import / process overhead. One paper, angular error (not
re-render error), not reproduced. **Verdict: speed is the only measured gain**, and it comes from BVH queries in-process,
not from a render engine.

### B.5 Anti-aliasing and dilation

Polycount: bake at 2x, downscale, **re-normalise** the normal map, pad after downscaling, 16-bit normals [B25].
Substance 2x2-8x8 subsampling [B18]; Simplygon multisampling + caster dilation 8-10 [B28]; Unreal ProxyLOD 16x
supersampling (source-read). **Verdict: Blender + 2x supersample + downscale + re-normalise + pad = the others.** No
measured comparison found.

### B.6 Bake by optimisation (differentiable rendering)

| work | venue, code, licence | measured vs a conventional bake | cost |
|---|---|---|---|
| Hasselgren et al., Appearance-Driven Automatic 3D Model Simplification | EGSR 2021; nvdiffmodeling + nvdiffrast, NVIDIA source licence, **non-commercial** [B32]-[B34] | one asset (735k-tri skull, 9k-tri base, 2048^2 normal map), re-render PSNR: Simplygon bake 27.07 dB, Substance 27.11 dB, theirs normals-only **26.22 dB (-0.9)**, theirs normals + vertex positions **28.30 dB (+1.19)** | "a few hours on a single NVIDIA V100" |
| Knodt, Pan, Wu, Gao, Joint UV Optimization and Texture Baking | TOG 2023; anonymous supplementary repo, licence unknown [B37] | claims +2-4 dB, "up to 10" over ray casting, BUT "For Blender, we use the default setting for cage extrusion"; plain nvdiffmodeling also beats that default bake (e.g. 28.03 vs 23.62 dB); best variant changes UVs, adds an SH parallax shader term and moves vertices | tens of minutes per asset (Titan XP) |
| Nicolet et al., Large Steps in Inverse Rendering of Geometry | SIGGRAPH Asia 2021, BSD-3 [B35] | positions only, no bake comparison | optimiser only |
| Munkberg et al., nvdiffrec | CVPR 2022, non-commercial [B36] | reconstruction from images, no bake comparison | |

**Verdict B.6:** the only gain over a TUNED ray bake comes from moving the low-poly geometry together with the normal map
(+1.2 dB, one asset, hours of GPU, non-commercial code, not reproduced against a tuned bake). Optimising the texture alone
loses. The larger published gains are against an untuned Blender cage, which our recipe fixes for free. This route needs
a differentiable rasteriser + optimiser, i.e. a render engine of sorts: **out of scope confirmed**.

### B.7 Displacement / micro-mesh, UV-free textures

NVIDIA Micro-Mesh toolkit (2023) is **archived**: "no longer maintained. The vulkan extension VK_NV_displacement_micromap
is no longer available" [B41][B42]. Nanite static displacement / tessellation consume a displacement map [B17]; Blender
bakes displacement / position passes [B1]. Ptex (Disney 2008, BSD-style) [B43], Mesh Colors (2010, 2017, 2019) [B44],
Htex (Unity 2022; 0.40 vs 0.42 ms vs UVs on an RTX 3090) [B45]: **no evidence any game ships them**; engines and glTF
expect UVs. Verdict: no new baker category needed; UV-free is out of scope for a game-mesh tool.

### B.8 What studios ship, and how to measure

Vendor docs assume Marmoset / Substance [B18][B22]; SideFX ships the Labs Maps Baker (claimed "order of magnitudes
faster", no numbers) and the Copernicus baker [B26][B27]; Unreal has in-editor Bake Textures / Bake All / Bake RC tools
[B29] (source defaults: projection distance 3.0, inward-then-forward-then-backward rays then nearest point, 4-texel
gutter, BSpline filter; COMMERCIAL_PIPELINES §2.5); Simplygon has normal / AO / colour casters [B28]; Unreal's HLOD
approximation bakes from 22 render captures, not from rays (source-read). No studio talk on bake pipelines was found.
Measuring tool: FLIP (HPG 2020, BSD-3, `pip install flip-evaluator`) [B39][B40]; protocol from the papers: render low +
maps vs high from N fixed views under fixed light (Knodt: 48 views), report mean FLIP + PSNR + worst view [B32][B37].

### B.9 Baking trade-offs and recommended settings

1. Compared with a tuned Blender bake, standalone bakers showed a speed gain (~10x, one paper) but no quality gain.
2. Baking does not require a full rendering engine. A bake is a geometric query on a BVH (ray
   along the cage direction or closest point) + interpolation + a TBN transform; AO = occlusion rays. fymesher's BVH
   (`crates/fymesher-core/src/bvh.rs`: closest point, ray queries) is the core of a baker already. An own baker would
   still only reach parity, and must re-implement MikkTSpace exactly [B14], margins and AA.
3. Building a renderer for the only approach with a measured quality gain (B.6) is outside the project scope.

**Recipe (PROPOSAL; no code in this lane).** Base: the project’s proven line (SOURCES_GAME_PROPS §2.3: Cycles selected-to-active,
cage extrusion 0.02 x size, max ray 0.06 x size, margin max(2, px / 128) EXTEND, base colour = Diffuse colour-only with
metallic and transmission zeroed, always from the HIGH; the game pipeline attributed no remaining failures to baking on
the control barrel, SOURCES_GAME_PROPS §3.3). Changes proposed from this research:

| step | setting | why |
|---|---|---|
| scene | isolated bake scene; HIGH joined; transforms applied | other render-visible objects can occlude AO [B11] (inferred from code) |
| LOW | triangulated before the bake and exported with that triangulation; hard edges only on UV seams; ship the baked normals | MikkTSpace consistency [B14][B22][B23] |
| cage | Cage ON (auto, averaged normals); **Extrusion = 1.1 x max distance of HIGH outside LOW; Max Ray Distance = Extrusion + 1.1 x max distance inside**, both from a closest-point survey on our BVH, never 0 (0 = unlimited) | replaces the fixed 0.02 / 0.06 x size; the untuned cage is the main failure in [B37]; no back-face rejection in Blender [B10], so the HIGH must be free of interior shells (`fymesher clean` / `visibility` first) |
| device | GPU (OptiX) if present, else CPU | [B3][B8] |
| samples | fixed: 16 for normal and colour, 256+ for AO; adaptive sampling OFF, denoise OFF for data maps | [B4][B8][B28] |
| resolution | bake at 2x final, box-downscale, re-normalise normals, re-pad | Blender AA stays inside triangles [B9][B25] |
| margin | 2x the final margin before downscale; Adjacent Faces for colour and AO, Extend (forced) for tangent normals | [B7][B11] |
| normal | Tangent space, swizzle +X +Y +Z (OpenGL); flip G for DirectX targets | [B5]; which engines need G flipped: [unverified] |
| colour | Diffuse, Color only; metallic / transmission zeroed on the HIGH | [B1]; SOURCES_GAME_PROPS §2.3 |
| AO | world AO distance relative to the bounding box | [B1] |
| image | Non-Color, 16-bit for normal maps | [B25] |
| check | re-render low + maps vs HIGH from fixed views: mean FLIP, PSNR, worst view; plus per-texel angular error vs the HIGH normal (no renderer needed) | [B38][B39] |

The recipe follows the source, not the manual: Cage ON together with Max Ray Distance is valid in current Blender source (`ui.py:2239` shows both in either mode; `bake.cc:334`), although the manual still says "Ray distance is only available when not using Cage".

**Smallest thing worth building in Rust:** the cage survey (signed closest-point distances HIGH -> LOW on `bvh.rs`,
output Extrusion / Max Ray Distance + a miss / overlap report). Not worth building now: an own baker (parity only), the
differentiable optimisation (+1.2 dB, hours, licence).

## C. Ranked shortlist: what is worth implementing in fymesher (max 8)

Benchmarks: **pairs** = Megascans raw + vendor low (the vendor ships 8k normal maps and UVs beside the low mesh);
**packs** = the Unreal reference packs (artist UVs, stored LOD chains: 165 meshes with stored LOD chains (FYM-B0d
hand-back Q4; 163 of them imported in the editor export, FYM-B0e; 162 of the 165 come from one pack); 602 meshes with >= 2 LODs from the editor export, FYM-B0e, merged 18f2376); **synth** = the synthetic set with
exact programs (551 designs, `docs/BENCH_SYNTHETIC.md`). UV quality columns used below: area / angle distortion (median
and P95 stretch), seam length / sqrt(area), island count, texel-density CV (px / m over faces), packing efficiency
(texels under triangles / atlas), overlap % of raster, shared-UV reuse ratio (UV area used / 3D-area-implied UV area).

| rank | item | evidence | cost | licence | benchmark that proves it |
|---|---|---|---|---|---|
| 1 | **Scripted Blender bake + BVH cage survey** (recipe B.9) | strong (B.1-B.5; the project’s line; [B37] shows the untuned-cage loss) | S | Blender run as an external tool (GPL program, not linked) | pairs: re-bake the vendor's low from the raw; per-texel angular error vs the vendor's 8k normal map and re-render FLIP; survey vs fixed 0.02 / 0.06 cage: misses and FLIP |
| 2 | **UV + bake scorer** (columns above; FLIP / PSNR re-render; per-texel angular error) | strong (needed by every other row; FLIP BSD-3 [B39]) | S-M | own + BSD-3 | packs: artist UVs as reference rows (their island count, seam length, density CV); synth: exact analytic charts give known distortion 1.0 |
| 3 | **Attribute carry + UV-aware QEM** (wedges, seams penalised / locked; meshoptimizer arm first) | strong (Hoppe [U51], Seamless [U50], meshopt [U53], Unreal source) | S (meshopt arm) / M (own) | MIT (meshopt) / own | packs: at each stored LOD1 / LOD2 count: 0 UV flips, seam length within 5 % of LOD0's, UV stretch P95, Hausdorff vs their LOD (stored LOD1 median 0.0044 of the diagonal, FYM-B0d Q4) |
| 4 | **Texel-density-targeted packing per LOD** (px / m target, halved per LOD; xatlas `texelsPerUnit` or fixed-scale Blender pack) | strong for the gap (Blender has no target [U2]); game measured the miss (hut 140 vs 256 px / m) | S | MIT (xatlas) | packs + synth: density CV <= 0.1 at the target, packing efficiency >= xatlas default, overlap <= 0.1 % |
| 5 | **Structure-driven UVs: charts from program terms, instances and mirrors stacked** | medium (exact by construction; S1b finds programs on 48 / 55; no external paper does this; Knodt & Gao [U57] shows the payoff of shared UV: 1-3 dB at equal size) | M (after the structure chain L6) | own | synth: shared-UV reuse ratio vs the program's ground-truth instancing (recall >= 0.95), distortion 1.0 on primitive faces, seam length vs Blender Smart UV on the same items |
| 6 | **Part-based chart split with a stretch bound** (PartUV recipe with our own parts; ABF / LSCM / BFF per part, split while stretch > 1.25) | medium-strong (PartUV Table 1 vs Blender [U17]; one paper) | M | OpenABF Apache-2.0 / BFF MIT | generated class + scans: island count, seam length, area distortion vs Blender Smart UV and xatlas (reproduce PartUV's direction on our sets) |
| 7 | **Island-signature stacking** for meshes without a program (hash islands, mirrored test, stack, pack with merge-overlapping) | medium (tool practice [U37][U42][U45]; no paper) | S | own | packs: recall of the artists' own stacked islands (overlapping identical islands detectable in their UV0); synth: recall vs program instances |
| 8 | **Shared atlas across LODs** (UV once on LOD0, chart-boundary-locked decimation, Sander 2001) | medium (canonical paper [U60], no code; Nanite / Unreal keep source UVs through reduction) | M (needs 3) | own | packs: all LODs on one atlas; texel loss per LOD vs a per-LOD re-unwrap; bake FLIP per LOD |

Not recommended now: an own Rust baker (parity at best; revisit if Blender latency or the dependency hurts),
differentiable bake optimisation (B.6), symmetry DETECTION on arbitrary meshes (Mitra / Pauly: no code, L), learned seam
models (no code), UV-free textures (no game uses them), Box Cutter-class packing (M, density is not our bottleneck).

## D. Could not verify

- Whether anyone reproduced PartUV's table (its licence is Apache-2.0 plus an NVIDIA non-commercial part for PartField; its Blender baseline is Smart UV Project, stated in the paper).
- Licences of: Flatten Anything, FlexPara, TexTools, Knodt 2023's
  anonymous repo; Luo 2023 says "to be updated".
- RizomUV unfold / auto-seam / stack features (docs site TLS error); UVPackmaster documentation pages (404).
- Vallet & Lévy 2009 "What you seam is what you get" (HAL blocked; snippet only); Valve hotspot wiki (403).
- Blender: that Angle Based is ABF++ (the manual does not name it); that the bake tangent function is MikkTSpace
  internally (Adobe lists Blender as a MikkTSpace consumer [B15]); default bake values (margin, extrusion, max ray);
  whether the bake path honours the sampling seed; how the Decimate modifier treats UVs.
- Unreal Bake Textures tool settings page and normal-map docs (blocked; source defaults in COMMERCIAL_PIPELINES §2.5
  instead); which engines need the green channel flipped; MikkTSpace on UE import.
- mikktspace.com (TLS / server error); InstaLOD and Handplane docs; xNormal feature list.
- Any measured PSNR / FLIP benefit of skew maps, painted cages, back-face rejection or name matching.
- An independent reproduction of Hasselgren's +1.2 dB against a tuned bake, and of AssetGen's 10.8x.
- Speed of Blender vs Marmoset / Substance on the same asset and GPU; studio bake-pipeline talks.
- Neural texture / normal fitting beyond [B32][B37]; NVIDIA Texture Tools as a baker: not researched.

## Sources: UV [U1]-[U66] (fetched 2026-12-06)

- [U1] Blender Manual, *Unwrapping* (Unwrap, Smart UV Project, Lightmap Pack), docs.blender.org, https://docs.blender.org/manual/en/latest/modeling/meshes/editing/uv.html. Fetched (curl; WebFetch 403).
- [U2] Blender Manual, *UV Editing tools* (Pack Islands, Copy/Paste UVs, Copy Mirrored UV, Average Island Scale, Arrange/Align, Custom Region), https://docs.blender.org/manual/en/latest/modeling/meshes/uv/editing.html. Fetched (curl).
- [U3] Blender 3.6 Release Notes, *Modeling: UV Packing*, https://developer.blender.org/docs/release_notes/3.6/modeling/. Fetched (curl).
- [U4] Blender 4.3 Release Notes, *Modeling & UV: Minimum Stretch*, https://developer.blender.org/docs/release_notes/4.3/modeling/. Fetched (curl).
- [U5] Blender 5.0 Release Notes, *Modeling & UV* (+ 4.0, 4.1, 4.2, 4.4, 4.5, 5.1 pages, same URL pattern), https://developer.blender.org/docs/release_notes/5.0/modeling/. Fetched (curl).
- [U6] Blender Manual, *UV Unwrap Node* (Geometry Nodes), https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/mesh/uv/uv_unwrap.html. Fetched (curl).
- [U7] xatlas, J. Young et al., GitHub, MIT, https://github.com/jpcy/xatlas (+ raw `source/xatlas/xatlas.h` + GitHub API last commit). Fetched.
- [U8] UVAtlas, Microsoft, GitHub, MIT, archived 2026-04-24, https://github.com/microsoft/UVAtlas. Fetched.
- [U9] *Scalable Locally Injective Mappings*, Rabinovich, Poranne, Panozzo, Sorkine-Hornung, 2017, ACM TOG, https://igl.ethz.ch/projects/slim/. Fetched.
- [U10] *Boundary First Flattening* (code), Sawhney & Crane, GitHub, MIT, https://github.com/GeometryCollective/boundary-first-flattening. Fetched (the project page at cs.cmu.edu returned empty).
- [U11] *Boundary First Flattening*, Sawhney & Crane, 2017, ACM TOG 37(1), https://arxiv.org/abs/1704.06873. Fetched.
- [U12] OptCuts code, M. Li, GitHub, MIT, https://github.com/liminchen/OptCuts. Fetched.
- [U13] *OptCuts: Joint Optimization of Surface Cuts and Parameterization*, Li, Kaufman, Kim, Solomon, Sheffer, 2018, ACM TOG 37(6), https://www.cs.ubc.ca/labs/imager/tr/2018/OptCuts/ (+ PDF doc/OptCuts.pdf via curl/pdftotext). Fetched.
- [U14] *Variational Surface Cutting*, Sharp & Crane, 2018, ACM TOG (SIGGRAPH), https://www.cs.cmu.edu/~kmcrane/Projects/VariationalCuts/. Fetched.
- [U15] *D-Charts: Quasi-Developable Mesh Segmentation*, Julius, Kraevoy, Sheffer, 2005, CGF 24(3) (EG), https://www.cs.ubc.ca/labs/imager/tr/2005/Vlad_DCharts/. Fetched.
- [U16] *Autocuts: Simultaneous Distortion and Cut Optimization for UV Mapping*, Poranne, Tarini, Huber, Panozzo, Sorkine-Hornung, 2017, ACM TOG 36(6), https://vcg-legacy.isti.cnr.it/Publications/2017/PTHPS17/. Fetched (title-only page).
- [U17] *PartUV: Part-Based UV Unwrapping of 3D Meshes*, Wang, Wei, Shi, Zhang, Su, Liu, 2025, arXiv 2511.16659 (abs + HTML v2 tables), https://arxiv.org/abs/2511.16659 and https://arxiv.org/html/2511.16659v2. Fetched.
- [U18] PartUV project page (venue SIGGRAPH Asia 2025), https://www.zhaoningwang.com/PartUV. Fetched.
- [U19] PartUV code, GitHub, https://github.com/EricWang12/PartUV. Fetched (licence type not visible).
- [U20] *SeamGen: Artist-Aligned UV Seam Generation via Graph Flow Matching*, Xu et al., 2026, arXiv 2607.12379, https://arxiv.org/abs/2607.12379. Fetched.
- [U21] *Nuvo: Neural UV Mapping for Unruly 3D Representations*, Srinivasan, Garbin, Verbin, Barron, Mildenhall, arXiv 2312.05283, https://arxiv.org/abs/2312.05283. Fetched.
- [U22] Nuvo project page, https://pratulsrinivasan.github.io/nuvo. Fetched.
- [U23] Nuvo ECCV 2024 poster page, https://eccv2024.ecva.net/virtual/2024/poster/188. Fetched.
- [U24] *Auto-Regressive Surface Cutting* (SeamGPT), Li, Cheung, Liu, et al., 2025, arXiv 2506.18017 (tech report), https://arxiv.org/abs/2506.18017. Fetched.
- [U25] SeamGPT project page, https://victorcheung12.github.io/seamgpt. Fetched.
- [U26] *ArtUV: Artist-style UV Unwrapping*, Chen, Liu, Li, et al., 2025, arXiv 2509.20710, https://arxiv.org/abs/2509.20710. Fetched.
- [U27] *SeamCrafter: Enhancing Mesh Seam Generation for Artist UV Unwrapping via Reinforcement Learning*, Xu, Chen, Li, et al., 2025, arXiv 2509.20725 (abs + HTML v1 tables), https://arxiv.org/abs/2509.20725. Fetched.
- [U28] *Flatten Anything: Unsupervised Neural Surface Parameterization*, Zhang, Hou, Wang, He, NeurIPS 2024, arXiv 2405.14633, https://arxiv.org/abs/2405.14633. Fetched (GitHub repo fetch timed out).
- [U29] *FlexPara: Flexible Neural Surface Parameterization*, Zhao, Zhang, Hou, Xia, Wang, He, IEEE TPAMI 2025, arXiv 2504.19210, https://arxiv.org/abs/2504.19210. Fetched (GitHub fetch timed out).
- [U30] *AUV-Net: Learning Aligned UV Maps for Texture Transfer and Synthesis*, Chen, Yin, Fidler, CVPR 2022, arXiv 2204.03105, https://arxiv.org/abs/2204.03105. Fetched.
- [U31] *Least Squares Conformal Maps for Automatic Texture Atlas Generation*, Lévy, Petitjean, Ray, Maillot, SIGGRAPH 2002, summary page https://web.engr.oregonstate.edu/~grimmc/content/research/Levy2002.html. Fetched. (HAL inria-00100754: **blocked**.)
- [U32] *ABF++: Fast and Robust Angle Based Flattening*, Sheffer, Lévy, Mogilnitsky, Bogomyakov, 2005, ACM TOG 24(2), https://www.cs.ubc.ca/~sheffa/ABF++/abf.htm. Fetched.
- [U33] *Progressive Parameterizations*, Liu, Ye, Ni, Fu, 2018, ACM TOG 37(4), https://ustc-gcl-f.github.io/projects/ProgressivePara/index.html. Fetched.
- [U34] *Atlas Refinement with Bounded Packing Efficiency*, Liu, Fu, Ye, Chai, Liu, 2019, ACM TOG 38(4), https://ustc-gcl-f.github.io/projects/AAAtlas/index.html. Fetched.
- [U35] *Box Cutter: Atlas Refinement for Efficient Packing via Void Elimination*, Limper, Vining, Sheffer, 2018, ACM TOG 37(4), https://www.cs.ubc.ca/labs/imager/tr/2018/BoxCutter/. Fetched (second attempt).
- [U36] *TABI: Tight and Balanced Interactive Atlas Packing*, Gu, Vining, Sheffer, 2026, arXiv 2602.07782 (abs + HTML), https://arxiv.org/abs/2602.07782. Fetched.
- [U37] Houdini *UV Layout SOP*, SideFX docs, https://www.sidefx.com/docs/houdini/nodes/sop/uvlayout.html. Fetched (first 100K chars).
- [U38] Houdini *UV Flatten SOP*, SideFX docs, https://www.sidefx.com/docs/houdini/nodes/sop/uvflatten.html. Fetched (first 100K chars).
- [U39] RizomUV homepage, https://www.rizomuv.com/. Fetched (rizom-lab.com: TLS mismatch, **blocked**).
- [U40] RizomUV 2027 release features, https://www.rizomuv.com/feature/rizomuv-2027-release-features/. Fetched.
- [U41] *RizomUV 2025 launches with powerful GPU packing*, 80.lv, https://80.lv/articles/rizomuv-2025-launches-with-powerful-gpu-packing. Fetched.
- [U42] UVPackmaster 4 for Blender, *Features* + homepage + Get page, 3 Coords Computing, https://uvpackmaster.com/for-blender/features/. Fetched (curl). (doc3 similarity page: 404.)
- [U43] Unreal Engine, *UVs category in Unreal Engine* (AutoUV, Layout), https://dev.epicgames.com/documentation/en-us/unreal-engine/uvs-category-in-unreal-engine. Fetched.
- [U44] Unreal Engine, *Generating Lightmap UVs*, https://dev.epicgames.com/documentation/en-us/unreal-engine/generating-lightmap-uvs-in-unreal-engine. Fetched.
- [U45] Zen UV docs, *Stack*, https://zenmastersteam.github.io/Zen-UV/latest/stack. Fetched.
- [U46] Zen UV docs, *Trim Sheet Operators*, https://zenmastersteam.github.io/Zen-UV/latest/trimsheet_operators. Fetched.
- [U47] Zen UV docs, *Hotspot Mapping*, https://zenmastersteam.github.io/Zen-UV/latest/trimsheet_hotspot. Fetched.
- [U48] *Trim Mapper* docs, Superhive, https://superhivemarket.com/products/trim-mapper/docs. Fetched.
- [U49] TexTools-Blender, `op_select_islands_identical.py`, GitHub, https://www.github.com/franMarz/TexTools-Blender/blob/master/op_select_islands_identical.py. Fetched.
- [U50] *Seamless: Seam erasure and seam-aware decoupling of shape from mesh resolution*, Liu, Ferguson, Jacobson, Gingold, 2017, ACM TOG 36(6), https://cragl.cs.gmu.edu/seamless/. Fetched.
- [U51] *New quadric metric for simplifying meshes with appearance attributes*, Hoppe, 1999, IEEE Visualization, https://hhoppe.com/proj/newqem/. Fetched.
- [U52] Garland & Heckbert, quadrics page (SIGGRAPH 97; *Simplifying Surfaces with Color and Texture using Quadric Error Metrics*, IEEE Vis 1998; QSlim), https://www.cs.cmu.edu/~garland/quadrics/. Fetched.
- [U53] meshoptimizer, A. Kapoulkine, GitHub, MIT, https://github.com/zeux/meshoptimizer. Fetched (first 100K chars).
- [U54] *Simplifying Textured Triangle Meshes in the Wild*, H.-T. D. Liu, X. Zhang, C. Yuksel, 2024/2025 (SIGGRAPH Asia 2025), arXiv 2409.15458, https://arxiv.org/abs/2409.15458. Fetched.
- [U55] *Partial and Approximate Symmetry Detection for 3D Geometry*, Mitra, Guibas, Pauly, 2006, ACM TOG 25(3), https://graphics.stanford.edu/~niloy/research/approx_symmetry/approx_symm_sig_06.html. Fetched.
- [U56] *Discovering Structural Regularity in 3D Geometry*, Pauly, Mitra, Wallner, Pottmann, Guibas, 2008, ACM TOG 27(3), https://www.dmg.tuwien.ac.at/geom/ig/pottmann/oldpub/2008/discovering08/discovering.html. Fetched.
- [U57] *Texture Size Reduction Through Symmetric Overlap and Texture Carving*, Knodt & Gao, 2025, ACM TOG 44(1), DOI 10.1145/3714408, via https://api.crossref.org/works/10.1145/3714408. Fetched (ACM DL page: **blocked** 403).
- [U58] *Texture Atlas Compression Based on Repeated Content Removal*, Luo, Jin et al., SIGGRAPH Asia 2023, https://texture-atlas-compression.github.io. Fetched.
- [U59] *Global Parameterization-based Texture Space Optimization*, Chen, Ren, Lei, Luo, Gu, 2024, arXiv 2406.04115, https://arxiv.org/abs/2406.04115. Fetched.
- [U60] *Texture Mapping Progressive Meshes*, Sander, Snyder, Gortler, Hoppe, SIGGRAPH 2001, https://hhoppe.com/proj/tmpm/. Fetched.
- [U61] *Computing Inversion-Free Mappings by Simplex Assembly*, Fu & Liu, 2016, ACM TOG 35(6), https://ustc-gcl-f.github.io/projects/SimplexAssembly/index.html. Fetched.
- [U62] *Bijective parameterization with free boundaries*, Smith & Schaefer, 2015, ACM TOG 34(4), https://history.siggraph.org/?p=112710. Fetched.
- [U63] *Seamster: Inconspicuous Low-Distortion Texture Seam Layout*, Sheffer & Hart, 2002, IEEE Visualization, https://www.cs.ubc.ca/~sheffa/papers/VIS02.pdf. Fetched (pdftotext).
- [U64] *Efficient Bijective Parameterizations*, Su, Ye, Liu, Fu, 2020, ACM TOG 39(4), https://history.siggraph.org/?p=104307. Fetched.
- [U65] OpenABF, EduceLab, GitHub, Apache-2.0, https://github.com/educelab/OpenABF. Fetched.
- [U66] *Houdini Trim Sheet Tools: Issues and Improvements*, M. Stevenson, 2024, https://masonstevenson-dev.github.io/posts/2024-06-21-PostgenUVs. Fetched.

Blocked (not cited for content): HAL inria-00100754 (LSCM) and inria-00600243 (Vallet & Lévy); dl.acm.org/doi/10.1145/3714408;
developer.valvesoftware.com hotspot texturing; sidefx.com autouv doc (404); uvpackmaster.com/doc3 (404); rizom-lab.com (TLS);
github.com/keeganhk/FlattenAnything and github.com/AidenZhao/FlexPara (timeouts); the cs.cmu.edu BFF project page (empty).

## Sources: bake [B1]-[B45] (fetched 2026-12-06)

- [B1] "Render Baking", Blender 5.3 Manual. Blender Foundation, 2026. https://docs.blender.org/manual/en/latest/render/cycles/baking.html. Fetched yes (curl; WebFetch got 403).
- [B2] "Structure: Normals / Custom Split Normals / Free Normals", Blender 5.3 Manual. https://docs.blender.org/manual/en/latest/modeling/meshes/structure.html. Fetched yes (curl).
- [B3] "GPU Rendering", Blender 5.3 Manual. https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html. Fetched yes (curl).
- [B4] "Sampling", Blender 5.3 Manual (Cycles render settings). https://docs.blender.org/manual/en/latest/render/cycles/render_settings/sampling.html. Fetched yes (curl).
- [B5] "Normal Map Node", Blender 5.3 Manual. https://docs.blender.org/manual/en/latest/render/shader_nodes/displacement/normal_map.html. Fetched yes (curl).
- [B6] "Blender 4.1: Modeling" release notes (Auto Smooth removed). https://developer.blender.org/docs/release_notes/4.1/modeling/. Fetched yes (curl).
- [B7] "Blender 3.1: Cycles" release notes ("Adjacent Faces" margin). https://developer.blender.org/docs/release_notes/3.1/cycles/. Fetched yes (curl).
- [B8] "Blender 3.0: Cycles" release notes (baking with hardware ray tracing, denoising and adaptive sampling). https://developer.blender.org/docs/release_notes/3.0/cycles/. Fetched yes (curl).
- [B9] Blender source `intern/cycles/kernel/integrator/init_from_bake.h` (main branch). https://raw.githubusercontent.com/blender/blender/main/intern/cycles/kernel/integrator/init_from_bake.h. Fetched yes.
- [B10] Blender source `source/blender/render/intern/bake.cc` (main). https://raw.githubusercontent.com/blender/blender/main/source/blender/render/intern/bake.cc. Fetched yes.
- [B11] Blender source `source/blender/editors/object/object_bake_api.cc` (main). https://raw.githubusercontent.com/blender/blender/main/source/blender/editors/object/object_bake_api.cc. Fetched yes.
- [B12] Blender source `intern/cycles/blender/addon/ui.py` (bake panels) and `source/blender/makesrna/intern/rna_scene.cc` (bake property tooltips). Both on raw.githubusercontent.com/blender/blender/main/. Fetched yes.
- [B13] "Blender 2.81: Cycles" release notes (OptiX backend could not bake at that time). https://developer.blender.org/docs/release_notes/2.81/cycles/. Fetched yes (curl).
- [B14] M. S. Mikkelsen, `mikktspace.h` (2011, zlib-style licence in the file header) and repo page github.com/mmikk/MikkTSpace. https://raw.githubusercontent.com/mmikk/MikkTSpace/master/mikktspace.h. Fetched yes.
  mikktspace.com: BLOCKED (TLS error with WebFetch; with curl the server returned an ASP.NET error page).
- [B15] "Tangent Space", Adobe Substance 3D Bakers docs. Adobe. https://experienceleague.adobe.com/en/docs/substance-3d/bakers/features/tangent-space. Fetched yes.
- [B16] "FBX Importer: Model tab" (Normals / Tangents), Unity Manual (current). https://docs.unity.com/en-us/engine/current/manual/assets-and-media/asset-types/models/importing/fbximporter-model. Fetched yes (via redirect from docs.unity3d.com).
- [B17] "Nanite Virtualized Geometry Overview", Unreal Engine docs, updated 2026-06-09. Epic. Read through dev.epicgames.com/community/api/documentation/document.json?path=en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine. Fetched yes (JSON API; the HTML page renders with JS and has a captcha).
- [B18] "Common Parameters", Adobe Substance 3D Bakers docs. https://experienceleague.adobe.com/en/docs/substance-3d/bakers/bakers-settings/common-parameters. Fetched yes.
- [B19] "GPU Raytracing", Adobe Substance 3D Bakers docs. https://experienceleague.adobe.com/en/docs/substance-3d/bakers/features/gpu-raytracing. Fetched yes.
- [B20] "Substance Painter: lightning-fast bakers" (Summer 2019 / 2019.2). Adobe Substance Magazine, 2019-08-17. https://www.adobe.com/products/substance3d/magazine/substance-painter-lightning-fast-bakers.html. Fetched yes.
- [B21] N. Alarcon, "Ray Tracing Integration in Substance" (interview). NVIDIA Developer Blog, 2019-03-19. https://developer.nvidia.com/blog/ray-tracing-integration-in-substance/. Fetched yes.
- [B22] J. Wilson, "The Toolbag Baking Tutorial". Marmoset; page metadata says 2026-11-06. https://marmoset.co/posts/toolbag-baking-tutorial/. Fetched yes.
- [B23] "Baking Tips & Tricks", Marmoset Toolbag docs, updated 2025-03-10. https://docs.marmoset.co/?p=1383. Fetched yes.
- [B24] "System Requirements", Marmoset Toolbag docs. https://docs.marmoset.co/?p=1167. Fetched yes.
- [B25] "Normal map" and "Texture Baking", polycount wiki (MediaWiki 1.23, old community wiki, CC-BY-SA). http://wiki.polycount.com/wiki/Normal_map and http://wiki.polycount.com/wiki/Texture_Baking. Fetched yes (curl; WebFetch got connection refused).
- [B26] "Bake Geometry Textures 2.0" COP node, Houdini 22.0 docs. SideFX; node available since Houdini 21.0. https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures-2.0.html. Fetched yes.
- [B27] P. Ambrosiussen, "Baking Texture & Masking Maps at Lightspeed" (Labs Maps Baker talk). SideFX, undated. https://www.sidefx.com/learn/talks/baking-texture-masking-maps-at-lightspeed. Fetched yes.
- [B28] "Material casters", Simplygon SDK 10.1 docs. https://documentation.simplygon.com/SimplygonSDK_10.1.400.0/api/concepts/materialcasters.html. Fetched yes.
- [B29] "Modeling Tools in Unreal Engine" (Bake Textures / Bake All / Bake Vertex Colors / Bake RC), updated 2025-03-22. Epic. Read through the docs JSON API (path=en-us/unreal-engine/modeling-tools-in-unreal-engine). Fetched yes.
- [B30] xNormal home page (v3.19.3c, free, Windows only). https://xnormal.net/. Fetched yes.
- [B31] A. Sergeev, "Quick Tips on Skewing in Toolbag 3". 80.lv, 2017-01-17. https://80.lv/articles/quick-tips-on-skewing-in-toolbag-3. Fetched yes. Thin page: it wraps a video and has no technical text.
- [B32] J. Hasselgren, J. Munkberg, J. Lehtinen, M. Aittala, S. Laine, "Appearance-Driven Automatic 3D Model Simplification". EGSR 2021 (DL-only track), DOI 10.2312/sr.20211293; arXiv:2104.03989. Fetched yes: abstract page, full PDF, and the NVIDIA research page https://research.nvidia.com/labs/rtr/publication/hasselgren2021diffmodeling/.
- [B33] NVlabs/nvdiffmodeling (README and LICENSE.txt). https://github.com/NVlabs/nvdiffmodeling. Fetched yes.
- [B34] NVlabs/nvdiffrast (README and LICENSE.txt); Laine et al., "Modular Primitives for High-Performance Differentiable Rendering", ACM TOG 39(6), 2020. https://github.com/NVlabs/nvdiffrast. Fetched yes.
- [B35] B. Nicolet, A. Jacobson, W. Jakob, "Large Steps in Inverse Rendering of Geometry", ACM TOG 40(6) (SIGGRAPH Asia 2021). Repo and LICENSE at https://github.com/rgl-epfl/large-steps-pytorch. Fetched yes.
- [B36] J. Munkberg et al., "Extracting Triangular 3D Models, Materials, and Lighting From Images", CVPR 2022 (oral); arXiv:2111.12503. PDF and repo LICENSE.txt (https://github.com/NVlabs/nvdiffrec). Fetched yes.
- [B37] J. Knodt, Z. Pan, K. Wu, X. Gao (LightSpeed Studios), "Joint UV Optimization and Texture Baking", ACM TOG 2023 (SIGGRAPH Asia 2023), DOI 10.1145/3617683. Author PDF at https://gaoxifeng.github.io/papers/2023/TOG_High_Quality_Texture_Baking.pdf. Fetched yes. The dl.acm.org page was BLOCKED (403).
- [B38] D. Wang et al. (Meta Reality Labs), "AssetGen: Deployable 3D Asset Generation at Interactive Speed", arXiv:2605.26137, 2026-05-22. https://arxiv.org/pdf/2605.26137. Fetched yes.
- [B39] NVlabs/flip (README and LICENSE, BSD-3-Clause, v1.7). https://github.com/NVlabs/flip. Fetched yes.
- [B40] N. Alarcon, "FLIP: A Difference Evaluator for Alternating Images". NVIDIA Developer Blog, 2020-07-14 (the paper is Andersson, Nilsson, Akenine-Möller, Oskarsson, Åström, Fairchild, HPG 2020 / PACMCGIT 3(2), DOI 10.1145/3406183). https://developer.nvidia.com/blog/flip-a-difference-evaluator-for-alternating-images. Fetched yes. The paper's author list and DOI come from a search snippet; the blog confirms HPG 2020, Andersson and Nilsson.
- [B41] "NVIDIA Micro-Mesh". NVIDIA Developer. https://developer.nvidia.com/rtx/ray-tracing/micro-mesh. Fetched yes.
- [B42] NVIDIAGameWorks/Displacement-MicroMap-Toolkit README and LICENSE.txt, plus the -SDK LICENSE.txt and GitHub API metadata (created 2023-02-24, archived). https://github.com/NVIDIAGameWorks/Displacement-MicroMap-Toolkit. Fetched yes.
- [B43] ptex.us home page and wdas/ptex LICENSE (BSD-style, "Copyright 2014 Disney Enterprises"). https://ptex.us/ and https://raw.githubusercontent.com/wdas/ptex/main/LICENSE. Fetched yes.
- [B44] C. Yuksel, "Mesh Colors" research page (Mesh Colors, ACM TOG 29(2) 2010; Mesh Color Textures, HPG 2017; Patch Textures, HPG 2019 / TVCG 2020). http://www.cemyuksel.com/research/meshcolors/. Fetched yes.
- [B45] W. Barbier, J. Dupuy (Unity Technologies), "Htex: Per-Halfedge Texturing for Arbitrary Mesh Topologies", PACMCGIT 5(3), 2022 (HPG); arXiv:2207.05618. Abstract page and PDF. Fetched yes.

Blocked (not cited for content): mikktspace.com (TLS / server error); Unreal 4.27 normal-map creation docs, the UE 5.3
release blog, the EBakeMapType API page and the Nanite tessellation page; projects.blender.org T99204; dl.acm.org 10.1145/3617683
(author PDF used); a polycount synced-normals thread; the FLIP research page (404); a Simplygon blog post (404).
