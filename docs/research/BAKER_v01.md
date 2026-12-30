# `docs/research/BAKER_v01.md` — Native High-to-Low Surface Baker (`fymesher bake`, CPU + Vendor-Neutral `wgpu` GPU Stage)

**Status:** Implemented (`FYM-BK3`, 2026-12-15) — `crates/fymesher-mikk`, `crates/fymesher-core/src/bake/`, `fymesher bake`, router module `bake.maps` / writer `bake.dir`, and Blender add-on `'Bake (internal)'`.

---

## 1. Problem Formulation: Mesh as Base Layer, Maps as Residual

In a rate-distortion asset pipeline [S57][S58][S59], a simplified triangle or quad mesh $\mathcal{M}_{\text{low}}$ is the low-frequency geometric base layer, while baked surface maps carry the high-frequency residual $\mathcal{R} = \mathcal{M}_{\text{high}} \ominus \mathcal{M}_{\text{low}}$ across tangent-space normals, scalar displacement, ambient occlusion, bent normals, thickness, curvature, and PBR material channels (`basecolor`, `metallicRoughness` / `orm`, `emission`) [S9][S29][S30][S31][S32].

Two architectural requirements forced `fymesher` to build a native permissive baker rather than relying solely on `scripts/bake/bake.py` (headless Blender Cycles [S1][S4][S37]):

1. **Scale at 17–50 M source triangles (`H5`):** Blender's full scene graph, `BMesh` import, and Cycles duplicate structures consume `~1.15 MB / ktri` (`~20–58 GB` at `17–50 M` triangles; see `scripts/bake/bake_mem.py`). Moving `TriMesh` directly into `fymesher_core::bvh::Bvh::from_parts` keeps the high-mesh geometry footprint near **`~80 B/tri`** (`~1.6 GB` at `20 M` triangles, `~4.0 GB` at `50 M` triangles) with tiled image evaluation (`O(tile_size^2)` working buffers independent of `--size`).
2. **In-process residual visibility for the router (`S6`) and vendor-neutral GPU portability (`H1`):** The router needs a millisecond-to-second per-face residual probe (`fymesher_core::bake::probe_residuals`) before committing to UV unwrapping or PNG encoding, and the ray engine must run identically across NVIDIA, AMD, Intel, and software Vulkan drivers via WebGPU-core WGSL compute shaders (`wgpu` 31 [S11]) without CUDA, OptiX [S41], or vendor extensions, while keeping `fymesher-core` under `MIT OR Apache-2.0` [S61].

---

## 2. Method & Mathematical Specification

### 2.1 Shipped-Triangulation MikkTSpace Tangent Frame (`crates/fymesher-mikk`)

Target engines (Blender Cycles/EEVEE [S4], glTF 2.0 viewers [S9], Godot [S27], Unreal, Unity [S17][S18]) reconstruct the tangent basis from the **exact shipped triangle index buffer** using Morten S. Mikkelsen's 2011 `MikkTSpace` algorithm [S7] **without** orthogonalising or re-normalising the interpolated vertex normal $\tilde{\mathbf{N}}$ and tangent $\tilde{\mathbf{T}}$ prior to tangent-to-world transformation:

$$\tilde{\mathbf{N}} = \sum_{k=0}^{2} \lambda_k \mathbf{N}_k, \qquad \tilde{\mathbf{T}} = \sum_{k=0}^{2} \lambda_k \mathbf{T}_k, \qquad \tilde{\mathbf{B}} = s \cdot (\tilde{\mathbf{N}} \times \tilde{\mathbf{T}}), \quad s \in \{-1, +1\}$$

To guarantee zero-seam lighting across hard edges and mirrored UV shells ($s = -1$), `crates/fymesher-mikk` vendors the Zlib / `MIT OR Apache-2.0` `mikktspace` implementation [S7][S8] with zero external math dependencies and implements Mikkelsen's exact unnormalised $3 \times 3$ adjugate inverse (`world_to_tangent_exact`) at every subsample before re-normalising the resulting tangent-space vector:

- **OpenGL (`+Y`, default, glTF 2.0 / Blender convention [S9]):** $(t_x, t_y, t_z) \mapsto \tfrac{1}{2}(t_x + 1,\; t_y + 1,\; t_z + 1)$.
- **DirectX (`-Y`, `--normal-y directx` [S17][S18]):** negates $t_y$ prior to encoding.

When the high-resolution source asset itself carries a tangent-space `normalTexture` (e.g., Khronos `WaterBottle`, `Lantern`, `BoomBox`), `HighScene::evaluate` computes MikkTSpace tangents on the high mesh at build time and transforms the high normal map into world space via `tangent_to_world_exact` before projecting onto the low mesh's MikkTSpace basis — matching Cycles' `NORMAL` bake pass [S4].

### 2.2 UV-Space Tile Rasterisation & Conservative Edge Coverage (`bake/raster.rs`)

UV coordinates are normalised to OpenGL/Blender `V-up` (`v_up = 1 - v_gltf` for glTF inputs; unchanged for Wavefront OBJ). Triangles are binned into `tile_size x tile_size` tiles (`512 x 512` default). For each covered texel:

1. **Interior supersampling:** `1x1`, `2x2` rotated-grid supersampling (RGSS, default), or `4x4` regular stratified subsamples are tested in 2D barycentric coordinates.
2. **Conservative edge coverage:** When a triangle boundary crosses a texel cell whose RGSS sample centres all fall outside the triangle (narrow slivers and chart borders [S15][S16]), an exact 2D Separating Axis Theorem (SAT) triangle-vs-texel-square test detects intersection and clamps the cell centre onto the closest point on the UV triangle (`closest_uv_bary_in_tri`), eliminating seam cracks before gutter dilation.

### 2.3 Watertight Welded Surveyed Cage & Thin-Wall Backface Rejection (`bake/cage.rs`)

Hard-edge low meshes split vertices along sharp normals and UV seams. Extruding a cage along split shading normals opens gaps at convex hard edges where rays miss the high surface entirely [S16][S18]. Conversely, `scripts/bake/bake.py --cage auto` extrudes uniformly by $2\%$ of the global high bounding-box diagonal, which pierces straight through thin double-walled shells whenever the asset sits on a wide base or plinth.

`LowScene::build` solves both problems:

1. **Position-welded cage directions:** Coincident 3D vertices are welded strictly by quantized position so every corner sharing a 3D point shares one watertight angle-weighted unit extrusion direction $\mathbf{c}_v$.
2. **BVH signed-distance cage survey + opposing-blocker ceiling (`--cage survey`, default):** An adaptive barycentric lattice per low triangle (`>= 8k` survey rays even across 2-triangle cards) casts outward rays and queries `Bvh::closest_oriented` on the high mesh (`dot(n_high, n_low) >= backface_cos`, capped by `max_distance`, default $15\%$ of high bbox diagonal, with lateral closest-point fallback bounded to $\le 4\%$ of high bbox diagonal). Whenever an unfiltered outward ray encounters an opposing surface ($\mathbf{n}_{\text{hit}} \cdot \mathbf{c} < \text{backface\_cos}$), it records a blocker ceiling $0.75\,t_{\text{blocker}}$ so the cage stops cleanly inside inter-fin / shroud air gaps. Each welded vertex takes $1.25\times$ the local maximum outward clearance plus $10^{-4}\,\text{diag}$, propagated across its 1-ring and clamped to `[min_floor, min(blocker, max_distance)]`.
3. **Correspondence ray + fallback hierarchy (`kernels_cpu.rs`, `bake_gpu.wgsl`):**
   - Primary inward ray from $\mathbf{p}_{\text{low}} + d_{\text{cage}}\,\mathbf{c}$ along $-\mathbf{c}$ up to $t_{\max} = d_{\text{cage}} + d_{\text{inward}}$, rejecting hits with $\mathbf{n}_{\text{high}} \cdot \mathbf{n}_{\text{low}} < \text{backface\_cos}$ (`-0.25` default) [S33].
   - Optional outward ray from $\mathbf{p}_{\text{low}}$ along $+\mathbf{c}$ (catches high geometry slightly outside a fixed cage) followed by `Bvh::closest_oriented` fallback within `max_fallback_dist`.
   - Under `--match-by-name` (`S5`), canonical stems stripped of `_low` / `_high` (and Blender `.001` suffixes) isolate ray hits strictly to matching `part_id`s [S15][S16].

### 2.4 Deterministic Hemisphere & Surface Kernels (`S3`)

For `ao`, `bent_normal`, and `thickness`, ray directions are stratified over a $\lfloor\sqrt{R}\rfloor \times \lfloor\sqrt{R}\rfloor$ grid mapped via Malley's cosine-weighted disk projection around an orthonormal basis built with Duff et al.'s branchless construction. Per-sample jitter uses a pure `u32` 4-word Murmur3 finaliser keyed strictly on `(seed32, global_x, global_y, sub_idx, ray_idx)`:

- **Thread & tile invariance:** Because `(global_x, global_y, sub_idx, ray_idx)` is independent of thread scheduling and tile partitioning, and subsample reduction runs in ascending `sub_idx` order, CPU outputs are **byte-identical** at `1`, `4`, and `16` threads.
- **WGSL bit-identity:** The exact same `u32` hash and branchless ONB run in `bake_gpu.wgsl`.
- **Curvature (`curvature.png`):** Evaluates four symmetric tangent-plane probes at radius $r = \max\big(\mathrm{clamp}(1.5\,\text{texel\_world},\; 10^{-4}\,\text{diag},\; 0.015\,\text{diag}),\; 1.35\,\bar{e}_{\text{tri}}\big)$ ($\bar{e}_{\text{tri}}$ = mean edge of the hit triangle; `kernels_cpu.rs` `shade_and_reduce_tile` + `eval_curvature_one`, corrected FYM-BK5 after review LF2-4) around the high hit point via `Bvh::closest_oriented`, projecting normal differences onto the radial offsets (`0.5` = flat, `> 0.5` = convex ridge, `< 0.5` = concave valley).

### 2.5 Vendor-Neutral `wgpu` Compute Stage (`S4`, `bake/gpu.rs` + `bake_gpu.wgsl`)

Behind optional Cargo feature `gpu` (`wgpu` 31 [S11], `MIT OR Apache-2.0`):

1. **Strict WebGPU-core portability (`H1`):** `requested_core_features_and_limits` requests `wgpu::Features::empty()` (enforced by unit test `h1_requests_strictly_webgpu_core_features_and_limits`) and `wgpu::Limits::default()` with only core `max_storage_buffer_binding_size` and `max_buffer_size` raised up to `min(adapter_limits, 1 GiB)`.
2. **Multi-bank chunked BVH upload (`H5`):** At `50 M` triangles (`~1.07 GB` of `GpuNode` (33.5 M nodes x 32 B; corrected FYM-BK5 after review LF2-2) + `1.8 GB` of `GpuTri` data, exceeding standard `128 MiB`–`1 GiB` single-binding limits on WebGPU/Vulkan adapters), BVH nodes are striped across two storage banks (`nodes0..nodes1`) and triangles across four storage banks (`tris0..tris3`, using all 8 WebGPU-core storage bindings per stage), uploaded in **`16 MiB` staging chunks** flushed every `64 MiB` so host upload peak stays bounded.
3. **Hybrid `f32` traversal + `O(1)` `f64` hit refinement (`H2`):** The WGSL kernel traverses the flat `32 B/node` BVH stacklessly/iteratively in `f32` (`workgroup_size(64)`) and returns hit `prim_id`. On readback, the CPU re-evaluates exact `f64` Möller-Trumbore barycentrics on that single triangle in `O(1)` (falling back to CPU `f64` traversal on every ray the kernel marks ambiguous: a leaf hit inside the `1e-2` barycentric edge band, a near-tie, a degenerate normal or a stack overflow; that share is not measured), staying within the tested bound of `0.1 deg` on `>= 99.9 %` of texels (`h2_map_normal_cpu_vs_gpu`; the former `< 0.01 %` / `0.05 deg` figures were not backed by data, review LF2-1) of the authoritative CPU path on both NVIDIA hardware and Mesa Lavapipe software Vulkan.

### 2.6 Mip-Safe Gutter Dilation & PBR Factor Collapse (`bake/dilate.rs`, `bake/output.rs`)

Unreached UV-gutter texels are dilated for `margin_px` rounds using deterministic 8-neighbour priority (`N, S, W, E, NW, NE, SW, SE` in `V-up`, matching `scripts/bake/bake_mem.py`), copying texel values that are already unit length for the 3D unit-vector maps (`normal`, `bent_normal` are re-normalised once per texel before encoding; dilation itself only copies, corrected FYM-BK5 after review LF2-3), so mipmap downsampling never darkens island borders [S15][S18]. Constant `metallicRoughness` (without `--orm`) and `emission` maps within `CONST_LSB = 1` (`1/255`) collapse automatically into glTF scalar factors in `low_baked.glb` unless `--force-textures` is set, matching `scripts/bake/bake.py` [S9].

### 2.7 In-Process Per-Face Residual Probe (`S6`, `bake/probe.rs`)

`fymesher_core::bake::probe_residuals_on_scene` evaluates a deterministic 7-point barycentric quadrature rule on every triangle of any candidate `TriMesh` against a cached `HighScene` BVH — requiring **no UVs** and writing **no images** — returning per-face and area-weighted geometric height RMS (`height_rms_rel`), normal deviation energy (`normal_energy_mean`), intra-face scene-linear RGB variance (`color_energy_mean`), and `composite_residual` in milliseconds.

---

## 3. Licence Provenance (`H6`)

- **Core licence preserved:** `fymesher-core` and `fymesher-mikk` are `MIT OR Apache-2.0`.
- **Zero GPL code read or ported:** No Blender GPL source (`bake.cc` [S1], `object_bake_api.cc` [S2], `texture_margin.cc` [S3], `multires_bake.cc` [S39]) was read or ported. Blender was invoked exclusively as an external black-box oracle (`scripts/bake/bake.py`) for H3 parity verification [S34][S35].
- **Permissive dependencies verified:**
  - `fymesher-mikk` (`crates/fymesher-mikk`): vendored from `gltf-rs/mikktspace` (`MIT OR Apache-2.0` [S8]) + Mikkelsen 2011 Zlib notice (`NOTICE` [S7]).
  - `image` `0.25` (`MIT OR Apache-2.0`), `png` `0.18` (`MIT OR Apache-2.0`).
  - Optional `gpu` feature: `wgpu` `31.0.1` (`MIT OR Apache-2.0` [S11]), `pollster` `1.0.3` (`MIT OR Apache-2.0`), `bytemuck` `1.25.2` (`Zlib OR Apache-2.0 OR MIT`).
- **Named gap (BCn / KTX2 compressed texture export, `S5`):** Direct BC7 / BasisU KTX2 encoding (`intel-tex-rs-2` [S19] / `ISPCTextureCompressor` [S23] / `KTX-Software` [S12] / `basis_universal` [S60]) is not in the offline workspace Cargo cache and requires C++/ISPC FFI toolchains; documented as an explicit named gap for a follow-up compression stage.

---

## 4. Measured Evidence Summary

Full machine-readable tables are checked into:
- **H3 Blender Cycles parity (8 public models x `1k` & `2k`):** `docs/perf/study/bk3_parity_v01.csv` (harness: `scripts/bake/parity_bk3.py`; surveyed-cage thin-wall comparison render: `out/bake_v01/better_than_reference_cage.png`).
  - Under matched `--cage auto`, **8/8 models (`16/16` rows)** beat Blender Cycles `lit_PSNR` (`delta_lit_auto = +0.07 .. +0.91 dB`, mean `+0.34 dB`, above the `-0.50 dB` pass line; internal CPU bake `1.2x–3.6x` faster on 14/16 rows). Under default `--cage survey`, **7/8 models (`14/16` rows)** pass (`-0.08 .. +0.85 dB`), while hollow double-walled `arena-trellis2-baseball-hat` scores `-1.16 / -1.24 dB` under unbounded inward survey reach (`+0.33 / +0.34 dB` under `--cage auto`). On the 7-fin tilted louver radiator (`8 mm` fins, `16 mm` air gap), `--cage survey` reaches **`24.55 dB` lit (`+2.16 dB`) / `26.22 dB` unlit (`+3.98 dB`)** vs Blender `--cage auto` (`22.39 dB` / `22.24 dB`).
- **H1 / H2 / H5 scale & GPU speedup (`1.5M / 2M / 8M / 20M / 50M` synthetic highs at `2k` & `4k`):** `docs/perf/study/bk3_scale_gpu_v01.csv` (harness: `scripts/bake/scale_gpu_bk3.py`).
  - `bk3_bake_gpu` (`14/14` tests) passes on both hardware NVIDIA GeForce RTX 3090 (`1.89 s`) and software Mesa Lavapipe `llvmpipe` Vulkan ICD (`3.86 s`); AMD and Intel GPU hardware are untested. Across `1.74 M`, `2.50 M`, `8.40 M`, `20.07 M`, and `50.63 M` triangles (`24` rows), BVH memory stays **`80.09–87.88 B/tri`**; `50.63 M` triangles bake all 5 correspondence maps (`s1_all@2048`) in `41.77 s` CPU / `43.74 s` GPU (`5,283 MB` peak RSS under the `18 GB` cap) and `ao@2048` in `70.64 s` CPU vs `40.64 s` GPU (`1.74x` total / `5.55x` ray-tiles, `5,283 MB` RSS); `s3_hemi@2048` (`ao,bent_normal,thickness`) reaches **`15.12x` total / `24.99x` ray-tiles** at `1.74 M` and **`11.17x` total / `26.19x` ray-tiles** at `8.40 M`.
- **S6 residual probe Spearman correlation (3 models x 3 budgets vs full-bake `lit_PSNR`):** `docs/perf/study/bk3_probe_v01.csv` (harness: `scripts/bake/probe_study_bk3.py`).
  - Across `khr-water-bottle`, `khr-lantern`, and `arena-spar3d-fox` at `25% / 10% / 4%` face budgets (`9` candidates), within-model Spearman(`-composite_residual`, `lit_PSNR`) = **`1.0000` on all 3/3 models** and pooled Spearman = **`0.8500`** (`0.7167` for `-height_rms_rel` alone), running in **`1.50–81.09 ms`** in-process (`median 3.07 ms`) vs `2.94–6.98 s` (`median 4.48 s`) for UV unwrap + `1024` full bake.

---

## 5. Verified Sources

- **[S1]** Blender `bake.cc` (`GPL-2.0-or-later`, **not read or ported**; cited solely for licence boundary), https://raw.githubusercontent.com/blender/blender/main/source/blender/render/intern/bake.cc
- **[S2]** Blender `object_bake_api.cc` (`GPL-2.0-or-later`, **not read or ported**), https://raw.githubusercontent.com/blender/blender/main/source/blender/editors/object/object_bake_api.cc
- **[S3]** Blender `texture_margin.cc` (`GPL-2.0-or-later`, **not read or ported**), https://raw.githubusercontent.com/blender/blender/main/source/blender/render/intern/texture_margin.cc
- **[S4]** Cycles `init_from_bake.h` & `scene/bake.cpp` (`Apache-2.0`), https://raw.githubusercontent.com/blender/blender/main/intern/cycles/kernel/integrator/init_from_bake.h and https://raw.githubusercontent.com/blender/blender/main/intern/cycles/scene/bake.cpp
- **[S7]** M. S. Mikkelsen, `mikktspace.h` (2011, Zlib-style permissive licence), https://raw.githubusercontent.com/mmikk/MikkTSpace/master/mikktspace.h
- **[S8]** `gltf-rs/mikktspace` `Cargo.toml` (`MIT/Apache-2.0`), https://raw.githubusercontent.com/gltf-rs/mikktspace/master/Cargo.toml
- **[S9]** Khronos glTF 2.0 Specification (`Specification.adoc`, MikkTSpace tangent space & PBR metallic-roughness maps), https://raw.githubusercontent.com/KhronosGroup/glTF/main/specification/2.0/Specification.adoc
- **[S11]** `gfx-rs/wgpu` `LICENSE.MIT` & `LICENSE.APACHE` (`MIT OR Apache-2.0`), https://raw.githubusercontent.com/gfx-rs/wgpu/trunk/LICENSE.MIT and https://raw.githubusercontent.com/gfx-rs/wgpu/trunk/LICENSE.APACHE
- **[S12]** Khronos `KTX-Software` `LICENSE.md` (`Apache-2.0`), https://raw.githubusercontent.com/KhronosGroup/KTX-Software/main/LICENSE.md
- **[S15]** Adobe Substance 3D Bakers, *Common Parameters*, https://experienceleague.adobe.com/en/docs/substance-3d/bakers/bakers-settings/common-parameters
- **[S16]** Marmoset Toolbag, *Baking Tutorial* & *Baking Tips & Tricks*, https://marmoset.co/posts/toolbag-baking-tutorial/ and https://docs.marmoset.co/?p=1383
- **[S17]** Adobe Substance 3D Bakers, *Tangent Space*, https://experienceleague.adobe.com/en/docs/substance-3d/bakers/features/tangent-space
- **[S18]** Polycount Wiki, *Normal map* & *Texture Baking*, http://wiki.polycount.com/wiki/Normal_map and http://wiki.polycount.com/wiki/Texture_Baking
- **[S19]** `Traverse-Research/intel-tex-rs-2` `Cargo.toml` (`MIT/Apache-2.0`), https://raw.githubusercontent.com/Traverse-Research/intel-tex-rs-2/main/Cargo.toml
- **[S23]** Intel `ISPCTextureCompressor` `license.txt` (`MIT`), https://raw.githubusercontent.com/GameTechDev/ISPCTextureCompressor/master/license.txt
- **[S27]** `godotengine/godot` `LICENSE.txt` (`MIT`), https://raw.githubusercontent.com/godotengine/godot/master/LICENSE.txt
- **[S29]** J. Cohen, M. Olano, D. Manocha, *"Appearance-preserving simplification"*, SIGGRAPH '98, https://doi.org/10.1145/280814.280832
- **[S30]** P. Cignoni, C. Montani, C. Rocchini, R. Scopigno, *"A general method for preserving attribute values on simplified meshes"*, IEEE Vis '98, https://doi.org/10.1109/VISUAL.1998.745285
- **[S31]** P. Cignoni, C. Montani, C. Rocchini, R. Scopigno, M. Tarini, *"Preserving attribute values on simplified meshes by resampling detail textures"*, The Visual Computer 15(10):519–539, 1999, https://doi.org/10.1007/s003710050197
- **[S32]** P. V. Sander, J. Snyder, S. J. Gortler, H. Hoppe, *"Texture mapping progressive meshes"*, SIGGRAPH 2001, https://doi.org/10.1145/383259.383307
- **[S33]** M. Tarini, P. Cignoni, R. Scopigno, *"Visibility based methods and assessment for detail-recovery"*, IEEE Vis 2003, https://doi.org/10.1109/VISUAL.2003.1250407
- **[S34]** FSF GNU GPL FAQ, `#GPLOutput`, https://www.gnu.org/licenses/gpl-faq.html#GPLOutput
- **[S35]** FSF GNU GPL FAQ, `#WhatCaseIsOutputGPL`, https://www.gnu.org/licenses/gpl-faq.html#WhatCaseIsOutputGPL
- **[S37]** Blender Manual, *About Free Software and the GPL* & *Render Baking*, https://docs.blender.org/manual/en/latest/getting_started/about/license.html and https://docs.blender.org/manual/en/latest/render/cycles/baking.html
- **[S39]** Blender `multires_bake.cc` (`GPL-2.0-or-later`, **not read or ported**), https://raw.githubusercontent.com/blender/blender/main/source/blender/render/intern/multires_bake.cc
- **[S41]** NVIDIA OptiX Ray Tracing Engine, https://developer.nvidia.com/rtx/ray-tracing/optix
- **[S57]** D. King, J. R. Rossignac, *"Optimal bit allocation in compressed 3D models"*, Comput. Geom. 14(1–3):91–118, 1999, https://doi.org/10.1016/S0925-7721(99)00025-5
- **[S58]** F. Caillaud, V. Vidal, F. Dupont, G. Lavoué, *"Progressive compression of arbitrary textured meshes"*, CGF 35(7):475–484, 2016, https://doi.org/10.1111/cgf.13044
- **[S59]** C. Portaneri, P. Alliez, M. Hemmer, L. Birklein, E. Schömer, *"Cost-driven framework for progressive compression of textured meshes"*, ACM MMSys '19, pp. 175–188, 2019, https://doi.org/10.1145/3304109.3306225
- **[S60]** `BinomialLLC/basis_universal` `LICENSE` (`Apache-2.0`), https://raw.githubusercontent.com/BinomialLLC/basis_universal/master/LICENSE
- **[S61]** FSF GNU GPL FAQ, `#AllCompatibility`, https://www.gnu.org/licenses/gpl-faq.html#AllCompatibility
