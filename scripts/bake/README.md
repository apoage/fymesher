# scripts/bake - scripted texture bake (FYM-B2 / B2m / B2v2 / B3 / B3v / B4 / B4v / BK4 / BK4v)

Carries a textured source model's maps onto a reduced mesh, headless, with Blender. No own baker (owner decision, see
`docs/research/UV_AND_BAKE_SOTA_2026-12.md`): the work is Blender's Cycles selected-to-active bake, driven by two scripts.

```
python3 scripts/bake/bake.py --high <textured .glb/.gltf/.obj> --low <reduced mesh .glb/.gltf/.obj WITH UVs> --out <dir> \
    [--size 2048] [--maps basecolor,normal,ao,metalrough,emission] [--orm] [--force-textures] [--strict] \
    [--cage auto|<float>] [--margin-px 8] [--samples 16] [--unwrap none|smart] [--tile-px 2048] \
    [--double-sided auto|on|off]
```

Needs `blender` (tested: 5.3.0) on PATH (or `BLENDER_BIN`). If the machine-wide `orch-res` command exists the run goes
through `orch-res run blender --`; always under `timeout -s KILL <N>` (900 s floor, scaled up with texels and samples).
`bake.py` never imports bpy. On `SIGTERM` / `SIGINT`, `bake.py` terminates the entire child process tree (incl. Blender),
cleans up its staging directory, and leaves no partial output files.

## Outputs (all in `--out`)
- `basecolor.png` (RGBA when the high model's material uses alpha, see "Material channels"), `normal.png` (tangent
  space, OpenGL `+X, +Y, +Z`), `ao.png`, `metallicRoughness.png` (`orm.png` with `--orm`), `emission.png` (only the
  requested maps, and only the ones that are not written as glTF factors).
- `low_baked.glb`: the low mesh with embedded PNG textures and zero absolute paths, one material; the slot table is
  under "Material channels". Readable by Blender and `fymesher info`; `bake.py` reads it back WITHOUT Blender
  (`model_probe.glb_material_slots`: every texture / image / bufferView index must resolve, else exit 1) and records
  the slots in the report.
- `bake_report.json` (schema `fymesher.bake/1`): `inputs` (`path`, `sha256`, `bytes`), `size`, `tile_px`, `margin_px`,
  `samples`, `seed`, `engine`, `cage`, `unwrap`, `uv_overlap_texels`, `uv_overlap_pct`, per-map (`coverage_pct`,
  `ray_miss_pct`, `uv_texels`, `gutter_texels_added`, `png`, `file`, `sha256`; metalrough / emission also `constant`,
  `source` (`factors` = read from the materials, `baked` = measured on the bake), `factor`, emission `strength`;
  `file: null` = written as a glTF factor), `material` (factors, texture files, alpha mode and `double_sided` /
  `double_sided_mode` of the baked material; `alpha_decision` when a high material is
  `BLEND`: `mode`, `cutoff`, `reason`, `levels`, `share`, `hit_texels`, `source_mode`),
  `unbaked_features` (per high material), `carried_features` (`alpha`, `texture_transform`, `multiple_uv_sets`),
  `outputs` (`low_baked_glb` `file` + `sha256` + `materials`: the GLB slot table read back), `low_faces`, `high_faces`,
  `warnings`, `seconds`, `blender_version`, `command`, `job`, `argv`.

## How it bakes
- High objects are selected, the low mesh is active; Cycles on the CPU, fixed seed 0, adaptive sampling off, denoise off.
  N-gons are triangulated on import; instanced glTF meshes are made single-user before applying world transforms;
  multi-material high meshes are all converted by datablock pointer (`as_pointer()`).
- **Cage / ray distance:** `--cage auto` = ray origin pushed out by 2 % of the high bounding-box diagonal, rays reach
  2x that (so 2 % outside to 2 % inside the low surface). `--cage <float>` is the same rule with your distance in model
  units. Large flat bases make the diagonal big: pass a smaller value for a small object on a big ground plane.
- **Base colour** is baked from an Emission copy of the high material's base colour (texture or factor), NOT Cycles'
  DIFFUSE pass, which is `base colour x (1 - metallic)` and turns metal parts black (Khronos WaterBottle: 6 dB PSNR with
  DIFFUSE, 30 dB with emission). Normal and AO are baked first from the high materials as imported, so a normal map on
  the high composes into the baked normal. AO distance = 10 % of the diagonal.
- **Normal-map convention (OpenGL `+Y`, verified FYM-B2v2):** tangent-space `(+X, +Y, +Z)`. Verified analytically
  (< 1 deg mean error vs > 10 deg for DirectX `-Y`; composed high tilt + normal map < 1 deg) and by 3-light Cycles
  re-render of a sinusoidal bumpy plane (RMSE 3.66–3.83 with baked normal map vs 16.80–22.33 unmapped and 23.34–36.08
  with green flipped).
- **Coverage / ray-miss / UV overlap / flipped normals:** one 1-sample EMIT pass gives the exact ray-hit mask.
  `coverage_pct` = share of UV-covered texels hit by a ray; `ray_miss_pct` = 100 - that. Overlapping UVs on the low mesh
  (strict interior covered by >= 2 triangles) are counted in the same 1 B/texel mask and reported in `uv_overlap_texels`,
  `uv_overlap_pct`, and `warnings`. Opposing low vs high normals (flipped low normals / inverted cage direction) are
  checked via a small BVH on the low mesh (and `B < 128` on baked normals) and reported in `warnings`.
- **Gutter:** `--margin-px` rounds of deterministic 8-neighbour propagation from hit texels (not Blender's own margin,
  so the hit mask stays exact). Texels never reached: normal `(0.5, 0.5, 1)`, AO `1`, base colour = mean of the hits.
- `--unwrap smart`: only when the low mesh has NO UVs, Blender's Smart UV Project (66 deg, island margin
  `max(0.002, 2 * margin / size)`). If the low mesh has UVs the flag does nothing.
- `--double-sided auto|on|off` (default `auto`, FYM-BK4v): `auto` exports the baked material single-sided (`doubleSided`
  omitted / `false`, `use_backface_culling = True`) when every high material is single-sided, and `doubleSided: true`
  when any high material is double-sided (or un-materialed / `.obj`); `on` forces `doubleSided: true` (pre-BK4v
  behaviour); `off` forces single-sided. Open single-sided scans gain +3.4..+7.4 dB lit PSNR (`si-helen-keller-bust`
  35.19 -> 42.58 dB, `stanford-bunny` 29.84 -> 33.27 dB) with no closed-prop loss above 0.44 dB.

## Material channels (FYM-B4)
Every channel after normal / AO is an EMIT bake of one Principled BSDF input: `_blender_bake.py:EmitOverride` plugs
that input (texture, factor, or any node maths in front of it) into an Emission shader on every high material, bakes,
and restores the node tree (links, temporary nodes, material slots). Faces without a material, and materials without
a Principled BSDF (glTF unlit, custom shaders), bake as metallic 0, roughness 1, no emission, alpha 1. Multi-material
highs bake into the one material of the low mesh (tested: 2-material cube, metal half / rough half, exact texel values
2 texels from the material boundary).

| map / pass | source socket(s) | image | glTF slot in `low_baked.glb` |
|---|---|---|---|
| `basecolor` | Base Color | sRGB | `pbrMetallicRoughness.baseColorTexture` |
| alpha (automatic) | Alpha (after the importer's MASK node maths) | A channel of `basecolor.png` (linear) | `alphaMode` `MASK` (+ `alphaCutoff`) from the high material; a high with a `BLEND` material: `OPAQUE` / `MASK` 0.5 / `BLEND` from the baked alpha (FYM-BK4) |
| `normal` | (Cycles NORMAL bake) | Non-Color | `normalTexture` |
| `ao` | (Cycles AO bake) | Non-Color | `occlusionTexture` (R) |
| `metalrough` | G = Roughness, B = Metallic (R = 1, or AO with `--orm`) | Non-Color (linear) | `pbrMetallicRoughness.metallicRoughnessTexture`, or `metallicFactor` / `roughnessFactor` |
| `emission` | Emission Color x Emission Strength / S | sRGB | `emissiveTexture` + `emissiveFactor` [1, 1, 1], or `emissiveFactor` alone; S > 1 -> `KHR_materials_emissive_strength` S |

- **Factors instead of flat textures:** a channel is written as a glTF factor, with no PNG, when every high material
  gives it the same value without a node input (read from the materials, no bake at all), or when the baked hit
  texels span <= 1 8-bit step (`CONST_LSB = 1`; the factor is their mean; verified in FYM-B4v that a 3-level gradient
  `100, 101, 102` stays a texture while a flat texture collapses to a factor). All-black emission = no emission. With
  `--force-textures` metalrough / emission are always textures; with `--orm` metalrough is always a texture.
- **Emission strength:** S = the largest unlinked Emission Strength (>= 1); the bake is colour x strength / S so an
  8-bit texture does not clip, and S is exported as the emissive strength. A node-driven strength is baked as is and
  clips above 1 (warning).
- **ORM:** `--orm` writes `orm.png` (R = the AO map after its gutter, G / B as above) and `occlusionTexture` and
  `metallicRoughnessTexture` point at the same texture. Without `--orm`, when both AO and metalrough are textures,
  Blender's glTF exporter itself packs them into one `ao-metallicRoughness` image in the GLB (the standalone PNGs stay
  separate).
- **Carried vs unbaked features** (`model_probe._gltf_material_features`, per material of the HIGH model, glTF only):
  - **Carried** (`carried_features`, NOT refused by `--strict`): alpha `MASK` / `BLEND` (glTF `alphaMode`; OBJ `d < 1`,
    `Tr > 0`, `map_d`), `KHR_texture_transform` (offset, scale, rotation), and second UV sets (`texCoord != 0` /
    `multiple_uv_sets` — verified in FYM-B4v: Blender 5.3's glTF importer maps both into node trees and Cycles bakes
    them accurately into base colour, metallicRoughness, and normal on the low mesh's single UV0).
  - **Unbaked** (`unbaked_features`): extensions `KHR_materials_transmission`, `clearcoat`, `sheen`, `volume`,
    `iridescence`, `anisotropy`, `specular`, `diffuse_transmission`, `dispersion`, `unlit`, `pbrSpecularGlossiness`,
    and `COLOR_0` on a primitive (`vertex_colors`). Default: one warning line on stderr, `unbaked_features` + `warnings`
    in the report, exit 0; `--strict`: exit 2 before Blender starts and nothing written.

**Measured & validated (FYM-B4 / FYM-B4v, B3 harness, 7 bakeable models x 25 / 10 / 4 %, 2048 px, 6 views lit + unlit,
sheets and table under `out/bake_study_v02/`, validation JSON under `out/bake_study_v02/validate/`, not tracked):**
B1n = the B3 study's B1 low mesh and Smart-UV unwrap baked again with the default 5 maps. FYM-B4v independently
re-measured 4 models x 3 budgets (`khr-lantern`, `khr-water-bottle`, `khr-traffic-cone`, `khr-boombox`, 36 cells):
`0.000 dB` max delta vs B4 stored numbers (bit-identical Cycles CPU bake & render), and verified all 4 baked GLBs with a
non-Blender raw JSON + PIL reader (1,000 surface points/model: every texture/image/bufferView resolves; G=roughness
median MAE 0.0–3.0 8-bit levels, B=metallic median MAE 0.0–0.1, linear encoding confirmed vs 28–61 if sRGB and 67–201 if
G/B swapped; emission sRGB confirmed 1.0–1.1 MAE on lit texels vs 29–39 if linear; note interior thin-wall ray overshoot
under `--cage auto` on `khr-water-bottle` / `khr-lantern`). Independently recomputed 7-model W / T / L (lit PSNR vs
Blender's UV-keeping decimate A2, tie band 0.2 dB): `4W/0T/3L`, `4W/0T/3L`, `3W/0T/4L` (old 3-map bake `1W/0T/6L`,
`1W/0T/6L`, `2W/0T/5L`); B1n vs old bake lit `7W/0T/0L`, `6W/1T/0L`, `6W/1T/0L`, unlit `0W/7T/0L` on every budget.
Largest gains over old bake: `khr-water-bottle` +18.4 / +14.0 / +8.2 dB (35.65 / 31.18 / 24.73 dB vs A2 24.44 / 21.56 /
17.52), `khr-lantern` +17.7 / +14.4 / +3.3 dB (37.09 / 33.74 / 20.64 vs A2 32.31 / 28.82 / 22.80), `khr-boombox` +8.9 /
+3.8 / +2.8 dB (27.98 / 21.17 / 19.55 vs A2 22.94 / 18.45 / 15.95), `khr-traffic-cone` +5.9 / +6.0 / +6.1 dB (24.5 ->
30.5 dB, still behind A2 41.29 / 37.06 / 31.61). Texture bytes in the GLB grow 0..+39 % (constant-material models like
`arena-spar3d-fox` and `si-shuttle-discovery`: +0 bytes, factors only); bake time 11..69 s at 2048 px, peak RSS
1.27..1.57 GB.

**Memory (`orch-res run heavy`, `/usr/bin/time -v`, `khr-water-bottle` 10 % B1 low mesh, 4096 px, 16 spp, re-measured
FYM-B4v):** main 3-map bake `1523.9 MiB` (94.9 s) vs this 5-map bake `1546.1 MiB` (`+1.46 %`, 123.9 s) and `--orm`
`1543.2 MiB` (`+1.27 %`, 121.8 s) — well within 15 %. Passes run one after the other and each map array is freed before
the next, so the peak is that of a single map.

## Alpha mode of a mixed opaque / BLEND source, and normal-map carry (FYM-BK4)
- **alphaMode from the baked alpha.** All high materials bake into ONE material, so one `BLEND` material (a glass pane
  among opaque parts) used to make the whole atlas `BLEND` (every texel in the transparent pass). Now, when a high
  material is `BLEND`, the alpha is still baked per texel into `basecolor.png`'s A channel and the mode is chosen from
  the 8-bit alpha of the ray-hit texels (`bake_mem.alpha_mode_from_histogram`): `OPAQUE` if every texel is >= 0.999;
  `MASK` with cutoff 0.5 if >= 99.5 % of the texels sit within +-2 LSB of two levels, one of them opaque (>= 0.5 % of
  hit texels) and the other either cut-out (alpha ~= 0) or >= 0.5; `BLEND` otherwise (graded alpha, two-valued with a
  translucent level `0 < alpha < 0.5` that would vanish under `MASK` 0.5, or one translucent level everywhere).
  `bake_report.json` `material.alpha_decision` and `maps.basecolor.alpha.decision` say which and why. Sources whose
  materials are only `MASK` / `OPAQUE` bake exactly as before (byte-identical PNGs and GLB); with a `BLEND` material
  the PNGs are unchanged and only the GLB material's `alphaMode` / `alphaCutoff` can differ. Known limit: a constant
  alpha 0.5 glass next to opaque parts becomes `MASK` 0.5, i.e. renders opaque (one material cannot be both).
- **The high's normal map IS carried** (verified FYM-BK4): Cycles' selected-to-active NORMAL pass reads the high's
  shading normal, and the glTF importer wires the high's `normalTexture` (Non-Color, tangent space, UV map `UVMap`,
  strength 1) into the Principled `Normal` input, which the normal pass bakes before any `EmitOverride`. Synthetic:
  a flat high with a strong patterned normal map onto a flat low reproduces the pattern at 48.99 dB PSNR (flat map
  16.30 dB; `test_bake_bk4.py`). On public scans / props a bake from the high WITH its normal map beats a bake from the
  same high with the map stripped (numbers in `docs/status/FYM-BK4.md`).

## Game-ready LOD recipe: when to bake vs when to keep UVs (FYM-B3 / FYM-B3v + FYM-B4 / FYM-B4v)

> **One-command driver (FYM-LOD1 / FYM-LOD1v):** to generate a full `LOD0..LODn` chain automatically — choosing per LOD between `keep-uv` (`fymesher run --attributes`) and the `route.py` + `bake.py` path below via `recipes/tree/lod_tree.json`, or `--route best` without Blender — run `python3 scripts/lod/make_lods.py --in model.glb --out DIR` (see `scripts/lod/README.md`). The manual 2-step bake recipe below is what `make_lods.py`'s `bake` candidate runs.

```
# 1. reduce (router with arbiter, default --pick diverse; --out must be outside any git work tree; exit 3 = fallback to plain QEM)
OUT="${TMPDIR:-/tmp}/lod" CLI=target/release/fymesher
if python3 scripts/router/route.py --in model.glb --budget N --out "$OUT/route" --k 3 --fymesher "$CLI"; then
  cp "$OUT/route/routed.glb" "$OUT/low.glb"
else
  [ $? -eq 3 ] && "$CLI" decimate model.glb --target-faces N -o "$OUT/low.glb"
fi
# 2. new UVs (Blender Smart UV) + PBR bake (basecolor + alpha, normal, AO, metalrough, emission; add --orm for packed ORM;
#    1024 px is within 0.36 dB unlit of 4096 px at 768 px views)
python3 scripts/bake/bake.py --high model.glb --low "$OUT/low.glb" --out "$OUT/bake" --size 2048 --unwrap smart
# result: $OUT/bake/low_baked.glb (and bake_report.json)
```
- **Study baseline & PBR flip (`docs/perf/study/bake_study_v01.csv`, sheets `out/bake_study_v01/<model>.jpg` and `out/bake_study_v02/<model>_{10,4}.jpg`, 6 views @ 768 px, tie band 0.2 dB):** in the validated 8-model study (`FYM-B3 / FYM-B3v`, 27/27 sample cells re-measured within 0.03 dB; 16/111 cells where a decimator stalled > 1 % off target flagged in the CSV), the old 3-map bake (`B1`: base colour, normal, AO) beat Blender's UV-keeping decimate (`A2`) on unlit base colour (`4W/1T/2L` @25 %, `5W/0T/2L` @10 %, `5W/0T/2L` @4 %; equal-face <= 1 %: `4W/1T/1L`, `5W/0T/1L`, `5W/0T/1L`) but lost under lighting (`1W/0T/6L`, `1W/0T/6L`, `2W/0T/5L`; equal-face `1W/0T/5L`, `1W/0T/5L`, `2W/0T/4L`; controlled proof on `khr-water-bottle` and `khr-traffic-cone` @10 % showed stripping unbaked material channels on the undecimated source dropped lit PSNR to 17.30 / 26.84 dB, while under matched defaults `B1` scored 30.35 / 29.20 dB). With the 5-map PBR bake (`B1n`, `FYM-B4 / FYM-B4v`, 7 bakeable models), lit vs `A2` flips to **`4W/0T/3L` @25 %, `4W/0T/3L` @10 %, `3W/0T/4L` @4 %** (`B1n` vs old `B1` lit `7W/0T/0L`, `6W/1T/0L`, `6W/1T/0L`), with unlit unchanged (`B1n` vs `B1` unlit `0W/7T/0L`). Our UV map (`scripts/spikes/uv`, arm `B2`) has no advantage over Smart UV (`B2` vs `B1` lit `2W/4T/1L`, `0W/7T/0L`, `0W/7T/0L`; median `1.17x`, up to `4.9x` slower on `si-shuttle` 25 %, and regresses `khr-boombox` 25 % by `-9.0 dB` unlit).
- **When to bake (route B1n):** standard PBR assets driven by base colour, normal, AO, metallic, roughness, emission,
  or alpha (`MASK` / `BLEND`), including models with `KHR_texture_transform` or `TEXCOORD_1`, especially dense scans or
  assets reduced to <= 25 % where UV-preserving decimation tears seams (`arena-spar3d-fox`, `khr-water-bottle`,
  `khr-boombox`, `khr-lantern` @25/10 %). At 25 % and 10 %, B1n beats Blender's UV-keeping decimate (A2) lit on 4/7
  models and beats it unlit on 4–5/7.
- **When to keep original UVs (A2 Blender Decimate COLLAPSE keeping UVs, or `fymesher run --attributes` — incl. opt-in
  `seam_mode: "slide"` [`8W/1T/15L` vs Blender, `20W/1T/3L` vs default `"locked"`, default flip = `FYM-OQ-17`] and
  carried-normal opposition guard [`36/36` `out <= in`] — on clean-seam assets >= 10 %; where baking still loses and why):**
  1. **Unbaked glTF material extensions:** `khr-chair-damask` uses `KHR_materials_sheen` + `KHR_materials_specular`
     (B1n gains only +0.2..0.4 dB over old bake and loses -6.77 / -3.18 / -1.99 dB lit vs A2); `khr-traffic-cone` uses
     `KHR_materials_specular` + `KHR_materials_unlit` (bulb) AND suffers a large unlit base-colour resolution gap on its
     asphalt ground plane inside a single 2048 px atlas (-10.83 / -6.56 / -1.10 dB lit vs A2). Run `--strict` to fail
     fast when an asset uses unbaked extensions.
  2. **Models without a base-colour texture:** `obja-diane` uses `emissiveTexture` with a black `baseColorFactor`;
     `bake.py` refuses (exit 2: flat / vertex-colour baking is not implemented; the study's unlit pass renders black silhouettes).
  3. **Thin multi-part assemblies where free decimation collapses:** `si-shuttle-discovery` @10 / 4 % stalls at 17.5k
     faces with collapsed silhouette (IoU 0.77, 10.83 dB vs A2 28.02 / 22.78 dB) — a decimator failure, not the bake
     (at 25 % where geometry holds, B1n gains +2.50 dB over old bake, 27.86 vs A2 31.36 dB).
  4. **Very coarse 4 % on thin geometry:** `khr-lantern` @4 % loses -2.16 dB vs A2 (20.64 vs 22.80 dB) despite winning
     by +4.8 / +4.9 dB at 25 / 10 %.
- Tree leaf: `recipes/tree/uv_tree.json` `leaf_game_ready_lod`.

## Refusals (exit 2, one line on stderr, nothing written; pre-flight checks run before Blender starts, plus a post-bake symlink TOCTOU re-check before commit)
Low mesh has no UVs (without `--unwrap smart`) or has UVs outside `[0, 1]` (tolerance `1e-6`, also with `--unwrap smart`);
high model has no base-colour texture (or the named file is missing; vertex / flat-colour baking is not implemented);
`--strict` with an unbaked material feature (above); `--orm` without both `ao` and `metalrough` in `--maps`;
any output path equals an input path or referenced texture/buffer/mtl (symlinks and hard links checked), or `--high`
equals `--low` (re-bake: a file only the low references may be replaced if `--out/bake_report.json` lists it and
its sha256 is unchanged); `--out` is a symlink or exists and is not a directory; any output file path is a symlink (including dangling
symlinks and symlink loops), a directory, or a non-regular file (FIFO); `--high` / `--low` is a FIFO or not a regular file; unsupported extension or unreadable
model; bad `--size` (16..16384), `--tile-px` (256..4096), `--margin-px` (0..size/4), `--samples` (1..4096), `--maps`,
or `--cage`, or `--double-sided` (not `auto|on|off`). Exit 1: Blender missing or Blender failed (one line). Paths with spaces, quotes, and `$` are passed only
through the JSON job file.

## Memory & Tile Seams (FYM-B2m, re-measured FYM-B2v2)
One Cycles bake call allocates ~225 bytes per texel of its target image (+0.25 GB at 1024 px, +1.0 GB at 2048, +3.9 GB
at 4096; untiled 8192 would need ~15 GB, 16384 ~60 GB). Baking is cut into square UV tiles of `--tile-px` (default 2048);
tiles touched by no UV triangle (mask halo or exact triangle UV AABB) are skipped; maps stay uint8 (3 B/texel); gutter
runs in row strips with `--margin-px` row overlap (bit-identical to full dilation); PNGs stream through TGA. Peak RSS of
the whole Blender run (alone under `orch-res run heavy`, `/usr/bin/time -v`, 3 maps, 16 samples, Blender 5.3.0):

| size | khr-toy-car (109k tris) B2m before -> after | B2v2 re-measured (MiB) | predictor (MB) | 1M-tri sphere B2m before -> after |
|---:|---:|---:|---:|---:|
| 1024 | 778 -> 815 | — | 828 | 1476 -> 1500 |
| 2048 | 1463 -> 1452 | 1450.8 (HWM 1450) | 1745 | 2129 -> 2153 |
| 4096 | 4184 -> 1633 | 1647.7 (HWM 1647) | 1815 | 4554 -> 2503 |
| 8192 | refused (cap) -> 1909 | 1917.5 (HWM 1917) | 2091 | refused (cap) -> 2720 |
| 16384 | refused (cap) -> 4779 | not re-run | 5257 | not run |

All three FYM-B2v2 ToyCar re-measurements match FYM-B2m within 0.9 % (predictor `round(bake_mem.predict_peak_gb(size, 108936) * 1000)` is conservatively +1.7 % to +20.3 % above measured across 1024–16384 px: +1.7 % at 1024 px, +9.1 % to +20.3 % at 2048–8192 px, +10.0 % at 16384 px). Runs whose predicted peak exceeds 8 GB print `heavy: expect about N GB peak memory` on stderr and continue.

**Tile seams (FYM-B2v2):** 1024 px smooth gradient sphere (`tile 256` vs single `tile 1024`, single-tile repeat = 0 diff):
`normal` 0 diff everywhere, `basecolor` max diff 1 LSB (0 % > 1; seam mean 0.0040 vs interior 0.0032), `ao` MC seed
noise (mean 1.18, max 32 at 16 spp). Real models (`khr-water-bottle` and `khr-toy-car` at 1024, `tile 256` vs `1024`):
0 tile-seam texels differ by > 32 on `basecolor` or `normal` (`seam_max` 7–27). A single triangle spanning 3 tiles and an
island resting exactly on the `u = 0.5` tile border give 0 normal diff and <= 1 LSB basecolor diff.

## Quality Check (FYM-B2v2, 3 public Khronos models, 10 % decimate + Smart UV, 2048 px, 6 views @ 768 px)
Compared against a hand-scripted single-image Blender reference bake on the identical unwrapped low mesh (sheets under
`out/bake_v02/`, not tracked):

| model | high -> low tris | cov % | UV overlap % | unlit PSNR bake.py / Blender ref (mean / worst dB) | lit PSNR bake.py / Blender ref (mean / worst dB) |
|---|---:|---:|---:|---:|---:|
| `khr-water-bottle` | 4,510 -> 451 | 99.672 | 0.000 | 27.42 (25.14) / 27.42 (25.14) | 30.28 (27.78) / 30.28 (27.78) |
| `khr-traffic-cone` | 17,224 -> 1,722 | 100.000 | 0.000 | 41.33 (40.84) / 41.34 (40.84) | 30.73 (28.76) / 30.73 (28.76) |
| `khr-toy-car` | 108,936 -> 10,893 | 99.990 | 0.177 | 22.62 (21.96) / 22.62 (21.96) | 18.69 (17.38) / 18.69 (17.38) |

`bake.py` matches the hand-scripted Blender reference within 0.00–0.01 dB on every model. **Not validated / not built:**
sheen / clearcoat / transmission / specular / unlit baking (reported as unbaked, FYM-B4; e.g. ToyCar / ChairDamask cloth sheen), flat/vertex-colour
baking, own BVH cage survey (SPINE P4-bake), multi-UDIM, 16384 sphere memory run, cross-Blender/cross-CPU determinism.

## Determinism & Tests
- Two runs with the same tiling give byte-identical PNGs on this machine (Blender 5.3.0, CPU); AO noise pattern differs
  between different `--tile-px` values because Cycles' per-pixel RNG seed uses tile-local coordinates.
- Pure python (129 tests: 50 `test_bake` + 45 `test_bake_mem` + 15 `test_bake_pbr` + 3 `test_bake_bk4` + 16 `test_study_table`): `timeout -s KILL 600 setsid -w .venv/bin/python -m pytest -q scripts/bake -p no:cacheprovider < /dev/null`
- Opt-in Blender (23 tests: 10 `test_bake` + 8 `test_bake_pbr` + 5 `test_bake_bk4`, together about 55 s; do NOT wrap in `orch-res run blender` — `bake.py` takes the lease itself): same with `-m blender -rs`.
  `scripts/bake` is not in `pytest.ini` `testpaths`.
