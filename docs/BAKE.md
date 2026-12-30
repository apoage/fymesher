# `docs/BAKE.md` — Native High-to-Low Surface Baker (`fymesher bake`)

`fymesher bake` transfers geometric detail, surface lighting proxies, and PBR materials from a high-resolution source mesh (`17–50 M` triangles supported under an `18 GB` memory cap) onto the UV layout of a reduced triangle or quad mesh, producing engine-ready PNG maps, an optional self-contained `low_baked.glb`, and a structured `bake_report.json`.

For method details, MikkTSpace derivation, GPU multi-bank BVH layout, and verified citations, see `docs/research/BAKER_v01.md`. For the headless Blender Cycles reference oracle, see `scripts/bake/README.md`.

---

## 1. Quick Start (`fymesher bake`)

```bash
# Default correspondence bake (normal.png, height.png 16-bit, color.png, low_baked.glb, bake_report.json)
fymesher bake --high high.glb --low low_uv.glb -o out_bake --size 2048

# Full PBR + ambient occlusion + ORM packing (Matches scripts/bake/bake.py output contract)
fymesher bake --high high.glb --low low_uv.glb -o out_pbr \
    --size 2048 --maps basecolor,normal,ao,metalrough,emission --orm

# Hemisphere & surface analysis maps (deterministic across 1 / 4 / 16 CPU threads; GPU-accelerated when built with --features gpu)
fymesher bake --high scan_20M.ply --low low_uv.glb -o out_surface \
    --size 4096 --maps normal,height,ao,bent_normal,thickness,curvature --rays 64 --backend auto

# DirectX (-Y) normal map + multi-part `_low` / `_high` isolation + UDIM 1001+ tiles
fymesher bake --high weapon_parts_high.glb --low weapon_parts_low.glb -o out_weapon \
    --size 2048 --maps basecolor,normal,ao,metalrough --normal-y directx --match-by-name --udim

# Fast per-face residual probe for router / LOD scoring (no UVs required on low mesh, no PNGs written)
fymesher bake --high high.glb --low candidate_low.obj --probe-only
```

### Key CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--high <FILE>` | *(required)* | High-detail source mesh (`.glb`, `.gltf`, `.obj`, `.ply`). |
| `--low <FILE>` | *(required)* | Target low-poly mesh with UVs (`.glb`, `.gltf`, `.obj`, `.ply`; or pass `--auto-unwrap` / `--probe-only`). `--high` and `--low` naming the same file is refused. |
| `-o, --out <DIR>` (alias `--output`) | *(required unless `--probe-only`)* | Output directory for PNGs, `low_baked.glb`, and `bake_report.json`. An existing directory is reused (same-named files in it are overwritten; other files are left alone, and leftover bake outputs that this run did not write are named in a warning). Refuses a symlinked output directory, a path that exists and is not a directory, symlinked or directory output files, and outputs that alias `--high` / `--low` or their sidecar files. |
| `--maps <CSV>` | `normal,height,color` | Comma-separated subset of: `normal`, `height`, `color`, `basecolor`, `position`, `id`, `ao`, `bent_normal`, `thickness`, `curvature`, `metalrough`, `emission` (the CSV parser also accepts `displacement`, `colour`, `base_color`, `albedo`, `ambient_occlusion`, `bentnormal`, `metallic_roughness`, `metallicroughness`, `emissive`; duplicates are dropped). |
| `--size <PX>` | `1024` | Square map resolution (`16..=16384`). |
| `--tile-size <PX>` | `512` | Working tile edge (`32..=4096`); image working RAM scales with `tile_size^2`, not `size^2`. |
| `--margin-px <PX>` | `16` at `--size >= 1024`, else `8` | 8-neighbour gutter dilation width (`0..=256`; alias `--margin`). The default is mip-4 safe at `1024` px and above (a 16 x 16 box block holding a UV-interior texel never reaches the miss fill) and mip-3 safe below; versus the former fixed `8` it changes only texels no ray hit: gutter texels and ray-miss texels inside islands within 16 px of a hit; every hit texel is unchanged (FYM-BK5). `--auto-unwrap` packs charts with `8` px unless `--margin-px` is given, and the packing margin is capped at `min(64, (size - 8) / 4)`. |
| `--supersample <1\|2\|4>` | `2` | Subsamples per texel (`1` = `1x1`, `2` = `2x2` RGSS, `4` = `4x4`) + conservative SAT edge coverage. |
| `--cage <auto\|survey\|FLOAT>` | `auto` | `auto`: uniform offset of `2%` of the high bbox diagonal along the shading normal (default since FYM-BK3v, same as `bake.py --cage auto`); `survey`: per-vertex signed-distance BVH survey + welded 1-ring smoothing (opt-in: better on thin double walls, worse on some scans / generated meshes, see "Cage default" below); `<FLOAT>`: fixed offset in mesh units (finite, `>= 0`). |
| `--max-distance <FLOAT>` | depends on `--cage` | Finite, `> 0`, mesh units. It is NOT a uniform cap on ray length; what it controls differs per cage mode, see "Cage and ray distances" below. With `--probe-only` it is the probe's search distance (default `5%` of the high diagonal). |
| `--ao-distance <FLOAT>` | `10%` of high diag | Finite, `> 0`. Occlusion ray length for `ao` and `bent_normal` (effective value floored at `1e-8`). |
| `--thickness-distance <FLOAT>` | `25%` of high diag | Finite, `> 0`. Inward ray length for `thickness` (effective value floored at `1e-8`). |
| `--backface-cos <FLOAT>` | `-0.25` | Finite, in `-1..=1`; `--probe-only` uses this dot threshold directly. Baking tries a facing cage hit first (respecting stricter positive thresholds), then for negative values a coincident double-sided back (`-1`: any back, even single-sided), shaded from the low side, before trying the outward ray and closest point. |
| `--no-closest-fallback` | off (fallback on) | Disables BOTH fallbacks after a cage-ray miss: the outward retry ray and the oriented closest-point search. A miss then stays a miss. |
| `--normal-y <opengl\|directx>` | `opengl` | Green-channel convention for `normal.png` and `bent_normal.png` (`opengl` = `+Y`, `directx` = `-Y`). |
| `--bit-depth <auto\|8\|16>` | `auto` | `auto` writes 16-bit PNGs for `height` and `position` and 8-bit PNGs for all other maps (alias `--bits`). |
| `--rays <N>` | `64` | Hemisphere ray budget per texel (`1..=1024`) for `ao`, `bent_normal`, `thickness`: each subsample traces `max(1, ceil(rays / supersample^2))` stratified cosine-weighted rays (default `64` at `--supersample 2` = 16 rays per subsample). |
| `--seed <U64>` | `42` | Deterministic global `(seed, x, y, sub, ray)` RNG seed. |
| `--orm` | `false` | Pack `R = AO, G = Roughness, B = Metallic` into `orm.png` (requires `ao` and `metalrough` in `--maps`). |
| `--force-textures` | `false` | Always emit `metallicRoughness.png` and `emission.png` even when constant within `1/255`. |
| `--no-glb` | `false` | Skip writing `low_baked.glb` (write PNGs + `bake_report.json` only); also skips the GLB watertight check below. |
| `--auto-unwrap` | `false` | UV-unwrap `--low` via `fymesher_core::uv::unwrap` only when `--low` carries no UV set 0; existing UVs are always used as-is. Without it (or `"auto_unwrap": true` in `--params`) a low mesh with no UVs is an error. |
| `--match-by-name` | `false` | Pair `_low` / `_high` (and `-low` / `-high`, `.001`) parts by stem so adjacent parts never cross-bleed. |
| `--udim` | `false` | Bake occupied UDIM tiles (`1001..1100`) to `<map>.<UDIM>.png`. A `--udim` bake writes NO `low_baked.glb`. |
| `--height-range <global\|tile>` | `global` | `--udim` `height` normalisation: `global` = ONE `scale` for every tile (one displacement material works on the whole asset); `tile` = each tile its own range (finer steps on flat tiles; the engine must read `maps.height.tiles.<UDIM>.scale`). Both are reported per tile in `bake_report.json` `maps.height.tiles` (FYM-BK5). |
| `--backend <auto\|cpu\|gpu>` | `auto` | `cpu` is authoritative; `gpu` runs vendor-neutral `wgpu` WGSL compute kernels (built with `--features gpu`), falling back to CPU with one stderr notice if no WebGPU/Vulkan adapter is present. |
| `--probe-only` | `false` | Run `probe_residuals` only (prints per-face & aggregate height/normal/colour residual JSON, `schema: fymesher.bake.probe.v1`, to stdout; no UVs or `-o` needed; nothing is written to disk). Only `backface_cos` and `max_distance` reach the probe (search distance default `5%` of the high diagonal, floored at `1e-8`); the other bake settings are still validated but do not change the probe. |
| `--params <JSON>` | *(none)* | Inline `BakeParams` JSON object (a JSON string on the command line, not a file path; unknown keys are rejected). How it combines with the other flags is **conditional**, see "`--params` precedence" below. |
| `--allow-open` | `false` | When the written `low_baked.glb` breaks the WATERTIGHT RULE (closed `--low`, open output), exit `0` with a stderr warning instead of exit `3`. The check is recorded as `watertight_check` (with `allow_open`) in the JSON printed to stdout, not in the on-disk `bake_report.json`; it runs only when `low_baked.glb` is written. Exit `3` does not remove the files already written. The baker never changes the mesh. |

### Cage and ray distances

All bbox-relative defaults use the **high** mesh's bounding-box diagonal (`diag`). For each texel sample the baker casts one ray from `p_low + offset * dir` back along `-dir` with length `t_max = offset + inward_reach` (`dir` = shading normal for `auto` / fixed, the welded cage direction for `survey`). If it finds no accepted hit and the closest-point fallback is on, it retries with an outward ray from `p_low` along `+dir` of length `fallback`, then an oriented closest-point search within radius `fallback`.

| `--cage` | `offset` | `inward_reach` | `fallback` | `cage.max_distance` in report |
|---|---|---|---|---|
| `auto` | `0.02 * diag` | `R - offset`, where `R = max(--max-distance or 0.04 * diag, offset)` | `R` | `R` |
| `<FLOAT>` = `e` | `e` | `max(R - e, e)`, where `R = max(--max-distance or max(2e, 0.02 * diag), e)` | `R` | `R` |
| `survey` | per vertex, clamped to `[floor, min(cap, local blocker)]` | `cap = max(--max-distance or 0.15 * diag, 1e-9)` | `max(--max-distance or clamp(1.5 * p95 offset, 0.005 * diag, 0.04 * diag), 1e-9)` | `cap` |

Consequences:
- With `auto`, a `--max-distance` at or below `0.02 * diag` leaves `inward_reach = 0`: only the outward segment down to the low surface is searched.
- With a fixed cage the inward reach is floored at the offset, so the cast can exceed `--max-distance`: `--cage 1 --max-distance 1` casts `t_max = 1 + max(1 - 1, 1) = 2`.
- With `survey`, `--max-distance` (or the `15%` default) is the per-vertex offset cap AND the inward reach, not the total ray length (which can reach about twice the cap); it also replaces the fallback distance.
- The survey offset floor is `0.0005 * diag` (at most half the cap); the `FYMESHER_BAKE_SURVEY_FLOOR` environment variable is a measurement switch, not a product setting.

### `--params` precedence

Explicit CLI flags do **not** always override `--params`. Without `--params` every flag (or its default) is used. With `--params`, the JSON object is parsed first (missing keys take the `BakeParams` defaults) and then each flag is merged by one of three rules (`crates/fymesher-cli/src/bake_cmd.rs`, `run`):

| Rule | Flags | Effect when `--params` is given |
|---|---|---|
| Value differs from the CLI default | `--maps` (exact string `normal,height,color`), `--size` (`1024`), `--tile-size` (`512`), `--supersample` (`2`), `--rays` (`64`), `--seed` (`42`), `--normal-y` (`opengl`), `--bit-depth` (`auto`), `--cage` (`auto`), `--backface-cos` (`-0.25`), `--backend` (`auto`) | The flag wins only when its value differs from the CLI default. Passing the default value explicitly (e.g. `--size 1024`) cannot reset a JSON value: the JSON value is kept. |
| Flag given | `--margin-px`, `--max-distance`, `--ao-distance`, `--thickness-distance`, `--height-range` | The flag wins whenever it is present, whatever its value. |
| One-way switch | `--orm`, `--force-textures`, `--auto-unwrap`, `--match-by-name`, `--udim` (can only turn on); `--no-glb`, `--no-closest-fallback` (can only turn off) | The switch forces its direction when given; when absent the JSON value is kept. No flag turns a JSON `true` for `orm` / `udim` / ... back off. |

The merged parameters are then validated once (ranges, `orm` needs `ao` + `metalrough`). `--backface-cos` is range-checked on the flag value even when the JSON value is kept.

JSON notes: map names inside `--params` must be the canonical ones (the CSV aliases are `--maps` only); `cage` is `"auto"`, `"survey"`, a number `>= 0` or a numeric string; `conservative_edges` (default `true`) has no flag and is reachable only through `--params`; `--backface-cos` counts as differing from its default only when it is more than `1e-12` away.

| Command | Effective value |
|---|---|
| `--params '{"size":2048}' --size 1024` | `size = 2048` |
| `--params '{"size":2048}' --size 512` | `size = 512` |
| `--params '{"cage":"survey"}' --cage auto` | `cage = survey` |
| `--params '{"backend":"gpu"}' --backend auto` | `backend = gpu` |
| `--params '{"ao_distance":0.5}' --ao-distance 0.2` | `ao_distance = 0.2` |
| `--params '{"orm":true,"maps":["ao","metalrough"]}'` (no `--orm`) | `orm = true` |
| `--params '{"write_glb":false}'` (no `--no-glb`) | no `low_baked.glb` |

### GLB watertight check

After a successful non-probe bake the CLI checks `<out>/low_baked.glb` against the WATERTIGHT RULE (input = `--low` as loaded, output = the GLB read back from disk). The check runs only on a `low_baked.glb` that this run wrote: none is written with `--no-glb` or `--udim`, and a leftover one in a reused output directory is not read.
- `bake_report.json` on disk is written before the check and never contains `watertight_check`; only the JSON printed to stdout gains `watertight_check` (with `allow_open`).
- If the rule is broken (closed `--low`, open GLB): with `--allow-open` one stderr warning and exit 0; otherwise one stderr line and exit 3. The written files stay on disk in both cases (no rollback).
- If `--low` or the GLB cannot be read back, the command fails (stdout `{"error": ...}`, exit 2) after the outputs were already written.
- The GLB is built from the low mesh's triangles and positions (positions stored as `f32`; corners that differ in position, normal or UV become separate vertices) with the shading normals and the baking UVs; when `--low` was auto-unwrapped those UVs are newly generated, so the GLB's attributes need not match `--low`'s.

---

## 2. Output Files & Map Encodings

| Map | File (`--udim`: `<stem>.<1001+>.png`) | Color Space | Default Bit Depth | Encoding |
|---|---|---|---|---|
| `normal` | `normal.png` | `Non-Color` (linear) | 8-bit | MikkTSpace tangent normal (`+X` right, `+Y` up OpenGL / `-Y` DirectX, `+Z` out); miss/background `(128, 128, 255)`. |
| `height` | `height.png` | `Non-Color` (linear) | **16-bit** | Signed displacement $\Delta h = (\mathbf{p}_{\text{high}} - \mathbf{p}_{\text{low}}) \cdot \mathbf{n}_{\text{low}}$ stored as `v = midlevel + \Delta h / scale` with `midlevel = 0.5` and `scale = 2 max|\Delta h|` (recorded in `bake_report.json`; decode `\Delta h = (v - midlevel) * scale`). With `--udim`, `maps.height.tiles.<UDIM>` gives each tile's `scale` / `range` / `observed_range`; the top-level `scale` is the one global scale (`--height-range global`, default) and is absent with `--height-range tile`. |
| `color` / `basecolor` | `color.png` / `basecolor.png` | `sRGB` | 8-bit (`RGB` or `RGBA`) | Scene-linear supersampled high albedo (`baseColorTexture x baseColorFactor x COLOR_0`, OBJ `map_Kd x Kd`) encoded to sRGB; `RGBA` when high material uses `MASK` / `BLEND` alpha. |
| `position` | `position.png` | `Non-Color` (linear) | **16-bit** | Hit position normalised to `[0, 1]^3` inside the high AABB (`bbox_min` / `bbox_max` in `bake_report.json`). |
| `id` | `id.png` | `Non-Color` | 8-bit | High-contrast deterministic golden-ratio RGB colour per part (`--match-by-name`), material slot, or primitive ID. |
| `ao` | `ao.png` | `Non-Color` (linear) | 8-bit | Cosine-weighted unoccluded hemisphere visibility within `ao_distance` (default `10%` of high bbox diagonal). Alpha-MASK cut-outs (`alpha < alphaCutoff`) do not occlude (FYM-BK5; also `bent_normal` and `thickness`). |
| `bent_normal` | `bent_normal.png` | `Non-Color` (linear) | 8-bit | Mean unoccluded cosine-weighted direction projected into the low mesh's MikkTSpace tangent frame. |
| `thickness` | `thickness.png` | `Non-Color` (linear) | 8-bit | Mean over all inward cosine-weighted rays of the first-hit distance, where a ray that hits nothing within `thickness_distance` counts as the full `thickness_distance`; divided by `thickness_distance` (default `25%` of high bbox diagonal) and clamped to `[0, 1]`. Not an average over hits only. |
| `curvature` | `curvature.png` | `Non-Color` (linear) | 8-bit | Local mean curvature from 4 tangent-plane BVH probes (`0.5` = flat, `> 0.5` = convex ridge, `< 0.5` = concave valley). |
| `metalrough` | `metallicRoughness.png` or `orm.png` | `Non-Color` (linear) | 8-bit | glTF 2.0 channel layout: `R = 1.0` (`AO` when `--orm`), `G = Roughness`, `B = Metallic`. Collapses to glTF factors when constant within `1 LSB` (unless `--orm` or `--force-textures`). |
| `emission` | `emission.png` | `sRGB` | 8-bit | Emissive RGB (`KHR_materials_emissive_strength` factor preserved when `> 1.0`). Collapses to factor / omitted when black or constant within `1 LSB`. |

---

## 3. Using `bake.maps` Inside Router Recipes

Recipes can bake against the high-resolution input as loaded (`"high_ref": "source"` keeps it from before simplification; no step needs to name it), run `clean` / `decimate` / `quad` / `uv.unwrap`, and bake directly in one `fymesher run` pipeline via module `bake.maps` and writer `bake.dir`. The loaded surface is always available as the reserved reference `"source"` (a step may not declare `"ref": "source"` itself); `uv.unwrap` takes its unwrapper settings nested under `"uv"` (plus the optional target UV `"set"`, default `0`), and `bake.maps` takes `BakeParams` under `"bake"`:

```json
{
  "recipe": 1,
  "id": "decimate-unwrap-and-bake",
  "steps": [
    { "do": "run", "id": "clean", "module": "clean.t210" },
    { "do": "run", "id": "dec",   "module": "decimate.qem", "params": { "target_faces": 2000 } },
    { "do": "run", "id": "uv",    "module": "uv.unwrap",    "params": { "set": 0, "uv": { "texture_size": 2048, "margin_px": 8 } } },
    {
      "do": "run",
      "id": "bake",
      "module": "bake.maps",
      "params": {
        "high_ref": "source",
        "bake": {
          "size": 2048,
          "maps": ["basecolor", "normal", "ao", "metalrough", "emission"],
          "orm": true,
          "cage": "auto"
        }
      }
    },
    { "do": "save", "path": "baked", "what": "artefact:bake_dir", "writer": "bake.dir" }
  ]
}
```

How the pieces work:
- Steps are strict: unknown keys are rejected. A `run` step's `params` may be omitted (module defaults). The per-step pin key is `"ref"` (not `"pin"`), and the name `"source"` is reserved: `"ref": "source"` is an error. No step needs to pin `source`.
- `"high_ref": "source"` makes `bake.maps` declare a `source` reference input. The planner then keeps the surface as loaded pinned from load until its last reader (here the bake step) and releases it after. `"high_ref": "high"` reads a reference named `high`, which an earlier step must pin with `"ref": "high"`.
- With `high_ref: "source"`, high textures / colours are transferred only when the input file can be re-read and has the same face count as the pinned surface; otherwise the bake runs without any high attributes (no high UVs, textures or colours).
- Instead of `high_ref`, `"high": "path/to/high.glb"` bakes against an external file (the two cannot be combined). With neither, `bake.maps` bakes `Main` onto itself.
- `uv.unwrap` params are nested: `set` (0 = `TEXCOORD_0`) and `uv` (the unwrapper settings). `bake.maps` auto-unwraps `Main` (writing UV set 0) when it has no UVs, so the `uv` step is optional.
- `bake.maps` `bake` takes the same `BakeParams` JSON as `--params`. When `bake` is omitted entirely the module uses `size 256`, `tile_size 256`, `margin_px 4`; when `bake` is given, its omitted fields take the `BakeParams` defaults (`size 1024`, `tile_size 512`, size-dependent margin).
- The bake result is stored as artefact `bake_dir`; `{"do": "save", "what": "artefact:bake_dir", "writer": "bake.dir"}` writes the PNGs, `low_baked.glb` (when the bundle has one) and `bake_report.json` into the extensionless directory `path` (`bake.dir` refuses paths ending in a mesh / image / JSON extension).

---

## 4. Blender Add-on (`View3D > Sidebar > fymesher > Mesh`)

The **Bake** box in `FYM_PT_mesh` exposes:
- **`Bake (internal)`** (`fymesher.bake_internal`): exports or references the high mesh (including zero-import **`Mesh from FILE`** anchors for `17–50 M`-triangle scans) and the active UV-unwrapped low object, runs `fymesher bake` asynchronously with live progress and `Esc` / `Cancel` support, saves the PNG maps into the output folder, and builds a ready-to-render **Principled BSDF** material on the active low object (`sRGB` Base Color & Emission, `Non-Color` Tangent Normal Map, `Non-Color` Separate Color -> Roughness / Metallic / AO, plus frame nodes for any extra maps such as `height` or `curvature`).
- **`Bake (Blender, reference)`** (`fymesher.bake_reference`): runs `scripts/bake/bake.py` (headless Cycles) and loads the resulting maps through the exact same Principled BSDF material builder for side-by-side comparison.

A ready-to-open 4-model studio comparison scene (`low + internal maps` vs `low + Blender reference maps` vs `high source` under shared lighting) is generated at `out/bake_v01/view/BK3.blend`.

---

## 5. Parity vs Blender Cycles (`scripts/bake/bake.py`): What Matches & What Differs

### What Matches Blender Cycles (`H3`)
- **Tangent-space normal maps (`normal.png`):** Exact MikkTSpace tangents on the shipped triangulation, OpenGL `+Y` (`+X, +Y, +Z`), including composition of high-mesh `normalTexture`s (`WaterBottle`, `Lantern`, `BoomBox`); a high `normalTexture` bound to `TEXCOORD_1..3` is decoded in the tangent basis of its own UV set (FYM-BK5; was set 0).
- **PBR material transfer & `low_baked.glb`:** `basecolor.png` (sRGB, unmodulated by metallic — avoiding Cycles `DIFFUSE` black-metal artefacts), `metallicRoughness.png` / `orm.png` (`Non-Color`, `G = Roughness, B = Metallic, R = AO`), `emission.png` (sRGB + `KHR_materials_emissive_strength`), `EXT_texture_webp` and `KHR_texture_transform` high textures, and `CONST_LSB = 1` constant-factor collapse.
- **AO range & gutter dilation:** Default `ao_distance = 0.10 * high_bbox_diagonal` and 8-neighbour `V-up` gutter propagation priority match `scripts/bake/_blender_bake.py` and `bake_mem.py`.

### Where `fymesher bake` Improves on `scripts/bake/bake.py`
1. **Surveyed watertight cage + thin-wall backface rejection (`--cage survey`, opt-in since FYM-BK3v):** `bake.py --cage auto` extrudes uniformly by `2%` of the global high bounding-box diagonal along split shading normals, which overshoots through thin double-walled shells (or props on wide bases) onto opposing inner walls. `fymesher bake` welds coincident positions for gap-free hard-edge cages, surveys local signed clearance through the BVH, and (in every cage mode) prefers facing hits as described under `--backface-cos`. Side-by-side lit render proof: `out/bake_v01/better_than_reference_cage.png`.
   **Cage default (FYM-BK3v):** on a pre-registered set of 10 public models (7 comparable; 12 views x 3 light rigs, lit PSNR vs the high) `survey` beat Blender's bake by up to `+7.9 dB` (khr-traffic-cone) but lost `-1.28 dB` on si-shuttle-discovery and `-1.72 dB` on the trellis2 baseball hat, while `auto` was within `-0.00 .. +0.70 dB` of Blender on all 7 and `+0.29 dB` on the hat. Bounding the survey's inward reach or `--max-distance` and replacing disagreeing welded directions by the shading normal did not fix the losses, so the default is `auto` and `survey` is opt-in (`scripts/bake/parity_bk3v.py`).
2. **Scale & speed (`17–50 M` triangles + `wgpu` GPU stage):** `~80 B/tri` BVH footprint vs Blender's `~1.15 MB/ktri` scene overhead, plus vendor-neutral WebGPU compute ray traversal (`--features gpu`).
3. **Additional engine maps & workflow features:** 16-bit `height.png` and `position.png`, `bent_normal.png`, `thickness.png`, `curvature.png`, `id.png`, DirectX `-Y` switch (`--normal-y directx`), `_low`/`_high` `--match-by-name`, `--udim` (`1001+`), and the millisecond `--probe-only` / `probe_residuals` router API.

### What Does Not Match / Explicit Scope Limits
- **Arbitrary procedural Blender node graphs & non-PBR Cycles closures:** `fymesher bake` evaluates standard glTF 2.0 PBR (`pbrMetallicRoughness`, `normalTexture`, `emissiveTexture`, `KHR_texture_transform`, `KHR_materials_emissive_strength`, `EXT_texture_webp`, `COLOR_0`) and Wavefront OBJ/MTL (`Kd`, `Ke`, `Pm`, `Pr`, `d`, `map_Kd`, `map_Ke`, `map_Bump`). Arbitrary procedural Blender shader networks (`ShaderNodeTexNoise`, custom math trees, subsurface/transmission/clearcoat closures) require Blender's shader VM (`Bake (Blender, reference)`).
- **Single-bounce vs multi-bounce AO:** `ao.png` traces single-bounce cosine-weighted hemisphere occlusion within `ao_distance` (matching Cycles' `AO` bake pass), without global illumination colour bleeding.
- **Direct BCn / KTX2 compressed export (`S5` named gap):** Outputs are 8-bit or 16-bit PNGs + embedded-PNG `.glb`; direct BC7 / BasisU KTX2 compression is not yet bundled in the offline permissive Rust crate cache.
