# Baking: carry the detail of a high mesh onto a low one

Use your high-detail mesh (a scan, a sculpt, a generated mesh) as `high.glb` and your low mesh with UVs as `low_uv.glb`. A bake writes the high mesh's
surface detail into textures for the low mesh: a normal map, colour, ambient occlusion and more. There are two bakers.

| | `fymesher bake` (internal) | `scripts/bake/bake.py` (Blender) |
|---|---|---|
| needs | the `fymesher` binary only | Blender 5.3 (it runs Cycles headless) |
| maps | `normal`, `height`, `color` / `basecolor`, `position`, `id`, `ao`, `bent_normal`, `thickness`, `curvature`, `metalrough`, `emission` | `basecolor`, `normal`, `ao`, `metalrough`, `emission` |
| default size | 1024 px | 2048 px |
| cage (how far rays start from the low mesh) | `auto` = 2 % of the high mesh's diagonal; `survey` and a plain distance are opt-in | `auto` (the same 2 %) or a distance |
| tangent space | MikkTSpace, `--normal-y opengl` or `directx` | Blender's |
| output | the PNG maps, `low_baked.glb` with the material set up, `bake_report.json` | the same kind of set |
| speed on very large highs | 50.6 M-triangle high mesh in 5.28 GB RAM (85 bytes per triangle, measured) | not measured at that size |
| same bytes each run | yes, at any thread count | up to one step in one texel in the normal map |

**Which one?** Use `fymesher bake` first: no Blender, same 2 % cage, and on 8 of 8 public test models its lit image
quality was within -0.08 to +0.91 dB of Blender's (a second model re-checked it on 10 other models and fixed what it found: the default cage, alpha cut-outs, GPU fallbacks). Use `bake.py`
when you want exactly what Blender's Cycles gives, for example to compare, or because your pipeline already uses its
files.

## `fymesher bake`

```bash
# (run for the guide check on stand-in meshes, 2026-12-27)
fymesher bake --high high.glb --low low_uv.glb -o baked --maps normal,color,ao --size 2048
```

The low mesh needs UVs. Without them, add `--auto-unwrap` (it runs `fymesher uv` first). `-o baked` gets one PNG per
map (`normal.png`, `color.png`, `ao.png`, ...; height and position are 16-bit by default,
`--bit-depth 8|16` overrides), `low_baked.glb` (the low mesh with the maps in its material) and `bake_report.json`.
Exit codes are the usual ones: 2 error, 3 written but a closed `--low` became open (`--allow-open` accepts it), 130
cancelled. Nothing is written when the run is cancelled or fails.

Switches you may want:

- `--margin-px N` (default 16 at `--size 1024` and above, 8 below): the gutter around islands. 16 is safe down to mip
  level 4, 8 to mip level 3; raise it if your engine reads smaller mips.
- `--supersample 1|2|4` (default 2): rays per texel along each axis.
- `--rays N` (default 64): rays per sample for `ao`, `bent_normal` and `thickness`.
- `--cage survey`: measures the offset per vertex instead of using one number. It won up to +7.9 dB on a prop with thin
  parallel walls (radiator fins: +2.16 dB lit) and lost more than 1 dB on a scan and on a generated double shell. That
  is why the default is `auto`.
- `--match-by-name`: pairs `_low` / `_high` parts by name so one part's detail does not bleed onto its neighbour.
- `--udim`: bakes the occupied UDIM tiles (1001 and up). Height uses one scale for every tile (`--height-range tile`
  gives each tile its own); `bake_report.json` lists each tile's scale under `maps.height.tiles`.
- `--orm`: packs ambient occlusion, roughness and metallic into `orm.png` (needs `ao` and `metalrough`).
- `--tile-size N` (default 512): the baker works in tiles, so memory depends on this and the high mesh, not on the map
  size.
- `--double-sided auto|on|off` (default `auto`): `doubleSided` of the material in `low_baked.glb`. `auto` writes a
  single-sided material only when every high material is single-sided (an OBJ or PLY high, or a face without a
  material, counts as double-sided). `on` is what every bake wrote before.
- `--probe-only`: a fast per-face estimate of how well a low mesh can be baked (no UVs, no images); a research tool, its
  ranking across models was not reliable (it ranked a traffic cone's budgets backwards).

**Check the bake** in `bake_report.json`, per map: `ray_miss_pct` is the share of texels that no cage ray reached,
`fallback_pct` the share of texels that were then filled from the nearest surface instead (outward ray or closest
point). A filled texel looks plausible but can come from the wrong part of the high mesh, so a game asset gate should
read `ray_miss_pct`; raise `--max-distance` or `--cage`, or fix the low mesh, when it is high.

Alpha-tested highs (glTF `MASK`) bake through their cut-outs; ambient occlusion, bent normals and thickness let their
rays through the cut-outs too (in a GPU build those rays run on the CPU for such a high).

A normal map of the high mesh that uses another UV set (`TEXCOORD_1` to `TEXCOORD_3`) is baked with that set's own
MikkTSpace tangent basis. High textures are decoded only for the
maps that sample them, so `--maps normal` on a big textured high costs about 64 MB less.

### The GPU build

`cargo build --release -p fymesher-cli --features gpu` adds a WebGPU compute stage for `ao`, `bent_normal` and
`thickness`. On those maps it was 3.9 to 12.8 times faster (repeated measurements, one NVIDIA card); for the
other maps it gains nothing. It is **off in the default build** because it adds 88 crates, and it is **untested on AMD
and Intel GPUs**. If the GPU is missing or fails, the run falls back to the CPU with one line on stderr; if a device is
lost mid-run, it exits 2 and writes no map. `--backend cpu|gpu|auto` picks (auto is the default).

## `scripts/bake/bake.py` (Blender)

```bash
python3 scripts/bake/bake.py --high high.glb --low low_uv.glb --out baked --size 2048   # (needs Blender; run for the guide check on stand-in meshes, 2026-12-27)
```

The baked material's `alphaMode` is chosen from the baked alpha, not copied from the source: `OPAQUE`, `MASK` at 0.5
for two-level cut-outs, or `BLEND` so that translucent parts below 0.5 do not vanish (`bake_report.json`,
`material.alpha_decision` says why). On six public models with a `BLEND` material this moved lit PSNR by up to +18.2 dB
(a gas stove), +11.5 dB (a cash register) and +9.5 dB (a generator). `--double-sided auto|on|off` (default `auto`)
carries `doubleSided` from the source: false only when every high material is single-sided (a bust +7.39 dB, a bunny
+3.43 dB; the worst loss on a closed prop was 0.44 dB). `--double-sided on` gives the old behaviour. The normal-map
detail of the high mesh is carried (checked on a synthetic case, 46 to 52 dB, and on 10 of 10 scan and prop cells,
which all beat a bake without the high's map).

## Known gaps

- Direct export to BC / KTX2 compressed textures is not built.
- The GPU stage is untested on AMD and Intel hardware, and on DirectX 12 and Metal back ends.
- `bake.py` (Blender): a `normalTexture` scale above 1 and explicit tangents on the high mesh are not followed exactly;
  the Cycles normal bake can differ by one step in one texel between runs.
- `fymesher bake`: the surveyed cage can go wrong on thin double-walled hollow shells (a generated baseball hat lost
  1.7 dB); the default `auto` does not.
- More in [KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) 29 and 30. In Blender the two bakers are the **Bake (internal)** and
  **Bake (Blender, reference)** buttons ([BLENDER.md](BLENDER.md)).

The commands on this page were also read from the code (`crates/fymesher-cli/src/bake_cmd.rs`,
`crates/fymesher-cli/tests/snapshots/fymesher__bake.txt`) and `bake.py --help`; the two bake commands were run as bakes for the guide check on stand-in meshes (2026-12-27).
