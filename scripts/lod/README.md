# scripts/lod - one command from a textured .glb to a game-ready LOD chain (FYM-LOD1 / FYM-LOD1v)

```
cargo build --release -p fymesher-cli --locked                        # the CLI (or set FYMESHER_BIN)
python3 scripts/lod/make_lods.py --in model.glb --out ~/lods/model \
    --fymesher target/release/fymesher                                 # LOD0 (copy) + LOD1..4 at 50 / 25 / 10 / 4 %
python3 scripts/lod/make_lods.py --in model.glb --out ~/lods/model --faces 20000,8000,2000 --force   # absolute budgets
python3 scripts/lod/make_lods.py ... --route best     # run both candidates, keep the better by a cheap no-Blender score
python3 scripts/lod/make_lods.py ... --inner-parts drop-from:3  # keep inner parts in LOD1..2, drop from LOD3+ (or keep,keep,drop,drop)
python3 scripts/lod/make_lods.py ... --sheet          # + sheet.png: all LODs side by side (one Blender run)
python3 scripts/lod/make_lods.py --in prop.glb --out ~/lods/prop --faces 12000,3200,1600,500 --route aggressive \
    --tex 2048                                          # FYM-KL1: generated props, far LODs (new UVs + bake)
python3 scripts/lod/make_lods.py ... --source generated --reduce-first 1000000   # big original: geometry on a 1 M copy,
                                                        # textures baked from the original (FYM-LOD351; bake routes only)
```

Exit codes: 0 every LOD reached its budget (within 2 %; or `--allow-over-budget` with a `warning:` line); 1 a LOD got
no mesh; 2 refused (nothing written); **4 (FYM-KL1, FYM-BH1: was 3) every file was written but at least one LOD missed
its budget by more than 2 %** (`reached: false`, `all_reached: false` in `lods.json`; one stderr line names the LODs).
Before FYM-KL1 a missed budget exited 0.

## Textured

To keep existing UVs without baking, use the `textured` recipe for a single reduction or `--textured` for a
chain. From the repository root with `FYMESHER_BIN` set to the built CLI and `TMPDIR` a writable directory
outside a checkout or mounted source tree, try the included UV fixture:

```sh
sample=crates/fymesher-core/tests/data/a4_f1_component.glb
"$FYMESHER_BIN" run recipes/attrs/textured.json "$sample" --attributes --set decimate.target_faces=600 -o "$TMPDIR/textured-one"
python3 scripts/lod/make_lods.py --in "$sample" --out "$TMPDIR/textured-chain" --faces 600 --textured --fymesher "$FYMESHER_BIN"
```

Replace the sample with your model and `600` with a decreasing list for multiple LODs in the second command.
Both require texture coordinates (UV0). `--textured` selects keep-uv without a bake fallback. It lets seams
slide, adapts crease and normal costs, and retries with welded but unpinned seams at the achieved face count
when slide stalls or too many junctions remain fixed. A retry can lose small charts; inspect silhouettes and
check actual counts. The existing routes and their defaults are unchanged.

If most remaining edges are locked when keep-uv runs out of legal collapses, the diagnostic shows how many
and reports the input's normal-only creases. These are shading splits, not UV cuts. Sliding preserves seam
junctions, so even a mesh with few UV islands can stall. `auto` normally tries a new atlas on a bakeable miss.
For a fixed texture set, try `--relax-seams` **instead of** `--textured`. It selects keep-uv without a bake
fallback and requires UV0. It runs `seam_mode: free` directly to the requested budget:
the sides stay welded in space, but small charts can disappear and sharp shading can change. Inspect texture
stretch, silhouettes and back faces before shipping. This is not a texture-error guarantee; a miss still exits 4
unless explicitly accepted. Use `--route bake` instead if you can replace the UVs and textures.

Needs: the `fymesher` CLI; `blender` (5.3.0 tested) on PATH for the bake candidate and `--sheet` (through
`orch-res run blender` when that command exists); `python3` with numpy, scipy and PIL for `--route best`
(`--score-python`). `--out` must lie outside any git work tree (like `scripts/router/route.py`). On `SIGTERM` /
`SIGINT`, `make_lods.py` terminates its child process tree (including Blender) and cleans up pending atomic `.tmp` files,
leaving no live Blender and no partial `LOD*.glb`.

## What it does, per LOD
Two candidates, both made by tools already on main:

| candidate | how | ships |
|---|---|---|
| `keep-uv` | `fymesher run` (`clean.t210` weld `1e-7`, no repairs + `decimate.qem` with `attributes.seam_mode: "slide"`, current default `normal_fix: "repair"` and `stall_guard: true`) `--attributes` (since `FYM-W1`, carries `TEXCOORD_0..3` and verbatim glTF materials/textures/images/samplers directly); `glb_tools.transplant_materials` skips when the output already carries textured materials and remains only as a pre-W1 fallback (verified on 4 models with an independent GLB reader: exact image bytes preserved, every texture index resolves, and on `uv0`-only outputs any `TEXCOORD_1` / `KHR_texture_transform.texCoord != 0` reference is remapped to `TEXCOORD_0` with a warning) | the original textures and UVs |
| `bake` | `scripts/router/route.py` (arbiter, `k = 3`; exit 3 -> `fymesher decimate --target-faces N`) for the geometry, then `scripts/bake/bake.py --unwrap smart --size <--tex 1024>` (Smart UV + base colour / alpha, normal, AO, metallic-roughness, emission) | ONE new material + atlas |

`--outline-fallback` (auto, bake, best) only acts when the bake router exits 3 and plain decimation succeeds.
It tries `--crease-weight 0.05 --guard-folds` to reduce the cost of preserving creases at tight budgets.
Both meshes must hit the exact target. The alternative must improve `bench-score` mean silhouette IoU by more
than 0.1 percentage point without increasing visible mean distance or back-facing share. Otherwise plain wins.
See `route.outline` in the bake candidate for scores and extra seconds. Only one mesh is baked. This comparison
does not certify that the router's guards pass; inspect thin parts and open shells.

`--route auto` (default) runs `keep-uv` first (seconds), walks the rule file `recipes/tree/lod_tree.json` (first match
wins) and runs the bake only when a rule picks it; `after_bake` rules can turn the pick back. `keep-uv` / `bake` force
one; `best` runs both and keeps the one that reaches the budget (within 2 %), then the higher `splat_psnr`, then the
lower `mean_vis`. A failing candidate falls back to the other one (`FALLBACK` in the reason).

| rule (in order) | pick | when |
|---|---|---|
| `R1_keep_uv_failed` | bake | the keep-UV run failed and the input is bakeable |
| `R2_not_bakeable` | keep-uv | not bakeable (no UVs / no base-colour texture: `bake.py` would refuse) |
| `R3_keep_uv_missed_budget` | bake | keep-UV missed the budget by `> 2 %` (seam junctions / locked creases stall it) |
| `R4_unbaked_material` | keep-uv | the material uses features the bake cannot carry (sheen, specular, unlit, clearcoat, ...) |
| `R4b_texel_starved` | keep-uv | `bake_texels_per_tri = (tex * tex) / target < 64.0` (fewer than one `8x8` bake-gutter cell per target triangle: Smart UV island margins starve the atlas; pass a larger `--tex` to bake dense meshes) |
| `R5_mild_reduction` | keep-uv | mild reduction: `ratio >= 0.4` (target >= 40 % of input) |
| `R6_default_bake` (default) | bake | standard PBR asset reduced below 40 % with `>= 64` texels/tri |
| `R7_both_missed` (`after_bake`) | keep-uv | the bake geometry ALSO missed the budget by `> 2 %` |

Outputs in `--out`: `LOD0.glb` (a byte COPY of the input; not a link), `LOD1.glb` .. `LODn.glb`, `lods.json`
(schema `fymesher.lods/1`: per LOD `route`, `faces`, `target`, `reached` (faces <= target + 2 %), `missed_pct`,
`seconds`, `texture_bytes`, `sha256`, the rule with every fact it read, both candidates' reports), `work/` (candidate
files and reports), `sheet.png` with `--sheet`. Targets are percentages of the scene triangle count with node instances
counted (as `fymesher` loads it). Refusals (exit 2, one line, nothing written): input missing / not a `.glb` / not a
regular file / `< 8` triangles; an OBJ `mtllib` that points outside the model's directory; `--out` equal to the input, a symlink, an existing non-directory, or inside a git work
tree; an output that exists (without `--force`) or is a symlink; bad `--lods` / `--faces` / `--tex` / `--k`. Exit 1: a
LOD with no mesh. Deterministic: `--route auto` LOD files are byte-identical run to run and to the same candidate of a
`--route best` run (checked on `khr-lantern` and `khr-water-bottle`, 8/8 files).

## Measured (FYM-LOD1v, current `main` `normal_fix: repair`, `--tex 1024`, lit 6-view PSNR @ 768 px, tie band 0.2 dB)
Re-fitted on the 5 study fit models (`arena-spar3d-fox`, `khr-boombox`, `khr-chair-damask`, `khr-traffic-cone`,
`si-shuttle-discovery`, 50/25/10/4 % = 20 cells) + 3 pre-registered public 50 % R5 fit models (`obja-gas-stove-056ccf`,
`obja-modular-pipes-f43677`, `arena-unilat3d-tshirt`; enlarged 50 % fit set voted `3W/1T/1L` for keeping R5 after
`R4b_texel_starved` handled `si-shuttle-discovery@50%`) + the texel-density diagnostic on `si-lincoln-life-mask@25%`
and `si-shuttle-discovery@50%` at `1024 / 2048 / 4096 px`. Locked rule tree evaluated ONCE on **6 held-out models x 4
budgets = 24 cells** (3 study check models: `khr-lantern`, `khr-water-bottle`, `obja-diane`; 3 fresh public models:
`khr-cesium-milk-truck`, `arena-trellis-bowl`, `si-lincoln-life-mask`). Blender = Blender 5.3 Decimate COLLAPSE keeping
UVs at the same target. Tables & JSON: `out/lod_v01/validate/summary_tables.md` (not tracked); harness `scripts/lod/study/`.

| scope | cells | auto vs always keep-UV | auto vs always bake | auto vs Blender | oracle (budget-valid / raw PSNR) | mean lit dB auto / keep / bake / Blender |
|---|---:|---|---|---|---|---|
| fit (5 study models) | 20 | 7W / 12T / 1L | 10W / 8T / 2L | 10W / 0T / 10L | 18/20 / 17/20 | 29.30 / 27.54 / 24.52 / 28.51 |
| fit enlarged (+3 R5 @ 50 %) | 23 | 7W / 15T / 1L | 12W / 9T / 2L | 13W / 0T / 10L | 21/23 / 20/23 | 30.00 / 28.46 / 24.57 / 28.69 |
| **held-out (6 models x 4 budgets)** | **24** | **11W / 10T / 3L** | **3W / 18T / 3L** | **20W / 1T / 3L** | **17/20 / 14/20** | **33.39 / 31.63 / 33.12 / 29.42** |
| held-out check (3 study check) | 12 | 6W / 6T / 0L | 0W / 10T / 2L | 9W / 1T / 2L | 6/8 / 6/8 | 30.93 / 26.29 / 31.88 / 27.35 |
| held-out fresh (3 fresh models) | 12 | 5W / 4T / 3L | 3W / 8T / 1L | 11W / 0T / 1L | 11/12 / 8/12 | 35.84 / 36.97 / 34.36 / 31.48 |
| held-out 25 / 10 / 4 % only | 18 | 11W / 4T / 3L | 1W / 17T / 0L | 16W / 1T / 1L | 15/15 / 12/15 | 31.49 / 29.15 / 31.13 / 26.68 |

(Without `R4b_texel_starved`, held-out 24 cells were `19W/1T/4L` vs Blender and `16/20` budget-valid oracle; `R4b`
flips `si-lincoln-life-mask@25%` from starved 1024 px bake `34.20 dB` to keep-UV `40.76 dB`, beating Blender `37.57 dB`.
Raw PSNR vs budget-valid oracle differs on `khr-cesium-milk-truck` 25/10/4 % where keep-UV stalls at 1,344 faces so its
PSNR `29.83 dB` is higher solely because it missed the budget; `R3` correctly picks bake which reaches budget and beats
Blender by `+7.81 / +6.08 / +3.67 dB`.)

**Texel starvation finding (Step 3 / D3):** on dense meshes (`si-lincoln-life-mask@25%` 37.5k tris, `si-shuttle-discovery@50%`
75k tris), router geometry beats keep-UV geometry (`mean_vis` `6.5e-5` vs `9.6e-5` and `2.8e-5` vs `6.4e-5`), but
Blender's Smart UV splits the mesh into `37,488` / `74,984` islands whose `2 * margin_px / tex` (`margin_px = 8`)
gutter consumes 94.6 % / 99.87 % of a 1024 px atlas (`uv_area = 0.0543` / `0.0013`). Raising `--tex` recovers PSNR:
Lincoln `34.20 -> 42.63 -> 44.26 dB` at `1024 / 2048 / 4096 px` (passing keep-UV `40.76 dB` at 2048 px where
`tex^2 / target = 111.8 >= 64`); Shuttle `18.77 -> 25.15 -> 32.66 dB` (`uv_area = 0.0175` even at 4096 px). `R4b_texel_starved`
(`bake_texels_per_tri < 64.0`) keeps UVs whenever the requested `--tex` would starve Smart UV.

**Where auto is wrong / limits:**
- **R5 at 50 %** still misses 3 held-out clean-PBR cells (`khr-lantern@50%` `-6.87 dB`, `khr-water-bottle@50%` `-4.55 dB`,
  `khr-cesium-milk-truck@50%` `-2.04 dB`), while winning on `arena-trellis-bowl@50%` (`+0.36 dB`) and `3W/1T/1L` on the
  enlarged 50 % fit set (`khr-boombox`, `arena-unilat3d-tshirt`, `obja-gas-stove-056ccf`).
- **Held-out losses vs Blender (3/24):** `khr-lantern@50%` (`-3.93 dB`, R5 miss), `arena-trellis-bowl@50%` (`-0.71 dB`,
  both candidates slightly behind Blender `51.87 dB`), `obja-diane@4%` (`-0.30 dB`, not bakeable).
- **Mixed `OPAQUE` + `BLEND` multi-material models:** `bake.py` merges all materials into one `BLEND` material when any
  source material uses `BLEND` (seen on `obja-gas-stove-056ccf@50%`: bake `9.81 dB` vs keep-UV `35.47 dB`; `R5` avoids
  it at 50 %, not yet flagged in `unbaked_features` for lower budgets).
- **D1 keep-UV material transplant:** since `FYM-W1` landed, `fymesher run --attributes` carries glTF materials,
  textures, images and `TEXCOORD_0..3` directly, so `glb_tools.transplant_materials` skips whenever the keep-UV output
  already carries textures/images (preventing duplicate image bytes and preserving `TEXCOORD_1..3`); the fallback stays
  for pre-W1 `uv0`-only outputs.

**Cheap score for `--route best`** (`cheap_score.py`, no Blender, ~3.5 s per candidate on a 4.5k-face model):
`splat_psnr` = an unlit point-splat render (1 M surface samples per mesh, own material with glTF linear `baseColorFactor`
applied in linear space before sRGB, 6 orthographic 128 px views, front 1 % depth slab averaged, hidden surfaces
excluded). Agreement with the rendered winner on the 24 held-out cells (20 two-candidate cells): `splat_psnr` alone
`15/20` lit (`10/15` equal-budget), `14/18` unlit (+2 render ties); `mean_vis` alone `17/20` lit; full `--route best`
decision (budget first, then `splat_psnr`, tie -> `mean_vis`) `15/20` budget-aware (`12/20` raw PSNR). **Known blind
spot: lighting channels** — `splat_psnr` scores unlit base colour only and does not see normal maps, roughness,
metallic, or specular highlights (e.g. `khr-lantern@50%` and `khr-water-bottle@25%`, where unlit base colour prefers
keep-UV while lit PBR bake wins by `+7..10 dB`). `tex_psnr` (kept in output) is not used for ranking because it
penalises bakes on hidden inner surfaces.

## `--route aggressive` (FYM-KL1): generated props, far LODs

For thin walls that turn inside out, try `--source generated --guard-folds`. This passes `--guard-folds` to
explicit decimation calls, including `--reduce-first` and handle-closed retries. It may cost time or miss a budget.
If closing the opening tears the rim, also try `--close-reject-crossings`: clean can undo a pierced forced seal
when fill crossings remain. That can leave an open skin, so check which attempt won in `lods.json`: the route
still prefers watertight results and can fall back to voxel remeshing, which does not use the guard.
Both switches are off by default and require the aggressive route without `--solid`.

If the original is a thin hollow shell of something meant to be solid, try `--source generated --solid`.
This explicitly chooses `voxel --solid --faces N` instead of cleaning and decimating the two walls for every LOD.
It works with `--reduce-first` and still bakes the original. Do not use it for bowls or intentional openings.
Requires inner parts `drop` and no `--functions`. No automatic switching. Check `lods.json`'s per-LOD
`surface_warning` and stderr: p99 distance above 3% of the diagnosed diagonal or over 20% missed base-colour
rays, where measured, merits inspection even when the face budget was met. This does not change the exit code.

For AI-generated props whose colour / UV patches split the surface, with hidden inner layers, double walls and
inside-out shells: the keep-UV candidate stops at its UV layout floor (charts), the bake candidate's plain decimation runs
on the raw double shell and stalls or shatters. The aggressive route is geometry only and throws the input's UVs away
on purpose (`scripts/lod/aggressive.py`; every step is a command on main):

| step | command | what it does |
|---|---|---|
| once | `fymesher diagnose IN` | bbox diagonal, double-wall share and gap (for the cage) |
| once | `fymesher clean IN --params '{"close":"outer"}'` | weld by POSITION at load (glTF splits vertices at every UV / colour seam), hidden layers dropped, closing rounds + forced seal, `skin.outer` (buried parts dropped): one closed outer skin (FYM-C1) |
| per LOD, first watertight one within 2 % | (a) `fymesher decimate CLEAN --target-faces N` | a closed input stays closed (FYM-WT1) |
| | (b) `fymesher quad CLEAN --budgets <all> --params '{"close":{"mode":"always"}}'` (once) + `decimate work_v01.glb` | the S1c handle closing (voxel morphological closing projected back onto the skin): generated skins carry hundreds of tunnels that floor (a) |
| | (c) `fymesher voxel CLEAN --faces N` | outer-shell voxel remesh + QEM |
| per LOD | `fymesher uv LOW --texture-size <tex> --margin-px 8` | new UVs |
| per LOD | `scripts/bake/bake.py --high IN --low LOW_UV --unwrap none --cage C` | every map from the ORIGINAL; C = `auto` (2 % d) on single-walled sources, else clamp(max(2 x wall gap, 1.25 x p99 dist LOW -> IN), 0.2 .. 2 % d) |

Inner parts (FYM-KL2, K1 base): `--inner-parts` takes K1v's grammar on every route (`keep | drop | keep,keep,drop,drop
| drop-from:N`); unset, it is `drop` on this route (clean params + `"inner_parts": "drop"`, since clean keeps deliberate
inner parts by default) and `keep` elsewhere; one clean skin per policy the chain uses.
`--functions PY` (opt-in): per LOD the function search (`scripts/structure/run.py --decline-exit --families
+brep_patches`, run by PY with numpy / scipy / trimesh / manifold3d) on a decimation of the clean skin to min(200,000,
16 x N) faces; its mesh replaces the decimation only when watertight, within the budget and not worse on visible error
(`bench-score` mean_vis vs the original, tie band 5 %). `lods.json` per LOD: `candidates.aggressive` with the geometry
attempts, the cage and why, the uv and bake reports and `report.ray_miss_pct` per map; top level `aggressive` (diagnose
+ clean facts, the closed working copy) and `inner_parts`. Measured: `docs/status/FYM-KL1.md`; harness
`scripts/lod/study/kl1_study.py`.

## FYM-KL2: `--source`, and the aggressive route's fixes
`--source auto|generated|authored` (also on `scripts/router/route.py`, and the Blender panel's 'Source' drop-down in
the LOD and router boxes). `generated` = handle it aggressively: `--route aggressive` (unless `--route` is given) and
inner parts `drop` (unless `--inner-parts` is given); on the bake route route.py gets `--source generated` (consolidation
arm forced, inner parts drop). `authored` = the conservative line: `--route auto`, inner parts `keep`, route.py
`--source authored` (no consolidation arm even when diagnose's generated signal fires). `auto` (default) = unchanged;
it prints `make_lods: looks generated: try --source generated` when a bake LOD's router saw the generated-shell /
layers signal (no extra call). Precedence everywhere: explicit switch > `--source` > the route's / purpose's default >
default.

The aggressive route (`aggressive.py`) now:
- refuses (exit 2, one line, nothing but `work/aggressive/` written) an input whose clean skin loses visible parts,
  unless `--source generated`: skin vs input by `fymesher bench-score`: silhouette IoU min < 0.9 or bbox diagonal
  ratio < 0.9 (bounds from KL1's data: traffic cone 0.06 / 0.535, toy car 0.17 / 0.41, lantern 0.48 / 1.0, glass vase
  0.83 / 0.93; generated props >= 0.98 / 1.0). `lods.json` `aggressive.guard`.
- closes handles as a radius LADDER (S1c `close.max_close` 1, 2, 3, smallest first, each rung only when the previous
  one does not reach the budget watertight): less webbing of nearby parts at small budgets.
- checks how much surface the clean skin invents (`fymesher dist SKIN IN`, p99 over the diagonal); above 2 % (a lid
  over a generated bowl: 7.3 %) it makes the `keep_closed: true` skin (FYM-GM1b) and uses it when it is watertight and
  invents less (`aggressive.skins.<policy>.invented`, `.keep_closed_alternative`).
- bakes with `bake.py --miss-fallback nearest`: a texel no cage ray reaches takes the colour-map values at the nearest
  source point; `report.ray_miss_pct` (unchanged meaning) and `report.fallback_pct` per map.
Harness: `scripts/lod/study/kl2_study.py` (pre-registration `KL2_PREREG.md`); numbers: `docs/status/FYM-KL2.md`.

## Tests
`FYMESHER_BIN=<cli> timeout -s KILL 900 setsid -w .venv/bin/python -m pytest -q scripts/lod < /dev/null` (collected by
the repo-root run; CLI tests fail if `FYMESHER_BIN` is set and missing). Opt-in Blender test (`--route best` with a
bake + `--sheet`): the same with `-m blender -rs` (`bake.py` takes the Blender lease itself).
