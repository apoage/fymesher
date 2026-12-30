# SPINE: published methods + a tuned pipeline (FYM-R2b, 2026-12-06); thesis corrected 2026-12-10

**Thesis.** As of 2026-12-06, the project implemented and tuned published methods.
Decision 2026-12-10: start with published methods but accept new mathematics when measurements demonstrate that it works.
The evidence still motivates starting from published methods: every commercial LOD tool whose method can be read is 1997-2001 edge collapse (quadrics,
attribute quadrics, volume terms) inside a meticulous pipeline (pixel / distance error targets, hidden-geometry removal, seam classification, guards,
fallbacks, voxel proxies + UVAtlas / xatlas + a bake for far LODs); the quad remeshers that document anything document the published cross-field ->
parametrisation -> extraction family; ZRemesher and Quad Remesher (same author) are unpublished ([CP] = `docs/research/COMMERCIAL_PIPELINES_2026-12.md`,
§1 has the one-paragraph answer). fymesher does the same in the open: each published method one module, measured per class, the order tuned by benchmark
(router design `docs/design/ROUTER_v03.md`, GLM-D1 2026-12-10; `ROUTER_v02.md` kept as history). The router stays an explicit, readable tree: named
measurable properties and found functions, evidence on every branch, fitted thresholds as readable cut values; where a choice is uncertain it runs the
top-k candidate recipes and keeps the best by `bench-score` against the input (measured selection); tree search outputs an explicit recipe + visit
statistics; never an opaque model (no learned small neural net). UV / bake evidence: [UB] = `docs/research/UV_AND_BAKE_SOTA_2026-12.md`.

Snapshot of 2026-12-13 (main `c7c9e00` + FYM-A9/A9v; incl. `30ce76f` FYM-QF4/QF4v flow component guard + FYM-I3 router integration, `f9bee38` FYM-A4 attribute review fixes, `ef34a87` FYM-B3/B3v 8-model bake study, `762b9c8` FYM-T40 mutant-killing tests, `d82449b` FYM-RT4/RT4v family-diverse router candidates & `part_proxy::convex_hull` fix, `95604d1` FYM-A5/A5v opt-in `seam_mode: "slide"`, `d1663d6` FYM-B4/B4v PBR bake + FYM-A6/A6v audit D7 fixes, `0c0b037` FYM-RT5/RT5v router second try & self-checks, `872e578` FYM-A7/A7v opt-in `normal_creases: "cost"`, `56468d2` FYM-A8/A8v default `normal_fix: "repair"` & opt-in `normals: "rederive"`, `699c6b2` FYM-G7/G7h no-copy BVH, `291a743` FYM-T41 backlog sweep, `c7c9e00` FYM-LOD1/LOD1v game-ready LOD chain): live lane state lives in `docs/STATUS.md` and `git log main` (21 default modules + opt-in `quad.quadriflow` behind `--features quadriflow`, 21 builtin recipes, linear executor, native controls X2, external upstream QuadriFlow parity QF2/QF2v [nothing vendored, `FYM-OQ-13`], quad flow QF3 + QF4/QF4v + Q3/Q3v, attributes steps 1–3e A1..A9v, M2 guards, Python router + arbiter RT1 + RT2/MP1/RT3/I3 + RT4/RT4v + RT5/RT5v + RT6, scripted PBR bake B2v2 + B3v study + B4v, game-ready LOD chain LOD1/LOD1v, function search FS1/FS1b + UVs FS2, topology pair tool TQ5v, UV round 3 U4v + X1b, hardening T39v/T40/T41, map V4); re-check a status word there before relying on it. Thesis corrected 2026-12-10 per owner (`project goals`); router design: `docs/design/ROUTER_v03.md`.
Status words: **exists** = on `main` (file or command); **in review** = branch + hand-back, not merged; **designed** = design doc only; **missing**. Benchmarks for the acceptance tests: **pairs** (Megascans raw + vendor low with the vendor's
8k maps and UVs; scan A with a professional LOD), **packs** (Unreal reference packs: 165 meshes with stored LOD chains
(FYM-B0d Q4), 163 of them with LOD1 `lod_kind` imported and 2 reduced-import in the editor export (FYM-B0e; the 'imported' row of `docs/BENCH_MODELS.md`, n = 164, pools both kinds minus one LOD1 the census could not measure); 602 meshes with >= 2 LODs in that export; FYM-B0e merged 18f2376: scripts `scripts/bench/ue/`, census
`docs/BENCH_MODELS.md`, data private), **synth** (551 designs with exact programs, `docs/BENCH_SYNTHETIC.md`), **table19** (the 19-model routing table, REV-FYM-L4a item 5). Pack tests use LODs
whose `lod_kind` is imported (FYM-B0e manifest field) only: engine-generated chains are Unreal's own quadric reducer at the asset's percent steps (50 % halving on 411 / 437 chains; [CP] §2.1), a baseline arm, not a professional answer. Caveat: 162 of the 165 stored chains come from one pack (FYM-B0d), so a pass rate measures fit to that pack; pack tests REPORT per pack (lead decision, see Proposed edits). The uasset reader behind FYM-B0d is merged (`scripts/bench/ue/uasset_read.py`, main 4f586e8, after hardening reworks B0dr-B0du).

## Pillar 1: input repair and hidden-geometry removal
- **Commercial [CP §2.3-2.4, §3]:** Simplygon culls by camera visibility and also WEIGHTS reduction and UV space by it;
  InstaLOD Occlusion Cull; Unreal's mesh approximation = fast-winding-number solidify -> morphological close -> simplify
  -> hidden-face removal (6 axes + 50 random rays, all must be blocked); ProxyLOD = OpenVDB SDF + close + isosurface.
  Unreal's static-LOD flags `bCullOccluded` / `bVisibilityAided` are unused in the source.
- **Exists:** `fymesher clean` (`crates/fymesher-core/src/clean.rs`: weld, visibility drop, confetti strip, bounded
  repairs, Liepa seal, second pass); `fymesher visibility` (`visibility.rs`: per-face score, hidden share);
  `close.rs` (voxel closing + projection, library); `fair.rs`; `fymesher voxel` (`crates/fymesher-core/src/voxel/`, the
  voxel ladder: sign by winding, narrow-band SDF, surface nets, vertex-move guard, QEM ladder; three memory bounds:
  estimated faces, estimated crossings of all faces, actual surface cells). Lanes L4a -> L4ar guard -> L4as memory
  bound -> L4at surface-cell bound -> L4au default pin; reviews L4a, L4ar, L4as, L4at each FAIL with narrower findings,
  REV-FYM-L4au PASS.
- **Measured:** the double shells hide exactly their inner copy (area share 0.4848, `docs/status/FYM-V1.md`); the ladder takes
  that to 0 and wins 0.38-0.57x on models where plain QEM stalls (REV-FYM-L4a item 5). On packs hidden area share is
  small (LOD0 median 0.0025, q3 0.056, max 0.68; FYM-B0e): hidden share is not a defect signal on hand-made meshes.
- **Missing:** winding-number solidify of open soups outside the ladder (catalogue H03 / H04) (visibility as a QEM weight exists in L5a `decimate.qem_vis`).
- **Next lanes:** (1) *voxel ladder merge*: done (L4au); its voxel surface has 0 crossing pairs on the measured fixtures
  (cube, cylinder, double shell, crate, barrel, scan A; table in `docs/status/FYM-L4a.md`, L4ar), its QEM LODs still
  self-intersect like plain `decimate` (lane L5). (2) *P1-solid* (H04 fast winding number, as Unreal does): accept =
  on synth double-shell + raw-soup items >= 99 % of the hidden inner area removed, <= 0.1 % of visible area changed; on
  packs LOD0 <= 1 % visible-area change. (3) *P1-order*: hidden removal BEFORE simplification (Unreal does it after,
  wasting budget): accept = at equal budget on table19, visible mean distance <= the after-order arm on >= 70 %.

## Pillar 2: routing by measurable properties (and error-driven targets)
- **Commercial [CP §2.1-2.2, §3, §7]:** near LODs by reduction, far LODs by proxy remesh, Nanite by cluster DAG; targets
  in pixels or distance (Simplygon OnScreenSize / MaxDeviation, Godot 1 px, Nanite 1 px per edge); Unreal's static LOD
  chain is 50 % per step and its pixel error sets only the switch distance.
- **Exists:** the measurements (`fymesher info`, `visibility`, `features`, `bench-score` + M2 exploit guards); framework types (`asset`, `module`, `registry`, `regions`); core drivers (`drivers/`); 26 stage modules (21 from L1b-3..B1 + `skin.outer` GM1b, `weld.components` GM1, `uv.unwrap` UV1, `bake.maps` BK3, `skin.self_shell` GM3q) + 5 writers + linear recipe executor + 21 builtin recipes (`fymesher modules`/`recipes`/`run`, unconditional linear pipelines in Rust; `quad.route_a` opt-in `integer_solver: "flow"`, QF3 + QF4 `30ce76f` connected-component guard `flow.allow_component_split` + Q3/Q3v tear fallback [`0/30` torn], per-step `run.json` `seconds`, opt-in `timing`/`pole_ops`/`ladder_closest` & incremental LOD fold count; plus opt-in `crates/fymesher-quadriflow` behind `--features quadriflow` adding `quad.quadriflow` + `quad.quadriflow_dir` running an external upstream QuadriFlow executable out of tree, nothing vendored per `FYM-OQ-13`, QF2/QF2v); Python explicit-tree router + measured arbiter (`scripts/router/` + `recipes/tree/router_v1.json`, RT1..RT4v `d82449b` + RT5/RT5v + FS1b, 34-arm pool + opt-in family `structure` [`--families +structure`]: set v1 held-out LOMO static `19W/2T/9L` tying `qem_balanced` on static-mode guards, arbiter `k=3` `21W/2T/7L` (`--pick diverse`, live) / `19W/2T/9L` (`--pick rank`), `k=5` `21W/2T/7L` `diverse` / `21W/1T/8L` `rank` (FYM-FIX299: replay applies the live inner-parts guard and the voxel budget pre-filter is gone), oracle `25W/2T/3L`; on 10 new out-of-family models [set v2, tree fitted on v1 only] does not hold out of family: default `--pick diverse` `k=3` `19W/1T/10L` [`22/30` pass, live; default chosen using the held-out set, 1-bit selection stated], `k=5` `17W/1T/12L`, `--pick rank` `15W/1T/14L` at `k=3` and `k=5` [`17/30` pass], static `13W/0T/17L`, oracle `21W/0T/9L`); legacy + builtin goldens; `docs/design/ROUTER_v03.md`, `docs/CATALOGUE.md`, shared `fymesher_core::bounds`, hardening (T21..T40, G9).
- **Measured:** routing rule from table19 (T50 < 2 voxels -> QEM; closed + hidden < 0.05 -> QEM; hidden >= 0.3 -> ladder;
  QEM stall -> ladder; REV-FYM-L4a item 5). Packs: stored LOD1 / LOD0 triangles median 0.65 at Hausdorff 0.0044 of the
  diagonal, LOD2 0.30 at 0.013; generated chains 0.5, 0.25, 0.125, ... (FYM-B0d Q4); Nanite fallback / source 0.63 at
  0.0027 (FYM-B0e). Targets in fymesher are face counts only.
- **Next lanes:** (1) *L9* conditions + per-region routing + seam stitch (`L1b-3` linear executor and `L1b-4` stage wrappers / writers are built).
  (2) *L5* visibility-weighted QEM: L5a Rust part (`decimate.qem_vis`, preliminary numbers) built on top of the L2b harness (`scripts/bench/{run.py,score.py,baselines/}`,
  fail-closed per-item §5.5 comparison with P1 guards incl. `hidden_area_share` + `sliver_area_share`); win-rule verdict awaits the §5.4 guard, and class rules 1-4, 8 (the QEF sharp switch is built: `voxel --sharp`, FYM-CHK280 sharp probe).
  (3) *P2-target* `--max-error` (fraction of the diagonal) next to `--target-faces`: accept = on packs, our LOD1 at the
  pack's own LOD1 Hausdorff lands within 0.8-1.25x of their triangle count on >= 70 % of the 163 imported chains
  (254 imported LODs; FYM-B0e), reported per pack.

## Pillar 3: feature, seam and UV preservation in collapse
- **Commercial [CP §2.1, §3]:** Hoppe 1999 attribute quadrics with per-wedge quadrics (Unreal: normal 16, UV 0.5 / range;
  seams, borders, material borders PENALISED by edge quadrics, not locked); meshoptimizer vertex kinds (seam / border /
  locked) and `simplifyWithAttributes`; Simplygon importance weights (texture, shading, material, symmetry).
- **Exists:** `fymesher decimate` (`decimate.rs`: Garland-Heckbert QEM, boundary/crease constraints, link/flip/turn guards, L5a `face_weights` + X2 `--controls` locks/edge-cost/curves — protected decimation loses on error at equal count `2W/25T/12L`, R5); `decimate.qem_vis`; `features.rs`. Default `io.rs` drops attributes; **opt-in `fymesher_core::attrs` (`run --attributes`, steps 1–3e + `stall_guard` + PBR passthrough, A1..A9v + E1/E1v + W1/W1v incl. `f9bee38`, `95604d1`, `d1663d6`, `872e578` & `56468d2`) carries `TEXCOORD_0..3` (`uv0..uv3`), normals, vertex colours, per-face materials, and verbatim glTF `materials`/`textures`/`images`/`samplers`/extensions (embedded into `.glb` by default or `--link-images`) + OBJ `.mtl` statements through load/write, `clean.t210`/weld, and `decimate.qem`** (seam-curve protection across all carried UV sets, per-wedge updates, UV flip/stretch guards, default QEM error bound `stall_guard` [`k=4, window=32, refused_share=0.5, min_error=1e-3, consecutive=3`, `0/160` false stops; `slide` on vs off `8W/16T/0L` `+0.76 dB`, `khr-lantern@10/4%` `20.48 -> 27.09 dB`, `locked` changed cells `7W/1T/0L` `+0.91 dB`], default angle-weighted carried-normal wedge repair `normal_fix: "repair"` [`out <= in` on `24/24`, `0` normal refusals; `"refuse"` reproduces A6 bytes], default `normals: "carry"` preserving authored shading + opt-in `normals: "rederive"` [`normals_crease_deg = 30`, default flip = `FYM-OQ-19`], opt-in Hoppe 1999 normal-field wedge quadric `normal_weight` [`0..=1e3`, default `0` pending `FYM-OQ-20`; `0.03` unguarded reaches **`11W/1T/12L`** `25.73 dB` on the 24 study cells while preserving authored shading and scores `6W/5T/7L` [`11/18 < 12/18` W+T] vs weight `0` on 18 held-out cells], staged relaxation in default `seam_mode: "locked"`, opt-in 5-D wedge-quadric seam sliding `seam_mode: "slide"` [default `"locked"`, default flip = `FYM-OQ-17`], opt-in `normal_creases: "cost"` keeping normal-only creases by cost rather than curve locks [default `"lock"`, default flip = `FYM-OQ-18`; `khr-lantern` junctions `366 -> 170`, `@10%` `slide` `1,212 -> 680` faces under `refuse`], normal negation on re-oriented faces, one shared `attrs/obj.rs` `map_*`/`mtllib` parser [last definition wins across separate `mtllib` lines as in Blender & `tobj`, first within one multi-library line] + input-sidecar overwrite refusal, mirrored-node winding; `48/48` W1v cells `0` Khronos validator errors; non-`--attributes` paths `12/12` byte-identical and default `--attributes` `8/8` byte-identical; 8 textured GLBs × 3 budgets `out/attrs_v07/validate/` + `out/errbound_v01/validate/` + `out/attrs_v09/validate/`: `slide` reaches budget on `7/8` @25%, `5/8` @10%, `3/8` @4%, `0` UV flips & `0` opened seams on `24/24`; default `repair + carry` (`normal_weight: 0`) in `slide` reaches **`7W/2T/15L`** [`24.68` vs `26.71 dB` with default `stall_guard`; `23.92` vs `26.67 dB` unguarded] vs Blender Decimate Collapse — up from A6 `refuse` `6W/3T/15L` [`23.88` vs `26.88 dB`], recovering `khr-water-bottle@4%` `248 -> 180` faces, `khr-chair-damask@10%` `1,351 -> 1,010`, `si-shuttle-discovery` `56,248 -> 45,744`, and `obja-diane@25%` `W` — opt-in `normals: "rederive"` unguarded reaches **`10W/2T/12L`** [`25.23` vs `26.67 dB`], and opt-in `normal_weight: 0.03` unguarded reaches **`11W/1T/12L`** [`25.73` vs `26.67 dB`]).
- **Measured:** plain QEM at the professional LOD's count on scan A: mean distance 0.00064 vs the pro LOD's 0.00047 of
  the diagonal (1.36x), Hausdorff 0.0067 vs 0.0051 (1.31x) (REV-FYM-L4a item 4). Geometry only: the pro LOD also keeps
  a UV layout.
- **Missing:** attribute carry-through beyond `clean.t210` + `decimate.qem` (`decimate.qem_vis`, `decimate.qem_multipart`, remesh, quad, voxel, close), plus soft/Hoppe seam-junction handling to close the PSNR loss vs Blender on dense-seam assets.
- **Next lanes:** (1) *L5*: L5a Rust part built (preliminary numbers; win-rule verdict pending §5.4 guard; QEF sharp switch built, `voxel --sharp`, FYM-CHK280 sharp probe; owns `DecimateParams`). (2) *P3-io* wedge table (built behind `run --attributes` as FYM-A1..A9v + E1/E1v + W1/W1v, see Exists; pack accept test open):
  (welded positions + per-corner UV0 / NORMAL / COLOR_0) after L1b-2's checked loader: accept = load -> write round trip
  of all pack LOD0 GLBs bit-exact per attribute. (3) *P3-attr* (catalogue S02 / S07; meshoptimizer as the S-cost arm
  first, own wedge quadric second): accept = on packs at their stored LOD1 count: 0 UV flips, UV-seam length within 5 %,
  UV stretch P95 <= 1.25, Hausdorff <= theirs on >= 50 % of chains.

## Pillar 4: UVs + bake
- **Commercial [CP §2.3-2.5, UB B.2-B.8]:** proxies get fresh UVs (Unreal: UVAtlas stretch 0.125 or xatlas) and a bake
  (Unreal ProxyLOD: two normal rays per texel, 16x supersampling, per-vertex tangents; mesh approximation: 22 render
  captures); artists bake in Substance / Marmoset / xNormal / Blender.
- **Research verdict [UB §0]:** bake = **Blender**: no conventional baker beats a careful Blender bake on any measured
  criterion; the one measured gain (+1.2 dB, joint geometry + normal optimisation, hours, non-commercial code) needs a
  differentiable renderer: out of scope, as the owner said. Correction: a bake is BVH queries, not a render engine, so
  the cage numbers can come from our own BVH. The recipe follows the source, not the manual ([UB] B.9). If a flattener is
  ever ported: libigl `igl/slim.h` is MPL-2.0. UVs: Blender flattening + packing is enough; published methods beat it on
  chart cutting of generated meshes (PartUV), UVs through decimation / across LODs, and texel-density targets.
- **Exists:** the scripted Blender PBR bake `scripts/bake/` (FYM-B2 / B2m / B2v2 + FYM-B3/B3v 8-model study `ef34a87` + FYM-B4/B4v PBR bake: tiled Cycles base colour + alpha / normal / AO / linear metallic-roughness / sRGB emission onto a given low mesh with UVs, `--unwrap smart` fallback, `--orm`, `--strict`; lit vs Blender UV-keeping decimate `4W/0T/3L`, `4W/0T/3L`, `3W/0T/4L` [old 3-map bake `1W/0T/6L`, `1W/0T/6L`, `2W/0T/5L`], unlit `4W/1T/2L`, `5W/0T/2L`, `5W/0T/2L`; python + Blender, no Rust; the BVH cage survey and the vendor-pair accept test below are NOT done); the one-command game-ready LOD chain driver `scripts/lod/make_lods.py` + `recipes/tree/lod_tree.json` (FYM-LOD1 / FYM-LOD1v: picks per LOD between keep-UV `fymesher run --attributes` and `route.py` + `bake.py`, incl. `R4b_texel_starved` `tex^2/target < 64`, or `--route best` no-Blender `splat_psnr`; validated on 6 held-out models x 4 budgets = 24 cells at 1024 px: `20W/1T/3L` vs Blender, mean `33.39` vs `29.42 dB`, `17/20` budget-valid oracle [`15/15` at 25/10/4 %]; `scripts/lod/README.md`); Rust UV generation and a baker exist since FYM-UV1 `98365fd2` (`fymesher uv`, module `uv.unwrap`: 0 flipped, 0 overlapping triangles on 16 of 16 comparison meshes) and FYM-BK3 `997e41f5` (`fymesher bake`, module `bake.maps`: native high-to-low baker, 11 map types, CPU + optional wgpu GPU stage; FYM-BK4 `7ee9b5e7` + FYM-BK5 `4efdc9df` gaps fixed, default gutter 16 px at >= 1024 px), so the parking-lot line "own CPU bake" is done; the python UV spike `scripts/spikes/uv/`, U1–U4: 0 overlap @1024/4096; unchanged default PSNR 39.49/39.57 dB < Smart UV 39.84 / xatlas 40.00; opt-in U4 knobs reach 39.94/39.98 dB, beating both on 3/6 while regressing `boombox` -1.00 dB and dropping shorter seams 10/11 -> 9/11 vs Smart UV, re-measured FYM-U4v); the bake proxy metric exists as `bench-score` columns `bake_*` (ROUTER_v02 5.3, L2a; M2 adds `bake_wrong_share`). the project’s Blender bake line is documented (`docs/research/SOURCES_GAME_PROPS_v01.md` §2.3-2.4, §3.2-3.3).
- **Next lanes:** (1) *P4-bake* scripted Blender PBR bake (recipe [UB] B.9; built as FYM-B2..B4v, see Exists) + BVH cage survey (open): accept = on pairs, re-baked
  vendor low vs the vendor's 8k normal map: per-texel angular error and re-render FLIP no worse than the fixed 0.02 / 0.06
  cage, 0 misses on visible texels. (2) *P4-score* UV + bake scorer (distortion, seam length, island count, texel-density
  CV, packing efficiency, overlap %, reuse ratio; FLIP / PSNR): accept = synth primitive charts score distortion 1.0;
  packs' artist UVs reported as reference rows; rerun byte-equal. (3) *P4-density* per-LOD texel-density packing (xatlas
  `texelsPerUnit`): accept = density CV <= 0.1 at target, overlap <= 0.1 %, used ratio >= xatlas default.

## Pillar 5: intersection-free collapse
- **Commercial:** no vendor documents it; Unreal's simplifier has a flip test and no intersection test (source-read,
  [CP §2.1]). Open state of the art checks per collapse (PaMO 2025, Robust Low-Poly 2023; catalogue S10, S11).
- **Exists:** link condition, flip and normal-turn guards (`decimate.rs`); the voxel ladder's vertex-move guard
  (`voxel/guard.rs`, L4ar; 0 guard-made intersections per its reviews; voxel surface only, not the QEM LODs).
- **Measured:** plain QEM self-intersects: barrel 11-49 pairs, scan A 18-153, crate 582-873; ladder LODs 7-751
  (REV-FYM-L4a S5).
- **Next lanes:** (1) *P5-check* exact self-intersection count as a new `bench-score` column: accept = finds 5 / 5 planted
  intersections, 0 on clean synth designs. (2) *P5-guard* (after L5): reject a collapse whose new faces cross non-adjacent
  faces (local BVH query): accept = 0 pairs on table19, scan A and synth at 3 budgets; budget within 1.02x on >= 95 %;
  mean distance <= 1.05x the unguarded QEM.

## Pillar 6 (beyond the commercial tools): structure / function search, and UVs from it
- **Commercial:** none found; no vendor documents primitive or program recovery [CP §7].
- **Exists:** synthetic set with exact programs (`scripts/bench/gen/`). **Spikes (report only):** `S1`,
  `S1b` (program recovered on 48 / 55 exact-program objects; curve terms equal the ground truth
  on 97-98 % of matched curves; amorphous stones get 0 terms = voxel; STRUCTURE_SPIKE_v02). **Designed:** L6a-L6c, L7, L8,
  L8r, L9-L11 (ROUTER_v02 6.1). **Built (FYM-FS1 + FYM-FS1b, 2026-12-14):** the command
  `scripts/structure/run.py` (`--budget` / `--min` / `--levels`, program.json, guides.json per level), the term interface
  `scripts/structure/terms/` (open library, ONE common loss: box with bevel(r), cylinder, cone, sphere, revolve,
  extrusion, planar proxy, FS3's deformed and horn, the spike's CSG program; a fused component splits into terms), a
  HARD budget with a watertight join (coarsen terms, move them to the cooked residual, else decline with exit 10), and
  the router family `structure`, OPT-IN (`route.py --families +structure`; not in the default pool, lead decision 2026-12-14: v2 held-out cells 0 W / 10 T / 0 L, FS1bv 16 routes 0 W / 16 T / 0 L, +60..+230 s per route). Exact programs: 38 / 55 without the spike's hint,
  41 / 55 with it (spike 48 / 55; subtractive programs are missed).
  **Templates and rings as terms (FYM-FS4, 2026-12-13, branch, not yet validated):** animation templates (human head,
  body, hand, foot, stylized / animal head, quadruped body; `scripts/structure/terms/template.py`) are the `template`
  family on the same interface and common loss: LOD ladder per level, Catmull-Clark steps above the finest LOD, a
  loop-keeping reduction below the coarsest by purpose (`general` / `deforming` / `low_poly`); partial fits (bust,
  mask, clothed body) split the region and are joined watertight (`terms/characters.py`); landmark rings are a
  guide-only family (`terms/rings.py`, `guides.json` loops). Not in `FAMILY_MODULES` yet (FS1b). Numbers:
  `scripts/structure/terms/README.md`, `out/functemplate_v01/`.
- **P6-uv: Built (`scripts/structure_uv/unwrap.py`, FYM-FS2 `fa67117`):** `scripts/structure_uv/unwrap.py` turns a function-search result into `TEXCOORD_0` (charts per term, instances stacked) + `TEXCOORD_1` (unique, packed); faces no term explains go to a Blender Smart UV placeholder. Measured on 15 exact-program synth objects: reuse recall 1.00 / precision 1.00 (6 instanced objects), distortion on primitive faces 1.000000, seam <= Smart UV 15 / 15, 0 flips, 0 undeclared overlap; packing UV0 median 0.41, UV1 0.53 vs Smart 0.70 (`scripts/structure_uv/tools/bench.py`; hand-back `review FYM-FS2-uvs-from-functions`).
- **Where the owner's UV idea lands:** automatic artist-grade UVs with reuse are strongest HERE. A program term has an
  exact unwrap (box face, unrolled cylinder, profile cap + strip) and identical / mirrored terms are known instances, so
  they share UV space without any symmetry detection (detection on arbitrary meshes has papers, only unofficial code [UB A.6]).
  The rest of the asset gets a PartUV-style part split with a stretch bound [UB A.2].
- **Next lanes:** (1) *L6a -> L6b / L6c* (accept as designed: >= 48 / 55 exact programs, guide files valid).
  (2) *P6-uv* charts from terms, instances stacked, per-LOD density: accept = on synth, shared-UV reuse ratio recall >= 0.95
  vs the program's instancing, distortion 1.0 on primitive faces, seam length <= Blender Smart UV on the same items.
  (3) *P6-split* part-based chart split (ABF / LSCM per part, split while stretch > 1.25) for non-structured regions:
  accept = on generated + scan items fewer islands and shorter seams than Blender Smart UV at area distortion <= 1.1x.

## Order of work (proposal)
1. Measurement first: P5-check and P4-score on the harness (built: voxel ladder L4au, drivers L1b-2, linear executor + stage wrappers L1b-3/L1b-4, `bench-score` L2a/L2c, harness L2b).
2. P3-io + P3-attr steps 1–3e on main (`A1`..`A9v` incl. `f9bee38`, `95604d1`, `d1663d6`, `872e578` & `56468d2`; default `seam_mode: "locked"`, opt-in `seam_mode: "slide"` [default flip = `FYM-OQ-17`] reaches **`7W/2T/15L`**, `23.92` vs `26.67 dB`, vs Blender under default `normal_fix: "repair"` + `normals: "carry"` (`normal_weight: 0`) — up from A6 `refuse` `6W/3T/15L` and recovering lost budgets — **`10W/2T/12L`**, `25.23` vs `26.67 dB`, under opt-in `normals: "rederive"` [`FYM-OQ-19`], and **`11W/1T/12L`**, `25.73` vs `26.67 dB`, on the 24 study cells [`6W/5T/7L` vs `0` on 18 held-out cells] under opt-in `normal_weight: 0.03` [default `0` pending `FYM-OQ-20`]; opt-in `normal_creases: "cost"` [default `"lock"` pending `FYM-OQ-18`] drops `khr-lantern@10%` `1,212 -> 680` faces under `refuse`) and P4-bake built (`FYM-B2..B4v` scripted Blender PBR bake; BVH cage survey open); next: L5 (§5.4 guard; the QEF sharp switch is built: `voxel --sharp`, FYM-CHK280 sharp probe).
3. P5-guard, P2-target, P4-density (and P3-attr extensions beyond `clean.t210` + `decimate.qem`); then the structure chain L6 -> P6-uv, P6-split.

## Proposed edits to other docs (not applied here)
- `docs/ROADMAP.md`, "Router / module lanes": add one line "Spine and pillar order: `docs/SPINE.md`; lanes P1-P6 are
  proposals until the lead adopts them." "Parking lot": keep "Own CPU bake" parked and add the reason: "research
  FYM-R2b: parity at best (one paper: ~10x speed); bake stays in Blender (recipe in
  `docs/research/UV_AND_BAKE_SOTA_2026-12.md` B.9)".
- Router design, for a ROUTER_v03 (ROUTER_v02.md not edited; now written: `docs/design/ROUTER_v03.md`, GLM-D1 2026-12-10): 6.4 "UV and attribute carry-over is OUT OF SCOPE" ->
  "attribute carry (P3-io) is in scope after L1b-2 and L5: the loader keeps UV0 / NORMAL / COLOR_0 as a wedge table and
  `DecimateParams` gains attribute weights (L5 stays the single owner); UVs and bake follow SPINE pillar 4". 5.3 "Colour
  MAD ... out of scope until a baker exists" -> "colour MAD via the scripted Blender bake (P4-bake)". The bake proxy's
  fixed cage c = 0.02 d can take the P4-bake cage survey value instead.
- **Lead decisions to write into ROUTER_v03 (S9)** (now written: `docs/design/ROUTER_v03.md`, GLM-D1 2026-12-10). (1) ROUTER_v02 6.4's gate ("UVs / bake after a measured geometric
  win") still holds for UV GENERATION and BAKING (deferred; bake = the Blender recipe). Attribute carry + UV-aware
  collapse (P3-io) is NOT behind that gate: it is pillar 3 of the owner-approved spine (owner direction 2026-12-06,
  `project goals`), so P3-io and L5 in step 2 may start before any router win; P4-bake waits for the gate. (2) Pack acceptance tests REPORT
  per pack; the >= 70 % thresholds are reporting targets, not merge gates, until a second imported-LOD source exists.
- Pillar order differs from the list put to the owner only in that pillar 4 is "UVs + bake" (owner redirect 2026-12-06)
  and the UV-reuse idea sits in pillar 6 (where the research puts it).
