# STATUS

What `main` does today, in short. History (every lane's own words, numbers and commands as run) lives in
[`docs/status/`](status/INDEX.md), one file per lane or merge, newest first in `docs/status/INDEX.md`.

**How this file is edited (FYM-D9, 2026-12-14).** A lane adds its own `docs/status/<LANE-ID>.md` (first line:
`<!-- status-fragment: id=<LANE-ID>; date=<YYYY-MM-DD>; title=<one line> -->`), runs
`python3 scripts/docs/build_status_index.py`, and never edits this file. The tables below are edited only by a docs lane.
`python3 scripts/docs/build_status_index.py --check` and `scripts/docs/test_status_index.py` guard the index and the
length of this file (<= 250 lines). Test counts, subcommands and performance numbers: the generated blocks in
`README.md` (`scripts/docs/refresh_facts.py`). Modules: `fymesher modules` (`docs/API.md`, "Registered builtin modules").

**Project state.** The lead decision of 2026-12-03 stands: fymesher is parked for the original game props, no
route-B quad work is done, work goes into the standalone tool ([`LEAD-park-game-props`](status/LEAD-park-game-props.md),
re-bench [`FYM-M7`](status/FYM-M7.md)). Blender's own tools are the floor this tool has to reproduce, not an opponent.

**User guide.** [`docs/guide/`](guide/README.md) says, in plain words, which commands work today and how to run them,
big meshes (5-50 M triangles) first, with measured times and memory ([`FYM-D10`](status/FYM-D10.md); kept current by
[`FYM-D11`](status/FYM-D11.md) and [`FYM-D12`](status/FYM-D12.md): baking, generated meshes, inner parts, `uv --wrap`).

## 1. What the tool does today, by pillar

Every line names the command or file on main and the doc that has the details. "Opt-in" = nothing changes unless you
ask for it; section 2 lists the switches.

- **Clean.** `fymesher clean` (T210 method: visibility drop, strip, repairs, manifold fix, seal) for raw double-shell meshes; `docs/API.md`, history [`M1`](status/M1.md). Loaders
  refuse hostile OBJ / GLB / glTF with one-line errors ([`MAIN-2026-12-13`](status/MAIN-2026-12-13.md), hardening lanes T18 .. T42). Every mesh-writing command checks that a closed
  input gives a closed output, else exit 3 (`--allow-open` to accept), `docs/API.md` section 2, [`FYM-WT1`](status/FYM-WT1.md); since [`FYM-F3`](status/FYM-F3.md) `quad` checks the
  working copy `work_v01.glb` it writes too (reported only when broken; route-B `raw/` LODs stay unchecked). Opt-in `clean` params: `close: outer` ends watertight (closing rounds, a
  forced last seal, `skin.outer`; the 17.4 M-face reference ends with 0 boundary edges in 8-9 closed parts, [`FYM-C1`](status/FYM-C1.md)); `fill` `minimal` (default) / `refine` /
  `fair` (Liepa 2003 refinement + fairing, slit zip; `fair` keeps creases that cross a hole, Jun 2005; [`FYM-H1`](status/FYM-H1.md), [`FYM-H2`](status/FYM-H2.md)). On the default
  path `clean` retries a closed input once with `orient_closed` when the result would be open and is byte-deterministic at 1 / 4 / 16 threads ([`FYM-C2`](status/FYM-C2.md),
  [`FYM-C2v`](status/FYM-C2v.md)). `fymesher diagnose`: a read-only defect report (components, non-manifold clusters, boundary loops, orientation, double walls, attributes, a verdict
  naming the commands that address each finding) and `--mark` (a `.glb` of the defect areas) at <= 1.5x the time of `info` up to 20 M faces ([`FYM-DG1`](status/FYM-DG1.md)). Second
  pass ([`FYM-DG2`](status/FYM-DG2.md)): it names the body (defects as flags), orders the commands to run first from a data table (`verdict.plan`), caps the mark file (300 k faces,
  spread over the clusters) and tells double shells from inner parts and cavities (`layers`, `route_signals`); on a pre-registered 46-model set the router rule it proposes fires on 0
  of 23 deliberate multi-part props and on 11 of 17 layered generated models. Inner parts are kept by default in `clean`, the router and `make_lods.py` (`inner_parts: keep`; `drop`
  is the opt-in, per target and per LOD; [`FYM-K1`](status/FYM-K1.md), [`FYM-K1v`](status/FYM-K1v.md)); the plan keeps them ([`FYM-DG3`](status/FYM-DG3.md)). Opt-in
  `close_skin_arrangement` / `close_resolve_fill_crossings` refine `close: outer` ([`FYM-C3`](status/FYM-C3.md)).
- **Decimate.** `fymesher decimate` (crease-aware QEM), `--weights`, native collapse controls `--controls` ([`FYM-X2`](status/FYM-X2.md)); visibility-weighted QEM and multi-part
  decimation with stall recovery as router modules (`decimate.qem_vis`, `decimate.qem_multipart`, [`FYM-D1`](status/FYM-D1.md), [`FYM-MP1`](status/FYM-MP1.md)); isotropic remesh
  `fymesher remesh` and `builtin:remesh-budget` ([`FYM-D2`](status/FYM-D2.md)). Opt-in `decimate --prepass on|auto`: a grid-clustering first stage (Lindstrom 2000) for 10-50 M face
  inputs, 20 M faces to 100k in about 70-78 s at 1.7 GB (direct: 120 s at 2.8 GB); default off because of a doubled error on hard-surface edges and one exit-3 case
  ([`FYM-P3`](status/FYM-P3.md)). The same options exist on `voxel`, `quad`, `clean`, `visibility` and `run`; the default is `auto` (above 4 M faces) only for the `visibility`
  summary and `off` elsewhere because `voxel` lost thin wire parts on 3 of 7 held-out cells ([`FYM-P5`](status/FYM-P5.md), [`FYM-P5v`](status/FYM-P5v.md)); the 50 M run: `voxel` 170
  s, `decimate` 233 s, `visibility` 280 s at 4.35 GB. `decimate` keeps a watertight input with coincident vertices watertight ([`FYM-C2`](status/FYM-C2.md)). Noise-free dense inputs
  no longer stall: exactly-zero-cost collapses pop shortest edge first on inputs of 20,000 faces or more (a 1.86 M-face flat mesh to 100k: 6-11 s instead of 886-1,248 s; on inputs
  with such ties the output is a different, equally valid mesh; also in `decimate.qem_vis` and the unguarded remesh pre-decimation, [`FYM-D4`](status/FYM-D4.md)), and a 4-ary queue
  with in-place stale purging makes every caller 1.5-2.2x faster at 2-20 M faces with 23 % less peak memory, byte-identical ([`FYM-D3`](status/FYM-D3-flat.md)).
- **Quads.** `fymesher quad` (route A: cross field, greedy integer extraction, ring-collapse LODs, Hoppe refit; an empty LOD is refused with exit 2, very coarse inputs (longest edge over 5.1 quad spacings) are pre-subdivided, FYM-FIX302), guides and Blender strokes, `fymesher guide-check`
  (`docs/QUADS.md`, history [`M3`](status/M3.md) .. [`M4-R2`](status/M4-R2.md)). Opt-in: the pure-Rust flow solver `integer_solver: "flow"` ([`FYM-QF3`](status/FYM-QF3.md)),
  `quad.quadriflow` running an out-of-tree upstream QuadriFlow binary behind the cargo feature `quadriflow` ([`FYM-QF2`](status/FYM-QF2.md)), `guide.align_integer`
  ([`FYM-G1q`](status/FYM-G1q.md)). `quad --budgets` takes any order and reports a missed budget ([`FYM-Q5`](status/FYM-Q5.md)); 32,000-triangle LODs 948 -> 130 s, same bytes
  ([`FYM-Q6`](status/FYM-Q6.md)). Quad output is deterministic run to run ([`FYM-T43`](status/FYM-T43.md)); the scale-ladder rungs run in parallel (1.1-2.4x faster, same bytes,
  [`FYM-P2`](status/FYM-P2.md)); opt-in `close.noise_quad_edges: 2` closes only tunnels narrower than 2 quad edges on closed inputs with > 3 handles (held-out 11 W / 42 T / 1 L,
  [`FYM-Q4`](status/FYM-Q4.md)). Since [`FYM-Q7`](status/FYM-Q7.md) / [`Q7b`](status/FYM-Q7b.md) / [`Q7f`](status/FYM-Q7f.md) (validated by [`Q7bv`](status/FYM-Q7bv.md),
  [`Q7fv`](status/FYM-Q7fv.md)) `quad` refuses the LOD, short-edge, doublet and strip-walk steps that trade zero-area faces for non-manifold edges (exit 3 gone on a squirrel scan at
  20,000 faces and a cleaned buddha at 10,000 / 50,000; default meshes otherwise byte-identical) and prints one `quad: hint:` line on a thin double-walled working copy (run `clean`
  first or a finer budget). Keeping quads on their own wall of a thin part is opt-in: `--params '{"extract":{"oriented_projection":true}}'` (off by default: +4.61 dB visible error on
  open foliage cards). Route B (`fymesher-quadwild`, GPL) is still compiled by the default cargo feature `route-b` but parked.
- **Voxel.** `fymesher voxel`: voxel remesh of the outer visible shell, or the voxel + QEM ladder (`--budgets`) ([`FYM-L4a`](status/FYM-L4a.md)). `fymesher visibility`: per-face
  visibility and hidden share ([`FYM-V1`](status/FYM-V1.md)).
- **Attributes and UVs.** `fymesher run --attributes` carries UV sets 0..3, normals, vertex colours, materials, textures and glTF skins through `clean.t210` and `decimate.qem`
  (keep-UV decimation; `docs/design/ATTRIBUTES_v01.md`, [`FYM-A1`](status/FYM-A1.md), [`FYM-A2`](status/FYM-A2.md), [`FYM-A3`](status/FYM-A3.md), [`FYM-W1`](status/FYM-W1.md)). Under
  `--attributes`, `clean.t210` cuts and stitches non-manifold edges (`cut_nonmanifold`, on by default there; opt-in `cut_sheets` separates crossing sheets), and the multi-part chain
  (`recipes/attrs/game_multipart_attrs.json`) and `skin.outer` (`recipes/attrs/game_outer_skin_attrs.json`, `game_outer_skin_crumbs_first_attrs.json`) carry every attribute table
  ([`FYM-A11-A14`](status/FYM-A11-A14.md)). A keep-UV decimation that misses its budget names its UV-layout floor (report field `keep_uv_floor` + one stderr line;
  [`FYM-A15`](status/FYM-A15.md)). `decimate.qem_vis` carries attributes too (AGY-FIX287); remesh, quad and voxel do not. Inputs: `.ply` (ascii + binary) and glTF with WebP / Basis textures load; `run
  builtin:decimate --attributes` works ([`FYM-IO1`](status/FYM-IO1.md)). `fymesher uv` / module `uv.unwrap`: a UV unwrapper in Rust (charts, LSCM + ARAP, bitmap packing;
  worst-triangle stretch <= 1.1; exact guarantee check with a bounded fallback, [`FYM-UV5`](status/FYM-UV5.md); opt-in `--wrap`, [`FYM-UV6`](status/FYM-UV6.md), since
  [`FYM-UV7`](status/FYM-UV7.md) / [`UV7v`](status/FYM-UV7v.md) also on scans and messy meshes: singular edges paired, scan-noise handles to the default charts, feature lines
  filtered, wrap charts merged; islands on 16 unseen public models 1,050 -> 304 median, packing 0.572 -> 0.660, 0 flipped / 0 overlapping on every output; default output
  byte-identical), set 0 or a second set (`docs/design/UV_UNWRAP_v01.md`, [`FYM-UV1`](status/FYM-UV1.md), [`FYM-UV2`](status/FYM-UV2.md)). Python, opt-in: `scripts/uv/unwrap.py`
  around existing unwrappers ([`FYM-X1b`](status/FYM-X1b.md)), `scripts/bake/bake.py` (Blender PBR bake, [`FYM-B2`](status/FYM-B2.md), [`FYM-BK4`](status/FYM-BK4.md)); `fymesher
  bake` / `bake.maps`, the internal baker (MikkTSpace, CPU, `--cage auto`; a WebGPU stage behind the off-by-default `gpu` feature; [`FYM-BK3`](status/FYM-BK3.md),
  [`FYM-BK3v`](status/FYM-BK3v.md); [`FYM-BK5`](status/FYM-BK5.md): a high normal map on `TEXCOORD_1..3` uses its own tangent basis, `--udim` height has one scale by default
  (`--height-range tile` opt-in), AO / bent normal / thickness rays pass alpha-MASK cut-outs, the default gutter is 16 px at `--size >= 1024` (8 below; `--margin-px` overrides), high
  textures decode on demand), `scripts/lod/make_lods.py` (LOD chain, [`FYM-LOD1`](status/FYM-LOD1.md); `--source generated|authored|auto` and `--route aggressive`,
  [`FYM-KL1`](status/FYM-KL1.md), [`FYM-KL2`](status/FYM-KL2.md)).
- **Router.** In Rust: `fymesher modules` / `recipes` / `run` execute linear JSON recipes of the registered modules and writers (`docs/API.md`). Over the CLI: the Python
  explicit-tree router + measured best-of-k arbiter `scripts/router/route.py` (`recipes/tree/router_v1.json`, `--purpose`; `scripts/router/README.md`, `docs/design/ROUTER_v03.md`,
  [`FYM-RT1`](status/FYM-RT1.md)). The generated-mesh arm (`--consolidate auto`) decides from `fymesher diagnose`'s layers rule
  ([`FYM-R6`](status/FYM-R6.md)); `--wt-preference absolute` with its open-input guard is the default, `--consolidate` stays
  off ([`FYM-R7v`](status/FYM-R7v.md)); `--source generated|authored|auto` ([`FYM-KL2`](status/FYM-KL2.md)). Recipe families: `recipes/game` (29 game recipes + `routing_v0.json`, `docs/BEAT_BLENDER.md`), `recipes/gallery`, `recipes/spec`,
  `recipes/longshot`, `recipes/found`, `recipes/crowd`, and 18 `recipes/tree/*.json` files (15 search-tree files / 133 leaves + 3 budget/rule tables; 134 until FYM-FIX306, 2026-12-26). Rust conditional / per-region
  routing (`when`, `choose`, `regions`) is designed, not built.
- **Function search (opt-in).** `python3 scripts/structure/run.py`: a shape described as mathematical terms (primitives, revolve, extrusion, planar proxy, deformed, horn,
  templates, landmark rings, subtractive `cut` terms) under one common loss, a hard triangle budget and a watertight join; exit 10 on decline; since FS12 an emitted level that loses a part or scores silhouette IoU < 0.5 is declined ([`FYM-FS12`](status/FYM-FS12.md)). Router family `structure` only with
  `route.py --families +structure`; scene mode `--split parts`; UVs from the found terms `scripts/structure_uv/unwrap.py`. `scripts/structure/README.md`,
  [`FYM-FSL`](status/FYM-FSL.md). Opt-in family `run.py --families +brep_patches`: analytic patches bounded by feature curves, priced against the greedy program by description length
  ([`FYM-FS10`](status/FYM-FS10.md), [`FYM-FS11`](status/FYM-FS11.md)). Opt-in `run.py --regions partial` ([`FYM-FS13`](status/FYM-FS13.md), [`FS13v`](status/FYM-FS13v.md)): plane /
  cylinder / cone / sphere regions inside one welded component, redrawn from their own boundary (default `whole` unchanged; ties on generated props and scans, loses on exact CAD with
  fillets, so it stays off). In scene mode a recognised human head is one closed quad cage from a nested ladder (`templates/human_head/cages/`, 56 / 246 / 984 / 3,000 quads, 90 to 95
  % of the head's volume, 0 double walls below 3,000; [`FYM-FS9`](status/FYM-FS9.md), [`FYM-FS9b`](status/FYM-FS9b.md), validated by FS9bv).
- **Generated meshes (opt-in).** Recipe `recipes/gallery/generated_consolidate.json`: `weld.components` (border zipper) -> `skin.outer` (one outer skin of interpenetrating closed
  parts) -> `clean.t210` with `keep_closed` (`docs/API.md` sections "FYM-GM1" / "FYM-GM1b", [`FYM-GM1b`](status/FYM-GM1b.md); validated, [`FYM-GM1v`](status/FYM-GM1v.md)); the four
  recipes use `skin.self_shell` ([`FYM-GM3`](status/FYM-GM3.md)): the hidden inner layer of a one-component folded double shell is removed and its rim bridged (a generated bowl:
  hidden share 0.38 -> 0.005, watertight, one component; a 1.96 M-face model cleans in 126 s at 462 MB). Recipe `recipes/gallery/generated_consolidate_quad.json`: consolidation, then
  quads with the plain genus trigger (`close.tris_per_handle: 0`): harp 0.74 -> 0.90 quads, butterfly 0.66 -> 0.83 ([`FYM-GM2`](status/FYM-GM2.md)). Both drop parts buried inside the
  outer skin.
- **Measurement.** `fymesher bench-score`, `dist`, `score`, `info`, the benchmark harness `scripts/bench/` and the model sets (`docs/BENCH_MODELS.md`, `docs/BENCH_SYNTHETIC.md`);
  memory on 2.6 M .. 31 M triangles ([`FYM-M1h`](status/FYM-M1h.md), [`FYM-G7`](status/FYM-G7.md), `docs/perf/`; after FYM-FIX318, 4 threads, scratch directory on disk: peak RSS of `clean` on the 30.72 M box 4747 MiB, closed or open (before 5605 / 4893), and of `remesh --target-faces 3200` on its clean output 5115 MiB (before 8004; re-measured 5233 MiB on the merged tree, the same with and without the transient tree, FYM-FIX318c), 1788 MiB on the 9.08 M crate (before 2616); FYM-FIX318c: `remesh --target-faces 3200` on a 5.08 M-face input of 2001 parts 1060 MiB (before the memory fixes 1993, with the flat-part check's tree held across the recovery 1526); the closed-input retry snapshot is a scratch file in `FYMESHER_SCRATCH_DIR`, else the system temp directory (`TMPDIR`, `/tmp` when unset), else beside the output when that directory is memory backed); every command at 2 / 8 / 20 M faces ([`FYM-P3`](status/FYM-P3.md)); voting feature detection on the 30.72 M-face noisy box: 4 min 15 s, 4.0 GiB (FYM-FIX315, 4 threads; time grows faster than the face count); rate-distortion: every output scored as rendered error against total bits (`scripts/rd/`, [`FYM-RD1`](status/FYM-RD1.md)). L14 is built (`scripts/bench/gen/calibrate.py`, `gen/degrader_calibration.json`,
  from 17 public generated meshes; long wobble band unmeasured, rounding radius from 2 meshes): `run.py` evaluates the §5.4 guard on `design` / `generated-no-truth` rows of its registered arms;
  `synthetic_v3` itself remains built with the uncalibrated degrader. The class-level verdict for ROUTER_v02 §5.5 rules 1-4 and 8 is built (`score.class_verdict`, `scripts/bench/class_verdict.py`).
- **Progress and cancel.** Every subcommand takes `--progress <stderr|fd:N|append:PATH|PATH>` (or `FYMESHER_PROGRESS`): JSON lines (stage, fraction, ETA, 1 s heartbeat, <= 10 per
  second) and stops on SIGINT / SIGTERM within about 0.7 s with exit 130, removing what the run wrote; `scripts/progress/reader.py` is the reference reader; `make_lods.py`,
  `route.py` and `structure/run.py` forward it ([`FYM-P1`](status/FYM-P1.md), [`FYM-I14`](status/FYM-I14.md)).
- **Blender add-on.** `blender_addon/`: operators over the CLI and a `Fymesher Nodes` tree generated from the module list (`blender_addon/README.md`, `docs/blender/NODES.md`);
  headless smoke `tests/blender/smoke_addon.py` (opt-in). A Mesh panel at the top of the fymesher tab: LOD chain, quads (greedy / flow / QuadriFlow), voxel, decimate, clean / fill,
  UV, consolidate, function search and the router, each with Run, Cancel and Live re-run, plus add-on preferences with Check; every CLI operator shows the watertight result and has
  Allow open ([`FYM-B3`](status/FYM-B3.md), [`FYM-B4`](status/FYM-B4.md); headless-verified, no GUI session yet). Big-mesh controls (Mesh from FILE, Import result reduced, Diagnose
  overlay, End closed, pre-pass, progress bar with non-blocking Cancel, a Generated mesh tick for the router; [`FYM-B5`](status/FYM-B5.md)). The mesh bridge uses `foreach_get` /
  `foreach_set` on native numpy buffers (binary PLY / native GLB in, the CLI's GLB back; 2 M faces: export 4.4 -> 0.14 s, result import 6.9 -> 0.34 s); objects with modifiers send
  the evaluated mesh (a preference); the old bridge stays behind "Old mesh bridge" ([`FYM-B6`](status/FYM-B6.md)).
- **MCP.** `mcp/`: an MCP server with 8 tools (6 over the CLI, 2 stubs) (`mcp/README.md`).

## 2. Defaults vs opt-in

"Validated" = a second model checked the lane (a `v` validation lane or a review verdict, as recorded in the history
fragment or the merge commit); read from those records, not re-run by FYM-D9.

| feature | default? | flag / recipe | lane | second-model validated? |
|---|---|---|---|---|
| T210 clean | yes | `fymesher clean`, `builtin:clean` | M1 | yes (review M1 PASS) |
| crease-aware QEM decimation | yes | `fymesher decimate`, `builtin:decimate` | M1 | yes (review M1 PASS) |
| closed in -> closed out, exit 3 | yes | `--allow-open` to accept an open result | FYM-WT1 | yes (WT1v) |
| collapse controls | no | `decimate --controls`, `controls` param | FYM-X2 | yes (X2v) |
| multi-part decimation | no | `builtin:game-multipart`, `decimate.qem_multipart` | FYM-D1, FYM-MP1 | yes (MP1v) |
| QEM error bound | no | `stall_guard` | FYM-E1 | yes (E1v) |
| quads, greedy integer solver | yes (for `quad`) | `fymesher quad` | M3, M4 | partly (M4.2 PASS; M3 / M3R1 before review) |
| quads on their own wall of a thin part | no (`extract.oriented_projection` false) | `quad --params '{"extract":{"oriented_projection":true}}'` | FYM-Q7, Q7b, Q7f | yes (Q7bv, Q7fv) |
| quads, flow solver | no | `integer_solver: "flow"`, `recipes/gallery/quad_flow.json` | FYM-QF3, FYM-Q3 | partly (QF4v, Q3v) |
| upstream QuadriFlow module | no | cargo `--features quadriflow`, `quad.quadriflow` | FYM-QF2 | yes (QF2v) |
| integer alignment to guides | no | `guide.align_integer` | FYM-G1q | no |
| voxel remesh / ladder | yes (for `voxel`) | `fymesher voxel` | FYM-L4a | yes (review PASS) |
| keep-UV decimation | no | `fymesher run --attributes` | FYM-A1 .. A9, W1, SK1 | yes (A1v .. A9v, W1v, SK1v) |
| seam sliding / free seams | no (default `locked`) | `attributes.seam_mode: "slide"` / `"free"` | FYM-A5, FYM-X3b | slide yes (A5v); free no |
| normal term in the collapse cost | no (`0`) | `attributes.normal_weight` | FYM-A9 | yes (A9v) |
| UV unwrap in Rust | no | `fymesher uv`, `uv.unwrap`; opt-in `--wrap` (wraps scans too since FYM-UV7) | FYM-UV1, FYM-UV2, FYM-UV5, FYM-UV6, FYM-UV7 | yes (UV2v, UV5v, UV7v); UV6 `--wrap` no |
| UV step around existing unwrappers | no | `scripts/uv/unwrap.py` | FYM-X1b | no |
| tree router | no (a script) | `scripts/router/route.py` | FYM-RT1 .. RT5 | yes (RT4v, RT5v) |
| router purpose | `static_prop` | `route.py --purpose` | FYM-RT6 | no |
| function search | no | `scripts/structure/run.py`; `route.py --families +structure` | FYM-FS1 .. FS7 | core search yes (FS1bv, FSv); templates, curves / repeats, UVs, patches no |
| function search, regions inside a component | no | `run.py --regions partial` | FYM-FS13 | yes (FS13v) |
| function search scene mode | no | `run.py --split parts` | FYM-FS6, FS8 | no (FS9bv validated the head cage only) |
| scene-mode head cage ladder | yes (in scene mode; `scene_head.HEAD_CAGE`) | `run.py --split parts`; off = FS8's face patch | FYM-FS9, FS9b | yes (FS9bv) |
| UVs from the function search | no | `scripts/structure_uv/unwrap.py` | FYM-FS2 | no |
| generated-mesh consolidation | no | `recipes/gallery/generated_consolidate.json` (incl. `skin.self_shell` since FYM-GM3) | FYM-GM1, FYM-GM1b, GM3 | yes (GM1v); GM3 on the automated gates |
| consolidation + quads | no | `recipes/gallery/generated_consolidate_quad.json` | FYM-GM2 | yes (GM1v) |
| LOD source hint / aggressive route | `auto` (advice only) | `make_lods.py --source generated`, `--route aggressive` | FYM-KL1, KL2 | yes (KL2v) |
| decimate pre-pass | no (`off`) | `decimate --prepass on\|auto` | FYM-P3 | no |
| clean that ends closed | no | `clean` param `close: outer` | FYM-C1 | yes (C2v) |
| hole fill refine / fair | no (`minimal`) | `clean` param `fill` | FYM-H1, FYM-H2 | yes (H1v) |
| closed-input retry in clean | yes | `orient_closed` retry, report `closed_retry` | FYM-C2 | yes (C2v) |
| non-manifold cut under `--attributes` | yes (under `--attributes`) | `clean.t210` `cut_nonmanifold` | FYM-A11 | yes (A14v) |
| sheet cut under `--attributes` | no | `clean.t210` `cut_sheets` | FYM-A13 | yes (A14v) |
| sub-quad tunnel closing | no | `quad` `close.noise_quad_edges` | FYM-Q4 | no |
| progress events + cancel | events no; cancel yes | `--progress`, SIGINT / SIGTERM -> exit 130 | FYM-P1, FYM-I14 | yes (P1v) |
| defect report | a command | `fymesher diagnose` (`--self-intersections`, `--visibility`, `--uv-overlaps` opt-in) | FYM-DG1 | no |
| LOD chain | no (a script) | `scripts/lod/make_lods.py` | FYM-LOD1 | yes (LOD1v) |
| PBR bake (Blender) | no (a script) | `scripts/bake/bake.py` | FYM-B2 .. B4, BK4 | yes (B2v2, B3v, B4v, BK4v) |
| internal baker | a command | `fymesher bake`; `--cage survey`, `--features gpu` opt-in; default gutter 16 px at `--size >= 1024` since FYM-BK5 | FYM-BK3, FYM-BK5 | yes (BK3v, BK5bv) |
| Blender node tree | add-on | `Fymesher Nodes` | FYM-N1 | no |
| MCP server | add-on | `mcp/` | FYM-T21, FYM-G11 | yes (G11v) |

## 3. Known failures and open gaps

Numbers are the measuring lane's own unless marked; "re-run" means FYM-D9 ran it again.

- **game props.** The gate line (>= 3 of 5 props) is not met: the router passes 0 of 5 props, the post-hoc best recipe per prop-LOD (a ceiling) 2 of 5 (FYM-M7 / M7b / M7c,
  `docs/m6/BENCH_m7_v02.md`).
- **game props, keep-UV path: budgets not reached.** `--attributes` with `seam_mode: "free"` stops 13x .. 69x over the face budget on 15 of 15 cells (0 of 5 props), colour fails 15
  of 15, 0 of 39 outputs watertight: the attribute path reads 381 .. 1,800 boundary loops on these welded, non-manifold inputs (FYM-M7e, `docs/m6/BENCH_m7_v04_plain.md`; v03 slide:
  FYM-M7d, `docs/m6/BENCH_m7_v03.md`).
- **Keep-UV decimation vs Blender Decimate on 24 textured cells.** The default stays a loss: 7 W / 2 T / 15 L, mean 24.68 vs 26.71 dB (FYM-E1 / E1v, [`FYM-A3`](status/FYM-A3.md)).
- **Owner acceptance scene: pass line not met.** Scene mode finds 4 of 5 parts on the sculpted variant (canister declined; the clean variant finds 5 of 5); bevel radius error 12 %
  (> 3 %); head IoU 0.95 / 0.93 since [`FYM-FS9b`](status/FYM-FS9b.md) (0.847 at FYM-FS6); double-wall faces 0 / 0 / 109 and 2 / 0 / 12 (head 0 / 0 / 0, not 0 elsewhere); silhouette
  IoU at 1,500 triangles 0.947 (< 0.984); one object, watertight, budget within 2 %: met (FYM-FS6, FS8, FS9bv). Scene mode is worse than the default on 4 of 4 public models, so it
  stays opt-in.
- **Subtractive terms.** No cut is accepted on 6 public CAD parts; on 20 synthetic parts x 3 variants all 60 are recovered, 53 of 60 with visibility weights (FYM-FS7).
- **Quads vs Blender QuadriFlow** (10 public models x 3 budgets, FYM-Q2 / Q2v, `docs/QUADS_VS_BLENDER_v01.md`): the class recipe wins shape 30 / 0 / 0 but loses quad quality 3 / 0
  / 27 and time 4 / 1 / 25 (median 14.0x slower). The opt-in flow solver does not meet its regularity pass line (14 of 27 vs 18 of 27 needed; FYM-Q3, `docs/QUADS.md`).
- **Guide rings do not become quad edge loops.** Rings reach the output as edge chains (share 0.8 .. 1.0) that turn and pass poles; 0 loops with <= 2 poles on any FS4 ring; root
  cause in extraction; `guide.align_integer` measured negative: pass line (>= 5 of 7) not met (FYM-G1q, `docs/research/GUIDES_INTO_QUADS_v01.md`).
- **UV unwrapper.** Since FYM-FIX326 `uv` no longer replaces a UV set 0 that a material samples (`.glb` output: new UVs in a free set; `--set 0` replaces; moving a texture onto new UVs is a re-bake with `bake`, never lossless). After FYM-UV2 it ranks ahead of `uvunwrap` 0.3.0 by the X1b ranking rule (X1b 24.12 vs 31.00, generated 19.83 vs 28.42) with about 3x the islands of FYM-UV1,
  and stays slower on small meshes: median 4.3x on the X1b inputs (1.4 .. 22x), 14x on the 16-model set (1.7 .. 47x)
  (FYM-CHK285, before the FYM-INT313 speed work: release CLI wall time per model at 1024 px, margin 4, against `uvunwrap` 0.3.0). Four opt-in switches (`--developable`, `--quad-loops`, `--upright` / `--up-axis`, `--stack-symmetric`; none met the held-out default rule;
  [`FYM-UV4`](status/FYM-UV4.md)); `--wrap` costs stretch (Linf up to 3.0 vs 1.1), so it stays opt-in; since [`FYM-UV7`](status/FYM-UV7.md) it wraps scans too (a squirrel scan 1,631
  -> 936 islands, 88 % wrapped). On the 1.09 M-face happy-buddha scan FYM-CHK285 measured 202 s for default `uv` and 1432 s for `--wrap`, past the lane scripts' 900 s cap; the later
  FYM-INT313 speed work took `--wrap` from 875 s to 666 s and default from 97 s to 86 s, and 20,000 tetrahedra as separate parts from 130 s to 8 s, all with byte-identical output
  (both lanes: one run each, wall time on a loaded box).
- **Generated meshes.** The consolidation closes the last of the 12 public generated models left open (a hat, 837 boundary edges -> 0) with the opt-in `clean` `seal_zip` (FYM-FIX294, on in the `generated_consolidate*` recipes; the hat's hidden share 0.022 -> 0.039, more self-intersections); `keep_closed`
  closes 3 of 4 earlier clean failures (FYM-GM1b, FYM-I12). Quads got worse after consolidation because `quad`'s handle closer fired only on the raw meshes' open edges; the opt-in
  `generated_consolidate_quad.json` fixes that (FYM-GM2).
- **Topology score.** Not usable for selection (held-out agreement at most 10-12 of 34, FYM-TQ3v); the preference pair tool is built but unlabelled
  ([`FYM-TQ4`](status/FYM-TQ4.md)).
- **Decimation volume stop** ([`FYM-FIX319`](status/FYM-FIX319.md)). `decimate` (and `decimate.qem`) lets no closed part drop below 0.80 of its volume (FYM-FIX345: such a part is frozen, the others go on) ([`FYM-FIX333`](status/FYM-FIX333.md); open parts are not protected): when no allowed
  collapse is left, mesh written, exit 4; `--allow-volume-loss` (recipes: `allow_volume_loss`) continues to the budget.
- **Mirrored glTF nodes** reverse winding on load in both the default loader and `--attributes` (AGY-FIX284; closes the FYM-OQ-16 gap in `io.rs`).
- **Big meshes.** `clean` `close: outer` on the 17.4 M-face reference ends watertight but as 8-9 closed parts with 157 forced fill faces that cross other faces (FYM-C1, FYM-C2); a
  17 M clean takes 21-38 min; consolidation and `make_lods.py` were killed after 30 min on it (FYM-P4). `quad_hardsurface.json` exited 101 on a noise-free 200k fandisk (FYM-D3v);
  fixed ([`FYM-D4`](status/FYM-D4.md)).
- **Tests that notice a wrong mesh.** Python: 50 of 1,533 read the file the CLI wrote (was 25 of 1,620; 98 duplicate MCP cases pruned, about 30 tests retargeted, 6 CLI sentinels in
  `test_cli_sentinels.py`, root `conftest.py` fixtures `meshfile` / `pngfile`; FYM-STR1). Rust: one sentinel per mesh-writing command reloads the written file and checks it closed,
  within budget and equal to the report (`crates/fymesher-cli/tests/sentinels.rs`; the report face count equals the file for all 11 writer rows; FYM-STR2; E10 checks that a keep-UV run above
  its budget x 1.1 writes the mesh and exits 4 by default, FYM-BH1: `crates/fymesher-cli/tests/bh1_budget_cli.rs`). The README facts tests reuse the facts file the gate collects (`FYMESHER_FACTS`; only 3 collect for real, opt-in `-m factsreal`; FYM-KL2m
  / KL2mv / KL2mw).
- **Not on main (2026-12-18):** head error weighted to the face features and the ladder top as a split of cage_1000 (FS9c, on its branch), UV lane UV3.
- **Not built:** attribute carry-through beyond `clean.t210`, `decimate.qem`, `decimate.qem_vis`, `decimate.qem_multipart` (the multi-part chain) and `remesh.tri` / `voxel.remesh` (closest-point post-pass transfer, `docs/ATTRS_REBUILD.md`; quad, close not built); Rust conditional / per-region routing (L9); structure search and templates in Rust (L6 .. L8); at class level, §5.5 rules 5 and 6, the abstain gate, the router rule, the per-module acceptance test, and any producer of `claimed_vis_area_share` / `pred_err` (rules 2 and 8 read them, so no real CSV can pass the class verdict yet); quad / joint-loop topology for rigged characters (not measured, FYM-Q6).

## 4. Owner decisions pending

Ids only; each question is kept in the project's owner-question list.

- FYM-Q6: quad / joint-loop topology for rigged characters.
- FYM-OQ-1 .. OQ-3: licence reading of the default GPL route-B build, README quote (not blocking).
- FYM-OQ-11, FYM-OQ-12: bench-score hardening and harness defaults (lead decisions stand until answered).
- FYM-OQ-14 (rest): one GUI session following `docs/blender/NODES.md`.
- FYM-OQ-15: topology preference labels.
- FYM-OQ-16: fix mirrored glTF winding in the default loader (on main since `b253d6b5`): decided, kept by the owner 2026-12-26.
- FYM-OQ-17 / OQ-23: make `seam_mode` `"slide"` / `"free"` the default.
- FYM-OQ-18, FYM-OQ-19, FYM-OQ-20: normal-only creases, re-derived normals, `normal_weight` defaults.
- FYM-OQ-21: flow vs greedy quad solver default.
- From hand-backs: keep or drop `guide.align_integer` (FYM-G1q); `--split parts` ever default, limb revolve (FYM-FS6); accept 4 closed parts on the fox (FYM-GM1b).

## 5. Old section references

Code comments and older docs cite `docs/STATUS.md §M1.8`, `§M2.7`, `§M3R1`, `§M4-R2`, ...: those sections now live in
`docs/status/` under the same headings (`grep -l '## M2.7' docs/status/*.md`). Milestone files: `M0`, `M1`
(§M1.1 .. M1.7), `FYM-M1h` (§M1.8), `FYM-G7` (§M1.9), `M2` (§M2.1 .. M2.5), `M2-R1` (§M2.6), `M2-R2` (§M2.7), `M3`,
`M3R1`, `M3B`, `M3B-R1`, `M3R2-note`, `M4`, `M4-R1`, `M4-R2`, `M6`; the old head of this file is
[`RUNLOG-M2-M6`](status/RUNLOG-M2-M6.md) and [`MAIN-2026-12-13`](status/MAIN-2026-12-13.md).
