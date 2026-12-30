# PROGRESS: FYMESHER-M4 (resumable; brief ~/game_props/tasks/FYMESHER-M4.md; worktree ~/fymesher-wt/m4 branch m4 from main 21aa5a2)

Route A first (route B parked at game budgets, merge record 21aa5a2). Heavy steps one at a time, 14G memory cap.

## Steps
- [x] 0 M3B nits (STATUS v03->v05, cult_altar diagnosis, libQEx header verbatim) — commit aa1c145
- [x] 1 guided core (quad/guided.rs) + locks in lod.rs + walk keep + unit tests
- [x] 2 CLI quad --guides, guide-check, seams json
- [x] 3 shambler clean (light lane, 65 s, 1.33 GB): out/m4_v01/shambler_clean_light/clean_v01.glb (queued heavy job stopped)
- [x] 4 guides files (barrel_hoops_v02 + nosym, shambler_v01), gate stage A out/m4_gate_v01/run (09:02-09:11)
- [ ] 4b gate stage B (game S1 IoU): queued heavy job, then `python3 -I tools/m4_gate_table_v01.py out/m4_gate_v01/run`
      and fill the IoU row of STATUS §M4.3 (pending at hand-back if the heavy lane is still held)
- [x] 5 Blender add-on + bpy smoke (17/17, out/m4_v01/blender_smoke_v04)
- [x] 6 patent note docs/research/PATENT_TAKAYAMA2013_v01.md (FYM-Q5)
- [x] 7 cargo test (91 / 82) + clippy both sets clean, sheets docs/m4/*_v01.jpg, STATUS §M4, ROADMAP, API.md §3

## Resume notes
- Frozen gate binary: out/m4_gate_v01/bin/fymesher_0920eaf (commit 0920eaf); script copy m4_gate_v01_frozen.sh.
- Dev runs out/m4_v01/dev_barrel_v01..v23, dev_shambler_v01..v04 (all kept).

# REWORK-1 (brief ~/game_props/tasks/FYMESHER-M4-rework-1.md; review fym-review_m4_report.md)
Started 2026-12-03. Red-first test per MUST. Dev runs out/m4r1_v01/dev_*; gate out/m4_gate_v02.
- [x] R1 M1 clip_positive (true plane clip, valence-1 on d=0 edges) + budget (2*half <= budget, half reduced under locks) + S1c closed passed (quad_remesh_work_closed)
- [x] R2 M2 line_exists winding-1 (lifted graph, no strict dt>0) + locked remove_doublets in diagonal_collapse_locked
- [x] R3 M3 (built; L2 target NOT met, see STATUS §M4-R1) sharp-rim guard in diagonal_collapse, lock share cap / hoop coarsening at coarse LODs, gcost cap in the ladder; target barrel hoops L2 <= 41.9 mm
- [x] R4 M4 smooth shambler strokes (shambler_v02.json, tools/smooth_strokes_v01.py) + unjittered tangents in alignment()
- [x] R5 gate line in ROADMAP §M4 (lead decision: cross-field < 5 AND quad-edge < 10 on route A); cross-field alignment measured
- [ ] R6 full gate v02 (stage A light, stage B game IoU heavy), sheets docs/m4/*_v02.jpg, STATUS §M4-R1, cargo test/clippy both sets, Blender smoke

## Rework-1 resume notes
- Frozen gate binary out/m4_gate_v02/bin/fymesher_652d6fc (commit 652d6fc); stage A: out/m4_gate_v02/run_a.sh (light);
  stage B: run_b_barrel.sh (light, cached S1 npz) + run_b_shambler.sh (heavy, 12G cap, S1 prep of the shambler);
  then python3 -I tools/m4_gate_table_v02.py out/m4_gate_v02/run; sheets out/m4_gate_v02/sheets.sh.
- The v01 stage-B heavy job (queued since 09:11 behind T239, never started) was stopped
  2026-12-03 10:4x: superseded by gate v02 (shambler v01 IoU therefore not measured).
- Dev runs out/m4r1_v01/dev_01..09 (+var03/06/07 variants), all kept; summary: python3 -I tools/m4r1_summary_v01.py <dir>.
- [x] R6b shambler S1 IoU (done 11:52) of gate v03: heavy job (12G) still queued behind
      T239_polish_v04 (31G) at hand-back 2026-12-03 11:17; it runs out/m4_gate_v03/run_b_shambler.sh by itself; then
      `python3 -I tools/m4_gate_table_v02.py out/m4_gate_v03/run` and fill the "pending" IoU cells of STATUS §M4-R1.2.

# REWORK-2 (brief ~/game_props/tasks/FYMESHER-M4-rework-2.md; the LAST M4 round) started 2026-12-03
Red-first test per item. Dev runs out/m4r2_v01/dev_* (light); gate out/m4_gate_v04; sheets docs/m4/*_v04.jpg.
- [x] Q3a (out/m4r2_v01/asym_v01: shambler HIGH 64.0 mm = 0.056 diag, p99 20 mm; barrel z 2.9 mm = 0.0021) measure mirror asymmetry (cleaned HIGH vs its mirror) of barrel + shambler (the hypothesis test)
- [x] Q3b symmetry gate (SYM_MAX_ASYM_REL 0.01; test red with the gate off: x extent -0.901): applied only when guides ask AND mirror Hausdorff <= GuideParams tolerance; else warn + skip (report)
- [x] Q2 crossing vertices (exact line x mirror seam) inserted before the seam imprint; both paths pass through them (dev_02dbg..08dbg; fix of a line lying in the plane after the Blender smoke failed 16/17, commit 2e1c8fa)
- [x] Q1 loop LOD priority in guides.json (loops[].keep_at_lod, priority) + automatic release when locks starve the LOD (dev_10/11: barrel v02 auto / v03 keep_at_lod 1 / v04 swap / v05 = gate file)
- [x] gate v05 (v04 stopped; shambler IoU 12:55-13:03 heavy) (stage A light, stage B heavy with a realistic memory cap), table, sheets v04, STATUS §M4-R2, ROADMAP, cargo test/clippy x2, Blender smoke

## Rework-2 resume notes
- Gate v04 (out/m4_gate_v04, binary e6617ea) was STOPPED at 12:36 during stage A: its binary had the in-plane crossing bug
  (Blender smoke 16/17). The gate is out/m4_gate_v05 (binary 2e1c8fa): run_a.sh (light), run_b_barrel.sh (light),
  run_b_shambler.sh (heavy, 12G cap, the shambler S1 cache of gate v03 via SCORE_CACHE_DIRS); table
  `python3 -I tools/m4_gate_table_v03.py out/m4_gate_v05/run`; sheets out/m4_gate_v05/sheets.sh -> docs/m4/*_v04.jpg.
- Tests at 2e1c8fa: cargo test 105/105 (+1 ignored) default, 96/96 no-default; clippy clean both; pytest 5/5; Blender smoke
  17/17 (out/m4r2_v01/blender_smoke_v02).

# FYMESHER-M6 (bench vs the project’s voxel lane on 5 game props; brief ~/game_props/tasks/FYMESHER-M6.md; worktree ~/fymesher-wt/m6 branch m6 from main 3439000)
Started 2026-12-03. Resumable bench run under `out/m6_v01/`. Outputs: `docs/m6/BENCH_v01.md` + `docs/m6/*_v01.jpg` (<= 300 KB).
M5 VLM painter is NOT built: guided arm runs on `oil_barrel` (`barrel_hoops_v05.json`) and `shambler` (`shambler_v02.json`) and is skipped on crate/cooler/shotgun.
LATO.2: checked not installed -> skipped.
Blind judging was skipped because the judges were unavailable (remote access restricted weekdays 08:00-19:00, tunnels down). If both judges are used, they must come from different model families.

## M6 Steps
- [x] 1 Build `fymesher` release binary (from `3439000` with `route-b`), frozen at `out/m6_v01/bin/fymesher_m6`; probed `fymesher remesh --mode tri` at game budgets (confirmed 3.5x-457.7x over-budget stall due to M2 multiscale voting default)
- [x] 2 Implemented `fymesher bench <bench.json>` CLI (`crates/fymesher-cli/src/bench.rs`, `examples/bench/m6_game_props_5props_v01.json`) + M6 game eval/table/sheet scripts (`tools/m6_{game_props_eval,table,sheets}_v01.py`) calling the project’s read-only tools in place
- [x] 3 Ran fymesher geometry arms on all 5 props (`tri_iso`, `tri_qem`, `quad_a`, `quad_guides` on barrel/shambler, `route_b_lod0` info) + `fymesher dist`, game `prim.py gate`, `guide-check` in light lane (full cleaned 9.08M crate peaked at 3.0 GB)
- [x] 4 Ran the project’s sharp scorer (`score_fix_v01/score_v01/scripts_v01/score_sharp_v01.py`) on all 5 props (all fymesher arms + game `VC_v020` & `VC_ladder` refs)
- [x] 5 Baked all 84/84 items via the project’s bake line (`xatlas_uv_v03.py` -> `bl_sharp_remesh.py --mode bake` 2048/1024/512; 12 duplicate-face items deduplicated and re-baked into `bake_out_v02/` + `measure_v02/`) and measured colour MAD via the project’s `bl_render_atlas.py` (parity vs game prebaked `VC_L0..2.glb` <= 0.0007 across all 15 prop-LODs)
- [x] 6 Rendered sheets `docs/m6/{barrel,crate,cooler,shotgun,shambler}_bench_v01.jpg` (96-249 KB, visually verified), wrote `docs/m6/BENCH_v01.md` (BEFORE REVIEW, verdict FAIL 0/5), updated `docs/STATUS.md`, `docs/ROADMAP.md`, `docs/API.md`, verified full test + clippy + pytest suite (`107/107` default, `98/98` no-default, clippy clean x2, pytest `5/5`)
