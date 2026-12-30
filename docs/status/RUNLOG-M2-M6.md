<!-- status-fragment: id=RUNLOG-M2-M6; date=2026-12-03; title=Milestone run headlines M2 .. M6 (head of the old STATUS.md) -->
# Milestone run headlines M2 .. M6 (head of the old STATUS.md)

Last run (M6, bench vs the project’s voxel + COLLAPSE lane on 5 game props): 2026-12-03T13:30 to 15:15+01:00 (bench dir `out/m6_v01/`, frozen binary `out/m6_v01/bin/fymesher_m6` from `main` `3439000` with `fymesher-core` unmodified + new `fymesher bench` CLI; table `docs/m6/BENCH_v01.md`; sheets `docs/m6/{barrel,crate,cooler,shotgun,shambler}_bench_v01.jpg`, 96-249 KB). **M6 FAILS the gate line (BEFORE REVIEW): 0/5 props pass all 3 LODs (0/5 on LOD0) against the project’s VC lane (reference `VC_v020` on barrel/crate/cooler, weaker than the props' per-LOD ladder, Q485; `VC_ladder` 0.5%/0.5%/1% on shotgun & shambler), both strict and with +/-0.005 colour noise margin; recommendation on all 4 classes is to keep the project’s VC lane.** §M6.

Previous run (M4 rework-2, the last M4 round): 2026-12-03T11:56 to 13:03+01:00 (gate `out/m4_gate_v05/`, stage A 12:37:22 to 12:47:51 by `date -Is` in `run_a.log`). **M4 closes FAILING the gate line (BEFORE REVIEW): symmetry gate (shambler 0.056 diag asymmetric -> skipped), crossing vertices (shambler neck on L1/L2 with the mirror), loop release at coarse LODs (barrel hoops_sym L2 36.99 mm <= 41.93, IoU ok; hoops_nosym L2 66.18 mm, IoU ok); quad-edge < 10 deg fails on most rows.** §M4-R2.

Previous run (M4): 2026-12-03T07:57 to 09:14+01:00 (gate `out/m4_gate_v01/`, stage A 09:02:49 to 09:11:09 by `date -Is` in
`out/m4_gate_v01/run_a.log`; stage B, the project’s S1 IoU, queued on the heavy lane behind another project's job, see §M4.6).
**M4 guides + Blender strokes (BEFORE REVIEW): add-on gate item PASSES, mirror identity PASSES, loop-exists PASSES on the
barrel and FAILS on the shambler (neck), stroke alignment < 5 deg FAILS on both (also without guides on the shambler).
The barrel's hoops now exist as edge loops on every LOD (the M3 failure), but its Hausdorff gets worse with them.** §M4.

Previous run (M3B rework-1): 2026-12-03T00:21 to 07:10+01:00 (gate `out/m3b_gate_v05/`, 05:33 to 06:48 by `date -Is`).
**M3B rework-1, route B as one general pipeline (BEFORE REVIEW): M2-M4 done, M1 FAILS** - the shape-specific v1 is
replaced by a general QuadWild pipeline (no classifiers / axes / per-shape counts, enforced by a test), but on its own it
is worse than route A on barrel, crate and cooler and its layout fails on shotgun, cult_altar and food_cart; the guard
took route A's LOD on 18 / 18 prop-LODs (reported). §M3B-R1.

Previous run (M3B): 2026-12-02T23:34:20 to 23:44:37+01:00 (`out/m3b_gate_v01.log`): the shape-specific v1, reviewed
FAIL (V-FYMESHER-M3B); its section §M3B below is kept as written.

Previous run (M3): 2026-12-02T16:01 to 18:10+01:00 (final gate chain 17:36:30 to 18:00:37 by `date -Is` in
`out/m3_gate_v03/run2.log`). **M3 quads, route A (BEFORE REVIEW): built and gated; the gate FAILS.** Quad share,
the project’s integrity gate and budgets pass on the barrel and the shotgun; Hausdorff beats the project’s voxel + COLLAPSE lane only on
the shotgun; S1 IoU is below the reference - 0.01 on every prop; the crate (and the cooler's LOD2) cannot reach budget
(handles). §M3. Next: review and a decision on what M3 needs next (§M3.8).


Last run (M2 rework-2): 2026-12-02T14:12 to 15:35+01:00 (gate chain `out/m2r2_v01/run_gate_v03.sh`, 15:06:54 to
15:07:36 by `date -Is` in its log). **M2 rework-2 (BEFORE REVIEW): every revised-gate item (docs/ROADMAP.md, unchanged)
and the V-FYMESHER-M2.2 S1b fidelity floor pass on the barrel's 16 k gate copy: 30 singularities (gate <= 32), body 0,
crease F1 0.816, rim deviation 4.6 mm, bung recall 1.000; the crate solves.** Honest caveat: the singularity total sits
at the edge of a narrow band (§M2.7: 12 of 72 neighbouring settings reach <= 32; median 36). Next: review.

Previous run (M2 rework-1): 2026-12-02T12:50 to 13:51+01:00: the revised gate passed except the barrel's singularity
total (36 > 32) and body (3 > 0); reviewed FAIL (V-FYMESHER-M2.2: F1 0.364 regression, 39.4 mm rim bite, crate crash).

Previous run (M2): 2026-12-02T11:56:20+01:00 to 12:48 (times from `date -Is` in the shell and the chain logs). Milestone:
**M2 cross-field in Rust: built, gate measured (BEFORE REVIEW): Rust/JAX agreement, cube corners and the barrel's solve
time PASS; the barrel's crease alignment passes on the mean and p95, not on the max; the barrel's singularity count
FAILS (2,014 vs <= 16).** M1 (below, from §M1.1) is accepted (V-FYMESHER-M1 PASS). Next: review of M2; the owner / lead
call on the barrel singularity item (§M2.4).
