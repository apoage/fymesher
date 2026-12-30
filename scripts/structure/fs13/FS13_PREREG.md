# FYM-FS13 pre-registration (committed BEFORE the first measurement run)

Switch under test: `scripts/structure/run.py --engine terms --regions partial` (default `--regions whole` = today).
Baseline: plain `fymesher decimate --target-faces N` of the same input.
CLI: main's release build `fymesher-0e9a1907` (out/bin/fymesher-current at lane start), copied to $TMPDIR.

## Models
Synthetic one-piece props (built by `scripts/structure/fs13/synth_props.py`, ground truth = the primitive each face
came from, noise 0.3 h along the normal): signpost, lamp_post, table, mug, bottle, blob_with_rod.

Public generated one-piece (6, ~/.cache/fymesher-bench/raw, read-only; inputs > 200k faces are first decimated with
`fymesher decimate --target-faces 200000` and that mesh is the input of BOTH arms):
arena-trellis-bowl, arena-trellis2-bowl, arena-hi3dgen-bowl, arena-hi3dgen-ornate-harp, arena-triposg-fox,
step1x3d-texture-example-000.

Public CAD-like (6): fandisk, rocker-arm, quadwild300-gearbox, quadwild300-hub, quadwild300-impeller,
quadwild300-pinion.

Game props A and B (paths only in the KL1 task file): their clean skin decimated to <= 200k faces.

Budgets: 500, 2000, 8000 triangles (one `--levels 500,2000,8000` run per model).
Rendered check (scripts/rd): fandisk, rocker-arm, arena-trellis-bowl, step1x3d-texture-example-000.

## Pass lines (fixed now)
1. Synthetic: region recall >= 0.8 and precision >= 0.8 over all 6 props (a ground-truth primitive is found when an
   accepted region of the same kind (plane / cylinder / cone / sphere) covers >= 50 % of its faces and >= 50 % of the
   region's faces lie on it); cylinder / cone axis error <= 2 degrees, radius error <= 5 %; 6 / 6 outputs watertight.
2. Owner default rule on the 12 public models x 3 budgets (only cells where both arms give a mesh): wins >= losses on
   `bench-score mean_vis` at equal faces (partial output's face count n; decimate to exactly n), no cell worse than
   factor 1.122 (1 dB), never less watertight. A tie = within 1 % of each other.
   Met -> the hand-back says so and leaves the default flip to the lead. Not met -> the switch stays opt-in.
3. Default path byte-identical: `--regions whole` (default) outputs `cmp`-identical to main on the FS12 test inputs.
4. Time / memory: a 200k-face input finishes or declines within 300 s (`--timeout 300`); peak RSS reported.
5. Game props: is a cylinder region accepted on the post (yes / no), explained share, faces saved, watertight.
