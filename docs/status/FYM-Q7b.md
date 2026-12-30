<!-- status-fragment: id=FYM-Q7b; date=2026-12-16; title=FYM-Q7b quad on thin walls, finished: sheet-aware LOD fold test, exit-3 fixes, thin-wall hint (route A default changes) -->
## FYM-Q7b quad on thin walls, finished (2026-12-16)

**Default output of `fymesher quad` (route A, greedy) changes on thin, double-walled and shelled working copies.
Single-sheet cells (fandisk, hub 5000 / 20000, rocker-arm) keep their medians; no cell is worse than main by the
3-renumbering rule except where all three renumberings give the same output (see below).**

Builds on FYM-Q7 (oriented projection), merged with FYM-Q6 (LOD step tables) and FYM-D4v.

### What changed

- LOD fold test reads each face's own sheet (`quad::lod::reduce_sheet`): every vertex carries the normal of the
  reference face nearest to it at the start of the reduce; a face folds when its normal opposes the reference sheet
  its summed corner hint faces (within 2 mean edges), or when it opposes one of its corners' sheets (a face spanning
  both walls). Ring and diagonal collapses never merge two vertices on opposite walls. The Q6 step tables are
  unchanged (the test stays local per try).
- `collapse_short_edges` takes a merge only when no non-manifold, inconsistent or boundary edge is added (it compared
  the total defect count: the scan squirrel at 5,000 triangles traded two zero-area faces for a non-manifold edge,
  exit 3), and ends with a pass that moves apart two vertices closer than its tolerance that still share a face
  (refused merge + nudge without direction, or a knot of three: the f32 weld of the output made them a non-manifold
  edge; squirrel 20,000 exit 3 on every renumbering, main included; buddha 50,000).
- One stderr hint line when the working copy is a thin double-walled shell (at least 25 % of its area, median wall
  gap below the quad spacing). Open input: run `fymesher clean` first. Closed input: the budget at about 3 wall gaps
  per quad. No output, report or exit-code change.
- `gm1v_d1` test fixture: the sunk sphere's radius 0.6 -> 1.0 (0.6 was below the quad spacing; FYM-Q7 closes that
  output, the test pinned the open one).

### Measured (main 08529f9a vs FYM-Q7b; median [range] over 3 vertex renumberings, exact f64 PLY, seeds 17/42/7)

| cell (triangles) | SI share main | SI share Q7b | mean_vis main | mean_vis Q7b | exit main | exit Q7b |
|---|---|---|---|---|---|---|
| hub 1500 | 0.092 [0.072..0.097] | 0.015 [0.015..0.030] | 0.00372 | 0.00183 | 0/0/0 | 0/0/0 |
| squirrel 5000 | 0.086 | 0.093 (ranges overlap) | 0.00100 | 0.00101 | 0/0/3 | 0/0/0 |
| squirrel 20000 | 0.025 | 0.025 | 0.00039 | 0.00037 | 3/3/3 | 0/0/0 |
| bunny 1500 / 5000 / 20000 | 0.165 / 0.253 / 0.040 | 0.082 / 0.066 / 0.059 | 0.0146 / 0.0125 / 0.0038 | 0.0083 / 0.0068 / 0.0037 | 0 | 0 |
| bust 2500 / 10000 | 0.193 / 0.092 | 0.088 / 0.042 | 0.0083 / 0.0041 | 0.0060 / 0.0037 | 0 | 0 |
| sweatshirt 2500 / 10000 | 0.498 / 0.224 | 0.277 / 0.023 | 0.0042 / 0.0025 | 0.0022 / 0.0008 | 0 | 0 |
| buddha 10000 | 0.041 | 0.042 | 0.00055 | 0.00056 | 3/3/3 | 0/3/0 |
| buddha 50000 | 0.007 | 0.007 | 0.000144 | 0.000148 | 3/0/timeout | 0/0/0 |

Fandisk, hub 5000 / 20000 and rocker-arm: medians equal to main. Worse by the rule (ranges do not overlap) only
where all three renumberings give one output: squirrel 1500 quad share 0.846 -> 0.840 and mean_vis 0.00188 ->
0.00212, bunny 20000 SI share 0.040 -> 0.059 (the bunny is open; see below). FYM-Q7's "hub 750 quads worse" is not
real (better on every metric); "bunny 10,000 quads SI worse" is real by the rule (0.040 -> 0.058 with FYM-Q7, 0.059
now) and comes from the shelled working copy.

### What stays broken, and what to do

- Open inputs: quad closes them into a thin double shell (bust, bunny, sweatshirt as delivered). Run
  `fymesher clean <in> -o <cleaned.glb>` first, then `fymesher quad <cleaned.glb> --budgets N`. Bust 2,500 / 10,000:
  SI 0.023 / 0.0035 (direct 0.088 / 0.042), 5,000: 0.008; bunny 1,500 / 5,000 / 20,000: SI 0.002 / 0.0006 / 0.000
  (direct 0.082 / 0.066 / 0.059), mean_vis 5-17x lower.
- Walls much thinner than the quad spacing (the sweatshirt: the wall is about 1/6 of the spacing at 2,500 triangles,
  also after `clean`): quads fold through it at any coarser budget, and an LOD reduced from a finer extraction folds
  again (2,500 LOD of `--budgets 11100,2500`: SI 0.26). Only a finer budget helps: `--budgets 11100` SI 0.013,
  `--budgets 20570` SI 0.009 (what the hint prints).
- Buddha 10,000, one renumbering: one non-manifold edge made by the LOD reduce (exit 3; main: all three). Suspected:
  the ring / diagonal guards compare the total defect count (the trade fixed above in `collapse_short_edges`).
