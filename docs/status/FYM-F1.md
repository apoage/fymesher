<!-- status-fragment: id=FYM-F1; date=2026-12-16; title=FYM-F1 fixes from the third-model review of 2026-12-15: watertight check on every mesh writer, visibility pre-pass fallback, closed stderr, fill pierce guards, uv report, doc corrections, the 50 M measurement stored -->
## FYM-F1: fixes from the independent review of 2026-12-15 (2026-12-16)

Twelve read-only review tasks found no P1. This lane fixes the P2 / P3 findings (API: docs/API.md "FYM-F1
additions").

- **Every mesh writer runs the WATERTIGHT RULE check (LC3).** `visibility --glb / -o` and `field --predecimate`'s
  `work.glb` had no post-condition; both now report `watertight_check`, exit 3 on a closed input with an open written
  mesh, `--allow-open` accepts it. `crates/fymesher-cli/tests/f1_findings.rs` classifies every subcommand of
  `fymesher --help` and runs each mesh writer with a debug hook that reports every output open: a writer without the
  check fails the test.
- **`visibility` does not use an unclean pre-pass result (LA1-2):** repair gave up, or a closed input came out open
  -> the direct path, one stderr note, `prepass.fallback`.
- **A closed stderr keeps the real exit code (LA3-1)** (was 101: `eprintln!` panicked on EPIPE).
- **Hole fill (LA2-1, LA2-2):** a `fill: fair` crease plan whose piecewise fill crosses more kept faces than the
  seal-checked one-piece fill is declined (`crease_declined.pierced`); relaxation swaps that cross more kept faces are
  refused (`relax_pierce_refused`).
- **`uv` report (DG2 section 7):** the counts are those of the written atlas; failed repair rounds go to
  `*_repaired`; zero-area 3D faces are not flips (`degenerate_faces`).
- **Docs:** guide (function-search exit codes, uv guarantee exception, WATERTIGHT rule wording, LOD timing),
  FYM-P5 superseded marker, FS10 Blossom-Quad citation, THIRD_PARTY (package count, two LLVM-exception crates, the
  ToyCar test fixture's origin and CC0 licence).
- **The 50 M measurement now has stored logs:** docs/perf/study/f1_50m_20261216.csv and
  docs/perf/study/f1_50m_20261216/ (see the table below).

### The 50 M / 20 M measurement with stored logs (review LB4)

FYM-P5v's 50 M numbers had no stored log (its temp dir was cleaned). Re-run on main's release CLI `81beeaf`, one
process at a time (`/usr/bin/time -v`, `timeout -s KILL 1800`, `prlimit --as=18000000000`, `RAYON_NUM_THREADS=4`),
input `bigmesh_gen spot_triangulated.obj <N> 0.003 1` (closed, organic). The machine ran other jobs (1-min load 9 to
32 at the start of the runs): wall times are upper bounds, RSS is not affected. Raw `time -v` + JSON per run:
`docs/perf/study/f1_50m_20261216/`; table: `docs/perf/study/f1_50m_20261216.csv`.

| input | command | wall s | max RSS GiB | rc | watertight | pre-pass faces out |
|---|---|---|---|---|---|---|
| 49,565,184 | `voxel --faces 100000 --prepass on` | 489.24 | 4.26 | 0 | true | 12,180,004 |
| 49,565,184 | `decimate --target-faces 100000 --prepass on` | 365.41 | 4.26 | 0 | true | 12,180,004 |
| 49,565,184 | `visibility --dirs 64` (auto) | 625.62 | 4.26 | 0 | (no mesh written) | 12,180,004 |
| 19,699,584 | `voxel --faces 100000`, off -> on | 130.28 -> 85.31 | 3.01 -> 1.70 | 0 / 0 | true / true | 3,788,496 |
| 19,699,584 | `decimate --target-faces 100000`, off -> on | 304.08 -> 77.52 | 3.52 -> 1.70 | 0 / 0 | true / true | 3,788,496 |
| 19,699,584 | `visibility --dirs 64`, off -> auto | 366.52 -> 139.26 | 2.49 -> 1.70 | 0 / 0 | - | 3,788,496 |

The 20 M hidden area share (`score == 0`) is 0.012100 direct and 0.010856 with the pre-pass, the same as FYM-P5v's
0.01210 -> 0.01086. Every run fits the 18 GB address-space cap; the largest RSS is 4.26 GiB (50 M). The 50 M input
here has 49,565,184 faces (`bigmesh_gen` target 50,000,000 gives the split n = 92); FYM-P5v's had 50,648,544 (n = 93;
its target argument is not recorded). The generator binary was the shared-target release build of 2026-12-15 20:12
(its source last changed 2026-12-15 15:37).
