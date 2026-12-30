<!-- status-fragment: id=FYM-M1h; date=2026-12-04; title=M1.8 M1 memory: peak RSS before/after the M1 memory stack (FYM-M1h, 2026-12-04; large run FYM-M1L, 2026-12-04) -->
## M1.8 M1 memory: peak RSS before/after the M1 memory stack (FYM-M1h, 2026-12-04; large run FYM-M1L, 2026-12-04)

Goal G7: peak RSS before/after on big meshes, honestly measured. Stack on `main` `a2a261c`: M1b `fb8f167` (clean base
EdgeTable + on-demand normals), M1e `e7d4721` (decimate heap entries 48 -> 24 B), M1a `483c99e` (EdgeTable counting sort),
M1d `562d182` (features on the CSR edge table), M1f `a2a261c` (sort-based weld, counting-sort `TriMesh::edges`). M1c (BVH
no-copy) stays parked, not in the stack. Outputs of every stage are identical X0 vs Xn (accept.sh `identical`): meshes
(`.glb`/`.obj`) byte for byte; JSON (clean report, feature dumps) and stdout after `norm_json.py`, which drops timings,
RSS and paths and rounds `feature_length` to 12 significant digits.

- X0 = release CLI of `82e0955` (`fb8f167^`, tree before the stack, `git archive` into scratch).
- Xn = release CLI of `466da03` (`main` on 2026-12-04, both tables below; `git diff --stat a2a261c 466da03` touches only
  the CLI (`crates/fymesher-cli/src/main.rs`: help text, negative `--weld` parsing, a quad-mode `-o` file check) and
  `crates/fymesher-cli/tests/cli.rs`; none is on a measured stage's path, so it is the stack tip `a2a261c` plus those
  CLI changes).
- Every stage after `clean` (info, features dihedral / voting, `decimate --target-faces 20000`, `remesh --target-faces 3200`
  tri) reads the X0 arm's clean output in both arms, so a clean difference cannot hide a downstream one.
- Threads: rayon default (`available_parallelism`), not pinned; peaks can move with the core count. The large run's
  machine has 64 cores but is shared (the run's hand-back notes a 32-core slice), so its exact thread count is not recorded.

### Mid size (dev machine, 8 cores / 16 threads, 54 GB RAM; `docs/perf/m1_mid_devbox_20261204.csv`)

Seeded box (2,155,610 tris, ~2.2 M) and ico (2,618,894 tris, ~2.6 M), `/usr/bin/time -v` peak RSS, single run each (not a
gate). These are the `clean` inputs; the downstream stages run on the clean OUTPUT, 1,080,000 / 1,310,716 faces, not on the
2.2 / 2.6 M input. Run-to-run noise: box `info` X0 varies about +-7 % (a review's 5 repeats: X0 244-253 MB, Xn 131-132 MB,
ratio 0.52-0.54; the committed run below gave 0.559). MB = kB / 1024 truncated (as the harness prints it); ratio from
the kB values. The first mid run (FYM-M1h, Xn = `a2a261c`, not committed as a CSV) gave ratios within 0.03 of these
(largest gap box `info`, 0.529); the other stages agreed within 0.015.

| stage | box X0 MB | box Xn MB | box ratio | ico X0 MB | ico Xn MB | ico ratio |
|---|---|---|---|---|---|---|
| clean | 735 | 445 | 0.606 | 875 | 545 | 0.623 |
| info | 236 | 132 | 0.559 | 305 | 178 | 0.584 |
| features dihedral | 171 | 101 | 0.596 | 257 | 121 | 0.472 |
| features voting | 220 | 139 | 0.631 | 261 | 166 | 0.634 |
| decimate | 329 | 237 | 0.721 | 388 | 284 | 0.732 |
| remesh (tri) | 365 | 226 | 0.621 | 425 | 269 | 0.634 |

Reproduce (~5 min; `orch-res` is an optional local lease wrapper, the plain command works without it):
`orch-res run heavy -- scripts/memory/accept.sh <X0 bin> <Xn bin> $TMPDIR/acc_mid mid` (exit 0, all 12 outputs per mesh
identical; harness and sizes: `scripts/memory/README.md`).

### Large size (offload machine, 64 cores, 503 GB RAM, shared; `docs/perf/m1_large_server_20261204.csv`, identity in `docs/perf/m1_large_server_20261204_identity.csv`)

Two synthetic single-shell meshes from `scripts/memory/gen_mesh.py`: ico10 = `ico 10 --seed 1`, 20,971,520 tris
(10,485,762 vertices); box_31 = `box 1600 --noise 0.0005 --seed 7`, 30,720,000 tris (15,360,002 vertices). Neither has an
inner shell or holes, so `clean` keeps every face (stderr: "kept 20971520 of 20971520", "kept 30720000 of 30720000", 1
component, 0 boundary edges, 0 fills): the downstream stages ran on clean outputs of 20,971,520 and 30,720,000 faces.
24 of 24 runs exit 0; `identity.csv` has 34 checks (the 6 output files per mesh, re-checked after every
later stage), all `same`, 0 differ. `/usr/bin/time -v` peak RSS, one run each, stages one after another; MB = kB / 1024 rounded,
ratio = Xn / X0 from the kB values. Wall m:ss from the same `time -v` runs, indicative only (shared machine).

| mesh | stage | X0 MB | Xn MB | ratio | X0 wall | Xn wall |
|---|---|---|---|---|---|---|
| ico10 | clean | 6949 | 4298 | 0.618 | 4:21.62 | 4:12.43 |
| ico10 | info | 3972 | 2267 | 0.571 | 1:12.80 | 0:38.91 |
| ico10 | features dihedral | 4037 | 1845 | 0.457 | 1:01.12 | 0:09.06 |
| ico10 | features voting | 4007 | 2556 | 0.638 | 0:43.49 | 0:19.23 |
| ico10 | decimate | 5665 | 3944 | 0.696 | 4:07.94 | 3:18.80 |
| ico10 | remesh (tri) | 5696 | 3945 | 0.693 | 5:29.92 | 4:41.33 |
| box_31 | clean | 9881 | 6014 | 0.609 | 3:43.55 | 2:58.56 |
| box_31 | info | 4677 | 2745 | 0.587 | 1:47.84 | 0:42.89 |
| box_31 | features dihedral | 5181 | 2701 | 0.521 | 1:40.78 | 0:16.43 |
| box_31 | features voting | 5211 | 4041 | 0.775 | 3:53.32 | 3:03.10 |
| box_31 | decimate | 7283 | 5731 | 0.787 | 7:45.60 | 6:21.30 |
| box_31 | remesh (tri) | 7381 | 5732 | 0.777 | 8:40.40 | 7:10.76 |

Reproduce: generate the two meshes with the `gen_mesh.py` arguments above, then run each stage of `accept.sh` (same
commands) through `scripts/memory/measure.sh` for both binaries, one after another; needs ~10 GB free RAM for the X0 clean
and ~80 min of stage time on that machine (sum of the wall column). The one-off wrapper that sequenced this run is not committed (`accept.sh` sizes stop at `big`, 8.6-10.5 M).

Not measured: a real 19-31 M prop (the cooler 19.2 M or the crate 31.6 M HIGH) after the stack. The synthetic meshes are
clean single shells, so the visibility drop, repairs and seal of `clean` do almost no work on them; a double-shell HIGH
can peak differently. No repeats at large size. Cross-check: ico10 X0 clean here 7,115,852 kB; the FYM-T12 audit measured a
pre-stack clean of the same ico10 size on the dev machine at 6,517,956 kB (different machine and build, ~8 % lower).

Other large-input peaks in this document (19-31 M tris), all from pre-stack builds and none an X0 vs Xn comparison: §M1.1
cooler (19,196,116 tris) clean 286 s / 5,574 MB (`time -v`: 4:46, 5.71 GB), repeated in §M1.2 as "cooler 19.2 M clean
5.6 GB"; §M1.4 crate 31.6 M HIGH clean 1,366 s / 9.0 GB; §M1.5 cooler clean after the see-through guard + parallel seal
320 s / 5,612 MB; the FYM-T12 ico10 number above. Every other peak-RSS figure in this document is for an input below
19 M tris (raw or cleaned props of at most ~9 M tris, synthetic meshes up to 2.6 M) or for the project’s own bake / atlas tools
(§M6.3).

Against the target: the T12 bound for clean was 0.80; it was relaxed to 0.88 for M1b alone (measured 0.84 / 0.855 at mid).
The full stack gives clean 0.606 / 0.623 at mid size and 0.618 / 0.609 at 21 / 31 M, i.e. inside 0.80. At mid size every
other stage is below 0.75 (weakest decimate, 0.72-0.73). At 21-31 M the ratios are 0.46-0.79: ico10 stays below 0.70, but
box_31 features voting, decimate and remesh are 0.78-0.79. Highest Xn peak: box_31 clean, 6,014 MB at 30.7 M tris.
