<!-- status-fragment: id=FYM-G7; date=2026-12-12; title=M1.9 Memory finish: peak RSS per input triangle, 2.6 M to 31 M (FYM-G7, 2026-12-12) -->
## M1.9 Memory finish: peak RSS per input triangle, 2.6 M to 31 M (FYM-G7, 2026-12-12)

Goal G7. Release CLI before (main `21ecde4`, which has the M1a/b/d/e/f stack) and after (`80c2f00`: M1c merged + `clean` BVH
take-over + `clean_owned`), synthetic meshes from `scripts/memory/gen_mesh.py` (2.6 M = `ico 8 --inner 0.97`, 10.5 M =
`ico 9 --inner 0.97`, 21 M = `ico 10`, 31 M = `box 1600 --noise 0.0005 --seed 7`), dev machine (8 cores / 16 threads,
53 GB), each command alone, `/usr/bin/time -v`-style peak RSS (`scripts/memory/measure.sh`), one run each, rayon default threads.
`decimate` = `--target-faces` 1 % of the input; `features` = `--mode voting`; `visibility` = report only. GB = kB / 1e6;
B/tri = kB x 1024 / input triangles.

| command | 2.6 M before | 2.6 M after | 10.5 M before | 10.5 M after | 21 M before | 21 M after | 31 M before | 31 M after |
|---|---|---|---|---|---|---|---|---|
| info | 0.35 GB, 137 | 0.35 GB, 137 | 1.19 GB, 116 | 1.19 GB, 116 | 2.32 GB, 113 | 2.32 GB, 113 | 2.81 GB, 94 | 2.81 GB, 94 |
| clean | 0.55 GB, 217 | 0.43 GB, 169 | 2.19 GB, 213 | 1.57 GB, 153 | 4.38 GB, 214 | 3.33 GB, 163 | 6.16 GB, 205 | 4.63 GB, 154 |
| features (voting) | 0.34 GB, 132 | 0.33 GB, 131 | 1.34 GB, 131 | 1.34 GB, 131 | 2.63 GB, 128 | 2.63 GB, 128 | 4.15 GB, 138 | 4.15 GB, 138 |
| decimate 1 % | 0.58 GB, 225 | 0.58 GB, 225 | 2.06 GB, 201 | 2.06 GB, 201 | 4.04 GB, 197 | 4.04 GB, 197 | 5.87 GB, 196 | 5.87 GB, 196 |
| visibility | 0.39 GB, 153 | 0.36 GB, 140 | 1.54 GB, 150 | 1.42 GB, 138 | 3.07 GB, 150 | 2.82 GB, 138 | 4.25 GB, 142 | 3.89 GB, 130 |

(each cell: peak RSS, bytes per input triangle; `info`, `features`, `decimate` read the same input file, not a cleaned one.)
Steps (one commit each, outputs byte-identical: `clean.glb` and `decimate` output `cmp` equal at all four sizes, JSON / stdout equal
after `scripts/memory/norm_json.py`, 1-thread vs default-thread `clean` output equal at 2.6 M):
- M1c (`bvh.rs`): the BVH keeps its triangles in id order (no leaf-order copy), exact node count, `tris()` / `into_parts()`.
  Three slot-order reads that the old M1c branch did not cover (`closest_oriented`, `closest_segment_aligned`, the leaf walk of the
  ray query) now go through `ids[slot]`; they were red in the visibility CLI tests before the fix.
- `clean_pass` moves the pass's positions and triangles into the BVH instead of copying them (`Bvh::from_parts(take, take)`),
  reads them back through `positions()` / `tris()`, and takes them back with `into_parts()` after the seal; `clean_owned` (used by
  `fymesher clean`) drops the raw input right after the weld. `clean`: 214 -> 163 B/tri at 21 M (-24 %), 205 -> 154 at 31 M (-25 %).
  `visibility` also drops 8-9 % because its BVH no longer reorders the triangle copy. `Bvh::heap_bytes` counts lengths (the
  `scene built ... bvh N MB` log line is pinned by the legacy golden).
- Not changed (largest remaining): `decimate` (about 196 B/tri, heap + edge/quadric tables) and `clean` (about 155-165 B/tri).
  Later readings (the figures above stay as measured 2026-12-12):
  - 2026-12-26, main `18087c58`, FYM-INT314 (4 threads; peaks in MiB = kB / 1024): `clean` 3895 / 5603 MiB = 195 / 191 B/tri on
    the 21 M ico and the 30.72 M box; `decimate` 1 % 2958 / 4365 MiB = 148 / 149 B/tri (the hand-back's text says 145 for the
    box; its own table's 4365 MiB over 30,720,000 triangles gives 149).
  - 2026-12-26, FYM-FIX318 (on `18087c58` plus its fixes), 30.72 M box only: `clean` closed 5605 -> 4747 MiB (191 -> 162 B/tri),
    open 4893 -> 4747 MiB (167 -> 162). The closed input no longer keeps the retry snapshot in memory (24 B/tri: positions,
    triangles and per-corner tables, now written to a scratch file). Three smaller savings landed with it: the BVH's
    per-triangle boxes are dropped before the ray copy is built (24 B/tri of the build), no visibility memo is kept by the
    last pass, and one result buffer instead of two (these last two: 146 MiB together on the open box). The hand-back
    expected about 155 B/tri; the gap was not investigated.
  - FYM-FIX318c, landed 2026-12-27 as `fb348908`: `clean` on the same box 4748 MiB.

Largest input each command handles, extrapolated linearly from the 31 M row (no run went above 31 M): within 32 GB, `info` about
340 M triangles, `clean` about 207 M, `features` about 231 M, `decimate` about 163 M, `visibility` about 247 M; within 48 GB
`info` 512 M, `clean` 311 M, `features` 347 M, `decimate` 245 M, `visibility` 370 M. These are linear extrapolations of synthetic single / double shells, not measurements; a real HIGH with open
boundaries, UV seams and attributes peaks higher (5.7 GB at 19.2 M for the cooler in §M1.1).
The `clean` and `decimate` figures in this paragraph rest on the 2026-12-12 bytes per triangle (later readings above), and the
cooler's 5.7 GB on the 2026-12-02 run (on 2026-12-26 FYM-INT314 read 2758 MiB for the cooler's `clean`, main `18087c58`).
The `features` figure is a memory extrapolation and says nothing about run time: on 2026-12-26 (main `18087c58`, FYM-INT314)
voting `features` did not finish within 1700 s on the 30.72 M noisy box (FYM-G7h had recorded 173 / 193 s, as quoted by
FYM-INT314 §4). That stopped being true the same day with FYM-FIX315b (landed as `03ca4e99`): 4:14 on the raw box and 4:03 on
the cleaned one at 4 threads on a shared machine, peak 4043 / 4044 MiB. Time still grows super-linearly on this noisy box:
from 7.68 M to 30.72 M faces, 4x the faces takes about 27x the time.
The ignored test `clean_bytes_per_triangle_bound` (`crates/fymesher-cli/tests/legacy_golden.rs`) fails when `clean` on the 2.6 M
double shell exceeds 190 B/tri (measured 168.5; 216 before).

Re-measured on the merged state (FYM-G7h, 2026-12-13): release CLI of `main` `872e578` (before) vs the merge of the G7 / G7v
branch onto it (after), same generator commands, dev machine, each run alone in a heavy lease under `/usr/bin/time -v`,
RAYON_NUM_THREADS=4 (worker unit cap; G7 used the default thread count), one run each, all exit 0:

| command | 10.5 M before | 10.5 M after | 31 M before | 31 M after |
|---|---|---|---|---|
| info | 1.19 GB, 116 | 1.19 GB, 116 | 2.81 GB, 94 | 2.81 GB, 94 |
| clean | 2.19 GB, 213 | 1.57 GB, 153 (-28 %) | 6.16 GB, 205 | 4.60 GB, 153 (-25 %) |
| features (voting) | 1.34 GB, 131 | 1.34 GB, 131 | 4.15 GB, 138 | 4.15 GB, 138 |
| decimate 1 % | 2.06 GB, 201 | 2.06 GB, 201 | 5.87 GB, 196 | 5.87 GB, 196 |
| visibility | 1.54 GB, 150 | 1.42 GB, 138 (-8 %) | 4.25 GB, 142 | 3.89 GB, 130 (-8.5 %) |

Every cell is within 1 % of the G7 table above. Clean report / visibility scores / feature dumps equal before vs after at both
sizes (`norm_json.py`); the ignored `clean_bytes_per_triangle_bound` passes with the merged CLI and fails with `872e578`
(217.1 B/tri > 190). Logs: `review FYM-G7h-memory-land-and-measure`.
