<!-- status-fragment: id=FYM-D10; date=2026-12-15; title=FYM-D10 user guide for what works today (docs/guide/), big meshes first; STATUS / README brought up to the lanes merged 2026-12-14 / 15 -->
## FYM-D10 user guide (2026-12-15)

**What.** `docs/guide/`: a map (`README.md`), `BIG_MESHES.md` (5-50 M triangles: look, clean, reduce, progress and
cancel, limits, with measured / extrapolated time and memory at 2 / 8 / 20 / 17 M scan / 50 M), `EVERYDAY.md`,
`BLENDER.md`, `WHAT_IS_OPT_IN_AND_WHY.md`, `KNOWN_PROBLEMS.md`. Docs only; no product code.

**How it was checked.** Every command in a bash code block of the guide was extracted
(`out/d10/extract_guide_commands.py`, untracked) into `out/d10/run_guide_commands.sh` and run on small public or
synthetic inputs (a 1.1 M-face noisy split of the Stanford bunny, the Khronos water bottle and lantern, a generated
bear, a Kenney fire truck, a 207k noise-free split of fandisk) with the release CLI `out/bin/fymesher-85455b8`. No
binary of main's crates commit `0153f1f` existed (no cargo build in this lane), so the commands touching FYM-H2
(crease-aware `fill: fair`) and FYM-C2 (closed-input retry, decimate coincident-vertex check) ran on a build without
those changes: the command lines are the same, their output may differ.

RESULTS (2026-12-15): 40 commands run, 40 with the expected exit code (37 exit 0; the cancel demo 130; the
two reproductions in KNOWN_PROBLEMS 7 and 11 exit 2 and 101 as stated). Relative links in docs/guide/,
docs/STATUS.md and this file: 79 checked, 0 broken.

Local measurements for the guide (1,736,275-face synthetic bunny split, `fymesher-85455b8`, `/usr/bin/time`,
`prlimit --as=12000000000`, load 17): `info` 2.31 s / 196 MB; `diagnose --mark --json` 3.18 s / 196 MB; `clean`
21.81 s / 331 MB (161 boundary edges left); `clean` `close: outer` 29.30 s / 902 MB (watertight); `decimate` to 100k
of the closed result 13.43 s / 349 MB, with `--prepass on --prepass-faces 500000` 3.92 s / 175 MB; `voxel --faces
50000` 12.28 s / 321 MB. All exit 0.

### Lines replaced in docs/STATUS.md (verbatim, as they stood before this lane)

```text
  [`FYM-WT1`](status/FYM-WT1.md).
  isotropic remesh `fymesher remesh` and `builtin:remesh-budget` ([`FYM-D2`](status/FYM-D2.md)).
  Quad output is deterministic run to run ([`FYM-T43`](status/FYM-T43.md)). Route B (`fymesher-quadwild`, GPL) is
  [`FYM-W1`](status/FYM-W1.md)). Other modules (`decimate.qem_vis`, `decimate.qem_multipart`, remesh, quad, voxel)
  do not carry attributes. `fymesher uv` / module `uv.unwrap`: a UV unwrapper in Rust (charts, LSCM + ARAP, bitmap
  packing), set 0 or a second set (`docs/design/UV_UNWRAP_v01.md`, [`FYM-UV1`](status/FYM-UV1.md)). Python, opt-in:
  `scripts/structure_uv/unwrap.py`. `scripts/structure/README.md`, [`FYM-FSL`](status/FYM-FSL.md).
  (`docs/API.md` sections "FYM-GM1" / "FYM-GM1b", [`FYM-GM1b`](status/FYM-GM1b.md)).
  ([`FYM-M1h`](status/FYM-M1h.md), [`FYM-G7`](status/FYM-G7.md), `docs/perf/`).
| UV unwrap in Rust | no | `fymesher uv`, `uv.unwrap` | FYM-UV1 | no |
| function search | no | `scripts/structure/run.py`; `route.py --families +structure` | FYM-FS1 .. FS7 | partly (FS1bv, 3 of 7 steps) |
| generated-mesh consolidation | no | `recipes/gallery/generated_consolidate.json` | FYM-GM1, FYM-GM1b | no |
- **UV unwrapper.** 0 flipped and 0 overlapping triangles on 16 of 16 comparison meshes and 12 of 12 generated models,
  far fewer islands than `uvunwrap`, but by the pre-registered ranking rule it does not beat `uvunwrap` (rougher chart
  borders, more stretch, 5 .. 10x slower) (FYM-UV1).
  Seal fills are unrefined slivers, so quads after consolidation get worse (FYM-GM1b).
- **Not on main:** the attribute-stack lanes A11 / A12 / A13 (keep-UV on dense seam atlases and many-piece meshes);
  hole fill refine + fair (FYM-H1) and the consolidation quad analysis (FYM-GM2) are queued.
```
