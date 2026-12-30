<!-- status-fragment: id=FYM-D11; date=2026-12-16; title=FYM-D11 user guide catches up with main of 2026-12-16 (50 M table, diagnose plan, pre-pass on six commands, fast Blender bridge, four uv switches, where the bits go) -->
## FYM-D11 user guide catches up (2026-12-16)

**What.** `docs/guide/` brought to `main` at `d6d669ce`: `BIG_MESHES.md` (decimate speed at 2 / 8 / 20 M and the tie order,
the pre-pass on all six commands with its per-command default and reason, a measured 50 M table, `diagnose` body / plan /
layers / mark cap), `BLENDER.md` (the fast bridge, the big-mesh controls that are on `main`), `EVERYDAY.md` (four opt-in
`uv` switches with island counts, quad budget order, the router's `--consolidate`), a new `WHERE_THE_BITS_GO.md`, and
`WHAT_IS_OPT_IN_AND_WHY.md` / `KNOWN_PROBLEMS.md` / `README.md` updated. Docs only; no product code, no cargo.

**How it was checked.** `out/d11/extract_guide_commands.py` (copy of the FYM-D10 one) makes `out/d11/run_guide_commands.sh`
from the bash blocks of the guide; run with `out/bin/fymesher-770254b`. Main's crates commit is `d6d669ce` (FYM-UV4:
`fymesher uv` switches); no binary of it exists, so the four `uv` switch commands are marked "not run by the guide check:
needs build d6d669ce" and were run by hand with the lane's own build `out/unwrap_v05/fymesher-uv4-4c8d153`. Everything
else is the same code in both builds.

RESULTS (2026-12-16): 49 commands run, 49 with the expected exit code (the cancel demo 130; the reproductions in
KNOWN_PROBLEMS: firetruck `uv` 2, the gallery quad recipe on a noise-free fandisk 101). Reproduced by hand (not in the
script): lamp `diagnose` plan vs `clean` (26 parts -> 4), `uv --quad-loops` on the Cesium milk truck (2 overlapping,
exit 0, with the lane build; the same with the merged-branch build), function search on the lantern with the default
engine (right; the `spike` engine needs a venv with `manifold3d`, not run).

Local measurements (1,111,216-face synthetic bunny split, `fymesher-770254b`, `/usr/bin/time`, load 8-13): `info`
1.68 s / 141 MB; `diagnose --mark` 4.19 s / 155 MB; `clean` 16.64 s / 233 MB (66 boundary edges left); `clean`
`close: outer` 24.79 s / 570 MB (watertight); `decimate` to 100k of the closed result 7.26 s / 204 MB, with `--prepass on
--prepass-faces 500000` 5.29 s / 132 MB; `voxel --faces 50000` 13.47 s / 243 MB; noise-free 1.86 M-face fandisk split to
100k 10.82 s / 336 MB. All exit 0.

**Doc sentences applied** (each checked against the code or the binary first): FYM-B6 2 (STATUS, README), FYM-DG2 2,
FYM-D3 / D3v 2, FYM-UV4 / UV4m 2, FYM-P5 / P5v 1. **Dropped because the lane is not on `main` at the last merge** (main
`d6d669ce`): FYM-F1 2, FYM-RD1 3 (the guide page `WHERE_THE_BITS_GO.md` is written from its measurements; its research note
lands with the lane), FYM-R6 2, FYM-R7 2, FYM-FS12 2, FYM-Q5 3 (the bug it fixes is a known problem in the guide);
FYM-V3 had none. `refresh_facts.py` was not run (it needs cargo): the generated README blocks are stale by the tests and
flags of B6, UV4, DG2 and D3.

### Lines replaced in docs/STATUS.md (verbatim, as they stood before this lane)

```text
big meshes (5-50 M triangles) first, with measured times and memory ([`FYM-D10`](status/FYM-D10.md)).
  ([`FYM-DG1`](status/FYM-DG1.md)).
  `decimate --prepass on|auto`: a grid-clustering first stage (Lindstrom 2000) for 10-30 M face inputs, 20 M faces to
  100k in about 70 s at 1.7 GB instead of 270 s at 3.6 GB; default off because of a doubled error on hard-surface
  edges and one exit-3 case ([`FYM-P3`](status/FYM-P3.md)). `decimate` keeps a watertight input with coincident
  vertices watertight ([`FYM-C2`](status/FYM-C2.md)).
  ([`FYM-B3`](status/FYM-B3.md), [`FYM-B4`](status/FYM-B4.md); headless-verified, no GUI session yet).
  generated 19.83 vs 28.42) with about 3x the islands of FYM-UV1, and stays 5 .. 10x slower. It can report 1 flipped
  zero-area triangle (Khronos lantern) and its guarantee fails at raw scale on one public model (exit 2)
  (`docs/guide/KNOWN_PROBLEMS.md` 7-8).
- **Not on main (2026-12-15):** the pre-pass on every command (FYM-P5 / P5v), the decimate tie fix for flat dense
  meshes (FYM-D3 / D3v), diagnose verdict plan (FYM-DG2), the Blender big-mesh panel and the router's
  generated-mesh arm (FYM-B5, FYM-R5, FYM-I15), UV lanes FYM-UV3 / UV4, the head template (FYM-FS9), clean speed
  (FYM-C3).
```
