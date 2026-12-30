<!-- status-fragment: id=FYM-UV2; date=2026-12-14; title=FYM-UV2 UV unwrapper second pass: border re-routing, Linf bound, 4-rotation packing (new defaults of fymesher uv) -->
## FYM-UV2 UV unwrapper second pass (border re-routing, Linf bound, packing; 2026-12-14)

- New defaults of `fymesher uv` / `uv.unwrap` (no other command changes bytes: 12 invocations identical): chart
  borders re-routed by shortest paths between chart corners (Sander et al. 2003), a worst-triangle stretch bound
  `--max-stretch-linf 1.1` (Sander et al. 2001), packing with 4 rotations; UV1 mode is one flag set away and
  byte-identical to UV1.
- Chosen on a DEV half of 28 meshes, checked on the held-out half: v2 vs v1 6 wins / 8 ties / 0 losses (rank tie band
  1.0), 0 flips / 0 overlaps on 28 / 28.
- X1b ranking rule (lower = better): X1b 16 ours 24.12 vs uvunwrap 31.00 (v1 29.88); generated 12 ours 19.83 vs
  uvunwrap 28.42 (v1 26.42). Costs: islands up (median 49 / 112.5 vs uvunwrap 47.5 / 194.5), unwrap 5 to 10x slower
  than uvunwrap (speed target missed).
- Details: docs/design/UV_UNWRAP_v01.md section 5, docs/API.md "FYM-UV2".
