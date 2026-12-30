# attic_v01 (NOT compiled)

The first route-B version (commit 165ed98 / 85ca25a), kept for the record after review V-FYMESHER-M3B found it to be
two shape-class special cases (one global cylinder axis, a box classifier, a fixed per-cap quad count). The general
pipeline that replaced it lives in `src/` (dynmesh, trace, layout, quantize, grid, driver). These files are not part
of the crate (no `mod` line); `tests/no_special_cases.rs` scans `src/` only.
