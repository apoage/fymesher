<!-- status-fragment: id=FYM-V1; date=2026-12-05; title=V1 visibility (2026-12-05, FYM-V1 + hardening FYM-V1b, merged in `3e4d4d9` / `4862e58`) -->
## V1 visibility (2026-12-05, FYM-V1 + hardening FYM-V1b, merged in `3e4d4d9` / `4862e58`)

`fymesher visibility` (core: `fymesher_core::visibility`; Python: `fymesher.face_visibility`) turns the visibility that
`clean` computes once and throws away into a product: a per-face score in 0..1 (outer / inner side scores too), a
hidden-share report (never seen / score < 0.05 / < 0.25 by count and area, inner-only skin, per welded component) and
`--scores` JSON / `--glb` (COLOR_0 ramp + `_VISIBILITY` attribute) / `-o` outputs. Definitions: `docs/API.md` section 2.

Measured (`docs/perf/visibility_devbox_20261205.csv`, dev box, 64 directions, full sphere):

| mesh | faces | never seen (count / area) | area score < 0.25 | inner-only area | components (never seen) | visibility wall / peak | clean wall / peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| quickstart icosphere | 1,280 | 0 / 0 | 0 | 0 | 1 (0) | 0.01 s / 8 MB | 0.01 s / 8 MB |
| cylinder (make_cylinder.py) | 2,400 | 0 / 0 | 0 | 0 | 1 (0) | 0.01 s / 8 MB | 0.01 s / 8 MB |
| crate M1 remesh (local out/, 73 k) | 73,325 | 0.379 / 0.064 | 0.151 | 0.0008 | 4 (3) | 0.36 s / 18 MB | 14.4 s / 37 MB |
| double-shell icosphere, 6 subdiv | 163,840 | 0.500 / 0.4848 | 0.4848 | 0 | 2 (1) | 1.2 s / 32 MB | 1.6 s / 42 MB |
| double-shell icosphere, 8 subdiv | 2,621,440 | 0.500 / 0.4848 | 0.4848 | 0 | 2 (1) | 28.6 s / 380 MB | 55.6 s / 541 MB |

The double shells hide exactly their inner copy (area share 0.97^2 / (1 + 0.97^2) = 0.4848; generator
`scripts/perf/double_shell_ico.py`); the first measurement found 1 and 35 inner faces "seen" through cracks between
outer triangles sharing an edge (f32 ray test), fixed in V1 by a 1e-5 barycentric slack. 2.6 M triangles stay within
`clean`'s budget: 0.70 x its peak RSS, about half its wall time.

V1b hardening (FYM-V1b, review REV-FYM-V1 SHOULD 1-6): the ray test runs on the mesh recentred on its bounding-box centre
(the double shell at +1000 / +1e6 scored 0.4814 / 0.0319 before, 0.4848 now); the default eps is 1e-4 x the bbox
diagonal (x0.001 scored 0.0 before); the crack guard is a world-space slack of 1e-9 x the diagonal decided in f64 near
the edges (the barycentric band grew with the triangle: 10 mm beside a triangle 1000 tall; now equal to an exact f64
brute force at heights 1, 100 and 1000); the core rejects non-finite vertices (Python raises ValueError); `--dirs` and
`--views` are capped at 4096; outputs that are hard links of the input are refused. Re-run of the table above with V1b
(dev box, sequential): ico, cyl, both double shells identical in every hidden-share column, peaks within 1%, 2.6 M
visibility stage 28.5 s vs 26.9 s for V1 back to back (indicative, loaded host); crate: 27,777 never-seen faces instead
of 27,733, all from the eps default (1.73e-4 instead of 2e-4: with `--eps 2e-4` 27,733 again; at equal eps 1 face of
73,325 differs, by one view). `clean` keeps the exact test and its outputs are byte-identical.

What it is not: it does not remesh, clean or delete anything; nothing uses the scores yet (decimate / remesh / clean are
unchanged; visibility-weighted QEM, automatic density and the structure spike FYM-S1 are later lanes). The ground plane
only zeroes faces within 0.01 of it; it does not block rays. MCP tool: `visibility` (FYM-T16u).
