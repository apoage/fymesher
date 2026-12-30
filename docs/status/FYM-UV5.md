<!-- status-fragment: id=FYM-UV5; date=2026-12-16; title=FYM-UV5 UV unwrapper: the guarantee is exact and always reached (fire-truck class fixed) -->
## FYM-UV5 UV unwrapper: the guarantee is exact and always reached (2026-12-16)

- `fymesher uv` on the Kenney fire truck `.glb` exited 2 ("4 flipped, 8 overlapping") at its raw scale; it now
  succeeds at every scale and position tested, with 0 flipped / 0 overlapping by the exact checker of FYM-UV4.
- Cause: not an absolute tolerance (2^k scales give identical results) but slivers and zero-area triangles whose
  near-zero UV area flips in the f32 snap, and a repair that re-packs the whole atlas and so chases new flips; the
  `.glb` vs `.obj` difference is the OBJ loader's vertex renumbering.
- Fix: the final check is exact on the written grid (no 1e-12 / 1e-9 slack), and a bounded fallback takes offending
  faces out as single triangles laid out on the U axis, whose written area provably stays >= 0.
- 60 public models x 5 arms (default, `--quad-loops`, `--developable`, `--upright`, `--stack-symmetric`): every
  arm 60 / 60 except stacking 57 / 60 (copies symmetric to the stacker's 1e-5 but not the checker's 1e-6); before:
  58, 57, 60, 60, 54. Default output: 56 / 60 byte-identical; held-out W/T/L 0 / 12 / 0 on the pre-registered 24.
- The milk truck's "2 overlapping" with `--quad-loops` was a stale count of repair round 1 (written atlas 0 / 0).
- Details: docs/design/UV_UNWRAP_UV5.md, docs/API.md "FYM-UV5".
