<!-- status-fragment: id=FYM-C2; date=2026-12-15; title=FYM-C2 clean is deterministic and keeps closed inputs closed -->
## FYM-C2 `clean` is deterministic and keeps closed inputs closed (2026-12-15)

Determinism: no defect. The "different pass-0 repair counts" of the 17.4 M-face reference were the k3 counts of
passes 0 / 2 / 3 of one run (identical in all 5 recorded runs); `clean` writes the same bytes and report counts at 1,
4 and 16 threads (stanford-happy-buddha 1.09 M; synthetic organic 1.9 M; 2 runs each).

Closed inputs: `clean` opened closed inputs (stanford-dragon: 84 boundary edges from its .ply; P3's synthetic organic
2 M: 1,545; exit 3) because faces seen only from their back (the ray offset `eps` crossing a thin part, or a
self-intersection) were flipped, the orientation fix dropped the inconsistent faces and the seal refused the holes.
New `CleanParams::orient_closed` (faces of closed, consistently oriented, positive-volume components keep their
orientation) and, on the default path, a closed-input retry: a closed input whose result is not watertight is cleaned
once more with `orient_closed` and that result is kept only if watertight (report key `closed_retry`). Both cases end
watertight; 17 of 18 public models are byte-identical to main (only the dragon changes). `run --attributes` with
`clean.close` keeps the A11 cut off unless the recipe sets it (owner reference: 0 non-manifold edges instead of 1,015,
watertight). `decimate` of a watertight input with coincident distinct vertices checks the link condition in position
space (the closed 4.9 M reference result to 200k: exit 3 with 1 non-manifold edge -> watertight). Tests: `crates/fymesher-core/tests/c2_closed_input.rs`,
`crates/fymesher-cli/tests/c2_attrs_close_cli.rs`; reference `docs/API.md` (FYM-C2 section).
