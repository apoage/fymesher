<!-- status-fragment: id=FYM-C3; date=2026-12-16; title=FYM-C3 + C3b close outer self-crossing steps (opt-in, regression fixed) and exact clean ray speed-ups -->
## FYM-C3 `close: outer` self-crossing resolution and exact `clean` ray speed-ups (2026-12-15, partial)

Failing skin.outer pairs on the 17.4 M-face owner reference: every one is a small, thin, folded flap (110-202
faces) whose own faces cross inside one body face, so the pairwise union's retriangulation meets crossing
constraints. New: a local mesh arrangement (Zhou, Grinspun, Zorin, Jacobson 2016; exact orient3d, CDT per cut
face, triple points) with generalized-winding-number labelling resolves (a) self-crossings of the forced fill inside
one part before skin.outer and (b) a failed pairwise union (`SkinParams::resolve_crossings`, report key
`arranged_pairs`). As C3 left it, both steps were on under `close: outer` and the owner reference ended NOT
watertight (1 non-manifold edge in the written file); FYM-C3b (below) made them opt-in and fixed that.

skin.outer no longer panics (index out of bounds) when a crossing inverted shell is flipped and kept.

`clean` speed (default outputs byte-identical, 14 default invocations identical to main): occlusion rays start in the
BVH subtree of the last hit (`FYMESHER_CLEAN_RAY_HINT`, `FYMESHER_CLEAN_RAY_HINT_UP`) and the first escaping ray
of each face is tried first in later passes (`FYMESHER_CLEAN_ESCAPE_MEMO`); the gain is small (pass 0 visibility
600 -> 566 s on the owner reference, single runs). An enclosure early-out for k2 was rejected (the BVH any-hit test
is not watertight, so it cannot prove the same verdict). Tests: `crates/fymesher-core/tests/c3_one_skin.rs`,
`crates/fymesher-cli/tests/c3_ray_speed_cli.rs`, `bvh::tests::c3_hinted_occlusion_matches_plain`; reference
`docs/API.md` (FYM-C3 section).

### FYM-C3b (2026-12-16): the two steps opt-in, the regression fixed

`close: outer` without new keys is FYM-C1 / C2's result again, byte for byte (owner reference, 18 public models,
14 default invocations, 12 public models + a 2 M synthetic). The steps are the opt-in keys
`close_resolve_fill_crossings` and `close_skin_arrangement` (default off). C3's regression (one edge with four faces
on the owner reference) was not a wrong label: `skin.outer`'s pairwise cut on the resolved mesh made two curve points
1.2e-8 apart, distinct in f64, one position in the written (f32) file. Under the opt-in keys every merged pair and
every arrangement result is checked in the written file's weld (a collapse is a failed attempt), regions put back
when their result is not closed, a soup above 250,000 faces refused, and a result less watertight than the default
path's replaced by it. Owner reference with both keys: watertight, 7 components (default 8), self-crossing face pairs
4,588 -> 3,487, mean two-way distance equal (-0.01 dB), peak RSS 3.88 GB (C3: 7.15 GB). The arena-trellis2-bowl
split (1 -> 2 bodies with `close_resolve_fill_crossings`) is the boundary of "winding number > 0" of a surface whose
largest part is mostly inside out; the default path flips that part whole instead. A test reproduces the old
`skin.outer` panic (red with the fix reverted). Tests: `crates/fymesher-core/tests/c3b_close_switches.rs`,
`c3_one_skin.rs` (2 new), unit tests `skin::c3b_tests` (3), `modules::clean` (1). Reference `docs/API.md` (FYM-C3b).

