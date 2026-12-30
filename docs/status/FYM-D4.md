<!-- status-fragment: id=FYM-D4; date=2026-12-16; title=FYM-D4 decimate tie order for the internal callers: quad_hardsurface no longer panics on noise-free CAD; length order for decimate.qem_vis and the remesh pre-decimation; threshold kept; FYMESHER_DECIMATE_TIES announced -->
## FYM-D4 decimate tie order for the internal callers (2026-12-16)

- **The panic (rc 101, `run recipes/gallery/quad_hardsurface.json` on a noise-free 207,136-face fandisk, main 81beeaf):**
  not an index type that a big fan overflows. Chain (gdb backtrace on main + intermediate files): the legacy tie order
  in `decimate.qem_vis` builds fans (max valence 119, 509 triangles under 0.01 degrees in the 60k-face output); the
  isotropic remesh of that leaves 318 zero-area faces; in the position-field hierarchy two vertices touching only
  zero-area faces merged with area weights 0 / 0 into a coarse vertex at the origin with lattice spacing 0, and
  `position_round` divided by 0: every lattice point became NaN (441 of 441 in the new unit test); `Bvh::closest` on a
  NaN point matched no primitive and returned its start value `prim = u32::MAX` as a hit; `quad::extract` indexed the
  face list with it. Fixes: `quad/posfield.rs` `coarsen` merges two zero-area vertices with equal weights;
  `bvh.rs` `Bvh::closest` returns `None` when no primitive matched (as `closest_oriented` already did);
  `quad/extract.rs` leaves a non-finite lattice point out of its cluster's mean (report key `nonfinite_points`,
  absent when 0). After: rc 0 with the default order and with the legacy order forced (2,551 faces, watertight, no
  non-finite point). Sibling grep (`u32::MAX` in decimate, qem_vis, multipart, attributes decimate): all sentinels
  there are checked before use.
- **Internal callers (pre-registered rule: no loss > 1 dB, wins >= losses, tie band 0.2 dB; quad callers also the
  scaled-Jacobian / irregular-share medians).** Switched to the length order (on inputs >= 20,000 faces):
  `decimate.qem_vis` (12 public models x 2 budgets: 2 W / 22 T / 0 L, worst -0.10 dB) and the unguarded remesh
  pre-decimation (`remesh --predecimate`, `remesh.tri`: 5 W / 16 T / 1 L, 2 both-refused, worst -0.55 dB, best
  +2.51 dB). Kept legacy (failed): quad pre-decimation (`quad --params {"predecimate":30000}`: 4 / 16 / 4, worst
  -3.52 dB), quad `qem` work copy (3 / 5 / 3, worst -2.63 dB), the S1b working copy (measured through `quad`
  default: 4 / 14 / 6, worst -1.50 dB), the guarded remesh pre-decimation (`builtin:remesh-budget`: 2 / 18 / 4).
  Quad outputs react chaotically to a changed work mesh (cells swing +-2 to 3.5 dB both ways). Attributes and
  multipart (measured with `FYMESHER_DECIMATE_TIES=length`): 0 / 22 / 0 and 1 / 23 / 0, UV flips 0 -> 0, opened
  seams 0 -> 0: the rule passes but nothing is won, so they keep the legacy order (no golden churn for no gain).
- **Threshold `ZERO_TIE_MIN_FACES` = 20,000: kept.** 24 public models under 20,000 faces x {25 %, 5 %}, plain
  `decimate`, threshold 20,000 vs 0: 3 W / 42 T / 3 L, worst -3.18 dB (t10k-42035 cord spool at 25 %), median
  regular-vertex share 0.2869 -> 0.2867: fails the "no loss above 1 dB" part. The step at 20,000 stays as it is
  (documented, docs/API.md FYM-D4).
- **`FYMESHER_DECIMATE_TIES`** (diagnostic, changes output bytes) is no longer silent: one stderr line per process
  when it is set (`... forces the decimate tie order (diagnostic): output bytes may differ from the default ...`, or
  `... is not key or length: ignored`), and every decimation it forces records `tie_order` + `tie_order_source` in its
  `DecimateStats` (so in `fymesher decimate`'s `stats` and every report that embeds decimate stats). Unset: no line,
  no keys, default bytes.
- Evidence: orch hand-back FYM-D4 (tables, commands, exit codes) and its artefacts directory.
