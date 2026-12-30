<!-- status-fragment: id=FYM-QF2; date=2026-12-13; title=FYM-QF2 upstream QuadriFlow as router module `quad.quadriflow` (optional feature `quadriflow`, 2026-12-13, BEFORE REVIEW) -->
## FYM-QF2 upstream QuadriFlow as router module `quad.quadriflow` (optional feature `quadriflow`, 2026-12-13, BEFORE REVIEW)

Built: optional crate `crates/fymesher-quadriflow` (MIT OR Apache-2.0; CLI `--features quadriflow`, off by default;
default CLI outputs byte-identical to main on 12/12 invocations) that runs an out-of-tree upstream QuadriFlow executable
(nothing vendored, owner decision FYM-OQ-13); 18/18 identical to standalone upstream on identical input; extras opt-in
(unit box, budget retry 5/30 -> 24/30 within 5 %); details `docs/QUADS.md` (FYM-QF2 section).
