<!-- status-fragment: id=FYM-R6; date=2026-12-16; title=FYM-R6 router consolidation arm decides from diagnose's layers signal (default rule layers; --consolidate stays off) -->
## FYM-R6: the router's generated-mesh arm decides from `fymesher diagnose` (2026-12-16)

`scripts/router/route.py --consolidate auto` now decides with FYM-DG2's rule on `fymesher diagnose`'s
`route_signals` (`--consolidate-rule layers`, the default rule; ONE extra `diagnose` call per route): fire iff
`inner_parts == 0 AND (double_shell_area_share >= 0.5 OR cavities >= 3)`. FYM-R5's rule stays selectable
(`--consolidate-rule r5`). New `--consolidate on` forces the arm. A safety net independent of the rule: when the
input has closed inner parts (diagnose `inner_parts`) and the consolidated candidate has fewer, the candidate is
marked `inner_parts_lost` and cannot win. The Blender router box's 'Generated mesh' is now Off / Auto / On (default
Off). The default `--consolidate` stays `off` (see below).

Measured on a pre-registered 86-model set (binary main 9ffeb24; `scripts/router/r6_eval.py`):

- False fires on 53 deliberate multi-part negatives (R5v's 24 + its 7 rebuilt hostile fixtures + DG2's props + 12
  new public models): layers rule **4/53** (cord-spool: a single thin-flanged solid; glass vase; sunglasses; a
  character with 3 nested inward shells), FYM-R5's rule 12/53 on the same models. Every one of the 53 negatives
  (fired or not) routes **byte-identically** with `--consolidate auto` and `off`: the 4 fired consolidation
  candidates all failed the router's guards.
- Positives (25 generated: DG2's 17 + 8 new synthetic): layers 15/25, R5 19/25. Misses read as well-formed inner
  parts or a single cavity (DG2's stated miss mode); not loosened.
- Whole set auto vs off: **6 W / 80 T / 0 L** (tie band 0.2 dB), 0 losses above 1 dB, worst +0.154 dB; wins up to
  -4.49 dB (arena-trellis2-bowl). **One cell less watertight**: `double_shell_00__gen` (the consolidated candidate
  has 4 boundary edges and is 1.04 dB better; the FYM-R5v watertight preference is bounded at 1.0 dB). By the owner's
  rule (never less watertight) the proposal is to keep `--consolidate off` as the default.
- Safety net, arm forced on 7 fixtures: 6/6 fixtures with deliberate inner parts flagged `inner_parts_lost`
  (bottle liquid, lamp bulb, barrel lids, eyeballs, crate's inner box, housing screws); on this set it changed no
  winner (the router's other guards or ties already kept the off winner).
- Cost: `diagnose` 0.02-10.5 s per route (median 0.14 s); non-fired routes +0.2 s median; fired routes +7.6 s median
  (the extra candidate). `--consolidate off`: 12/12 routed meshes byte-identical to main's route.py.

Details: orch hand-back FYM-R6, docs/API.md "FYM-R6 additions", scripts/router/README.md.
