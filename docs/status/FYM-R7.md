<!-- status-fragment: id=FYM-R7; date=2026-12-16; title=FYM-R7 router switches --wt-preference banded|absolute|wide and --keep-inner-parts off|on (defaults unchanged) -->
## FYM-R7: never less watertight, never drop deliberate inner parts (2026-12-16)

Two switches on `scripts/router/route.py`, both defaulting to the router before FYM-R7 (12/12 routed meshes
byte-identical to main's route.py with defaults):

- `--wt-preference banded|absolute|wide`: `banded` = FYM-R5v's preference (only when the consolidation arm fired,
  within 1 dB); `absolute` = on every route a guard-passing watertight candidate beats a guard-passing open one;
  `wide` = the same within 3 dB. On a closed input nothing changes (the guard `watertight lost` already fails every
  open candidate): the switch acts on open / non-manifold inputs.
- `--keep-inner-parts off|on`: with `on` the FYM-R6 inner-parts check (`fymesher diagnose` route_signals.inner_parts,
  input vs candidate) applies to the would-be winner of EVERY arm (lazy: the winner, then the next); a candidate with
  fewer closed inner parts than the input cannot win, unless every purpose drops interiors by design (`low_poly`,
  card LP_DELETE_HIDDEN; the row is labelled `interior_dropped_by_design`).

Measured on a pre-registered 110-model set (FYM-R6's 86 + 24 held-out public / synthetic models; binary main
9ffeb24; `scripts/router/r7_eval.py`: one real route per model, every switch combination replayed from it with
route.py's own selection; replay = real run on 110/110):

- `--wt-preference absolute` (and `wide`) with `--consolidate off`: **0 routed results change** (0 W / 110 T / 0 L): on
  this set no route crowns an open candidate while a watertight one passes. With `--consolidate auto` it removes the
  one less-watertight cell FYM-R6 found (`double_shell_00__gen`, 1.04 dB): auto vs off on FYM-R6's 86 becomes
  **5 W / 81 T / 0 L, 0 cells less watertight** (today's banded: 6 W / 80 T / 0 L, 1 cell less watertight).
- `--keep-inner-parts on`: 16 routed results change, **0 W / 96 T / 14 L**; 0 routes keep losing inner parts (today
  16 do, e.g. lamp-bulb 3 -> 1 components, housing-screws 6 -> 1); 4 real props end with no candidate (drill press,
  portable generator, Apollo 11 CM, Napier engine: every passing candidate at 5,000 triangles loses some small inner
  parts). The losses are mostly numeric (the today's winner drops the hidden part and keeps the visible shell exact,
  mean_vis ~1e-17; the new winner keeps the part at ~2e-9), but torus_00__gen (+2.94 dB; a generated inner part the
  layers rule misses) and synth-bottle-liquid (2.8e-9 -> 6.8e-6) are real. Cost: 0.08 s median, 3.9 s max per route
  (26.8 s over 110 routes = 0.9 % of route time).
- Proposal (a second model validates; nothing flipped): `--wt-preference absolute` default ON (ties everywhere,
  removes the only less-watertight cell); `--keep-inner-parts` stays OPT-IN (it loses by the owner's 1 dB rule and
  turns 4 passes into no-candidate); `--consolidate auto` becomes acceptable once `absolute` is the default.

Details: orch hand-back FYM-R7, docs/API.md "FYM-R7 additions", scripts/router/README.md.
