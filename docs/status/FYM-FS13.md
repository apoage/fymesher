<!-- status-fragment: id=FYM-FS13; date=2026-12-17; title=FYM-FS13 function search: primitive regions inside one welded component (run.py --regions partial, opt-in; does not pay on generated props) -->
## FYM-FS13 function search: primitive regions inside one welded component (2026-12-17)

New opt-in switch `scripts/structure/run.py --regions partial` (terms engine): a component that is not explained as a
whole gets plane / cylinder / cone / sphere regions INSIDE it (Efficient-RANSAC-style proposals, Schnabel et al.
2007), accepted region by region at the existing 2.5 h line plus a systematic-error line (0.25 h); accepted ruled
regions are redrawn on the cooked mesh from their own boundary loops (no new vertex: no gap, no T-junction), a piece
that cannot be stitched is dropped, never the run. Default `--regions whole` byte-identical (12 / 12 inputs).
Design + citations: docs/design/FUNCTION_SEARCH_FS13.md. Pre-registration: scripts/structure/fs13/FS13_PREREG.md.

- Synthetic one-piece props (6, noise 0.3 h): region recall 0.97 (31 / 32), precision 0.94 (33 / 35), axis error
  <= 0.31 deg, cylinder radius error <= 1.25 %; 18 / 18 outputs watertight. Pass line 1 met.
- Game prop A: the post IS accepted now (cylinder, residual 0.30 h, systematic 0.21 h, 4.6 % of the visible area)
  but never redrawn (its pieces on the cooked mesh are 1-47 faces with an unsupported boundary); outputs identical to
  today. Game prop B: 11 plane regions accepted (board faces), 1-2 pieces redrawn per level; vs today's engine
  -1.8 % / tie / tie. Plain `decimate` stalls on both at 500 (A 1,634, B 5,518 faces).
- 12 public models x 500 / 2,000 / 8,000 (scripts/structure/fs13/results/study_v3_table.md): 2 models decline (budget
  500 cannot be cooked: harp, gearbox; today's engine too). Against plain decimate at equal faces: 5 wins / 5 losses
  / 20 ties, but worst cell x3.16 (pinion 2,000) and fandisk 8,000 x2.49 (both errors ~1e-8 of the diagonal), pinion 500 x1.19, rocker
  arm 2,000 x1.18, hub 8,000 x1.61: the owner's default rule (no cell > 1 dB worse) is NOT met; the switch stays opt-in. FS13's own
  effect (vs today's terms engine, cells with a redraw): 3 wins (impeller -6 / -7 %, rocker 500 -2 %), 5 losses
  (pinion 500 / 2,000, rocker 2,000, hub 8,000, fandisk 8,000), 6 ties. On the generated models nothing or almost
  nothing is redrawn (0-1 piece): it does not pay there.
