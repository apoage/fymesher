<!-- status-fragment: id=FYM-Q8; date=2026-12-18; title=FYM-Q8 quad: no inside-out output on thin closed shells, no closing skin on open scans -->
## FYM-Q8 quad: thin closed shells are never written inside-out; open scans are not wrapped into a skin (2026-12-18)

Two default changes to `fymesher quad` (route A, greedy), both found with stage dumps (`FYM_DEBUG_STAGES`):

- **Inside-out retry** (`extract.oriented_if_inverted`, default on): the vase t10k-53858-vase (closed, wall 1.7 at
  radius 15) came out inside-out at 400 / 150 / 60 triangles (signed volume -29,126 / -37,930 / -6,223, exit 3). The
  flip happens in the extraction: the nearest-point projection crosses the wall, the untangle moves the outer wall
  onto the inner one (flipped faces 26 -> 266), the flip fix collapses it. When an extraction of a closed, outward
  working copy is inside-out, the chain runs again with FYM-Q7's oriented projection. Vase now: exit 0 at all three
  budgets, volume +15,912 / +15,309 / +52,025 (input +14,083), mean_vis 0.0103 -> 0.0029, 0.0121 -> 0.0059,
  0.0216 -> 0.0175.
- **Skin guard** (`close.skin_max_area_ratio` 1.5): the S1c closing of an open scan whose hole is wider than the
  closing radius produced a closed double-walled skin (si-helen-keller-bust: 1.89 x the input's area, volume 51 vs
  380); quads folded between its walls. The closing is now dropped when it more than 1.5 x the area. Bust vs Blender's
  QuadriFlow (PG9 cells, same bench-score): 5 % 6.33 x -> 0.33 x, 1 % 4.73 x -> 0.59 x.

Default arm vs main 96c3b3ec on the pre-registered set (`scripts/quads_q8/preregistered_q8.json`: PG9's 16 quad cells
+ 8 held-out public models, raw input + 2 renumberings, `eval_q8.py`): 96 / 96 runs exit 0 in both arms; 80 / 96
byte-identical to main; per class (median dB, wins / losses beyond the run-to-run swing): cad 0.00 (0 / 0), gameprop
0.00 (0 / 0), generated 0.00 (1 / 0), scan 0.00 (2 / 0), thin_shell -5.28 (2 / 0): no class worse. The 16 differing
runs: the bust (skin guard, 6), and inputs whose main extraction was inside-out: arena-trellis2-bowl (6; main wrote
it inside-out with exit 0: -10.6 / -15.5 dB), arena-trellis-sweatshirt 5 % (3; -5.5 dB), abc-00000050 1 % raw input
(1; mean_vis 0.0217 -> 0.0090, but one 20-face component of the output (0.04 % of the area) has a negative volume).

`extract.oriented_closed` (opt-in) runs the oriented projection on every closed, consistently wound working copy:
measured on the same set it wins on thin shells / generated shells but loses on gso-squirrel 5 % (+2.2 dB) and
khr-flight-helmet 5 % (+16 dB on 2 of 3 inputs), so it stays a key.
