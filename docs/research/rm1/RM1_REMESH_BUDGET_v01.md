# FYM-RM1 - what `fymesher remesh` is for, and whether it reaches its budget (2026-12-18)

## What remesh is for

`remesh` (tri) is the **isotropic** remesher: near-equilateral triangles of one edge length over the whole surface
(Botsch & Kobbelt 2004 split / collapse / flip / relax). The budget it takes is a density (`--target-faces N` is turned
into an edge length). It is not the tool for the fewest faces at a given error: that is `decimate` (QEM, adaptive),
which is closer to the input than the `--guarded` arm on 12 of the 16 cells below (both against the same Blender arms at equal faces). Nor is
it the tool for one closed outer shell: that is `voxel`. So the bar for remesh is: **land on N** and be **no worse than
Blender's remeshers** (Voxel Remesh, Remesh modifier sharp / smooth) at equal faces.

## What was wrong (PG9b, reproduced)

- Budget: the default floors far above N on 11 of 12 runnable cells (2-60x). Cause, read in the code
  (`drivers/remesh.rs` legacy path + `remesh/isotropic.rs`): every voting / dihedral feature edge stays a feature and
  feature corners never collapse, multi-part inputs keep every sub-resolution part (helmet 85, boombox 14), and the
  budget loop rescales the edge at most 3 times by sqrt(faces / N) from scratch with no bracket (FYM-D2 measured the
  edge exploding 9-430x on the way). The guarded path of FYM-D2 (Nyquist + capacity feature filter, sub-resolution part
  retirement, bracketed controller, QEM trim) already existed in `remesh.tri` / `builtin:remesh-budget`, but the CLI
  could not reach it.
- Non-manifold input: exit 2 although `clean::repair_manifold` (FYM-D2) repairs it.

## What changed

- Input repair (`clean::repair_manifold` before the remesh) was made the default here; FYM-RM1f (2026-12-19) moved it
  back behind `--guarded` (the area-majority repair turned a majority-reversed closed sphere inside-out with exit 0,
  audit FYM-RM1x section 4): the default refuses such input (exit 2) as before RM1; `--guarded --no-repair` refuses too.
- `--guarded` (opt-in, needs `--target-faces`): FYM-D2's guarded budget remesh with the settings of
  `builtin:remesh-budget` and the CLI's 10 passes (the recipe's 8 passes lost the CAD clamp to the default at equal
  faces; 10 passes win it). No new algorithm: Botsch & Kobbelt 2004, Botsch et al. 2010 sec. 6.6, Dey, Edelsbrunner &
  Guha 1999 (link condition), Garland & Heckbert 1997 (QEM trim), as implemented in FYM-D2.

## Method

PG9b's: the 8 public models, N = 5 % / 1 % of the input tris, `bench-score --samples 200000 --seed 1`, mean_vis (lower
is better); per Blender arm (PG9b's Voxel Remesh / Remesh modifier sharp / smooth meshes, not re-run) the larger mesh is
decimated with `fymesher decimate` to the smaller count when > 5 % apart, and the cell's ratio is against the Blender arm
with the lowest equalised mean_vis. W < 0.95, T 0.95..1.05, L > 1.05; no output = L. Scripts and rows:
`out/rm1/scripts/` (`rm1_run.py`, `rm1_h2h.py`, `rm1_table.py`, reusing `out/pg9b/scripts/pg9b_run.py`).
The default columns are PG9b's rows (CLI ce2d1b0c; the remesh sources are unchanged from ce2d1b0c to main 4efdc9df).

### PG9b 16 cells: `remesh --target-faces N --guarded` (branch CLI e4467803)

| model | N | default (PG9b) tris / x Blender best | arm tris (err) | arm x Blender best (arm) | wt / comps | s |
|---|---|---|---|---|---|---|
| abc-00000050 | 2235 | exit 2 / - | 2298 (+2.8 %) | 0.155x (bl-voxel) W | False / 3 | 1.93 |
| abc-00000050 | 447 | exit 2 / - | 412 (-7.8 %) | 2.342x (bl-voxel) L | False / 3 | 1.58 |
| arena-spar3d-fox | 1218 | 3156 / 3.84x | 1218 (+0.0 %) | 0.681x (bl-voxel) W | True / 1 | 0.33 |
| arena-spar3d-fox | 244 | 3152 / 1.96x | 228 (-6.6 %) | 0.938x (bl-voxel) W | True / 1 | 0.22 |
| arena-trellis-sweatshirt | 2540 | exit 2 / - | 2504 (-1.4 %) | 1.082x (bl-voxel) L | False / 1 | 0.99 |
| arena-trellis-sweatshirt | 508 | exit 2 / - | 472 (-7.1 %) | 2.449x (bl-voxel) L | False / 1 | 0.81 |
| gso-squirrel | 3372 | 42462 / 3.94x | 3468 (+2.9 %) | 1.013x (bl-voxel) T | True / 1 | 1.56 |
| gso-squirrel | 674 | 40358 / 6.92x | 1074 (+59.4 %) | 5.912x (bl-voxel) L | True / 1 | 2.46 |
| khr-boombox | 302 | 1705 / 20.08x | 308 (+2.0 %) | 1.056x (bl-sharp) L | True / 3 | 0.17 |
| khr-boombox | 60 | 1705 / 20.08x | 62 (+3.3 %) | 0.928x (bl-sharp) W | True / 2 | 0.11 |
| khr-flight-helmet | 4736 | 30329 / 2.55x | 4730 (-0.1 %) | 2.327x (bl-voxel) L | False / 64 | 3.45 |
| khr-flight-helmet | 947 | 28348 / 11.56x | 968 (+2.2 %) | 4.656x (bl-voxel) L | False / 37 | 3.79 |
| si-helen-keller-bust | 7500 | 18331 / 1.39x | 7766 (+3.5 %) | 0.438x (bl-sharp) W | False / 1 | 2.22 |
| si-helen-keller-bust | 1500 | 14723 / 0.95x | 1521 (+1.4 %) | 0.396x (bl-voxel) W | False / 1 | 1.49 |
| t10k-1483721-gopro-longboard-clamp | 2372 | 2454 / 2.59x | 2342 (-1.3 %) | 2.283x (bl-sharp) L | True / 1 | 2.52 |
| t10k-1483721-gopro-longboard-clamp | 474 | 956 / 3.46x | 490 (+3.4 %) | 2.669x (bl-sharp) L | True / 1 | 0.64 |

within 10 % of N: default 1/16, arm 15/16; vs Blender best arm W/T/L (tie = within 5 %; no output = L): default 0/1/15, arm 6/1/9

Default after RM1 as first merged here (repair on, same remesher; since FYM-RM1f the default refuses these 4 inputs again): the 12 runnable cells keep their bytes; the 4 cells that were exit 2 now
give output: abc-00000050 2,348 / 1,304 tris for 2,235 / 447 (0.25x / 0.85x vs Blender best after equalisation),
trellis-sweatshirt 9,822 / 9,822 for 2,540 / 508 (1.38x / 0.96x). Default within 10 %: 1/16 -> 2/16; vs Blender best
arm 0/1/15 -> 2/2/12 (the two new wins are QEM-decimated overshoots).

### `--guarded` vs the default at equal faces (head-to-head, larger decimated to the smaller)

| set | W / T / L (`--guarded` better = W) | cells |
|---|---|---|
| PG9b's 8 models (tuning set) | 12 / 0 / 0 | 12 (4 cells: default exit 2) |
| held-out 8 (`heldout_models.json`, registered before the run) | 9 / 0 / 5 | 14 (teapot: default exit 2) |

Held-out losses: arena-unique3d-cat@5 % 1.07x, gso-schleich-lion@1 % 1.16x, khr-lantern@1 % / 5 % 1.52x / 2.10x,
t10k-violin-bracket@1 % 2.39x. In all but the cat the default overshot N by 1.9-52x (lantern 2,852 tris for 54) and
the equaliser's QEM decimation of that overshoot is what wins; the cat's default landed at +9.5 % (a true loss, 7 %).
Budget on the held-out set: default 3/16 within 10 % (2 exit 2, 1 exit 3), `--guarded` 16/16 (all exit 0).

## Budget: what still blocks N

- gso-squirrel@1 % (`--guarded` 1,074 tris for 674): the input is closed with Euler characteristic -194 (genus 98, scan
  noise tunnels). The guarded collapse keeps the Dey-Edelsbrunner-Guha link condition, so no handle is ever closed;
  the bracketed controller reaches its edge clamp (3 x the first edge) and the QEM trim is refused by the same
  condition. This is the guard that forbids N; removing it would let the remesher change topology.
- Every other cell lands within 10 % (`--guarded` 15/16 PG9b, 16/16 held-out).

## Quality vs Blender: where isotropic remesh cannot get there

`--guarded` loses to Blender's best arm on 9/16: CAD clamp 2.28x / 2.67x (vs Remesh modifier sharp), abc@1 % 2.34x,
trellis-sweatshirt 1.08x / 2.45x, squirrel@1 % 5.91x (budget miss), flight-helmet 2.33x / 4.66x (85 open parts;
37-64 kept), boombox@5 % 1.06x. Measured alternatives on those cells (ratios vs the same Blender arms):

| cell | `--guarded` | `voxel --faces 4N` then `--guarded` to N | `decimate` (QEM) |
|---|---|---|---|
| gso-squirrel@1 % | 5.91x (1,074 tris) | **1.15x (674 tris)** | 10.03x (1,418 tris: floors) |
| gso-squirrel@5 % | 1.01x | 0.96x | 1.88x |
| flight-helmet@5 % / 1 % | 2.33x / 4.66x | 1.89x / 3.22x | 0.67x / 10.68x (1,791 tris: floors) |
| abc-00000050@1 % | 2.34x | 1.55x | 0.08x |
| clamp@5 % / 1 % | 2.28x / 2.67x | 3.37x / 3.73x | 0.05x / 0.19x |
| sweatshirt@5 % / 1 % | 1.08x / 2.45x | 2.94x / 3.22x (4,944 / 1,240 tris: misses) | 0.35x / 0.65x |

Proposal (not built): `remesh --target-faces N` should route a **high-genus** input (handles beyond what N can carry,
a threshold on the Euler characteristic, not yet measured) and an **open many-part** input at a low budget through `voxel` first (the voxel shell closes
handles and fuses parts; it fixed the squirrel budget and improved helmet and abc@1 %), and keep the guarded remesh for
the rest. It does not help CAD (the clamp is lost to Blender sharp's feature-snapping either way; QEM is 20x better
there): an isotropic remesher at 1-5 % of a CAD part's faces is not the right tool, `decimate` is.

## Decision (default rule)

`--guarded` is not better than the default on every held-out cell at equal faces (9 W / 0 T / 5 L), so under the
owner's default rule it stays behind a key; input repair only adds output where there was exit 2 (it was made the
default here; FYM-RM1f moved it behind `--guarded` again because it can turn a closed shell inside-out, see the last
section). Open question for the owner: if a run that misses N by more than 10 % (or exits 2) counts
as a loss, `--guarded` is 16 / 0 / 0 on PG9b's cells and 15 / 0 / 1 held-out (the one loss: arena-unique3d-cat@5 %,
1.07x, where the default landed at +9.5 %), and the default should flip.

## Validation (2026-12-19; experiment RM1v, CLI of main da065e7d + this branch)

Re-derived on the merged tip with the same method (PG9b 16 cells, the held-out 16, and a second pre-registered set of 6
public models x 2 budgets, `heldout2_models.json`; default and `--guarded` both with the repair on). Scripts and rows:
the RM1v review (`rm1v_run.py`, `rm1v_h2h.py`, `rm1v_bl.py`, `tables.md`).
Blender arms: PG9b's meshes for the PG9b cells, new runs for the other 28 cells (Blender 5.3.0, same script).

| set | cells | within 10 % of N default / guarded | guarded vs default at equal faces W/T/L | at the budget N | vs Blender best arm default / guarded |
|---|---|---|---|---|---|
| PG9b 16 | 16 | 2 / 15 | 14 / 0 / 2 | 14 / 0 / 2 | 4/0/12 / 5/1/10 |
| RM1 held-out 16 | 16 | 3 / 16 | 10 / 1 / 5 | 9 / 1 / 5 | 5/1/9 / 7/2/7 |
| second set 6 x 2 | 12 | 1 / 11 | 7 / 0 / 5 | 6 / 0 / 5 | 4/0/7 / 5/0/7 |
| all | 44 | 6 / 42 | 31 / 1 / 12 | 29 / 1 / 12 | 13/1/28 / 17/3/24 |

Correction of the PG9b head-to-head above (12 / 0 / 0): that count excluded the 4 cells where the old default exited 2.
With the repair the default produces output there, and its QEM-decimated overshoot beats `--guarded` on two of them
(abc-00000050@1 % 2.51x, trellis-sweatshirt@1 % 3.23x): 14 / 0 / 2.

Per class over the 44 cells (equal faces): CAD 6 / 1 / 5, scans 9 / 0 / 1, generated 10 / 0 / 2, game props 6 / 0 / 4
(vs Blender best arm: default CAD 4/0/8, scans 2/0/7, generated 3/0/8, game props 4/1/5; `--guarded` 2/1/9, 6/1/3,
6/1/5, 3/0/7). The 12 losses: traffic-cone 7.51x / 5.12x, lantern@5 % 5.21x, northern-warrior@1 % 4.15x,
trellis-sweatshirt@1 % 3.23x, abc-00000050@1 % 2.51x, violin-bracket@1 % 2.45x, nautilus-gear 1.79x / 1.54x,
lantern@1 % 1.49x, lion@1 % 1.41x, unique3d-cat@5 % 1.08x. In 11 of the 12 the default overshoots N by 1.9-52x and the
equaliser's QEM decimation of that overshoot is what wins (the default did not land on N there); the one loss at a
landed budget is unique3d-cat@5 % (+9.5 %, 1.08x, inside the swing-free 5 % tie band's margin of 3 %).

Budget misses of `--guarded` (2 of 44): gso-squirrel@1 % (1,074 for 674, genus 98) and t10k-81221-nautilus-gear@1 %
(246 for 69: genus 24 at 69 faces; `qem_trimmed` true, the trim is refused by the link condition). The default misses
38 of 44 (more than 2x over N on 31, exit 3 on 2: it opens the closed nerdy-bear@1 % and lincoln-mask@5 %; `--guarded`
keeps both closed and exits 0).

Hard guards: closed input -> open output: default 2 cells (those exit-3 cells), `--guarded` 0; non-manifold output
edges: 0 of 86 meshes by the remesh report's unwelded count (CORRECTED by audit FYM-RM1x: on the position-welded
definition 8 default outputs have 1-2 non-manifold edges; `--guarded` 0); RAYON_NUM_THREADS 1 vs 4: 86 of 86 output meshes byte-identical (sha256), the 2 exit-3 cells
exit 3 at both thread counts. Inverted components (`fymesher diagnose`, closed components of class `inverted`, counted
against the input; a difference of global counts, which audit FYM-RM1x showed gives false positives and negatives and
misses nested inversions; its per-shell numbers replace these): new closed-inverted components on open many-part inputs
(the claim "none of the 20 closed-input cells" is WITHDRAWN: the default exposes a source cavity on the closed
nerdy-bear@1 %, a cell that was not measured because it exits 3):
default on 4 cells (helmet 0 -> 1 at both budgets: one 312-324-face part, 1.4 % of the area; toy car 0 -> 2 at 5 % and
0 -> 3 at 1 %: parts of 886 / 1,154 faces, ~1.5 % of the area), `--guarded` on 4 (helmet 0 -> 1 at 5 % (4 faces) and
0 -> 5 at 1 % (16-18 faces, 1.1 %), toy car 0 -> 1 at 1 % (4 faces), unique3d-cat@1 % 0 -> 1 (26 faces, 0.07 %)).
`--guarded`'s new inversions are mostly small (all <= 26 faces except one 16-face, 1.1 % helmet part, per FYM-RM1x); the
default's are small but real parts. Non-manifold inputs were repaired by both arms in this validation (abc, sweatshirt,
teapot, northern-warrior: 44 NM edges + 696 degenerate/dup faces); since FYM-RM1f only `--guarded` repairs them.

**Answer to open Q1: `--guarded` stays a flag.** It is not at least as good as the default on every class at equal faces
(CAD 6/1/5, game props 6/0/4) nor at the budget N; the classes that lose are CAD (mostly 1 % budgets) and open
many-part game props. What it does universally is land on N (42 / 44 vs 6 / 44) and keep closed inputs closed. With
FYM-BH1's exit 4 on a missed budget, today's default would exit 4 on 38 of these 44 cells; that is a budget-honesty
question for the owner (keep `--guarded` as the way to land on N, or route `--target-faces` to the guarded path when
the budget is honested), not a quality argument for the flip.


## FYM-RM1f (2026-12-19): orientation fix on the guarded path, default refusal restored

Audit FYM-RM1x found that `clean::repair_manifold` orients a component by the area majority of its original winding with
no outward test, so a closed sphere with 1,296 of 2,208 faces reversed came out inside-out with exit 0 (default and
`--guarded`), and that `--guarded` leaves new inside-out shells on 4 cells (helmet, toy car, cat; 4-26 faces). Changes:
input repair only with `--guarded`; on that path `shell_orient::orient_repaired_shells_outward` after the repair and
`shell_orient::orientation_check` after the remesh (docs/API.md, `remesh`; exit 3 when a closed shell's orientation
changed). Regression tests: `crates/fymesher-cli/tests/rm1f_orientation_cli.rs` (synthetic UV spheres) and the unit tests
in `crates/fymesher-core/src/shell_orient.rs`. The 44-cell numbers above were NOT re-measured after this change: the
guarded cells FYM-RM1x lists with new inversions (helmet@1/5 %, toy car@1 %, cat@1 %) are expected to exit 3 now; that is
for the validation lane to measure.

## FYM-RM1h (2026-12-19): exposed former cavities, split lineage, corrections

Reviews RM1fr / RM1runv found that `orientation_check` passed a negative output shell as `inherited_inside_out`
whenever its nearest source shell was negative, whether or not the source shell had been enclosed (finding 2), and that
the plurality vote over 9 samples chose a lineage even when the candidates disagreed (finding 3). Changes (guarded path
only; the default path and its bytes are untouched): `exposed_negative_source` (an enclosed negative source shell that
comes out inside no closed output shell) and `ambiguous_lineage` (candidates with different verdicts, one failing) now
fail the check (exit 3); containment is judged per enclosing shell, either orientation. Unit tests `rm1h_*` in
`crates/fymesher-core/src/shell_orient.rs`; the combined exit-3 / exit-4 stderr advice is fixed and tested in
`crates/fymesher-cli/tests/rm1f_orientation_cli.rs`. Not re-measured on the 44 cells.

Corrections to the text above: "what it does universally is land on N (42 / 44) and keep closed inputs closed" is the
measured count on those 44 cells before FYM-RM1f, not a universal property (the controller's high-genus floor misses N,
and a closed input can still exit 3); "today's default would exit 4 on 38 of these 44 cells" is an extrapolation from
the PRE-RM1f default (which repaired input), not a measurement of the current default (which refuses such input with exit
2). An `orientation_check` pass is evidence about the sampled shells only (limits: docs/API.md, `remesh`), not a
general guarded-safety result.
