# FS11: the patch family inside the priced function search (v01, 2026-12-15)

Lane FYM-FS11. Builds on FS10 (`docs/research/FS10_BREP_PATCHES_v01.md`: analytic patches bounded by shared feature
curves, family `brep_patches`). Code: `scripts/structure/terms/__init__.py` (price + whole-shape path),
`scripts/structure/terms/patches.py` (closure fixes, ladder, separable parts), `scripts/structure/terms_engine.py`
(per-level choice), `scripts/structure/run.py --families`. Tests: `scripts/structure/tests/test_patches_fs11.py`.
Measurement: `scripts/structure/patch_bench/fs11_measure.py`.

## 1. One price for every program (description length)

FS10 left the family outside the search: `terms.search` prices a term set by `loss + 0.05 h x parameters`, so a
description with hundreds of parameters never wins although it explains the shape exactly. FS11 prices whole programs
by a two-part minimum description length, in bits, the same formula for every family, no per-family or per-model
constant:

    L = L(model) + L(data | model)
    L(model)        = k/2 * log2(n)                 k free parameters, n = 2500 input samples
    L(data | model) = sum over the n input samples and n candidate samples of
                        covered   (distance d <= 3 delta, on a non-residual face): 1 + 2 log2(1 + d / delta)
                        uncovered (farther, or on a residual / free-form face):  3 log2(diag / delta)

- The two-part code and its asymptotic parameter cost (k/2) log n: J. Rissanen, "Modeling by shortest data
  description", Automatica 14(5):465-471, 1978 (doi 10.1016/0005-1098(78)90005-5). The same penalty is the Bayesian
  information criterion: G. Schwarz, "Estimating the dimension of a model", Annals of Statistics 6(2):461-464, 1978
  (doi 10.1214/aos/1176344136). Both checked against their bibliographic records on 2026-12-15.
- The residual of a covered sample is an integer distance in units of delta, coded with an Elias-gamma-length code
  (2 log2(1 + m) + 1 bits, P. Elias 1975, "Universal codeword sets and representations of the integers", IEEE Trans.
  Inf. Theory 21(2)) — the "coded residual at the measured error".
- An uncovered sample is a point sent verbatim at resolution delta: "uncovered area x error". The NULL program (the
  region cooked by voxel / decimate) sends every sample that way. Free-form faces of a description copy the input and
  are priced the same way, so a partial description pays for what it does not explain.
- Candidate samples are coded too (a program that invents surface pays); samples buried inside another term of a union
  are left out, as in `common_loss`.
- delta = h in the search; delta = max(h, CHORD_FRAC x level resolution) when re-priced at a level.

Parameter count of a description (`patches.description_params`, honest, larger than FS10's `complexity_of`): surface
parameters (plane 3, sphere 4, cylinder 5, cone 6, torus 7, extrusion 12 + 2 per profile spline coefficient) + curve
parameters (arc 3, circle 6, spline 3 per coefficient, a line is its two corners) + 3 per used corner. Fandisk: 346.

Where it applies (`terms.search`, `_whole_shape`): families with `whole_shape = True` are not part of the greedy set
search; after the greedy program is finished, each whole-shape candidate that passes the same ACCEPT_LOSS competes
with it (accepted greedy program, else the null program) by L. No whole-shape candidate = the greedy `Program` object
returned unchanged, so existing selections cannot move. The greedy step keeps its own objective (loss + 0.05 h x
parameters) unchanged: changing it would move existing programs; the description length decides only between whole
programs. In `terms_engine.emit_level` a region whose program came from that comparison is re-priced at every level
(both programs drawn at the level, delta from the level) and the shorter one is drawn: the per-level winner is in
program.json (`levels[].per_region[].description_length`).

## 2. Closed emission: what was wrong on t10k-cord-spool (all synthetic-reproduced, tests red-first)

FS10's 1500 / 6000 levels of t10k-cord-spool had 77 / 63 boundary and 8 non-manifold edges. Five causes:
1. Sliver patches: four 0.03-wide step faces between near-coplanar planes (< 0.1 h); their two boundary chains were
   merged as coincident, leaving a curve shared by 3 patches and a patch bounded by one open curve. Fix: a patch on
   both chains of a coincident pair collapses to the curve; its faces join the neighbour.
2. The coincident-chain test measured chain-to-chain VERTEX distance: long CAD edges (2 vertices) were never found
   coincident. Fix: point-to-segment distance.
3. Two coincident chains with NO common patch (touching walls of a slot) were merged into one 4-patch curve (a
   non-manifold edge the manifold input does not have). Fix: they stay two curves and are sampled with at least one
   interior vertex each.
4. Half-disc faces bounded by an arc and its chord: at coarse spacing the arc's samples equal the chord's: a zero-area
   patch drawn as a grid outside its boundary. Fix: a patch whose boundary segments cancel pairwise is skipped at that
   level (level rule).
5. A sphere patch reaching the poles of its chart axis (a ball cut by a plane): the Mercator rows stopped at the
   boundary's latitude range, leaving open rings. Fix: rows follow the patch samples up to the latitude where a ring
   has ~4 edges; the last ring is closed by a fan to the pole.

## 3. Results (`patch_bench/fs11_measure.py`, CLI fymesher-f728af5; rows kept outside the repo in out/funcpatch_v02/rows)

Split pre-registered before measuring: DEV f360-49896, f360-50784, fandisk, rocker-arm; HELD-OUT the four t10k parts
(cord-spool was inspected for its closure bug). tri = triangles at budget 300 / 1500 / 6000; arm `brep` = run.py
--families +brep_patches; `default` = run.py without it; `own` = run_patches.py (FS10 entry with FS11 fixes).

| model | winner per level (brep arm) | brep arm tri | brep sil IoU | default tri | default sil IoU | own tri (quad share) |
|---|---|---|---|---|---|---|
| fandisk | patches / patches / patches (null = cooked lost) | 296 / 1460 / 5816 | .993 / .996 / .996 | 300 / 1500 / 6000 | .998 / 1.0 / 1.0 | same as brep (.68 / .89 / .95) |
| f360-49896 | patches (forced: greedy cannot meet 300) / greedy / greedy | 284 / 1500 / 3196 | .992 / .999 / 1.0 | declined / 1500 / 3196 | - / .999 / 1.0 | 284 / 1396 / 5998 |
| f360-50784 | no comparison (15 components, each pin < 3 curves: the family declines per region) | = default | | 300 / 360 / 360 | .955 / .933 / .933 | 300 / 1440 / 5640 |
| rocker-arm | family declines (free share 0.83) | = default | | 300 / 1500 / 6000 | .968 / .994 / .998 | declined |
| t10k-cord-spool (held-out) | null / patches / patches | 300 / 1442 / 5914 | .999 / 1.0 / 1.0 | 300 / 1500 / 3890 | .999 / 1.0 / 1.0 | n.r. / 1410 / 5936, closed |
| t10k-counter-part (held-out) | null / patches / patches | 300 / 1432 / 5618 | .919 / .988 / .989 | 300 / 1094 / 1094 | .919 / 1.0 / 1.0 | n.r. / 1432 / 5618 |
| t10k-coverslip-holder (held-out) | null / null / patches | declined / 1500 / 5788 | - / .962 / .990 | declined / 1500 / 3992 | - / .962 / 1.0 | n.r. / n.r. / 5746 |
| t10k-violin-bracket (held-out) | family declines (free 0.73) | = default | | 300 / 1500 / 6000 | .994 / .999 / 1.0 | declined |

Every emitted level of every arm is closed (0 boundary edges). Feature-curve length on mesh edges where patches win:
0.99-1.0 (fandisk, cord-spool, counter-part, coverslip 6000). The default arm keeps the input (counter-part 1094
triangles is the input itself) or cooks it, so its silhouette IoU at 1500 / 6000 is higher; the patch arm wins on
description length (bits), not on distance at equal triangles.

## 4. Negatives (plain)

- Low budgets: the description ladder (`description_ladder`) does not reach 300 on cord-spool / counter-part /
  coverslip-holder. On cord-spool the first coarse rung drops patches 64 -> 15 but the curves only 189 -> 110 and it
  does not emit closed at its spacing, so it is discarded. At 300 the search therefore picks the null program
  (cooked) on those parts: a mixed per-level result, not a patch description.
- Separable parts: built and tested on a synthetic plate with a boss (part + rest closed, volumes add up within 2 %);
  on 6 public models tried (quadwild300 hub / gearbox / bracket, t10k mk7-extruder, atari-housing, caliper-hook) and
  the 8 CAD parts none has a sub-shell standing on a PLANE patch along one loop (bosses there stand on cylinders /
  tori, or the family declines the model).
- Partial descriptions: a description with free-form patches IS a closed program (rocker-arm with the decline line
  relaxed to 0.95: 1444 / 5786 triangles at 1500 / 6000, closed), but violin-bracket's free patch does not emit at any
  level; the decline line (free share > 0.5) is kept, so both stay declined.
