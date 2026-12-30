# What should decide "good topology"? (FYM-TQ4, design + small proof)

Status: research note, python spikes only (`scripts/spikes/toposcore/`). v1.0 / v1.1 / v1.2 files are untouched. Section 6 describes the pair tool as built (FYM-TQ5, validated FYM-TQ5v): built, not yet labelled.
Data: `docs/research/data/tq4_postmortem_oos34.json`, `tq4_rulecards_oos34.json` (re-derived from the stored v1.2 run `results_v12.json` of lane FYM-TQ3v; no mesh was regenerated).
Project goal: improve both how closely topology follows the model's structure and how well it serves its intended use.

## 1. Post-mortem of the 34 held-out picks (`postmortem_tq4.py`)

The thing the score was compared with is **a name of a generator** (`prior_arm`: quadriflow / remesh_qd / rings_quad / template), written from the INPUT surface and the budget before any output existed (`oos_priors_v11.py`). It is not a judgement of two output meshes. 18 of 34 priors name quadriflow, 9 remesh_qd, 5 template, 2 rings_quad. So "agreement" means "the rule chose the arm the modeller would have bet on before looking".

Headline v1.2 rule `tq1_abs` (strict manifold, error band, then highest T): **10 of 34**. Why the other 24 differ:

| cause | n | meaning |
|---|---:|---|
| AGREE | 10 | rule names the prior |
| OUT_OF_BAND | 11 | prior arm is a valid candidate but fails the error band (mean or Hausdorff distance to the input); the rule never sees it, picks decimate (5) or another arm (6) |
| NOT_GENERATED | 8 | the prior arm produced no candidate (QuadriFlow fails on open / non-manifold inputs: lion x3, penguin, cat; remesh_qd on bear@20k; template on synth_body x2) |
| NON_MANIFOLD | 5 | the prior arm exists but is non-manifold and the strict filter drops it (remesh_qd on armadillo, fox, bear, clamp at 1.5k; quadriflow on bunny) |
| SCORE_VS_PRIOR | **0** | prior in the band and the score ranked another arm above it: **never happened** |

Decidable cases (a case is decidable when the prior arm is a valid candidate and at least one other valid candidate exists):
- **21 of 34** have the prior among the valid (strict-manifold) candidates: this is the **ceiling for any score** that picks among valid arms without an error band (13 cases cannot be won by any score: 8 not generated + 5 non-manifold).
- **9 of 34** have the prior inside the error band together with at least one other arm: the only cases where the band-based rule can disagree with the prior through its score. v1.2 `tq1_abs` gets **9 of those 9**; the other 1 of its 10 hits is a case with one arm in the band (undecidable, a free hit: poseable_hand).
- So the topology score itself is not what lost the 24: 13 are impossible by construction, 11 are the error band cutting the preferred arm out. Same finding as the band sensitivity table in the TQ3v hand-back (halving the band: 5/34, doubling: 13/34).
- Without the band (`topo_only`, 12 of 34; ceiling 21) the score disagrees in the other direction: it prefers `rings_quad` and `template` (more loops, fewer poles) where the prior bets on quadriflow (e.g. crane_blub@20k, armadillo@20k) and the decimate trap is gone (2 of 34).

Where the preference is itself debatable (mesh pairs):
- `poseable_hand@5000`: prior remesh_qd (mean error 3.5e-4); `template` scores T=0.71 but with error 2.2e-2 (60x worse): the "template" candidate is a stitched artist mesh that does not follow this input. Prior and score are both defensible; the measurement that decides is the error, not topology.
- `crane_spot@20000`, prior rings_quad vs picked quadriflow: both pure-quad, T 0.61 vs 0.55 in v1.2. The prior text says "exact concentric loops on horns / ears / legs"; whether the quadriflow flow lines also do that is a visual question no score here answers (this is design C's job).
- `lincoln_mask@20000` / `synth_hand@5000`, prior template: the rationale is "artist-authored loops" (a property of the generator, not measurable from the output mesh by a pole count).
- The prior flips between budgets for the same mesh (`rocker_arm`: remesh_qd at 1.5k, quadriflow at 20k; `synth_body_01`: quadriflow, template, template), by stated reasons about the generator, not about the output.

Lessons: (1) a preference over generators cannot be reproduced by any pure function of the output unless the generators differ systematically in that function; (2) the error band and generator failures decide 24 of 34 before topology is looked at; (3) future preference data must be **pairs of concrete outputs**, not generator names.

## 2. Three designs

### A. Rule-card checklist (readable list of violated rules)
- What: score = 1 - weighted share of violated cards (`rulecards_tq4.py`, weights in `rulecards_tq4_weights.json`, fixed before scoring). The report is a list: rule, measured value, violation. Part A1 (done, mesh-only): irregular-vertex share, valence >= 6 / doublets, tri/n-gon share, quad squareness, quad planarity, poles on high-curvature vertices, open edge-loop share, doublet share. Part A2 (not done): loops around detected ring landmarks (`scripts/spikes/rings`), edge flow along detected feature curves, pole count against the Gauss-Bonnet budget of the detected genus / holes (the exact 38 patterns become unit tests of the counters, not features).
- Needs: A2 needs the landmark / feature detectors to be pose-stable (v1.2 made the consensus landmarks so); a place on each candidate for each rule (per-vertex attribution so the owner sees where it is violated).
- Cost: A1 1 day (done); A2 3-4 days.
- Validation without tuning on the test set: weights written from the cards (2 for laws, 1 for practices), commit sha recorded, then scored once on held-out data; the ordering of rules may later be re-fitted from design C pairs (a permutation of weights, nothing else) on a separate pair set.

### B. Task proxies for "usable" (measure the consequences)
- What: (1) one Catmull-Clark step: Hausdorff / normal deviation of the limit surface to the input, plus the pinch measure at poles (valence-n star area ratio); (2) deformation: bend / twist a part by a two-bone linear-blend skin with weights from geodesic distance, volume loss and self-intersection count; (3) UV-ability: automatic unwrap (xatlas / libigl LSCM), area and angle distortion, island count; (4) selectability: number and length of closed edge loops (already inside A1 as R8).
- Needs: a subdivision routine (`libigl` has it), a skinning proxy and limb selection (needs the rings / tube stations), an unwrap tool (spike package `libigl`; xatlas not installed). New dependencies for the spike venv only.
- Cost: (1) 1 day, (4) done, (3) 2 days, (2) 4-5 days and the least reliable (the proxy skinning is a stand-in for an animator's).
- Validation: each proxy has a physical unit (distortion, volume ratio), so it is checked on synthetic cases with a known answer (a clean torus must pass, a waffled torus must fail) and against pair preferences from design C, never tuned on the 34 cases.

### C. Pairwise preferences from the owner
- What: a small tool that renders two candidate meshes of the same case side by side (the existing sheet composer `compose_sheets_v11.py`, shaded + wire), records `left / right / tie` and one tag (design draft: loops-at-features, poles, density, silhouette, clean-flow, other; built in `make_label_html.py` as `poles`, `loops at features`, `even quads`, `triangles placement`, `silhouette`, `other`) into a JSON file. It fits nothing: it counts, per rule card and per proxy of A and B, on how many pairs the rule picks the same side as the owner, over the pairs where the rule discriminates.
- Needs: the tool (about 1 day), ~100 candidate pairs drawn from the stored candidates (3-5 arms x 34 cases already exist: 66+ distinct same-case pairs without a new generator run), pairs where both are valid and in the band.
- Minimum pairs for a stable ordering: with K = 14 rules / proxies and agreement rates that differ by at least 0.15 (e.g. 0.75 vs 0.60), separating two rules at 95% needs about n = 2 x 1.96^2 x 0.25 / 0.15^2 = 85 discriminating pairs per rule pair. Practical stop rule: split the pairs in two halves, stop when the two orderings of the top 5 rules agree (Kendall tau >= 0.8); expect **80-100 pairs**, and with some rules not discriminating on every pair, about 120 shown.
- Owner effort: 120 pairs x about 12 s each (one glance at a sheet + one tag) = **25 min**, in two sittings of 60 pairs to check consistency (20 repeated pairs: his own flip rate bounds the possible agreement).
- Validation: pairs are drawn from cases disjoint from the 34 and from the rule design; the final report is agreement on a held-out third of the pairs.

Comparison: A is cheapest and gives explanations; B measures what "usable" means but costs most and the deformation proxy is the weakest; C is the only one that supplies ground truth, and it is cheap for the owner (25 min). A + C together is the plan: C orders A's cards (and B's proxies as they land).

## 3. Small proof: design A1 on the frozen 34 cases

Weights committed before any held-out candidate was scored: commit `dd8ec20255f25c45aec45a1262da995fbf6d5e4d` (module, weights file and synthetic tests; the 34 cases were scored only after it). Runner: `run_rulecards_tq4.py`; candidates are the stored v1.2 outputs. Selection rule: argmax checklist score among the arms of the frozen v1.2 `tq1_abs` band (strict manifold), ties to lower mean error; secondary: argmax over all strict-manifold arms.

| selection | all 34 | decidable (prior valid, n=21) | prior in band with another arm (n=9) |
|---|---:|---:|---:|
| **A1 checklist, in band (headline)** | **9 / 34** | 9 / 21 | 8 / 9 |
| A1 checklist, all manifold arms | 12 / 34 | 12 / 21 | 6 / 9 |
| v1.2 `tq1_abs` | 10 / 34 | 10 / 21 | 9 / 9 |
| v1.2 `one_sided_usable_floor` | 12 / 34 | 12 / 21 | 8 / 9 |
| v1.2 `topo_only` | 12 / 34 | 12 / 21 | 5 / 9 |
| ceiling (prior is a valid candidate) | 21 / 34 | 21 / 21 | 9 / 9 |

Result, plainly: **a readable rule-card checklist does not beat v1.2 on this set** (9 vs 10 headline, 12 vs 12 without the band). It is a **negative result for "a better score would fix the agreement"**: within the cases a score can decide the checklist is as good as v1.2 (8 of 9 and 12 of 21), and the cases it loses are the ones the prior wins by a band or generator failure (24 of 34), not by topology. The checklist's value is the explanation: for each case its report says which rules the picked and the preferred arm violate (`tq4_rulecards_oos34.json`, field `detail`); median measured values over the 34 cases: quadriflow and rings_quad have irregular share 0.02-0.04 and every edge loop closed, but 0.67-0.71 of their poles sit in the top-quartile-curvature zone (rule R7 violated); remesh_qd has irregular share 0.39 and 0.996 of its edges on open loops; template 0.22 and 0.89; decimate violates every quad rule (score 0.29 in all cases).

What this proof does not show: A2 (loops around landmarks, flow along features) is not implemented; the prior text names exactly those ("concentric loops on horns / ears / eye / mouth"), so the 12 / 21 may rise when they exist. It was not run because the 34 cases are now burned for tuning; A2 must be evaluated on new pairs (design C).

## 4. Recommendation

1. Stop scoring against generator-name priors; this set cannot grade topology (13 of 34 are unreachable, 11 are decided by the error band).
2. Build design C's tool first (1 day), draw ~120 same-case pairs from the stored candidates (both valid, both in band), and let the owner label them (25 min). The count of agreements per rule is then an explicit, readable ordering of the rules (not a selection rule; §6).
3. In parallel finish A2 (landmark loops, feature flow) and B(1) subdivision deviation (1 day), so that C has more than the 9 mesh-only rules to order.
4. Fix upstream before any re-test: QuadriFlow open-mesh failures and remesh_qd non-manifold output cause 13 of the 24 misses.

Questions for the maintainer: (a) Is 25 min across two sessions available for design C? (b) Should the error band stay a hard gate, or become one more rule that C orders (11 of 34 priors lose to it)? (c) Should a prior ever identify a tool rather than a visual preference between outputs?

## 5. Reproduce
`python scripts/spikes/toposcore/postmortem_tq4.py results_v12.json pm.json` (no mesh needed); `run_rulecards_tq4.py results_v12.json out.json` (about 2 min, numpy + trimesh, candidates from the v1.2 run). Tests: `scripts/spikes/toposcore/test_rulecards_tq4.py`.

## 6. Pair tool as built (FYM-TQ5 + validation FYM-TQ5v)

Status: **built, not labelled.** Design C exists end to end; the owner has not labelled yet, so there is no ordering.

**Where.** Code under `scripts/spikes/toposcore/pairs/`: `build_pairs.py` (discover stored candidates, audit, score A1 + A2 + subdivision proxy, select pairs), `render_pairs.py` + `blender_render_pair.py` (sheets), `make_label_html.py` (the page), `fit_order.py` (the ranker), `rules_registry.py` (the 16 rules: A1 x9, A2 x3, B_subd x4, each with a direction and a difference threshold). Rule cards: `rulecards_a2.py` (A2), `subdivision_proxy.py` (B). Dataset, not tracked: `out/topo_pairs_v01/` = `label.html`, `sheets/P001.jpg..P120.jpg`, `pairs_manifest.json` (audit trail), `pair_scores.json` (what the ranker reads).

**The 120 pairs.** 100 primary pairs + 20 mirrored repeats (the same two meshes, left and right swapped, 22-107 sheets after the original; all in the second sitting). 33 public / synthetic models, no private name. Both sides of a pair are outputs for the same input and budget, from two different arms, each inside the error band (`mean_vis <= 0.035`; the two sides within `max(2.2x, +0.0015)` on `mean_vis` and `max(3.0x, +0.020)` on `haus_vis`), with no non-manifold edge. 31 distinct arm pairs; the most frequent arm (`quadriflow`) is in 37 % of the pairs, none above 40 %. Per rule, the number of primary pairs on which it differs: 15 of 16 rules 37-95; `R4_ngon_share` differs on 0 (no stored arm emits n-gons) and cannot be ordered from this set.

**How to label.** Open `out/topo_pairs_v01/label.html` in a browser via `file://` (a static file; it makes no network request, it loads only `./sheets/`). Per sheet: `A` = left, `B` = right, `=` = no preference; `1`-`6` an optional reason tag; `Space` / `Enter` / right arrow = next, `U` = next unlabelled. Progress is kept in the browser's `localStorage` and survives a reload; **Export labels.json** writes only `pair_id`, `choice`, `tag`. Two sittings of 60 (the page shows a checkpoint at 60); about 25 minutes. Sheets that are not a topology question (one side is a torn mesh rather than a solid: P005, P024, P046, and P067 borderline) should get `=`: `=` is counted as a label tie, not as a vote.

**How to fit.** `PYTHONPATH=scripts/spikes python -m toposcore.pairs.fit_order labels.json --scores out/topo_pairs_v01/pair_scores.json`. It fits nothing. Per rule it counts, over the labelled primary pairs on which the rule differs (a difference below the rule's threshold is a rule tie), how often the rule picks the owner's side: `agree / (agree + disagree)`, a 95 % Wilson interval, and a rank (rate, then interval lower bound, then number of decided pairs). A rule with fewer than 8 decided pairs is unorderable. Repeats are excluded from the agreement counts and give the labeller's flip rate (the share of mirrored pairs answered with the same *key*, which means the other mesh). The direction of every rule is fixed in `rules_registry.py`; a labeller who prefers the opposite scores 0 %.

**What is NOT claimed.** Nothing selects by a topology score until the owner has labelled, and after that the result is an ordering of the 16 rules by agreement with him on this set, not a score and not a selection rule: the ranker does not say which mesh is better. The pairs reuse stored candidates, so the 34 cases of section 1 are not a held-out set for it, and the set cannot order `R4_ngon_share`.

**Checks that the tool passes** (`scripts/spikes/toposcore/pairs/test_pairs.py`, `test_fit_order_synthetic.py`, `test_rulecards_a2.py`, `test_subdivision_proxy.py`; run in a venv with `scripts/spikes/requirements.txt`): the page works with real key events in a headless browser and exports only the three fields; no arm, recipe or model name in the page, the file names or the JPEG metadata; left / right is balanced per arm; the ranker recovers a labeller that follows one rule (rank 1), one that follows it with 20 % noise (rank 1, rate near 0.8), and reads nothing into a random labeller or one that always presses left; the Wilson interval equals scipy's. Mutants that flip a rule's direction, count a tie as agreement, or count a repeat twice are red.

**Blinding defects found and fixed in validation.** (1) The sheets painted back faces coral, and one arm (`b1_remesh_qd`) showed so much back-side surface that its sheets were identifiable from colour alone (8 of 16, no errors); the clay is now the same on front and back faces and the 120 sheets were re-rendered with identical cameras. (2) The builder's audit checks non-manifold edges but not connectivity, so a few pairs have a torn side (the four listed above); they are kept and marked here rather than silently dropped.
