<!-- status-fragment: id=FYM-DC1v; date=2026-12-18; title=FYM-DC1v second-model validation of the plain fymesher decimate default: 18/0/2 vs old and 16/1/3 vs Blender on 10 unseen public models across 5 classes, 52/52 hard guards, 36/36 unchanged callers (2026-12-18) -->
## FYM-DC1v second-model validation of the plain `fymesher decimate` default: 18/0/2 vs old and 16/1/3 vs Blender on 10 unseen public models across 5 classes, 52/52 hard guards, 36/36 unchanged callers (2026-12-18)

Validated FYM-DC1 (`crease_deg` 60, `crease_weight` 0.5, `max_normal_turn_deg` 90, `stall_recovery` on) on a second
pre-registered 10-model public held-out set (`docs/research/dc1/heldout2_models.json`, 2 per class across CAD, scans,
generated, game props, organic; 0 overlap with DC1's train or first held-out set) at 5 % and 1 %: `new vs OLD` 18/0/2
(median 0.68x; every class improves: CAD 3/0/1 0.79x, scan 4/0/0 0.59x, generated 4/0/0 0.70x, game props 3/0/1 0.40x,
organic 4/0/0 0.71x; both losses are 1 % stalls where `old` stops at 2.1x and 3.5x the budget) and `new vs Blender`
16/1/3 (median 0.89x; `old vs Blender` 5/1/14, 1.16x). All 52 cells (20 + 32) exit 0, are `cmp`-identical at `RAYON 1`
vs `4`, keep 0 boundary edges in the written `.glb` file on all 26 closed inputs, and preserve signed volume sign.
Reproduced `arena-triposr-baby-penguin` @ 1 % (1.086x Blender) and tested DC1's turn-guard hypothesis with one ablation
(`--max-normal-turn-deg 180`: 1.112x, falsified). Verified 36/36 unchanged-caller invocations (6 each for
`builtin:decimate`, `decimate.qem`, `recipes/game/*`, `--work`, internal callers, legacy flags) + `arms.py` `qem`
`cmp`-identical to `main`. Wired CLI `--stall-recovery` default to `CLI_STALL_RECOVERY` and killed 2 own mutants
(`CLI_CREASE_WEIGHT`, `CLI_STALL_RECOVERY`). Default kept (`docs/research/dc1/DC1_DECIMATE_DEFAULT.md`).
