<!-- status-fragment: id=FYM-FS12; date=2026-12-16; title=FYM-FS12 function search: wrong shape on khr-lantern fixed + output guard (2026-12-16) -->
## FYM-FS12 function search: wrong shape on khr-lantern fixed + output guard (2026-12-16)

`scripts/structure/run.py` (spike engine, the `--budget` default) emitted a WRONG shape with exit 0 on khr-lantern
(FYM-RD1 open question 1: post and beam missing, the base repeated at the chain links). Cause: `analyse_structure`
labelled the components on the welded mesh in memory; `emit_from_analysis` reloaded the welded OBJ, which
`common.save_obj` writes with vertices renumbered by first reference, and labelled them again: other ids, so the
repetition group (5 chain links) and the analytic term pointed at the base, the post and the beam. Node transforms
were applied correctly. Fix: the analysis stores its per-face labels (`face_comp`) and the emission uses them
(`structure_arm.face_components`); older analysis caches are refused. Lantern 250 / 1,000 / 4,000: mean silhouette
IoU 0.27 / 0.36 / 0.36 -> 0.90 / 0.995 / 0.997, every one of 17 parts present.
New: an output guard on every engine (`scripts/structure/output_guard.py`): an emitted level whose mean silhouette
IoU is < 0.5 (FSv's part line), whose visible mean distance is > 2.5 (terms.ACCEPT_LOSS) x the level's length
unit, or that misses input parts carrying > 5 % of the visible area (bench `COMPONENT_COVERAGE_DELTA`) is DECLINED
(exit 10), never returned as `ok`. On FSv's 120 ground-truth runs, FS10's 8 and FS11's 6 models it turns 0 of 133
`ok` results into declines; it declines all 3 pre-fix lantern outputs. docs/API.md section "FYM-FS12 additions".
