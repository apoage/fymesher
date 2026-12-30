<!-- status-fragment: id=FYM-FS9; date=2026-12-15; title=FYM-FS9 head cage ladder + budget by need in scene mode (opt-in) -->
## FYM-FS9 the head as a cage ladder, the budget by need (scene mode, opt-in; 2026-12-15)

FYM-FS9 has not yet been independently validated. Scene mode only (`run.py --split parts`).

- `scripts/structure/terms/head_cages.py` + committed data `templates/human_head/cages/` (MIT, derived from
  ICT-FaceKit): a closed all-quad ICT head (inner lips trimmed and zipped, eyes capped keeping the inner lid ring,
  neck capped; 10,599 quads, 0 double walls at the scene gap) and a nested ladder by poly-chord + quad collapse
  (Daniels et al. 2008): 3,000 and 1,000 quads on target with 2 / 2 / 2 eye / mouth loops; the 250 and 60 targets stop
  at 635 and 325 quads (2 / 2 / 2 and 1 / 1 / 1 loops) and lose volume (54 % / 39 % of the fine head).
- `scripts/structure/scene_head.py`: the recognised head drawn as ONE closed cage in the exact union (no stitch;
  planes when the smallest cage does not fit), and the level budget split by one common error level over the parts'
  error-vs-triangles curves (Funkhouser & Sequin 1993, min-max form) with a benefit / cost fill of the leftover.
- Owner scene (out/owner_scene_v04): v1 1,500 lands on budget (1,496; FS8 1,134); silhouette IoU v1 0.9151 / 0.9693 /
  0.9734 (FS8 0.9216 / 0.9578 / 0.9758), v2 0.9086 / 0.9462 / 0.9518 (FS8 0.9027 / 0.9468 / 0.9571); eye / mouth loops
  2 / 2 / 2 at 6,000; head double walls WORSE than FS8 (v2 93 / 112 vs 18 / 62 at 1,500 / 6,000), from the coarse
  cages. Design: docs/design/HEAD_CAGES_v01.md.
