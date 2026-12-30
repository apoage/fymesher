<!-- status-fragment: id=FYM-FS9b; date=2026-12-18; title=FYM-FS9b low head cages by a global re-layout (scene mode data) -->
## FYM-FS9b low head cages that reach their budget (scene mode, opt-in; 2026-12-18)

FYM-FS9b has not yet been independently validated. FS9 merged onto main first; default mode
byte-identical (crate, barrel, desk, helmet at 300 / 1,500 / 6,000).

- `scripts/structure/terms/head_relayout.py`: cage_60 and cage_250 are LAID OUT again instead of collapsed: a box-grid
  quad layout (one-cube polycube) with cuts on the eyes, mouth, nose base and brow, eye / mouth sockets (concentric
  quad rings = edge loops), ray-mapped onto the closed fine head (ears dropped) and refit (Hoppe et al. 1993).
  cage_1000 = cage_250 split once + refit. 56 / 246 / 984 quads, 90 / 94 / 95.5 % of the fine volume, loops
  1 / 1 / 1, 2 / 2 / 2, 4 / 5 / 5, 0 double walls (FS9: 325 / 635 / 1,000 quads, 39 / 54 / 87 %, 68 / - / 73).
- Owner scene (out/owner_scene_v05): head double walls 0 / 0 / 0 on v1 and v2 (FS8 v2 0 / 18 / 62); v2 1,500 one
  component; v1 6,000 draws cage_1000. NOT better: v2 6,000 draws cage_250 (438 head triangles; FS9 1,976): the
  common error level is set by the residual and cage_250's mean error is already under it. Design:
  docs/design/HEAD_CAGES_v01.md (FYM-FS9b section).
