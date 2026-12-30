# scripts/structure/subtractive_bench: the FYM-FS7 evidence for the `cut` term family

The `cut` family (`scripts/structure/terms/subtractive.py`) is a host term minus negative primitives: through and blind
holes, counterbores, rectangular pockets and slots, spherical dimples, chamfer cuts and V-grooves (wedges). Method,
sources and results: `docs/research/FS7_SUBTRACTIVE_TERMS_v01.md`.

Ground truth is built WITHOUT the term code (manifold3d booleans of analytic solids). Needs an own venv with numpy,
scipy, trimesh, manifold3d (the repo venv has no manifold3d) and the fymesher CLI.

| Step | Command | Writes |
|---|---|---|
| 20 GT shapes (clean) | `python gen_shapes.py OUT/shapes` | `<name>_clean.obj`, `gt.json` |
| noise + voxel variants | `python make_variants.py OUT/shapes FYMESHER` | `<name>_noise.obj` (isotropic remesh + 0.2 % noise), `<name>_voxel.obj` |
| search + GT match | `python eval_search.py --shapes OUT/shapes --variant clean --rows OUT/search_clean.jsonl` | one row per shape |
| level ladder | `python run_ladder.py --shapes OUT/shapes --variant clean --cli FYMESHER --out WORK --rows OUT/ladder_clean.jsonl` | run.py `--levels min,300,3000 --no-csg-hint`, `fymesher info` + `dist` per level |
| table | `python summarize.py OUT` | `OUT/table.md` |
| negatives | `python negatives.py --rows OUT/negatives_rows.jsonl --convex-dir OUT/convex MESH...` | 0 accepted cuts expected |
| public models | `python public_bench.py --cli FYMESHER --out WORK --rows OUT/public_rows.jsonl MESH@BUDGET...` | structure vs decimate vs router |

A GT cut counts as recovered when a found cut of the same kind sits at its place (axis line within 3 % of the
diagonal) and every parameter is within 3 % (`gt_match.py`); a shape is recovered when every cut is and the counts are
equal.
