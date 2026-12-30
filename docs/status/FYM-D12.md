<!-- status-fragment: id=FYM-D12; date=2026-12-17; title=FYM-D12 user guide onto main of 2026-12-17: BAKING and GENERATED_MESHES pages, inner parts kept by default, uv --wrap, quad budgets, second rate-distortion pass -->
## FYM-D12 user guide onto main (2026-12-17)

Merged the held guide lane FYM-D11 and brought `docs/guide/` to `main` bf46775c (merged last). Docs only; no Rust, no
cargo. New pages: `BAKING.md`, `GENERATED_MESHES.md`. Updated: `README.md` (map, how the guide is checked),
`EVERYDAY.md`, `BIG_MESHES.md`, `BLENDER.md`, `WHAT_IS_OPT_IN_AND_WHY.md` (new rows and a "defaults that changed" table),
`KNOWN_PROBLEMS.md` (3, 7, 9, 13 fixed; new 14, 28 to 30; a "finished on branches" list), `WHERE_THE_BITS_GO.md`
(second pass). Also `docs/STATUS.md` (inside the 250-line rule) and the hand-written README sentences.

How checked: the only CLI available was fymesher-0e9a1907 (older than `main`). It was run on the Khronos water bottle:
`uv` default, `--quad-loops`, `--developable` exit 0; `uv --wrap` exit 2 (unknown flag); `quad --budgets 250,1000,4000`
report has no `budgets_missed`; `decimate` exit 0. Everything that main added after it is read from the code and the help
snapshots in `crates/fymesher-cli/tests/snapshots/`, and marked "read, not run" in the pages. Python switches:
`bake.py --help`, `make_lods.py --help`, `route.py --help` were run.

Pending (named, not explained): quad fold fix (Q7b), generated-mesh consolidation at scale (GM3), `--source generated`
and the aggressive LOD route (KL1 / KL2), the function search on parts of a prop, `uv --wrap` on scans.

### Lines of docs/STATUS.md replaced by this lane (kept verbatim, scripts/docs/status_lost_lines.py)

```text
  bitmap packing; chart borders re-routed, worst-triangle stretch <= 1.1, 4-rotation packing), set 0 or a second set
  (Blender PBR bake, [`FYM-B2`](status/FYM-B2.md)), `scripts/lod/make_lods.py` (LOD chain, [`FYM-LOD1`](status/FYM-LOD1.md)).
| UV unwrap in Rust | no | `fymesher uv`, `uv.unwrap` | FYM-UV1, FYM-UV2 | yes (UV2v) |
| PBR bake (Blender) | no (a script) | `scripts/bake/bake.py` | FYM-B2 .. B4 | yes (B2v2, B3v, B4v) |
  `make_lods.py` were killed after 30 min on it (FYM-P4). `recipes/gallery/quad_hardsurface.json` exits 101 on a
  noise-free 200k fandisk (FYM-D3v; reproduced by FYM-D10).
```
