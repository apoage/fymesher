<!-- status-fragment: id=FYM-B3; date=2026-12-14; title=FYM-B3 Blender add-on: UV unwrap, consolidate, clean fill / keep_closed, function search, watertight result + Allow open -->
## FYM-B3 Blender add-on: the commands that landed since N1 (2026-12-14)

(Not the 2026-12-12 bake lane of the same id, which is recorded in [`FYM-B2`](FYM-B2.md).)

The add-on (`blender_addon/fymesher_blender`, new `cli_ops.py` + `commands.py`, panel "Unwrap, Consolidate, Clean,
Function Search") gained four operators:
- `fymesher.uv_unwrap` (`fymesher uv`, set 0 / 1, texture size, margin);
- `fymesher.consolidate` (`recipes/gallery/generated_consolidate.json`; the Quads variant runs
  `generated_consolidate_quad.json` at a budget when that file is in the checkout: it is not on main at 8afaf42);
- `fymesher.clean` (`clean.t210` `fill` minimal / refine / fair + `keep_closed`, through `run --attributes`);
- `fymesher.function_search` (opt-in, `scripts/structure/run.py --levels`, `--split parts`; greyed out with the
  reason when the checkout's Python cannot import numpy + scipy).

GLB exchange carries UV maps, materials (the source material is restored), the active colour attribute and the skin
(vertex groups + armature modifier). Every CLI operator stores and shows the watertight result; exit 3 is an error
naming what opened, and `Allow open` passes `--allow-open` (also added to remesh, preview and decimate with
fym_protect).

Tests:
- `blender_addon/tests/test_commands_v03.py`: 12 tests, no Blender, real CLI incl. a real exit 3.
- `blender_addon/tests/test_blender_v03.py` (`-m blender`): 21 checks in headless Blender 5.3.0 on
  `examples/quickstart/icosphere.obj` and a synthetic rigged cylinder; skin weights equal within 1e-6 after clean,
  consolidate and uv.

The Quads variant passed once with a temporary checkout holding lane FYM-GM2's recipe (193 faces, 189 quads at budget
400). User page: `docs/blender/ADDON_v03.md`; API: `docs/API.md` section 7, "FYM-B3 additions".
