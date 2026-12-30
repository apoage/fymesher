# fymesher add-on: the Mesh panel (FYM-B4, 2026-12-14)

View3D > Sidebar (`N`) > **fymesher** > **Mesh**: the top panel of the tab. It works on the active object. The older
panels (guides / preview, attributes & Geometry Nodes, the FYM-B3 tools) follow below it, collapsed.

**Verified headless only.** Everything below ran in `blender -b --factory-startup` (Blender 5.3.0, Python 3.13.13):
the suite `blender_addon/tests/blender_b4_suite.py` (26 checks) and an install of the zip into a throw-away config.
Nobody has opened this panel in a Blender window yet. Drawing, redraw while a job runs, clicking Cancel and dragging
a slider with Live on were NOT seen on screen. The first-use walk below is that missing test.

## Layout

The top row has **Check** and the CLI version, then **Side by side**, **Wire** and **Source**, then **Allow open**. One
box follows per operation. A box header holds the box name (click it to open or close the box), **Live** and **Run**.
Under the properties: `running 3.2 s` + **Cancel** while a job runs, the error if it failed, else the last result line.

| box | properties | what runs |
|---|---|---|
| LOD chain | Levels (%) `50,25,10,4`, Route auto / keep-uv / bake / best | `scripts/lod/make_lods.py` (needs the checkout) |
| Quad remesh | Target faces (quads), Solver greedy / flow / QuadriFlow, Mode, Use guides | `fymesher quad` (route A); QuadriFlow: `recipes/gallery/quad_quadriflow.json` |
| Voxel remesh | Target faces | `fymesher voxel --faces N` |
| Decimate | Use ratio + Ratio (of the triangles) or Target triangles, Keep UVs, Protect weights (if `fym_protect` exists) | keep UVs: `fymesher run --attributes` with the LOD chain's keep-UV recipe; else `fymesher decimate [--weights]` |
| Clean / fill | Hole fill minimal / refine / fair (default fair), Keep closed (default on) | `clean.t210` through `fymesher run --attributes` |
| UV unwrap | UV set 0 / 1, texture size, margin | `fymesher uv` |
| Consolidate generated mesh | Variant Surface / Quads, Budget | `recipes/gallery/generated_consolidate*.json` |
| Function search levels | Levels `min,300,3000`, Split parts | `scripts/structure/run.py --levels` (opt-in; needs numpy + scipy) |
| Auto (router) | Purpose static_prop / low_poly, Budget (triangles), Want quads | `scripts/router/route.py`; the result line starts with the winning recipe |

Every run makes a **new** object next to the source and never changes the source. The name says what made it and how
many faces it has: `Suzanne_quad_480f`, `Suzanne_voxel_2000f`, `Suzanne_dec_890f`, `Suzanne_auto_400f`. LODs are
`Suzanne_LOD0..n` in the collection `Suzanne_LODs`. The result line reads like `189 faces, 99 % quads, WATERTIGHT,
1.8 s`. `OPEN n` counts boundary and non-manifold edges, with vertices at the same position merged.
`(budget N not reached)` means the CLI stopped above the target and said so.

## Tuning: Live

Turn on **Live** in a box. A change to any value of that box re-runs it 0.6 s after the last change. A drag is one
run, not one run per step. A change during a run kills that run first. The new result **replaces** the box's previous
Live result and keeps its place, so you can move it aside and keep tuning. Results made with **Run** while Live is off
are never replaced.

Runs are asynchronous: a subprocess in its own process group, polled by a timer every 0.1 s. Blender stays usable
while one runs. **Cancel** kills the whole process group, including the Blender bake that the LOD chain may start, and
deletes the job's temp folder. Above **Live: max input faces** (preferences, default 200,000) Live switches itself
off and says why. Run still works on any size.

## Preferences (Edit > Preferences > Add-ons > fymesher)

| setting | default when empty |
|---|---|
| fymesher executable | `$FYMESHER_BIN`, then `fymesher` on PATH |
| fymesher checkout (recipes, LOD chain, router, function search) | `$FYMESHER_REPO` |
| Python for scripts (numpy + scipy) | `$FYMESHER_PYTHON`, `<checkout>/.venv/bin/python`, `python3` |
| QuadriFlow executable | `$FYMESHER_QUADRIFLOW`, `quadriflow` on PATH |
| Timeout (s) / Memory cap (GB) / Live: max input faces | 900 / 16 / 200,000 |

**Check** (here and at the top of the panel) runs `fymesher --version` and `fymesher modules --json`. It lists what is
available: QuadriFlow (the CLI must be built `--features quadriflow`, the executable found, the recipe in the checkout),
the function search, the LOD chain and the router. The QuadriFlow solver works only with a CLI built that way. The
default build lists 24 modules without `quad.quadriflow`.

## First use: 10 steps (Blender 5.3 on Linux)

1. Build the CLI: `cargo build --release -p fymesher-cli` (add `--features quadriflow` for the QuadriFlow solver).
2. Edit > Preferences > Add-ons > Install from Disk > `out/addon_v04/fymesher_blender.zip`, then tick **fymesher**.
3. In the add-on's preferences set **fymesher executable** (`target/release/fymesher`), **fymesher checkout** (the repo
   folder), and **Python for scripts** (`<repo>/.venv/bin/python`). Press **Check**. Expect `version: fymesher 0.0.1`
   and `available` on the LOD chain, router and function search lines.
4. Add > Mesh > Monkey, press `N`, open the **fymesher** tab. The **Mesh** panel is on top and shows `Suzanne: 500
   faces`.
5. **Voxel remesh**: Target faces 2000, **Run**. Expect `Suzanne_voxel_2000f` and `2,000 faces, WATERTIGHT` (seen
   headless on the monkey, 0.2 s).
6. **Quad remesh**: Target faces 400, Solver greedy, **Run**. Then turn **Live** on and drag Target faces: one new
   result about 0.6 s after you let go, replacing the last one. Try Solver **flow** too.
7. **Decimate**: Ratio 0.5, Keep UVs on, **Run**. On the monkey expect `(budget 484 not reached)`. Its default UVs have
   856 seam edges and keep-UV decimation stops at 890 triangles; the CLI says the same. Untick Keep UVs and it reaches
   484.
8. **Clean / fill** (fair, keep closed): the monkey's eye holes are filled. Headless result: `930 faces, WATERTIGHT`.
9. **LOD chain** with `50,25,10,4`: four LODs + LOD0 in `Suzanne_LODs`. On the monkey keep-UV LODs stop at 890 (same
   reason as step 7; the line says `target missed`). On a textured glTF model the auto route can pick the bake instead.
10. **Auto (router)** with budget 400, then **Side by side** and **Wire** to compare everything. Click a result and
    press **Source** to get back to the monkey. Start a LOD chain and press **Cancel** while it runs: the line says
    `cancelled` and no new object appears.

Report what looked wrong: a panel that does not redraw while a job runs, a Live run that never fires, an object in the
wrong place.

## Known limits

- The router puts its own `prlimit --as=12 GB` on each CLI call. If Blender itself was started under a lower hard
  address-space limit, the router box stops with a message that says so. A normal Blender start has no such limit.
  In the headless suite (started under the mandated 10 GB `prlimit`) the router box was therefore tested with a
  stand-in for `route.py`. The real router command line runs on the real CLI in `test_meshing_b4.py` (icosphere,
  budget 400, winner `builtin:decimate`, 1.9 s).
- Live keys are `<object name>|<box>`: renaming the source while a job runs loses that job's result.
- Results made inside a timer callback are not on Blender's undo stack.
- The in-process `import fymesher` path is not used by this panel (CLI only).

## Tests

- `blender_addon/tests/test_meshing_b4.py` (12 tests, no Blender): every command line; levels and target parsing;
  result lines; the capability check; the keep-UV recipe equal to the LOD chain's. Real CLI: voxel, decimate, quad
  greedy + flow, and the router.
- `blender_addon/tests/test_live_b4.py` (8 tests, no Blender): debounce with a fake clock (a burst gives one run); a
  change during a run kills it and restarts; Cancel; error display; real processes (the process group, including a
  grandchild, killed; work dir removed; timeout; memory cap kept under an existing hard limit).
- `blender_addon/tests/test_blender_b4.py` (`-m blender`): the headless suite. Every box on the monkey and the
  icosphere, QuadriFlow when a `--features quadriflow` CLI and the executable are given. Live: two quick changes give
  exactly one result, and the running first process is killed. Live replace keeps the transform. Cancel leaves no
  process group and no temp dir. Also the face-count guard, exit 3, the compare helpers, and no leftover temp dirs.
