# Known problems

Open defects on `main`, each with a way to see it. "Reproduced for this guide" means the command was run again for
this page, with the result shown. Everything else is quoted from earlier [test reports](../status/INDEX.md).
All test models are public: the Khronos glTF samples, Kenney, the Stanford and Poly Haven scans, and fandisk.
Supply your own copies for the commands below: `scan.glb` (your scan), `firetruck.glb` (Kenney fire truck),
`lantern.glb` (Khronos lantern), `fandisk.obj` (the original CAD mesh) and `flat2m.glb` (its noise-free
subdivision to about two million faces).

## Big meshes

**1. `close: outer` ends closed, but not as one piece.** On the 17.4 M-triangle reference scan the result has 0
open edges, but 8 or 9 separate closed parts. Some crossing pairs (thin folded flaps of 110 to 202 faces) fail the
skin union. 157 of the forced fill faces still cross other faces. The mesh passes the WATERTIGHT rule, but it is not
free of self-intersections.
See it: `fymesher clean scan.glb -o c.glb --params '{"close":"outer"}' --report r.json`, then `components_after` and
`rounds[].forced_pierced_tris` under `close` in `r.json`. Reproduced for this guide on a 0.9 M-face stand-in scan
(2026-12-27): `watertight_check.watertight` true, 0 open edges, 2 closed parts.

**2. `--prepass` on hard-surface meshes.** The error on sharp edges doubles (2 M: 1.81e-4 to 3.76e-4; 8 M: 2.70e-4
to 5.17e-4). On a 20 M hard-surface synthetic mesh the output had one non-manifold edge and exit 3.

**3. (Fixed.) `diagnose`'s plan used to name a `clean` that deleted deliberate inner parts.** Today `clean` keeps
deliberate inner parts by default (`inner_parts: keep`), and the plan names a `clean` that keeps them (with a caution
line) or names no step at all when no command of this tool changes the finding (a one-component double shell, such as
a thin generated bowl, is listed as unaddressed). A one-body closed scan with noise gets `clean` with `close: outer`
in the plan. On the Khronos barn lamp the old plain `clean` left 7,436 faces (the part inside was deleted); the new
plan keeps it (7,716 faces). Still true: the "deliberate" test is geometry only, so a generated mesh with one buried
part (the 'generated-shell' rule) is only flagged, and two public props were flagged wrongly in the check. Read
`route_signals` anyway. Re-run for this guide on a stand-in with a deliberate inner part (2026-12-27): the plan's
`clean` step carries the caution and keeps the part.

**4. The closed-input retry costs time.** When a closed input would come out open, `clean` runs again: +27 % to
+99 % time on the public models where it fired, and about +25 min estimated on a closed 17 M input. 2 of the 6
public closed models that used to break still come out open (exit 3).

**5. Big generated-mesh consolidation and the LOD script time out.** On the 17 M scan,
`generated_consolidate.json` was killed after 30 min at 8.5 GB, and `make_lods.py` after 30 min before consolidation was updated. The `skin.self_shell` step and a pre-skip of deep-hidden faces made the recipe scale on a 1.96 M-face
model (126 s at 462 MB), but the 17 M scan was not re-measured and the reference model still ends open
with the recipe. Reduce first.

**6. ETAs for `clean`, `remesh` and `voxel` are poor**, and their coarse loops stop by the 0.5 s watchdog rather
than at a checkpoint (still within about 0.7 s). `kill -9` can leave `.fymesher-tmp-*` files.

## UVs

**7. (Fixed.) The unwrapper's guarantee failed on one model at its original scale.** The public Kenney fire truck, converted to `.glb`, exited 2 and wrote nothing:

```bash
fymesher uv firetruck.glb -o firetruck_uv.glb  # exit 2 before the fix, exit 0 now
```

```text
fymesher: uv: guarantee failed after repair rounds: 4 flipped, 8 overlapping, 0 out of [0,1]
```

The cause was not the scale itself. Zero-area and sliver triangles could flip when their UVs were rounded to f32, and
the repair re-packed the whole atlas, which moved other charts. Now the run succeeds at every scale tested,
with 0 flipped and 0 overlapping by an exact check.

**8. (Fixed.) `uv` could report 1 flipped triangle while its help says 0.** Reproduced for this
guide on the Khronos lantern: exit 0, `"flipped": 1, "overlapping": 0` in the report. The written file had 0 flipped
triangles: the count was left over from the first packing round, which the repair round fixed (`repair_rounds: 1`).
The report now gives the written atlas's counts (`"flipped": 0`) and the repaired ones separately
(`"flipped_repaired": 1`), and lists 3D-degenerate faces under `degenerate_faces` (their written UV area
is also guaranteed `>= 0`).

```bash
fymesher uv lantern.glb -o lantern_uv.glb
```

**9. (Fixed.) `uv --quad-loops` could write overlapping triangles and still exit 0.** On the Khronos Cesium milk truck
the old report said `"overlapping": 2`. The new exact check runs on every switch: 60 of 60 held-out cells of
`--quad-loops` came out with 0 flipped and 0 overlapping. (reported, not re-tested)

**10. Keep-UV decimation cannot go below the UV layout's floor.** This is by design. The run stops and prints a
`keep-UV floor` line. Measured floors: 1.3 % to 12.5 % of the input faces on public scanned and generated models.
On real game bake meshes made of crossing parts, budgets are reached in 0 to 3 of 15 cells. Below the floor, re-bake
(the LOD chain does it). Reproduced for this guide (2026-12-27): target 50 on a textured stand-in stops at 356 faces
with the floor line, exit 4.

**11. A format change mirrors existing UVs.** The attribute writers carry UVs raw between `.glb` (V down) and `.obj`
(V up), so going from one format to the other mirrors existing UVs. New UVs from `fymesher uv` are written correctly.
One exception: `uv` converts a set 0 it keeps because a material samples it (`.obj` or `.ply` in, `.glb` out).
Reproduced for this guide (2026-12-27): `uv model.obj -o out.glb --set 1` on a mesh with no textured material keeps
set 0, and its `vt 0.1 0.1` comes out as `TEXCOORD_0` (0.1, 0.1), which in a `.glb` is the mirrored place (0.1, 0.9
is the same place).

**28. `uv --wrap` costs worst-triangle stretch, and is slow on scans.** It is opt-in because worst-triangle stretch
grows (Linf up to 3.0 against 1.1 for the default), which fails the rule for a default. It no longer
falls back on scans: small handles of scan noise go to the default charts and the rest wraps (a squirrel scan: 1,631
islands of the default, 936 with `--wrap`, 88 % of the surface wrapped; a bust: 677 -> 225; a Kenney washer-dryer with
271 duplicated triangles: 572 -> 29). It still costs time: 19 to 33 s per scan against 3 to 8 s, and 1 M-face scans
take 13 to 15 minutes or time out. A merge of two wrap charts is refused when the union's bounding rectangle grows more
than `wrap.merge_max_bbox_growth` (1.1) over its parts. Read `report.wrap.wrapped_area_share` (median 0.97 on 24
public models) to see how much was wrapped.

## Quads

**12. (Fixed on `main`.) A gallery quad recipe crashed on noise-free CAD meshes.** Reproduced for this guide (exit
101, internal error):

```bash
cargo run --release -p fymesher-core --example bigmesh_gen -- fandisk.obj 200000 0 1 fandisk200k  # (not run by the guide check: needs cargo; the check builds this input itself)
fymesher run recipes/gallery/quad_hardsurface.json fandisk200k.glb -o qh --set budget.tris=5000  # exit 101
```

```text
fymesher: internal error (please report; the input may be unsupported): index out of bounds: the len is 46988 but the index is 4294967295
```

Fixed: a closest-point query that matched nothing now returns no result instead
of the face id 4294967295. Its record: a noise-free 207k-face fandisk exits 0 and the result is watertight. On a
1.92 M-face noise-free CAD stand-in the same recipe exits 0 (2026-12-27).

**13. (Fixed.) `quad --budgets` with the smallest budget first used to return one size for every LOD.** Any order works
now: the chain runs from the largest budget down and `lod<k>` is the k-th budget you gave. A LOD outside 0.9 to 1.0 of
its budget is reported (`budgets_missed` in `quad_report.json`, `budget_miss` on that LOD, one line on stderr); the exit
code stays 0 unless the LOD has more than 1.1 x its budget, which exits 4 (`--allow-over-budget`: 0). Known misses: a mesh already smaller than the budget band (bunny at 2,500 and 750 gave 0.79 and 0.70 of
the budget) and a small cylinder test mesh without symmetry (264 of 300). Re-run for this guide (2026-12-27):
`--budgets 800,2000` on a stand-in gives lod0 in the 800 band and lod1 in the 2000 band.

**14. Large quad budgets are faster, not fast.** The ring collapse and the triangle walk now check a try from the faces it
touches. Same output bytes; armadillo at 32,000 triangles went from 948 s to 130 s, 16,000 from 167 s to 56 s. Above
about 64,000 triangles the triangle-pairing walk still dominates and was not made linear. (reported, not re-tested)

**15. Quads with guides can come out with a non-manifold edge**: `fymesher quad --guides` on fandisk at 1500 gave 1
non-manifold edge (exit 3).

**16. Guide rings do not become clean edge loops.** They reach the output as edge chains that turn and pass poles.
The opt-in `guide.align_integer` did not fix it.

**17. The flow solver and QuadriFlow are not ready to be defaults.** Flow: less regular than needed (14 of 27 cells
against 18 needed), 6 to 146x slower. QuadriFlow: 2 of 18 closed inputs came out open, and one open 38-part model got
10 vertices thrown outside its box.

**18. Reading the quad `.obj` back can report 1 non-manifold edge** that the `.glb` of the same LOD does not have.
The cause is how the `.obj` n-gons are split into triangles on load.

## Generated meshes

**19. Consolidation destroys deliberate inner parts** (eyeballs, liquid in a bottle, a lamp bulb, an inner box) and
caps open bowls flat. That is why it is opt-in: the recipes now say `inner_parts: drop` out loud, while plain `clean` and
the router keep inner parts. Reproduced for this guide (2026-12-27): the recipe on a stand-in with a deliberate inner
part returns one part and the inner part is gone.

**20. Open inputs can come out more open.** The watertight rule only protects closed inputs, so an open input can end
with more open edges and exit 0. The measured case, a generated hat (6 open edges in, 837 out), is closed by the
`generated_consolidate*` recipes since `seal_zip`; plain `clean` without the flag is unchanged. The price
on the hat: hidden surface 2.2 % -> 3.9 %, self-intersecting pairs 4 -> 21, which no check refuses. One model (a fox)
stays 4 closed parts, because its parts do not touch.

## Function search

**21. Validated and not validated parts.** A second model checked the core search: 120 of 120 independent test
ladders were in budget and watertight, and the exact shape family was found 87.5 % of the time on clean inputs (55 %
with noise). NOT validated: the template family, the UVs from the search (`scripts/structure_uv/`), the patch family
(unit tests only), and the curve / repeat terms.

**22. The function search's `spike` engine can emit a wrong shape.** On the Khronos lantern (budgets 250, 1,000, 4,000)
the output had no post and no beam and the base repeated 3 times (silhouette error 0.36 to 0.39). Found by the
rate-distortion study; an output check that declines instead of emitting a wrong shape is on `main` now. Checked for this guide with the default engine (`--levels`): on the lantern it returned the
right parts (component coverage 1.0). `--budget` uses the `spike` engine, which needs a venv with `manifold3d`
(`scripts/spikes/requirements.txt`); it was run for this guide on a box stand-in (2026-12-27, the repo `.venv` has
`manifold3d`: exit 0), not on the lantern. (reported, not re-tested)

**23. The test scene does not pass yet.** Scene mode finds 4 of 5 parts on the sculpted variant (the canister
is declined). Bevel error is 12 % (needs < 3 %). The silhouette at 1500 triangles is 0.947 (needs >= 0.984). The
head is fixed: a recognised human head is drawn as one closed quad cage from a nested
ladder (56 / 246 / 984 / 3,000 quads, 90 to 95 % of the head's volume), so head IoU is 0.95 / 0.93 and the head's
double walls are 0 at every level (before: 39 % / 54 % volume, up to 62 double walls). The scene's other double walls
remain.

**24. Subtractive terms** (holes, pockets, slots) are found on all 60 synthetic test parts but accepted on none of 6
public CAD parts.

## Baking

**29. The two bakers differ in known ways.** `fymesher bake --cage survey` (opt-in) won up to 7.9 dB on one prop but
lost more than 1 dB on a scan and on a generated double shell; the default `auto` is the same 2 % cage as
`bake.py`. The default gutter (16 px at 1024 and above, 8 px below) is safe to mip 4 (mip 3 below 1024); smaller
mips need a wider `--margin-px`. The GPU stage is built only with `--features gpu` and was tested on one
NVIDIA card and on a software Vulkan, not on AMD or Intel. Direct BCn / KTX2 export is not built.

**30. `bake.py` limits that come from Blender.** The Cycles normal bake can differ by one step in one texel between
runs, so "byte-identical" holds up to that. A `normalTexture` scale above 1 and explicit non-MikkTSpace tangents on the
high mesh are not followed exactly (31 dB and 19 dB agreement in the synthetic tests). Between 99 % and
99.6 % two-level alpha, the choice between `MASK` and `BLEND` can change with the texture size.

## Loading and Blender

**25. (Fixed on `main`.) Mirrored glTF nodes loaded inside out** in the plain commands (correct under `--attributes`).
Fixed (mirrored, negative-determinant nodes flip winding for the default loader too);
re-run for this guide (2026-12-27): scale- and matrix-mirrored nodes come out of plain `decimate` watertight with the
mirror applied.

**26. Not carried under `--attributes`:** glTF morph targets (dropped with a warning) and tangents (readers
recompute them). `quad`, `voxel` and `remesh` carry no attributes at all. Reproduced for this guide (2026-12-27): a
stand-in with one morph target keeps the base mesh and prints the drop warning.

**27. Blender: the router box needs a memory limit of at least 12 GB**, because `route.py` sets its own 12 GB limit.
The default job timeout of 900 s is too short for a full clean of a 17 M scan. The quad path of the Consolidate
operator may import the `.obj` without the Y-up to Z-up turn (suspected, not confirmed).

## Fixed since the last version of this page

- **`decimate` crawling on dense, exactly flat meshes.** A noise-free 2 M-face split of fandisk took 886 to 1,248 s to
  reach 100k. Reproduced again for this guide on build 770254b: 1.86 M faces to 100k in 10.8 s, exit 0 (the
  independent run took 6.5 s). Details: [BIG_MESHES.md](BIG_MESHES.md#step-3-reduce).

  ```bash
  fymesher decimate flat2m.glb -o flat_100k.glb --target-faces 100000   # 1.86 M faces, exactly flat: seconds now
  ```

- **Blender: "big meshes are not on `main`".** The file mode, reduced import, Diagnose overlay, End closed, pre-pass and
  progress bar are on `main` now ([BLENDER.md](BLENDER.md)).

- **`quad` exiting 3 with a non-manifold LOD on thin and folded inputs.** Since 2026-12-18 `quad`
  refuses the collapse, doublet and strip-walk steps that traded zero-area faces for non-manifold edges, so the
  squirrel scan at 20,000 faces and a cleaned buddha at 10,000 and 50,000 exit 0 with 0 non-manifold edges; default
  meshes are byte-identical wherever the old output was valid. When the working copy is a thin double shell `quad`
  prints one `quad: hint:` line: run `fymesher clean` first or choose a finer budget. Keeping quad vertices on their
  own wall of a thin part is opt-in (`--params '{"extract":{"oriented_projection":true}}'`): it cuts self-intersections
  on nested shells but costs up to 4.6 dB visible error on open foliage cards, so it is off by default.

## Landed on `main` since the last version of this page (read, not run)

One line each; the pages named have the how-to. The quad fold fix (above); generated-mesh consolidation at scale
(`skin.self_shell`, problem 5; [GENERATED_MESHES.md](GENERATED_MESHES.md)); `--source generated` with the aggressive
LOD route ([GENERATED_MESHES.md](GENERATED_MESHES.md)); the function search on parts of a prop
(`run.py --regions partial`, opt-in: ties on generated props, loses on exact CAD with fillets, so it stays off by
default; [EVERYDAY.md](EVERYDAY.md#function-search-opt-in-for-cad-like-and-simple-shapes)); the head cage ladder in scene mode (problem 23);
`uv --wrap` on scans (problem 28); the internal baker's gaps (normal maps on `TEXCOORD_1..3`, one UDIM height scale,
alpha-masked highs, 16 px gutter at 1024 px and up; [BAKING.md](BAKING.md)). Problems 19 and 20 stand as written.
