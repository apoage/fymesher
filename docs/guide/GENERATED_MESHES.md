# AI-generated meshes: what the tool does with them today

A mesh from an image-to-3D generator is not a modelled mesh. This page says what the tool sees in one, what works on
`main` today, what does not, and what that means for a game prop. One screen; the details are linked.

## Which path for which generated mesh (measured)

Replace `mesh.glb` with your generated mesh and `N` with your target face count.

Numbers: 12 public generated models x budgets of 5 % and 1 % of the faces (24 cells), against
Blender 5.3 Decimate and Voxel Remesh + Decimate, quality = `bench-score` mean_vis (lower is better). It was run with
the CLI of `4efdc9df`, before the new plain-`decimate` default; the router arm there is `route.py` with its
candidate recipes, not that default. Every count and ratio below is recomputed
from GEN1's saved per-cell rows; where GEN1's own summary disagreed with its rows, the rows win. Only the first four rows' example commands were re-run on `ac00fe8f`, on the model named in the row at its **1 %**
budget (exit 0, result checked with `fymesher info`; no mean_vis re-measured); the other rows' numbers are the original
GEN1 run. `R` = `recipes/gallery/generated_consolidate_decimate.json`, run as
`fymesher run R mesh.glb -o out --set budget.tris=N` (the result is `out/out.glb`). `route.py` needs the CLI:
`--fymesher <path to the fymesher binary>` or `FYMESHER_BIN` (without either it exits 2).

| kind of generated mesh | run | expect | measured on |
|---|---|---|---|
| single closed prop | `fymesher decimate mesh.glb -o lod.glb --target-faces N` (or `scripts/router/route.py --in mesh.glb --budget N --out routed --fymesher <cli>`) | watertight, 1 component, on budget; the router is as good as Blender Decimate or better (mean_vis 7.1e-4 vs 7.7e-4 at 5 %, fox); Blender Voxel+Dec is about 3x worse. On the closed props of GEN1 (fox, sf3d-tshirt) the router delivered at both budgets; where it refuses (exit 3, see the limits), use `R` | spar3d-fox 24,356 -> 244 faces (1 %): watertight, 1 component; `decimate` and `route.py` both exit 0 (re-run on `ac00fe8f`) |
| open garment (open borders) | `R` | closed (watertight, 1 component); the router default keeps it open at 5 % and exits 3 at 1 %; Blender Decimate opens it further (3 components) | unilat3d-tshirt 14,394 -> 144 (1 %): watertight, 1 component, 0 boundary edges (re-run) |
| two-layer shell / double wall, the layers separable | `R` | the only fymesher path that removes the hidden layer: hidden surface 38 % -> 0.5 % (5 %) / 0.2 % (1 %); mean_vis 1.1x (5 %) / 1.6x (1 %) lower than Blender Decimate and 2.5x lower than the router at 1 %; Decimate, the router and `make_lods --source generated` keep the 38 % | trellis2-bowl 290,218 -> 2,902 (1 %): watertight, 1 component (re-run) |
| multi-part (several closed or open parts) | `R` | the parts are unioned into one closed skin at the same error as plain decimation; **drops everything inside the skin** | nerdy-bear 19 parts -> 794 faces, 1 component; ornate-harp 8 parts, open -> 3,254, watertight, 1 component (both 1 %, re-run) |
| 2-layer garment with an inner layer | `R` (the least-hidden fymesher path, but not a fix) | 22 to 25 % of the surface stays hidden in every fymesher path; `R` leaves the least hidden surface (24 % vs 25 % for the router at 5 %), while the router has the lower mean_vis (6.9e-4 vs 9.1e-4; both closed); Blender Voxel+Dec leaves 10 % (5 %) / 6 % (1 %) | trellis-sweatshirt 50,802 -> 2,540 (5 %); GEN1 only |
| many parts and a double shell (hundreds of components) | Blender Voxel Remesh + Decimate won here; `fymesher voxel mesh.glb -o out.glb --faces N` is the fymesher counterpart (not measured on this model) | `R` ends open (exit 0, 2 % hidden, mean_vis 7.4e-5 at 5 %); Blender Voxel+Dec was the only path that was watertight with a low error (3.6e-4 at 5 %, 0.2 % hidden); `make_lods --source generated` is watertight (3 components) but 20x worse than Blender Voxel+Dec at 5 % (5.8x at 1 %) | trellis2-baseball-hat 320 components, 281,256 -> 14,062 (5 %); GEN1 only |
| huge (> 5 M triangles) | `R`, with `--progress stderr`; see the limits | the opt-in `skin.self_shell` step makes it scale (1.96 M faces in 126 s at 462 MB) | not in GEN1; see "What does not work yet" |
| textured LODs with maps | `make_lods.py --source generated` | geometry always watertight (24 of 24 cells) but 1.1 to 2.2x worse mean_vis than `R` at the same budget on the 12 delivered non-hat cells (the hat, delivered at both budgets: 21x at 1 %, 99x at 5 %), and **a LOD is delivered on only 7 of 12 models** (see the failures) | GEN1 arm C |

Totals over the 24 cells: `R` (the consolidate + decimate arm) made a mesh on 24/24, watertight on 22/24 (not the
hat), on budget on 24/24; against Blender Decimate 16 wins / 7 ties / 1 loss (tie = mean_vis ratio 0.98 to 1.02; the
loss, ornate-harp at 5 %, is 2.1 % off; the watertight results there are `R` and Blender Voxel+Dec, which has 2
components and 12x the mean_vis); against Blender Voxel+Dec `R` has the lower mean_vis on 24/24 cells (ratio 0.09 to
0.84, median 0.25), but on the hat Voxel+Dec is still the better path because `R` stays open. The router default
alone: 18 of 24 meshes, 12 watertight. Blender Decimate: 8 of 24 watertight, 22 of 24 on budget; on the hat it floors
at 20,246 faces and cannot reach the budget. The "kind" column is not detected for you: `fymesher diagnose` reports
the components, boundary loops and double-shell share that tell which row fits.

### Known limits (what the scorecard found failing)

Every exit other than 0 of the 12 models: 16 of the 72 fymesher cells (no crash, no timeout on a mesh command):

- `route.py` exit 3 `no_candidate_passed`, 6 of 24 cells; honest refusals, every candidate failed a guard and the best
  failing mesh is kept as `routed_best_failing.glb`: unilat3d-tshirt at 1 % (normal deviation 47.0 to 58.7 > 45
  degrees), trellis-bowl at 1 % (vertex-noise guard), trellis-sweatshirt at 1 % (normal deviation 47.6 to 68.4 > 45;
  back-facing share 0.22 to 0.33 > 0.2), baseball-hat at both budgets (5 %: boundary edges 118 to 758 above the allowed
  14.6, components up to 1,259 > 320; 1 %: candidates above the budget or failing the boundary / normal guards),
  unique3d-cat at 1 % (sliver share 0.10 to 0.22 > 0.053). Use `R` for these.
- `make_lods.py --source generated` exit 1, 10 of 24 cells (the 5 models below at both budgets): `bake.py exit 2:
  refused: high model has no base-colour texture; vertex / flat colour baking is not implemented`. Geometry and UVs are
  made, no LOD file is written. Models without a base-colour texture (hi3dgen-bowl, nerdy-bear, ornate-harp,
  monarch-butterfly, unique3d-cat) cannot use this route today; use `R` for geometry.
- Two-layer shells whose layers are one folded wall are fixed only where the layers are separable; the sweatshirt keeps
  its inner layer (22 to 25 % hidden). The 320-part hat ended open with `R` in this scorecard; since `seal_zip`
  `R` closes it (the table above is not re-measured).
- The router default does not consolidate unless `--consolidate auto|on` or `--source generated` is given: on these 12
  models consolidation never fired (0 of 24 router cells); the router chose among its candidates, which included a voxel
  remesh followed by decimation (2 of 18 winners, both on the closed fox and sf3d-tshirt at 1 %). It is not plain
  decimation, and these numbers do not credit the router's quality to plain `decimate`.
- Huge references: the open GM4 work. Consolidation of very large generated references ends watertight but can keep a hidden
  inner surface; that is not fixed on `main`, and the reference model still ends open with the recipe.
- The voxel path (`fymesher voxel`) is experimental; this page gives no voxel numbers beyond the
  Blender Voxel+Dec ones above, which are Blender's, not fymesher's.

## What a generated mesh looks like to the tool

- **Double shells.** The generator makes a second skin a hair below the first, or two overlapping copies. Faces point
  both ways, so the mesh is thick where a model would be a single sheet. `fymesher diagnose` reports it under `layers`
  and `route_signals.double_shell_area_share`.
- **Buried parts.** Closed pieces sit inside the body: some are mistakes, some are meant (eyeballs, a bulb, liquid in a
  bottle). The tool cannot always tell them apart, because the test is geometry only (`route_signals.inner_parts`,
  `inner_part_components`). It flags a generated shell separately, but only as advice.
- **Unwelded patches.** Many closed parts that overlap, open borders that nearly touch, tiny holes through thin parts.

Start with `fymesher diagnose mesh.glb`: it names the body, lists the findings and gives the commands to run, in order
([BIG_MESHES.md, step 1](BIG_MESHES.md#step-1-look-first-info-diagnose)). A double shell that is one single part (a thin
bowl) is still reported by `diagnose` as "unaddressed"; that is no longer true of the consolidation
recipes (their `skin.self_shell` step removes the inner layer), only of `clean`, `close: outer` and `voxel`.

## What works on `main` today

| you want | run | note |
|---|---|---|
| one closed skin, nothing inside | `fymesher run recipes/gallery/generated_consolidate.json mesh.glb -o out` | zips borders, unions the parts into one outer skin, cleans. On 11 of 12 public generated models the result was watertight. **Drops everything inside the skin** and caps open bowls |
| the same, then quads | `recipes/gallery/generated_consolidate_quad.json ... --set budget.tris=5000` | closes every small handle; quad share rose from 0.74 to 0.90 (a harp) and 0.66 to 0.83 (a butterfly) |
| a closed mesh without a union of parts | `fymesher clean mesh.glb -o c.glb --params '{"close":"outer"}'` | keeps deliberate inner parts; may end as several closed pieces on a big scan |
| let the router decide | `python3 scripts/router/route.py --in mesh.glb --budget 3000 --out routed --consolidate auto` | the arm runs when `diagnose` finds a double shell or buried cavities and **no** deliberate inner part; off by default; `--consolidate on` forces it |
| keep the inner parts (default) / drop them | `clean --params '{"inner_parts":"drop"}'`, `route.py --inner-parts drop`, `make_lods.py --inner-parts drop-from:3` | keep is the default (`make_lods.py` with `--route aggressive`, which `--source generated` selects, drops by default); drop is the aggressive result, and `--purpose low_poly` chooses it by design |
| LODs of a generated prop, the aggressive line | `python3 scripts/lod/make_lods.py --in mesh.glb --out DIR --source generated` | `--source auto` (default) keeps the output and only prints `looks generated: try --source generated`; `generated` = inner parts dropped, consolidation on, the aggressive LOD route (clean skin with closing, decimate, new UVs, bake); `authored` forces the conservative line; an explicit `--route` / `--inner-parts` wins over the hint. The route exits 2 on an authored multi-part asset when the clean skin loses silhouette or box; `--source generated` lifts that guard. The game's 2 % missed-texel gate is not met (ray misses 6.6 to 17.9 %) |

The consolidation recipes name `inner_parts: drop` themselves, so they stay the aggressive route on purpose.

A generator hint is on `main` too: `scripts/router/route.py` and `scripts/lod/make_lods.py` take
`--source generated|authored|auto`, and `make_lods.py --route aggressive` is the aggressive LOD route for generated props.

## What does not work yet

- **Consolidation at scale.** The opt-in `skin.self_shell` step removes the hidden inner layer of a one-component
  folded double shell and makes the recipes scale (a 1.96 M-face model cleans in 126 s at 462 MB); the
  reference model still ends open with the recipe. The 17 M-face scan case is not re-measured for this page.
- **One-part double shells** (a thin generated bowl): on `main` the recipe's `skin.self_shell` step removes the inner
  layer (a public generated bowl: hidden surface share 0.38 -> 0.005, watertight, one component); plain `clean` still
  leaves it unchanged.
- **Open generated meshes** can come out more open (exit 0, because the watertight rule only protects closed inputs). The
  measured case, a hat (6 open edges in, 837 out), now ends closed: the consolidation recipes set `clean.t210`
  `seal_zip`, which fills a long narrow slit with its minimum-area triangulation. It costs hidden surface
  (hat: 2.2 % -> 3.9 %) and self-intersections (hat: 4 -> 21 pairs; not gated by any check). One fox stays 4 closed parts (the `triposg-fox`, not the `arena-spar3d-fox` of the GEN1 numbers above, which is one component).
- **Quads after consolidation** need the `_quad` recipe; plain `quad` on a consolidated mesh got worse.

## The honest state for game props

Generated meshes can be made closed, and the recipes get them to one skin, but the tool does not turn a generated prop
into a clean game asset by one command. The project is parked for game props (the router passed 0 of 5 test props against the gate) ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md), problems 19 and 20).
What you can rely on: `diagnose` to see what is wrong, `clean` with `close: outer` for a closed result with inner parts
kept, consolidation when you accept losing everything inside, and `make_lods.py --source generated` for the aggressive LOD line.

Commands
are the ones in [EVERYDAY.md](EVERYDAY.md#generated-meshes-consolidate-into-one-closed-skin-opt-in), run there; the
`--consolidate` flag is read from `scripts/router/route.py --help`.
