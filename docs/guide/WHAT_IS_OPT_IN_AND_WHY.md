# What is opt-in, and why

These switches were added between 2026-12-14 and 2026-12-16. They are all OFF unless you ask for them: with the switch itself, a build feature, an environment variable, or a
choice that implies it (`--source generated`, `--route aggressive`, a purpose); the rows say which. The visibility
pre-pass is the one exception that is on by default. Each one was
measured. The third column gives the measured reason it is not the default. The rule behind most of these
decisions: a switch becomes the default only if it loses nowhere by more than 1 dB on held-out models.

`--params` is a JSON string on the command. `--set step.key=value` sets a key on a `fymesher run` recipe step.
Details for every key: `docs/API.md`.

| switch | what it does | why it is not the default (measured) | turn it on when |
|---|---|---|---|
| `decimate --prepass on` / `auto` | fast grid-clustering first stage before the decimation | 2x the error on sharp hard-surface edges; one 20 M hard-surface case ended with exit 3; no gain below 4 M (2 M: 9 s direct; 12-18 s with the pre-pass in earlier runs) | the first cut of a 5-50 M scan (20 M: 71-78 s against 120 s, 1.7 GB against 2.8 GB) |
| `voxel`, `quad`, `clean`, `run --prepass on` / `auto` | the same first stage on those commands | `voxel`: on three of seven 5 M test cells thin wires, struts and sheets disappeared or split (up to 2.2 % of the model's size); `quad`: Hausdorff error x3.5 on an 8 M test; `run`: refused with `--attributes`. They stay off | `voxel` / `quad` on a 20-50 M input you cannot reduce first and where thin parts do not matter |
| `visibility --prepass` (default `auto` above 4 M faces for the summary only) | the same first stage | this is the one place it is on by default: 7 of 7 held-out cells within 0.0011 hidden-area share at 0.21 to 0.62x the time. Off with `--scores`, `--glb` or `-o` | `--prepass off` when you want exact per-face scores |
| `clean --params '{"close":"outer"}'` | keeps closing until the mesh is watertight (erode + re-fill, forced last fill, one outer skin) | opt-in so default outputs stay byte-identical; on the 17 M scan it took 33 min instead of 21 min. No quality loss was found (watertight 14 to 17 of 18 public models) | you need a closed result |
| `clean --params '{"close":"outer","close_skin_arrangement":true,"close_resolve_fill_crossings":true}'` | two extra steps of the closing: re-cut the skin where parts cross, and re-fill forced fill faces that cross other faces | with both on, the 17 M reference ends closed in 7 parts instead of 8 at 3.9 GB peak, but the first version of these steps broke the closed result once, so they stay off and `close: outer` is byte-identical to before | you want fewer pieces after `close: outer` and can afford the memory |
| `uv --wrap` | fewer, larger islands: seams only on creases and hidden edges, cut further only where stretch passes the bound; also on scans and messy meshes (singular edges paired, scan-noise handles to the default charts, feature lines filtered, wrap charts merged) | worst-triangle stretch Linf 3.0 against 1.1 for the default; 1 M-face scans take 13 to 15 min or time out; islands on 16 unseen models 1,050 -> 304 (median), packing 0.572 -> 0.660, but the stretch fails the 1 dB-class rule for a default | smooth props and scans where fewer seams matter more than worst-case stretch; not on very large scans |
| `fymesher bake --cage survey` | a per-vertex cage measured from the high mesh | won up to +7.9 dB on one prop, lost more than 1 dB on a scan and on a generated double shell; the default `auto` is a uniform 2 % cage | thin parallel walls, such as radiator fins (+2.16 dB lit in the test) |
| `fymesher bake --backend gpu` (needs a build with `--features gpu`) | once the GPU is set up, the correspondence rays of every map run as WebGPU compute (a hit on an alpha-MASK cut-out texel is traced again on the CPU); the hemisphere rays run on the GPU only when AO, bent normal or thickness is requested and the high mesh has no alpha-MASK cut-outs | 88 more crates in every build for a gain only on those three maps (3.9x to 12.8x); plain maps gain nothing; tested on one NVIDIA card and software Vulkan, not on AMD or Intel. What happens when the GPU is missing or fails: see "Bake back ends" below | many AO / thickness bakes at 4k and above |
| `bake.py --double-sided on` | the baked material is always double-sided (the old behaviour) | the default `auto` carries single-sided from the source: a bust +7.39 dB, a bunny +3.43 dB, worst closed-prop loss 0.44 dB | you want the old bytes |
| `FYMESHER_DECIMATE_TIES=key\|length` (environment) | forces the order in which zero-cost collapses are taken, on every decimation in the process and at any size: `key` = the old edge-key order, `length` = shortest edge first | changes output bytes. Without the variable, shortest edge first is used only where the caller asks for it (`fymesher decimate`, `decimate.qem`, `decimate.qem_vis`, the unguarded `remesh` pre-decimation) AND the mesh that enters the decimation has 20,000 faces or more (counted after any pre-pass). Other callers (`decimate --work`, the guarded `remesh` pre-decimation, the multipart decimation) use the key order. When the variable is set, one stderr line per process announces it and each decimation records `tie_order` / `tie_order_source` in its internal stats (not every command's report prints them); any other value prints one warning and is ignored | reproducing an older build's output |
| `clean --params '{"fill":"refine"}'` / `"fair"` | hole patches refined to the mesh density / also smoothed into the curvature (keeps creases on `main`) | `fair` loses more than 1 dB on 4 held-out scan / generated meshes (coastal rock scan +6.78 dB, a bust +1.97 dB) | smooth organic scans; CAD-like holes that a crease crosses |
| `make_lods.py --inner-parts drop` / `drop-from:3` (LOD3 and higher drop) / a list as long as the chain (`keep,keep,drop,drop`); `route.py --inner-parts drop` (alias `--keep-inner-parts off`); `clean --params '{"inner_parts":"drop"}'` | lets deliberate closed inner parts (a bulb, a bottle's liquid, screws) go with the hidden faces, per LOD or for the whole mesh | the default is conservative (`keep`). The policy is not a promise that parts are removed or preserved: what you get depends on which candidate wins, and `--source`, `--route` and `--purpose` can also set it. See "Inner parts: who decides" below | higher / far LODs (`drop-from:N`), outer-shell-only targets, AI-generated meshes with nested junk |
| `clean` `keep_closed: true` | restores regions where the clean opened a closed input | costs time and memory (17 M scan: 28 min and 5.8 GB, plain clean 21 min and 2.5 GB); the default path now has its own closed-input retry | generated meshes in the consolidation recipe (it uses it) |
| `clean` `orient_closed: true` | keeps the orientation of closed parts (visibility may drop, never flip, them) | measured only as the automatic retry (closed input that would come out open: 4 of 6 public cases fixed, +27 % to +99 % time) | you see flipped faces on a closed input |
| `clean` `cut_sheets: true` (with or without `--attributes`) | cuts glued-together sheets of a game bake mesh into separate parts (it runs after `cut_nonmanifold` but does not need it) | changed 12 of 48 public cells (all better), but it is a new code path; kept opt-in. Not to confuse with `cut_nonmanifold`: under `--attributes` a `clean.t210` recipe step turns that one on by itself, unless the step sets it or uses `close: outer` / `force`; `cut_sheets` is never turned on by itself | keep-UV decimation stalls on a bake mesh made of crossing parts (budgets 0 to 3 of 15 on the hard test props) |
| `generated_consolidate.json` recipe | AI-generated mesh -> one closed outer skin | drops everything inside the skin: eyeballs, bottle liquid, a lamp bulb, an inner box; caps open bowls | generated meshes made of overlapping closed parts |
| `generated_consolidate_quad.json` recipe | consolidation, then quads that close every small handle | closes real holes larger than a quad edge on high-genus meshes (50 of 50 such holes destroyed in a test; one model 90x worse) | generated meshes only |
| `quad --params '{"close":{"noise_quad_edges":2}}'` | closes tunnels narrower than 2 quad edges before quadding | held-out 11 better / 42 same / 1 worse, the worse one by 2.43 dB; can close designed small holes on CAD parts; up to 7x slower on one large mesh | generated meshes full of pinholes |
| `quad` `guide.align_integer` | snaps quad lines to guide rings | measured negative: 0 of 7 test models at 2500 tris (main: 1 of 7) | do not |
| `uv --max-stretch-linf 1.3` | allows more stretch per triangle | the default 1.1 was chosen for low stretch; 1.3 gives fewer islands (49 to 30.5 median) | you want fewer, larger islands |
| `uv --developable` | flat stretch-1 unfolds of planes, cylinders and cones | held-out 13 better / 8 tied / 3 worse, but 22 cells more than 1 dB worse, 21 of them island count (CAD set 64 -> 100, 16-model set 49 -> 133) | hard-surface parts |
| `uv --quad-loops` | charts follow the edge loops of a quad mesh | held-out 1 better / 16 tied / 7 worse; islands 54 -> 165 on the quad set; the 2-overlap defect it once had is fixed (60 of 60 cells exact) | the texture must follow quad loops |
| `uv --upright` / `--up-axis` | quarter-turns each chart so world up is +V | held-out 4 / 8 / 12: packing is worse (0.65 -> 0.60 on CAD) | tiling or directional textures |
| `uv --stack-symmetric` | stacks the mirror half on the first | breaks unique baking (both halves write the same texels); 2.45x time on generated models | assets that are meant to share texels |
| `route.py --consolidate auto` / `on` (`--source generated` means `on` unless `--consolidate` is given) | `auto`: the generated-mesh consolidation candidate may be added when its signal fires; `on`: the signal is treated as fired on every input. Either way the candidate is added only under the conditions in "Consolidation: when the candidate is added" below, and it is one more candidate, not a guaranteed winner | its signal fired on 8 of 24 meshes that are not generated; consolidation destroys inner parts | generated meshes, through the router |
| Blender preference **Old mesh bridge (slow)** (or env `FYMESHER_LEGACY_BRIDGE=1`) | goes back to the old bridge: OBJ text for the geometry, Blender's glTF exporter / importer for the attribute boxes | it is 6 to 10x slower; kept only to compare. With it off, the add-on still uses the glTF exporter for an object with a deforming armature and the glTF importer when the native reader cannot take a GLB's materials; quad results are OBJ either way | never, unless a result differs |
| `seam_mode: "free"` / `"slide"` (keep-UV decimation) | UV seams may vanish / slide along the surface | free: opens seams on some models (a hat: 9 opened seams at the 4 % and 1 % budgets), the texture of vanished charts is lost; slide: one held-out loss | free: you will re-bake anyway; slide: the budget is just missed |
| recipes `recipes/attrs/game_multipart_attrs.json`, `game_outer_skin_attrs.json`, `game_outer_skin_crumbs_first_attrs.json` | keep-UV decimation per piece / after an outer skin | reach the budget on synthetic many-piece atlases (6 of 6) but 0 to 3 of 15 on real game bake meshes | many-piece textured props |
| `diagnose --self-intersections` / `--visibility` / `--uv-overlaps` | slower extra checks | 2.1x the time of `info` (self-intersections); mirrored atlases overlap on purpose (UV) | before a cleanup you do not trust |
| `--progress <target>`, or env `FYMESHER_PROGRESS` (the flag wins) | JSON-lines progress on every CLI subcommand; `make_lods.py` and `route.py` have their own `--progress` and set `FYMESHER_PROGRESS` for the CLI calls they make | off (neither the flag nor the variable set) = no output change; overhead within noise (+2.8 % / -2.2 %) | any long run, any UI |
| `--allow-open` | exit 0 even when a closed input became open | the rule protects you from silently broken meshes | you accept an open result |
| `route.py --families +structure` | lets the function search compete in the router | 0 wins / 16 ties / 0 losses on 16 held-out routes, but 18x slower | never by default; for experiments |
| `structure/run.py --split parts` | scene mode: split into parts, describe each | worse than the default on 4 of 4 public models; the test scene fails its pass line | multi-part CAD scenes, experiments |
| `structure/run.py --families +brep_patches` | lets analytic patches bounded by feature curves compete | declines organic and non-manifold inputs; fine on CAD (fandisk: closed, silhouette IoU 0.993-0.996) | CAD-like parts |
| `quad --params '{"extract":{"oriented_projection":true}}'` | quad vertices, the LOD fold test and untangling use the face's own oriented sheet, so quads stay on their own wall of a thin part | nested-mess cells: self-intersections sweatshirt 10,000 0.211 -> 0.025, bust 2,500 0.193 -> 0.088 (up to 9.85 dB better); but one open foliage cell is 4.61 dB worse in visible error, so it fails the default rule | nested or double-walled closed meshes whose quads fold through the wall |
| `structure/run.py --regions partial` | a welded component the search cannot explain as a whole also gets plane / cylinder / cone / sphere regions inside it, redrawn from their own boundary | 0 wins / 12 ties / 3 losses against plain decimate on 5 unseen held-out models (5 W / 5 L / 20 T on the 12 public models); wins on an impeller, loses up to 3x on a pinion | CAD with large ruled surfaces at mid budgets, tried case by case |

## Bake back ends: what happens when the GPU is missing or fails

`--backend` is `auto` by default. The back end is chosen for each atlas, so a `--udim` bake chooses it again for every
tile and a note below can appear once per tile.

- Build without the `gpu` feature: `auto` and `cpu` bake on the CPU without a message; `gpu` prints
  `note: GPU bake stage not compiled in (build with --features gpu); falling back to CPU` and bakes on the CPU.
- Build with the `gpu` feature, `--backend cpu`: the GPU is never touched.
- `--backend auto`: no usable adapter, or the device request fails: CPU, **no message**. An error while setting up
  (for example a high mesh too large for 4 storage banks): one `note: GPU stage unavailable (...); falling back to CPU`
  line, then CPU.
- `--backend gpu`: a set-up error prints the same `GPU stage unavailable` note; no adapter or a failed device request
  prints `note: no usable WebGPU/Vulkan GPU (no adapter available, or the device request was refused); falling back to CPU`. Both then bake on the CPU.
- After the GPU is set up there is no fallback: an error while tracing on the GPU ends the bake before any map is
  written, and the command exits 2. Maps already in the output folder from an earlier run are not removed.

The `--backend` help text ("automatic 1-line CPU fallback") is broader than this: `auto` can fall back silently, and a
tracing error does not fall back.

## Inner parts: who decides

`make_lods.py`:

- Route: `--route` if given, else `aggressive` for `--source generated`, else `auto`.
- Inner parts: `--inner-parts` if given, else `--source` (`generated` drops, `authored` keeps), else the route
  (`aggressive` drops), else `keep`. An explicit `--route` therefore beats the route that `--source generated` would
  pick, and `--source` beats the route's own default. Examples: no hints = `auto` / `keep`;
  `--source generated` = `aggressive` / `drop`; `--source generated --route auto` = `auto` / `drop`;
  `--source generated --inner-parts keep` = `aggressive` / `keep`; `--source authored --route aggressive` =
  `aggressive` / `keep`.
- `--route aggressive` without `--source generated` runs the authored-asset guard and refuses when the route would drop
  visible parts.
- The aggressive route cleans with `close: outer` (plus `inner_parts: drop` for a drop LOD). If that clean exits 3
  (the closed-input rule), it is retried without `close`; if the retry also fails and the input is watertight, the
  input is used as the skin. So the skin is not always a single `close: outer` result.
- Only the aggressive skin and the bake candidate see the setting: the bake candidate passes the LOD's policy (and a
  `--source` other than `auto`) to `route.py`. The keep-UV candidate never receives it.

`route.py`:

- Policy: `--inner-parts` or its alias `--keep-inner-parts` (if both are given and disagree, the run is refused), else
  `--source` (`generated` drops, `authored` keeps), else the purpose files, else `keep`. With several `--purpose`
  names the purpose result is `drop` only if every one of them drops (`low_poly` drops, `static_prop` keeps). So
  `--source authored --purpose low_poly` keeps.
- `drop` given as a switch: the winner is not checked at all.
- `drop` from `--source` or a purpose: the winner is checked only to label it; if it lost inner parts it is recorded as
  `interior_dropped_by_design` and still wins.
- `keep`: a winner that lost inner parts is rejected and the next candidate is tried. If none is left, a fallback can
  pick the candidate that kept the largest share of them, or else one that lost them (with a warning on stderr).

## Consolidation: when the candidate is added

- Mode: `--consolidate` if given, else `--source` (`generated` = `on`, `authored` = `off`), else `off`.
- Nothing happens with `--no-arbiter`, or when the back end cannot measure the signal.
- `auto` adds the candidate when the signal fires; `on` treats the signal as fired. It is still skipped when the
  purpose does not allow the `consolidate` family, or when the same arm is already a candidate.
- Safety net, independent of the inner-parts policy: when the added candidate has an output file and the back end can
  count layers, its closed inner parts are compared with the input's. If the input has at least one and the candidate
  has fewer (or its count is unknown), the candidate gets a guard reason that the keep fallback above does not lift.
  If the input count is unknown, the net gives no verdict.
- An added candidate competes like the others; it can lose.

## Defaults that changed since the last version of this page

| default | before | now | why (measured) |
|---|---|---|---|
| `clean` and the router, deliberate inner parts | dropped with the hidden faces | policy **keep** (`inner_parts: keep`) when nothing else sets it; `drop` is the opt-in, per LOD in `make_lods.py`. The router's purpose files set it only when no switch and no `--source` does (`static_prop` keeps, `low_poly` drops; repeated `--purpose` drops only if every purpose drops). A policy is not a guarantee: see "Inner parts: who decides" | validated by a second model on 30 fresh models (12 deliberate props, 10 generated); the keep-or-drop test is geometry only, so a generated mesh with one buried part is flagged but not told apart from a deliberate one |
| `diagnose` plan | a `clean` that could delete a bulb; a recipe that did nothing on a one-body double shell | keeps inner parts (with a caution) and names no step that changes nothing | the step-must-change test in the code runs every step the plan can name |
| `fymesher bake --cage` | `survey` | `auto` | survey lost more than 1 dB on two inputs and no bound fixed it |
| `bake.py` alpha mode | copied from the source material | chosen from the baked alpha (`OPAQUE`, `MASK 0.5`, `BLEND`) | gas stove +18.2 dB lit PSNR, cash register +11.5 dB |
| `bake.py` double-sided | always on | from the source (`--double-sided auto`) | see the row above |
| `fymesher bake` gutter (`--margin-px`) | 8 px at every size | **16 px at `--size 1024` and above** (8 below; `--margin-px` still overrides; the Blender add-on keeps passing 8) | mip 1 to 4 bleeding equal or better on 231 of 231 cells (8 models x 3 sizes x 11 maps), 0 hit texels changed, seam renders better on 15 of 15 views (up to +11.7 dB); the old 8 px was mip-3 safe only |
| `decimate.qem_vis`, unguarded `remesh` pre-decimation | old tie order | shortest edge first when the mesh entering the decimation has 20,000 faces or more (as `fymesher decimate` and `decimate.qem` already did); `FYMESHER_DECIMATE_TIES` overrides it at any size | a noise-free CAD input that panicked now runs (207 k fandisk: exit 101 -> exit 0 in 20 s) |
| router `--wt-preference` | `banded` | `absolute`, with a guard for open inputs | R7v: 0 wins / 40 ties / 0 losses on 40 fresh models and the open-input attacks |
| `uv` guarantee | checked with a tolerance | exact on the written 2^-24 grid, with a bounded fallback | 60 of 60 unseen public models pass with the default and with each of the four opt-in switches (before: 57 of 60, three exit 2) |
