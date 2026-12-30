# Why the quad arm got worse after consolidation (FYM-GM2, 2026-12-14)

Question (lanes GM1b, H1): after `recipes/gallery/generated_consolidate.json` the quad arm at 5,000 triangles is worse on
two public generated models (harp quad share 0.88 -> 0.74, irregular 0.36 -> 0.53; butterfly 0.84 -> 0.66, 0.25 ->
0.55). H1 refuted "sliver seal fills". The goal is to improve quad quality by closing generated meshes.

**Answer.** Consolidation does not add anything the quads choke on; it removes the trigger of a repair the quad arm was
doing on the raw input. `quad`'s S1c handle closing (`crates/fymesher-core/src/close.rs`, mode `auto`) runs when the
input has ANY open boundary edge, or when `(|chi - 2 c| / 2) x close.tris_per_handle (40) > smallest budget`. The raw
harp has 4 open edges, the raw butterfly 466, so S1c voxel-closes their ~30 sub-quad tunnels (genus 37 -> 1, 28 -> 2)
before the cross field. The consolidated skin is closed and its 30 / 28 handles cost 1,200 / 1,120 triangles < 5,000,
so S1c stays off and the tunnels reach the field: 698 / 679 singularities instead of 427 / 332, and the extraction loses
the quads (by-stage table). The tunnels were in the generated meshes already (raw main part genus 37 / 28); consolidation
did not make them.

**Fix (opt-in, recipe-level, no Rust change).** `recipes/gallery/generated_consolidate_quad.json` = the consolidation
recipe followed by `quad.route_a` with `close.tris_per_handle: 0` (the plain genus trigger: S1c runs when the skin has more
than 3 handles). Harp 0.90 / 0.27, butterfly 0.83 / 0.26 (raw 0.88 / 0.36, 0.84 / 0.25), visible mean error lower than
both raw and consolidated; harp 3x faster (70 -> 25 s). CLI equivalent: `fymesher quad in.glb --out d --budgets N --params
'{"close":{"tris_per_handle":0}}'`. Default unchanged (see "Default").

Everything below: main 98365fd release CLI, `quad --budgets 5000`, scripts in `scripts/quads_after_consolidation/`
(`run_models.sh`, `run_synth.sh`, `synth.py`, `tables.py`, `input_change.py`, `genus_parts.py`, `qf_arm.py`), raw
outputs and tables in `out/genmesh_v03/` (not tracked). `mean_vis` = `bench-score` visible mean distance / bbox diagonal
against the raw input (100k samples). Arms: `g` greedy default; `f` `integer_solver: "flow"`; `gA` greedy + `close.mode:
"always"`; `gT` greedy + `close.tris_per_handle: 0` (= the recipe); `gO` greedy + `close.mode: "off"`.

## 1. Reproduce (6 models: GM1b's two regressions + 4 that stayed equal or improved)

| model | side | arm | quad | irr | mean_vis | comps in | chi in -> after S1c | bnd in | S1c ran | field sing. (Euler min) |
|---|---|---|---|---|---|---|---|---|---|---|
| harp | raw | g | 0.88 | 0.36 | 8.54e-4 | 8 | -59 -> 0 | 4 | yes | 427 (0) |
| harp | raw | gO | 0.69 | 0.57 | 1.40e-3 | 8 | -59 | 4 | no | 657 (276) |
| harp | con | g | 0.74 | 0.53 | 9.10e-4 | 1 | -58 | 0 | no | 698 (232) |
| harp | con | gT | **0.90** | **0.27** | **7.73e-4** | 1 | -58 -> 0 | 0 | yes | 319 (0) |
| butterfly | raw | g | 0.84 | 0.25 | 2.73e-4 | 12 | -34 -> -4 | 281 | yes | 332 (16) |
| butterfly | raw | gO | 0.66 | 0.57 | 3.38e-4 | 12 | -34 | 281 | no | 692 (168) |
| butterfly | con | g | 0.66 | 0.55 | 3.32e-4 | 1 | -54 | 0 | no | 679 (216) |
| butterfly | con | gT | **0.83** | **0.26** | **2.70e-4** | 1 | -54 -> -4 | 0 | yes | 328 (16) |
| nerdy-bear | raw / con | g | 0.91 / 0.90 | 0.24 / 0.26 | 1.61e-4 / 1.64e-4 | 19 / 1 | 32 / -4 | 0 | no / no | 244 / 228 |
| trellis2-bowl | raw / con | g | 0.79 / 0.82 | 0.42 / 0.42 | 3.84e-3 / 3.24e-3 | 4 / 1 | 8 / 2 | 0 | no / no | 16 / 16 |
| trellis2-hat | raw / con | g | 0.92 / 0.89 | 0.22 / 0.25 | 7.35e-4 / 7.17e-4 | 2148 / 1 | 3079 / -60 | 5546 / 837 | yes / yes | 67 / 214 |
| triposg-fox | raw / con | g | 0.86 / 0.85 | 0.40 / 0.46 | 2.39e-4 / 2.32e-4 | 11 / 4 | 18 / 4 | 0 | no / no | 677 / 717 |

(`chi in` / `comps in` / `bnd in` are S1c's own numbers on its input, after `quad`'s pre-decimation.) `gT` on the other
four: bear, bowl, fox = identical to `g` (fewer than 4 handles: S1c stays off); hat = identical (open: S1c ran anyway).
`gA` (always) also helps where there are no handles: bowl 0.82 / 0.42 -> 0.89 / 0.28, mean_vis 3.24e-3 -> 6.23e-4 (its
restored thin double wall is merged); fox 0.85 / 0.46 -> 0.89 / 0.32 (mean_vis 2.32e-4 -> 3.28e-4); bear 0.90 -> 0.92.
Fox: every `fox` quad run exits 3 (watertight rule: 1 non-positive-volume component; pre-existing, H1 saw it too).

**Flow** (`f`; pure-quad): harp raw 1.00 / 0.08 vs con 0.98 / 0.12; butterfly 0.99 / 0.07 vs 0.99 / 0.16 (same
mechanism, smaller in quad share because flow outputs quads anyway). `fT`: harp 1.00 / 0.06 (mean_vis 2.12e-3 vs
1.06e-3 con `f`); butterfly: flow tears on the S1c surface and the closed-input greedy safety net takes over
(`tear_fallback: true`, result = `gT` 0.83 / 0.26). The recipe uses greedy.

**QuadriFlow** (upstream executable `810b7a0` run directly, `-f 2500`; the `quad.quadriflow` module needs a
`--features quadriflow` CLI, not built here): not affected. Irregular share raw / con: harp 0.105 / 0.098, butterfly
0.126 / 0.111, bear 0.042 / 0.047, trellis2-bowl 0.014 / 0.016; hat raw no output (rc 0, empty), con 0.028. Its outputs
are open on the harp and butterfly (12-118 boundary edges): it does not keep the tunnels either, it tears them.

## 2. What changed in the input (raw -> consolidated)

| model | comps / Euler / boundary / non-manifold edges / faces (raw) | (consolidated) | main part genus raw -> con | new edges (cut / fill / zip) and their dihedral > 35 deg |
|---|---|---|---|---|
| harp | 8 / -59 / 4 / 0 / 325,378 | 1 / -58 / 0 / 0 / 254,660 | 37 -> 30 | 818 new edges (6 new vertices), 513 > 35 deg |
| butterfly | 12 / -34 / 466 / 0 / 353,186 | 1 / -54 / 0 / 0 / 351,486 | 28 -> 28 | 0 new vertices (zipper snaps only) |
| nerdy-bear | 19 / 32 / 0 / 0 / 79,516 | 1 / -4 / 0 / 0 / 79,196 | 3 -> 3 | 0 |
| trellis2-bowl | 1 / 5 / 0 / 3 / 290,218 | 1 / 2 / 0 / 0 / 290,212 | 0 -> 0 | 0 |
| trellis2-hat | 317 / 1040 / 0 / 3386 / 281,228 | 1 / -196 / 837 / 0 / 129,051 | 355 -> 98 | 156, 125 > 35 deg |
| triposg-fox | 11 / 18 / 0 / 0 / 1,525,644 | 4 / 4 / 0 / 0 / 1,520,256 | (> 400k faces: not run in python) | - |

(`fymesher info --weld 1e-6`; genus per part `genus_parts.py`; new edges `input_change.py`.) No handles were created:
the genus of the main part stays or drops. Share of all edges with dihedral > 35 deg (the quad arm's `feature_angle`):
harp 0.035 -> 0.043, butterfly 0.021 -> 0.021, bear 0.026 -> 0.024, bowl 0.007 -> 0.007: the new seams are few. What
the quad arm sees differently is only the S1c decision (table 1, column "S1c ran").

**How small are the tunnels.** S1c grows the closing radius 1, 2, 3 cells (cell = 0.6 % of the diagonal; harp cell
0.0077, the lattice spacing is 0.020). Harp consolidated: chi -58 -> -16 at 1 cell, -12 at 2, 0 at 3; butterfly -54 ->
-4 at 1 cell. So 21 of the harp's 30 and 25 of the butterfly's 28 handles are gaps under ~3 cells (about one quad edge):
topological noise in the sense of Wood et al. 2004, not designed holes. Dose-response on the consolidated meshes
(`close.mode: always`, `max_close` 1 / 2 / 3): harp genus 30 / 9 / 7 / 1 -> quad 0.74 / 0.82 / 0.83 / 0.90, irregular
0.53 / 0.38 / 0.36 / 0.27; butterfly genus 28 / 3 / 3 / 3 -> 0.66 / 0.83 / 0.83 / 0.83.

## 3. By stage (S1c on vs off; stage dumps `FYM_DEBUG_STAGES`, quad / irregular share per stage mesh)

| model | arm | field sing. | integer singular faces | flipped after untangle | s1 extract | s2 cleanup | s4 LOD reduce | s6 final |
|---|---|---|---|---|---|---|---|---|
| harp raw | g (S1c) | 427 | 312 | 163 | 0.78 / 0.35 | 0.78 / 0.35 | 0.80 / 0.36 | 0.88 / 0.36 |
| harp raw | gO | 657 | 460 | 1,737 | 0.52 / 0.57 | 0.52 / 0.57 | 0.52 / 0.57 | 0.69 / 0.57 |
| harp con | g | 698 | 545 | 1,149 | 0.57 / 0.52 | 0.57 / 0.52 | 0.58 / 0.53 | 0.74 / 0.53 |
| harp con | gT | 319 | 210 | 23 | 0.81 / 0.28 | 0.81 / 0.28 | 0.82 / 0.27 | 0.90 / 0.27 |
| butterfly raw | g (S1c) | 332 | 247 | 525 | 0.74 / 0.25 | 0.74 / 0.25 | 0.74 / 0.27 | 0.84 / 0.25 |
| butterfly raw | gO | 692 | 593 | 808 | 0.50 / 0.59 | 0.50 / 0.59 | 0.50 / 0.59 | 0.66 / 0.57 |
| butterfly con | g | 679 | 570 | 801 | 0.51 / 0.56 | 0.51 / 0.56 | 0.51 / 0.56 | 0.66 / 0.55 |
| butterfly con | gT | 328 | 251 | 549 | 0.75 / 0.24 | 0.75 / 0.24 | 0.74 / 0.26 | 0.83 / 0.26 |
| fox raw | g | 677 | 526 | 84 | 0.75 / 0.39 | 0.75 / 0.39 | 0.56 / 0.48 | 0.86 / 0.40 |
| fox con | g | 717 | 548 | 69 | 0.75 / 0.41 | 0.75 / 0.41 | 0.38 / 0.62 | 0.85 / 0.46 |

(s3 imprint = s2, s5 refit = s4 on every row.) Harp and butterfly lose their quads in the cross field (singularities
x2) and the integer stage (singular faces x2); extraction (s1) already shows the full loss; cleanup, LOD reduce, refit
carry it. Consolidated without S1c = raw without S1c, stage by stage (butterfly rows 2 and 3). The fox's small loss (irregular
+0.06) is a different stage: LOD reduce (s4 0.56 -> 0.38 quads) on the 4-part consolidated mesh; not investigated.

## 4. Hypothesis tests (controlled synthetics, `synth.py`; `run_synth.sh`)

| test | case | quad | irr | mean_vis | field sing. |
|---|---|---|---|---|---|
| (a) genus, big smooth handles (hole ~3 quad edges) | sphere g0 / g3 / g10 / g19, closed | 0.97 / 0.96 / 0.91 / 0.85 | 0.09 / 0.12 / 0.16 / 0.25 | 2e-5 .. 1.4e-4 | 8 / 40 / 146 / 248 |
| | same, one small hole (S1c fires, handles closed) | 0.90 / 0.89 / 0.88 / 0.86 | 0.27 / 0.20 / 0.26 / 0.29 | 1.0e-3 .. 4.6e-3 | 78 / 125 / 150 / 213 |
| (a') genus, small handles (hole ~0.65 quad edges) | g10 / g19 closed | 0.94 / 0.90 | 0.12 / 0.17 | 3.4e-5 / 4.3e-5 | 145 / 276 |
| | same, one small hole | 0.92 / 0.90 | 0.22 / 0.25 | 2.4e-3 / 3.3e-3 | 82 / 100 |
| (b) thin shell | closed slab t = 4 / 2 / 1 / 0.5 / 0.25 quad edges | 0.97 / 0.98 / 0.98 / 0.96 / 0.97 | 0.02 - 0.03 | 1.5e-4 .. 2e-3 | 8 - 14 |
| | open sheet, default (S1c thickens it) / close off | 0.81 / 1.00 | 0.24 / 0.00 | 2.9e-4 / 1.5e-6 | 9 / 4 |
| (c) union seam | two interpenetrating spheres as 2 parts / their `skin.outer` union | 0.93 / 0.97 | 0.16 / 0.08 | 2.9e-5 / 2.3e-5 | 78 / 8 |
| | same, features off (`feature_angle` 179, `hard_features` false) | 0.93 / 0.98 | 0.16 / 0.09 | | 78 / 16 |

- (a) reproduces the DIRECTION: at a fixed budget each kept handle costs quad share (about 0.006 per handle at 5,000
  triangles on the big-handle spheres; harp 0.16 / 29 = 0.0055). It does not reproduce the RECOVERY: on clean, well
  sampled handles S1c closing gives no quads back and costs shape 20-70x (they are real geometry). On the generated
  meshes the closing gives the quads back AND lowers the visible error: their tunnels are sub-resolution noise.
- (b) thin closed shells down to t = 0.25 quad edges: no drop. Not the cause.
- (c) the union seam (a sharp concave crease, detected as a feature at the default 35 deg) does not hurt; the union is
  BETTER than two interpenetrating parts. Not the cause.

Named cause: sub-quad tunnels (topological noise) that the generated meshes already have; the quad arm removed them on
the raw input only as a side effect of the open-boundary trigger of S1c, and consolidation (which seals the boundary)
switches that side effect off.

## 5. Default

Not changed. `close.tris_per_handle: 0` or `close.mode: "always"` as a default would also close designed handles
(synthetic (a): shape 20-70x worse) and changes every default `quad` output. A size-aware trigger is the next lane:
fire when a closing of radius <= ~1 quad edge removes handles (S1c's own `tries` already measure that), i.e. remove
topological noise only (Wood et al. 2004), measured on a held-out set under the DEFAULT RULE. The open-sheet case
(b) shows the opposite side of the same trigger: S1c thickens open sheets (0.81 vs 1.00 quads with `close.mode: off`;
documented for scans in docs/QUADS.md).
