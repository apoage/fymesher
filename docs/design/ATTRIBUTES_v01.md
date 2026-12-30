# ATTRIBUTES v0.1: carry UVs / normals / colours / materials through the tool (I1)

**Status:** steps 1, 2, 3, 3b, 3c, 3d and 3e (3e, FYM-A9 / FYM-A9v `out/attrs_v09/` + `out/attrs_v09/validate/`: opt-in `attributes.normal_weight` [`0..=1e3`, default `0` pending `FYM-OQ-20`] puts the carried normal field into the collapse cost as a Hoppe 1999 wedge quadric — `0.03` reaches `11W/1T/12L` [`25.73` vs `26.67 dB` unguarded] vs Blender in `slide` on the 24 study cells and scores `6W/5T/7L` [`11/18 < 12/18` W+T, `+0.51 dB` mean] vs weight `0` on 18 held-out cells; 3d, FYM-A8 / FYM-A8v `out/attrs_v07/`: `normal_fix: "repair"` default replaces A6's refusal, `normals: "carry"` default preserves authored shading while opt-in `normals: "rederive"` is recorded as `FYM-OQ-19`; 3c, FYM-A7 / FYM-A7v: opt-in `normal_creases: "cost"`, default stays `"lock"`, default flip = open owner question `FYM-OQ-18`; 3b: `seam_mode: "slide"`, opt-in; default stays `"locked"`, default flip = open owner question `FYM-OQ-17`) are BUILT behind the opt-in `--attributes` flag of `fymesher run` (step 1, FYM-A1: load / passthrough / write of UVs, normals, colours, material ids; step 2, FYM-A2: `clean` / weld carry the per-corner tables; step 3, FYM-A3/A3v: `decimate.qem` carries the tables with seam protection; review fixes FYM-A4 + FYM-A4v: flipped faces negate their carried normals, mirrored-node winding reversed, mtllib symlink escape refused, input-side overwrite protection covering `.mtl` libraries / their `map_*` textures / external `.gltf`+`.glb` buffers and images, `#` / `\` material renames; step 3b, FYM-A5 + FYM-A5v `95604d1`: opt-in `attributes.seam_mode: "slide"` with 5-D Garland-Heckbert wedge quadrics, single-parameter two-sided seam sliding, and `opened_seams` crack counter; audit D7 fixes FYM-A6 + FYM-A6v `d1663d6`, `out/attrs_v05/` + 8-model re-measurement in FYM-A7/A7v `out/attrs_v06/`: `decimate.qem` non-relaxably refused collapses in `locked` and `slide` leaving a surviving corner normal opposed in `f64`/`f32` GLB precision [`6W/3T/15L` vs Blender], and one shared parser in `attrs/obj.rs` handles typed `map_*`/`bump`/`disp`/`decal`/`refl`/`norm` options, `\` continuations, and spaced or multi-library `mtllib` lines with Blender/`tobj`-compatible last-definition-wins across separate `mtllib` lines, first-wins within one multi-library line, and `30/30` hostile overwrite refusals (writes; FYM-A10: an OBJ `.mtl` texture name that leaves the OBJ's directory is refused at load like a glTF image URI, exit 2); step 3d, FYM-A8 + FYM-A8v `out/attrs_v07/validate/`: default `attributes.normal_fix: "repair"` re-derives offending normal wedges instead of refusing collapses [recovering `khr-water-bottle@4%` `248 -> 180` faces, `khr-chair-damask@10%` `1,351 -> 1,010`, `si-shuttle-discovery` `56,248 -> 45,744`; `0` normal refusals, `out <= in` on `24/24`, `slide` vs Blender **`7W/2T/15L`**, `23.92` vs `26.67 dB` unguarded, budgets `7/8, 5/8, 3/8`], while default `attributes.normals: "carry"` preserves authored shading and opt-in `attributes.normals: "rederive"` [`normals_crease_deg` default `30`, `FYM-OQ-19`] reaches **`10W/2T/12L`**, `25.23` vs `26.67 dB` unguarded, vs Blender; step 3e, FYM-A9 + FYM-A9v `out/attrs_v09/` + `out/attrs_v09/validate/`: opt-in `attributes.normal_weight` [default `0`, `FYM-OQ-20`]; QEM error bound `stall_guard`, FYM-E1 + FYM-E1v `out/errbound_v01/validate/` [its error is the queue key: geometric without `slide` / `uv_weight` / `normal_weight`, an upper bound with them, see docs/API.md]: ON by default with `--attributes` (`k=4, window=32, refused_share=0.5, min_error=1e-3, consecutive=3`, final-pass-only in `locked` so clean staged runs stay byte-identical), stops destructive stall grinding (`stopped: "error_bound"` + stderr line), lifting `slide` mean PSNR `23.92 -> 24.68 dB` (`+0.76 dB`, `8W/16T/0L` on vs off, `7W/2T/15L` vs Blender, `khr-lantern@10/4%` `20.48 -> 27.09 dB`, `khr-boombox@4%` `10.27 -> 12.78 dB`) and `locked` changed cells `+0.91 dB` (`7W/1T/0L`, `0/160` false stops); complete material / texture / extra-UV-set passthrough, FYM-W1 + FYM-W1v `out/attrs_v08/validate/`: `TEXCOORD_1..3` carried with seam protection & partial-UV prefix contiguity, verbatim glTF `materials`/`textures`/`images`/`samplers`/extensions JSON compacted & re-indexed to surviving materials, external file-URI images embedded into `.glb` by default [`--link-images` keeps non-`..` links], passthrough `extensionsRequired` accepted, verbatim OBJ `.mtl` statements carried & mapped to GLB [`48/48` cells across 16 public models `0` Khronos validator errors, `0.00 dB` written-vs-rebound PSNR delta on `4/4` Blender re-renders]). Geometry steps beyond `clean.t210` and `decimate.qem` (remesh, quad, voxel, close, `decimate.qem_vis`, `decimate.qem_multipart`) are still refused with `not yet supported: step 3`. Default paths without `--attributes` are byte-identical to `main` (`12/12` `cmp`-identical), default `--attributes` (`normal_weight: 0`) matches FYM-I7 (`8/8` `cmp`-identical), `--attributes` runs with `stall_guard: false` + `normal_weight: 0` reproduce `main` `56468d2` (`8/8` `cmp`-identical; goldens untouched), and when `decimate.qem` runs under `run --attributes` without a preceding `clean.t210` step (and without explicit vertex-index `controls`), 3D positions are exact-welded automatically (`weld_attrs(..., 0.0)`, FYM-WT1v) so seam-split glTF/GLB and multi-body OBJ inputs keep seams welded in 3D instead of cracking (`clean.t210 + decimate.qem` recipes stay byte-identical). The sections below keep the design as written (I1); where they differ from the code, `docs/API.md` (the `--attributes` entry) is the current contract.
**Unblocks:** UV-preserving decimation (`P3-attr`), structure-derived UVs (`P6-uv`), the Blender bake
handoff (`P4-bake`) — SPINE pillars 3-4; GALLERY defect 10. Evidence: `docs/SPINE.md` P3/P4,
`docs/research/UV_SPIKE_v01.md` ("what the Rust tool needs first"). Census table: the I1 report.

## 1. Today (what the census found)

The mesh type is `TriMesh { positions: Vec<[f64;3]>, triangles: Vec<[u32;3]> }` (`mesh.rs:6-10`); a
second full mesh type `PolyMesh` (`quad/poly.rs:10`) serves the quad lane. ~70 sites in ~45 files
construct, copy, compact or write meshes. Every attribute is dropped at load:

- OBJ: tobj 4.0.5 (`single_index: false`, `use_f64`) parses `vt`, `vn` tables AND their per-corner face
  indices, and pops a new model per `usemtl` run (`material_id` per run) — `load_obj` (`io.rs:29-74`)
  reads positions + position indices only; `_mats` and `material_id` are discarded (`io.rs:35`).
- glTF: `load_gltf_with` (`io.rs:995-1113`) reads POSITION + indices; TEXCOORD_0 / NORMAL / COLOR_0 are
  never validated (`check_accessor` only knows POSITION + integer-scalar indices), never read
  (`docs/API.md:125` documents the gap); `prim.material()` is never read. Only an out-of-range accessor
  INDEX fails (`open_gltf` `io.rs:907-919`).
- Writers: `save_obj` writes `v`+`f`; `save_glb` writes exactly 2 accessors (POSITION f32 + u32
  indices); the other 2 registry writers are `glb.visibility` (per-vertex COLOR_0 + score — the
  4-accessor precedent, `visibility.rs:583-592`) and `quad.lod_dir`. `router/exec.rs:239-330
  execute_save` is the single choke point for all 4.
- `Asset::content_hash` (`asset.rs:129-150`) hashes positions + indices only.

Corner ids `3*f+i` are already load-bearing (`TriMesh::edges` packs them into u64 keys, `metrics.rs`
builds per-corner normal arrays, `edges.rs` incidence words `(face<<2)|corner`) — the wedge table
extends this idiom.

## 2. Prior art (what the minimal correct data model is)

All five read from primary sources this session ([abstract] = thesis-only wording); links in the
I1 report.

1. **Hoppe 1999 (wedge quadrics)** [read, newqem.pdf]: a vertex is partitioned into k >= 1 WEDGES,
   each with its own attribute vector; a quadric PER WEDGE (area-weighted sum of its faces' quadrics);
   seam/border edges get an extra plane quadric added to the adjacent wedge corners — discontinuity
   curves are PENALISED and may slide, never locked. Attribute values across a collapse are RE-SOLVED
   (not copied): the attribute error is a linear functional `ŝ(p) = g·p + d` in 3D position space, so
   the joint minimiser yields position + all wedge attributes at once (ill-conditioned => midpoint +
   attribute-only solve; normals renormalised). Weights pre-scale attribute values (α ~0.1 colour,
   ~0.02 normal); "memoryless" recomputation from the simplified-so-far mesh is confirmed beneficial.
2. **meshoptimizer `simplifyWithAttributes`** [read, simplifier.cpp]: the API demands a SPLIT vertex
   space (attribute seam = duplicated vertices in the index buffer), but internally builds exactly a
   wedge table (`buildPositionRemap` + `wedge[]` linking same-position vertices) and classifies kinds
   Manifold / Border / Seam / Complex / Fringe / Locked with a collapse-legality table — seams may
   SLIDE along seams, borders/locked may not. Edge quadrics: borders weight 10, seams 0.5. Attributes
   enter per-face quadrics pre-scaled by weights ("1/weight attribute change over d ≈ position change
   d"); default collapses inherit the target's attribute values, `WithUpdate` re-solves Hoppe-style;
   target error is relative to mesh extents. Emulation on our welded space: feed CORNER IDS as the
   split-space vertex ids — no mesh surgery.
3. **glTF 2.0 spec** [read]: attributes are per-VERTEX per-primitive accessors with equal counts;
   material is per PRIMITIVE (splitting primitives is the sanctioned way to assign materials);
   COLOR_0 is VEC3/VEC4 float or NORMALIZED u8/u16, a LINEAR multiplier clamped to [0,1] (VEC3 =>
   alpha 1); NORMAL must be unit length; TEXCOORD_n VEC2 f32/normalized u8/u16; indices SCALAR u8/u16/
   u32 and must not contain the component max (primitive restart); a negative-determinant node
   transform mirrors winding; tangents are optional (clients recompute with MikkTSpace).
4. **OBJ `vt`/`vn`/`usemtl`** [read, OBJ.spec + tobj]: v/vt/vn are separate 1-based index spaces
   GLOBAL to the file (negatives = count backwards); face corners are triple-indexed with vt/vn each
   omittable (`v`, `v/vt`, `v//vn`) but CONSISTENT within one face; `usemtl` is a state switch over
   SUBSEQUENT faces (per-face materials, legal mid-object); `vt` may be 1-3 components. tobj 4.0.5
   represents a mid-object switch by POPPING A NEW MODEL per `usemtl` run (its `material_id` is per
   model run), which `load_obj` today concatenates and discards — per-face materials are recoverable.
5. **MikkTSpace** [read, mikktspace.c/h; two thesis-only points [abstract]]: the API consumes
   per-face-CORNER position/normal/UV; it internally welds by bitwise-equal (position, normal, UV) so
   seam corners stay distinct; tangents are per face, then averaged only among identical welded
   corners; degenerate triangles inherit from a good neighbour; output is PER CORNER and UNINDEXED —
   "DO NOT use an already existing index list" (a fresh wedge index must be built for export). A weld
   that merges UV-seam corners breaks baked normal maps for exactly this reason.

**Minimal correct model (verdict): per-corner attribute arrays keyed by corner id over a welded
position space, plus a per-face material table.** meshoptimizer's split-vertex requirement is an
emulation detail at the decimate boundary, not the storage model: a welded space + wedge arrays can
represent every split vertex (the split vertex = one welded position with disagreeing corners), and it
keeps `weld` / `split_pinch_vertices` / `edges()` semantics intact.

## 3. Data model

```rust
pub struct WedgeAttrs {
    pub uv0: Vec<[f32; 2]>,        // 0 or 3*n_faces, corner id = 3*f + c
    pub normal: Vec<[f32; 3]>,     // 0 or 3*n_faces (unit, f32 as stored by glTF/Blender)
    pub color0: Vec<[f32; 4]>,     // 0 or 3*n_faces (normalized 0..1, alpha default 1)
    pub material: Vec<u32>,        // 0 or n_faces (per FACE)
    pub materials: Vec<MatRef>,    // the material table: name (OBJ usemtl) + optional baseColorFactor
}
```

- **Invariants.** I1: every table is empty (attribute absent) or exactly `3*n_faces` (`material`:
  `n_faces`) — checked where `io::check` checks the rest; I2: a table is never partially present (UVs
  without their face material are fine; normals without UVs fine); I3: corner ids are stable under
  vertex-only operations (weld, remove_unreferenced, split_pinch_vertices never touch wedge arrays —
  corners reference faces, not vertices); I4: face-mask operations permute wedge arrays with the same
  mask; face flips swap corners 1 and 2; I5: with all tables empty, every loader/writer behaves and
  hashes byte-identically to today; I6: normals are unit-length after any transform (renormalise).
- **Seams are derived, never stored:** a UV seam is a position (or edge) whose incident corners carry
  differing `uv0` values; a material border is adjacent faces with differing `material`. Deriving is
  O(corners); no parallel "seam" bit array to keep in sync.
- **Materials:** per face, interned into `materials`. OBJ `usemtl` runs and glTF primitive materials
  both map onto it. glTF primitive splitting on load is therefore unnecessary — primitive order gives
  face material runs.
- **f32 storage** (UVs, normals, colours): matches glTF, Blender and the visibility writer; f64 OBJ UV
  precision is truncated on load (recorded reason; every consumer is f32).
- **Placement, step 1:** out-of-band — `load_*_attrs` returns `(TriMesh, WedgeAttrs)`; writers take
  `Option<&WedgeAttrs>`. Rejected for step 1: fields inside `TriMesh` (the census shows ~70
  construction/copy sites and byte-level goldens; `Arc<TriMesh>` in `Asset` makes an additive Option
  field a cross-crate churn with no step-1 benefit). Step 3 re-visits placement when decimate needs
  the tables at hand (decision: by then they live on `Asset` alongside `face_weights`).

## 4. Staged plan (each step merges alone, gates green, goldens intact)

- **Step 1 — load + passthrough + write, no geometry change.**
  `load_obj_attrs` (tobj `texcoords`/`normals`/`texcoord_indices`/`normal_indices` + per-run
  `material_id`), `load_gltf_attrs` (TEXCOORD_0/NORMAL/COLOR_0 through `check_accessor` type rules;
  normals inverse-transpose-transformed per node, renormalised; per-primitive material ids),
  `save_obj_attrs` (v/vt/vn, triple-indexed f, `usemtl` before each run, stub `.mtl` beside the OBJ),
  `save_glb_attrs` (per-material primitive split; TEXCOORD_0/NORMAL/COLOR_0 accessors; materials with
  name + baseColorFactor). CLI/recipe surface: one opt-in flag (`--attributes`); default paths and
  bytes unchanged. Degenerate OBJ faces (arity 1/2, repeated corners) alias one wedge twice —
  recorded reason, dropped by clean later anyway.
- **Step 2 — clean / weld carry wedges.** Thread `WedgeAttrs` through the two weld implementations
  (`mesh.rs:131 weld`, `clean.rs:236 weld_grid`), `remove_unreferenced`, `split_pinch_vertices`
  (no-op for wedges), clean's keep/flip/drop masks (flip = swap corners 1/2), Liepa hole fills (new
  faces get the nearest loop corner's wedges, or absent — recorded). In the wedge model a weld cannot
  destroy UV seams (corners keep their values); what it must not do is merge CORNER VALUES — it never
  touches them. `decimate_vis`'s documented "face_weights stays aligned through split_pinch"
  (`modules/decimate_vis.rs:242`) is the pattern to copy for wedge arrays.
- **Step 3 — decimate: seam locking first, attribute quadrics second.** Arm A (S-cost): meshoptimizer
  `simplifyWithAttributes` behind a flag — corner ids fed as the split-space vertex ids (meshopt's
  internal wedge table is the same corner-vs-position mapping; no mesh surgery), seams/borders locked,
  upstream edge-quadric weights (border 10 / seam 0.5), attribute weights pre-scaled (UV 10-100 or
  1/sqrt(mean UV area), normal/colour 1) exposed in `DecimateParams` (L5 stays the single owner).
  Arm B (own): Hoppe wedge quadrics in `decimate.rs` (collapse placement is the QEM optimum,
  not the midpoint — wedge values re-solve in the linear attribute subspace; seam wedges penalised
  via edge quadrics, sliding seams kept as a later opt-in). Acceptance per SPINE P3-attr: packs at
  stored LOD1 counts, 0 UV flips, seam length within 5%, stretch P95 <= 1.25, Hausdorff <= theirs on
  >= 50% (report per pack).
- **Step 3b — sliding seams (FYM-A5 / validated & patched in FYM-A5v, built, opt-in `attributes.seam_mode: "slide"`).**
  Arm B's wedge quadrics as Garland & Heckbert 1998's 5-D quadric over (position, `s` x UV) per wedge (Hoppe's wedges:
  a seam vertex has one per side), merged on collapse; seam edges collapse to an end or the segment optimum with both
  sides interpolated by one parameter; junctions and boundary/unreadable seam vertices fixed (`uv_eps`-consistent side
  equality + both-fixed collapse refusal patched in FYM-A5v; 6/6 mutants killed); seam tolerances (3D and per-side UV)
  become a cost penalty with hard caps, so one cost-ordered pass replaces lock + staged relaxation. Crack counter
  `opened_seams` reported in both modes (`0` on all `24/24` textured cells vs Blender tearing `22/24`, incl.
  `3,331/2,452/1,486` open 3D edges on `arena-spar3d-fox`). Measured on the 24-cell textured study (`0.2 dB` tie band):
  in pre-A6 `out/attrs_v04/`, `slide` beat `locked` `20W/1T/3L` (`22.96 -> 23.90 dB`) and reached `8W/1T/15L` vs Blender
  Decimate (`7W/2T/15L` at `slide` face counts; median `-0.08 dB` excl. dense-junction `khr-lantern` &
  `si-shuttle-discovery`); on current `main` (`out/attrs_v06/`, with FYM-A6's opposed-normal refusal active), `slide`
  beats `locked` **`19W/4T/1L`** (`23.00 -> 23.88 dB`, `+0.88 dB`) and is **`6W/3T/15L`** vs Blender (`23.88` vs
  `26.88 dB`; `obja-diane@25%` `+0.25 -> +0.09 dB` and `arena-spar3d-fox@4%` `-0.03 dB` moved into `±0.2 dB` ties, and
  budget reached shifted from `7/8, 6/8, 3/8` to `7/8` @25%, `5/8` @10%, `2/8` @4%). `locked` remains the default and
  byte-identical (`16/16` `cmp` checks); FYM-A5v proposes flipping the default to `slide` (open owner question
  `FYM-OQ-17`).
- **Step 3c — normal-only creases by cost (FYM-A7 / validated & patched in FYM-A7v, built, opt-in `attributes.normal_creases: "cost"`, default stays `"lock"` pending `FYM-OQ-18`, `out/attrs_v06/`).**
  The A3 seam set mixed two kinds of discontinuity. A UV / colour / material seam must not move sideways (textures
  tear), so it stays a protected curve. A NORMAL-ONLY crease (UV, colour, material continuous; corner normals differ
  beyond `normal_seam_deg`) is a shading feature, not a texture boundary: with opt-in `"cost"` it is not traced into curves
  (`seam_edges_split` separates the two; FYM-A7v fixed `crease_kind`/`on_crease` red-first so UV-dart edges are not
  miscounted as normal-only creases, and killed `4/4` mutants), its vertices and junctions collapse like any other, the surviving vertex keeps
  one wedge per side (Hoppe's wedges, the same grouping that keeps UV sides apart) and the geometric quadric's crease
  planes price flattening; the UV flip / stretch, A6 opposed-normal and 60-degree normal-turn checks still hold.
  Default `"lock"` reproduces `main` (A3..A6) byte for byte (`8/8` `--attributes` + `4/4` plain outputs `cmp`-identical), keeping hard
  crease edges intact unless `"cost"` is requested. Diagnosed on `khr-lantern` (FYM-A5v section 6: 368 of 1,268 seam edges
  normal-only, 366 locked junctions = 63 % of the remaining vertices): junctions `366 -> 170`, `@10%` `slide`
  `1,212 -> 680` faces (crease edges out `251 -> 1`; `@25%` `253 -> 82`, `+1.03 dB`, area-weighted normal deviation
  `26.04° -> 18.58°`; `cost` vs `lock` `3W/19T/2L` in `slide`, vs Blender `6W/3T/15L` unchanged); report counters `normal_crease_edges_in/out`, `locked_junctions` /
  `locked_junctions_lock`, `crease_collapses_along/across`. What still stalls: UV-seam junctions (lantern 170, shuttle
  14,865 on an 8,350-chart atlas) — the remaining fix is a multi-wedge junction collapse or chart merging / re-unwrap
  + bake (the bake route exists).
- **Step 3e — normal-field wedge quadric (FYM-A9 / validated & patched in FYM-A9v, built, opt-in `attributes.normal_weight`, default `0` pending `FYM-OQ-20`, `out/attrs_v09/` + `out/attrs_v09/validate/`).**
  Problem (FYM-A8v §2): authored "fake bevel" normals held by COPLANAR support loops; a support loop has zero geometric
  error, so QEM removed it first and the surviving wide face interpolated the bevel normal across its width. Fix: the
  attribute block of Hoppe's quadric (H. Hoppe, "New quadric metric for simplifying meshes with appearance attributes",
  IEEE Visualization 1999, §3; cf. Garland & Heckbert 1998, "Simplifying surfaces with color and texture using quadric
  error metrics") for the carried normal, one per wedge (the A5 wedge ids, so a hard normal edge keeps one quadric per
  side). On face `f` with corner normals `n_i`, each component is linear on the plane, `n_k(p) = g_k . p + d_k`
  (`g_k` in the plane, solved from the two edge differences), and the wedge error of a new vertex `(p, n)` is
  `E(p, n) = sum_f A_f sum_k (g_k . p + d_k - n_k)^2`. Stored as `sum A g_k g_k^T` (6), `sum A d_k g_k` (3), `sum A g_k`
  (9), `sum A d_k` (3), `sum A`, `sum A d_k^2` = 23 floats (the full Garland-Heckbert 8-D form needs 45, and Hoppe's
  form keeps the geometric part in the existing vertex quadric and measures the normal error on its own, not as a
  distance in a mixed position-normal space). Positions relative to the bbox centre. At fixed `p` (the geometric QEM
  placement, unchanged) the optimum is `n_k = (sum A g_k . p + sum A d_k) / sum A`, renormalised; it replaces the
  closest-triangle sample as the carried normal when the effective weight is `> 0`. When `normals: "rederive"` is set or
  the input carries no normals, `normal_weight` is ignored (`effective_normal_weight() == 0`; no quadrics built, bytes and
  report identical to weight `0`, patched in FYM-A9v). Cost added per merged wedge:
  `(normal_weight * bbox_diag)^2 * E(p, n_opt)` (scale: a unit-vector error `|dn|` over area `A` costs like a height error
  `normal_weight * bbox_diag * |dn|` over `A` in the area-weighted geometric quadric; scale-invariant). `normal_weight`
  was calibrated on 2 models (traffic cone, lantern at 25 %, weights 0.01 / 0.03 / 0.1 / 0.3) and checked on all 24
  study cells (reproduced to `0.00 dB` max diff in FYM-A9v). Measured (`slide`, 24 study cells): **`11W/1T/12L`** vs Blender
  (`25.73` vs `26.67 dB`; weight `0` `7W/2T/15L` `23.92 dB`; rederive `10W/2T/12L` `25.23 dB`); independent 15-pt/face
  area-weighted normal error at 25 % cone `1.88 -> 0.32` deg, lantern `20.80 -> 8.83` deg, fox `3.26 -> 2.40` deg
  (rederive `0.97`, `10.49`, `4.04`); authored-shading fixtures unchanged (`<= 0.005` deg). On 18 pre-committed held-out
  cells (`6` new public textured GLBs x `25/10/4 %`), `0.03` vs `0` scores **`6W/5T/7L`** (`W+T = 11/18 < 12/18`
  pre-committed default threshold, `+0.51 dB` mean, min `-0.50 dB`, `0` losses `> 1 dB`, `haus_vis > 1.5x` on `2/18`; vs
  Blender `10W/0T/8L` `26.62 dB` vs weight `0`'s `9W/4T/5L` `26.11 dB` vs Blender `25.42 dB`), so the default stays `0`
  (opt-in; default flip = `FYM-OQ-20`). Costs when enabled: `mean_vis` > +10 % on `7/24` study cells (`10/18` held-out;
  budget redistribution from curved walls to coplanar bevel strips: untextured flat-shaded PSNR changes `-0.44..-0.60 dB`
  on bottle/lantern, `IoU 0.9959..0.9999`); shuttle (150k faces) peak RSS `112.6 -> 135.9 MB` (`+20.7 %`), wall
  `2.89 -> 3.36 s` (`+16.1 %`). Weight `0` (the default) = FYM-A8 bytes.
- **Step 3d — normal repair & opt-in output normal re-derivation (FYM-A8 / validated & patched in FYM-A8v, built, `normal_fix: "repair"` default, `normals: "carry"` default / `"rederive"` opt-in pending `FYM-OQ-19`, `out/attrs_v07/validate/`).**
  Replaces A6's opposed-normal refusal with angle-weighted wedge normal repair (`normal_fix: "repair"` default; `"refuse"` reproduces A6 bytes, `"off"` disables): when a collapse passes geometric and UV checks and only `check_normals` objects, offending normal wedges are re-derived from post-collapse face normals (FYM-A8v patched over-hemisphere wedges to sub-split at `normals_crease_deg` before per-corner fallback so smooth `< 30°` sides stay seam-free, and moved `rederive_normals` ahead of output seam/crease counting). Authored-shading fixtures (24-sided & 6-sided smooth cylinders with hard caps, face-weighted bevelled box, authored hard crease on smooth sphere) survive `carry` (`0.00°`, `0.00°`, `0.00°`, `0.14°` max error) while `rederive` facets 60° cylinders (`30.00°`), facets face-weighted bevels (`54.74°`), and overwrites custom crease normals (`20.40°`), so `normals` defaults to `"carry"`. On the 24-cell `slide` study vs Blender Decimate: default `repair + carry` reaches **`7W/2T/15L`** (`23.92` vs `26.67 dB`, budgets `7/8, 5/8, 3/8`, `0` normal refusals, `out <= in` on `24/24`), and opt-in `repair + rederive` reaches **`10W/2T/12L`** (`25.23` vs `26.67 dB`, `khr-lantern@25%` `27.86 -> 35.74 dB` vs Blender `32.31`, `khr-traffic-cone` `+6..+7 dB`). Lantern `@10/4%` forced-collapse tail (`1,200 -> 1,102` faces drops `27.40 -> 20.48 dB`) is stopped by FYM-E1/E1v `stall_guard` (`1,102 / 20.48 -> 1,172 / 27.09 dB`, `+6.61 dB`).
- **Step 3f — why keep-UV decimation loses to Blender: seam rules measured against existing simplifiers (FYM-X3, 2026-12-13, MEASUREMENT ONLY, no code change, `out/seamstall_v01/`).**
  Same 24 cells (8 textured GLBs x 25 / 10 / 4 %), same EEVEE 6-view 768 px lit harness and `bench-score` metrics as
  FYM-E1v; every arm re-run on main `d07b459` (ours reproduces E1v's `7W/2T/15L`, PSNR `0.00 dB` max diff; Blender
  re-rendered at target matches `attrs_v04` to `0.01 dB` on 16 cells). New per cell: seam-band PSNR (pixels within 2 px
  of a visible input UV / material seam) and an independent UV-flip / opened-seam check (FYM-A5v verifier) on every
  output, Blender's included. Source read (file + line citations in `out/seamstall_v01/rule_table.md`):
  | rule | Blender Collapse 5.3.0 | meshopt v1.3 default | meshopt permissive | ours (slide default) |
  |---|---|---|---|---|
  | UV seam in the cost / checks | none (loop UVs are custom data); the glTF importer's default `merge_vertices: False` makes every seam an OPEN BOUNDARY | wedge discontinuity (position remap) | same, but Seam / Locked vertices become Complex unless `Vertex_Protect` | protected curve (`seam_controls`, `trace_curves`) |
  | collapse across a seam | allowed; with the split import each chart decimates independently and the sides drift apart (cracks) | refused (seam pairs move along their seam only) | allowed: all wedges move to the matching target wedge | refused (along-curve slide within `slide_curve_tol` only) |
  | junctions (>= 3 wedges, curve ends) | no vertex is ever locked | Locked | movable unless protected | locked (`locked_mask`) |
  | open boundaries | kept by cost: boundary plane x 100 | Border slides along its loop | same | stays on its boundary, boundary planes x `crease_weight` |
  | UV after a collapse | per side: loops equal to the collapsing value are interpolated by the optimum's edge parameter, the other side keeps its old UV | kept wedge's value (half-edge), attribute quadric in the cost | same | per wedge: closest incident triangle's UV map at the new point |
  | fold checks | 3D only (~89 deg) | 3D only (cos < 0.25) | 3D only | 3D + UV sign + UV stretch cap |
  Result (24 cells; W / T / L vs Blender at the arm's own face count, 0.2 dB band; stalled = more than 2 % over budget):
  ours `7/2/15`, reaches budget `16/24`, 0 flips, 0 opened; meshopt default `10/0/14`, `18/24`, flips on 23 cells;
  meshopt permissive `11/0/13`, `24/24`, flips on 23 cells, opened seams on 17; existing key **`protect_seams: false`
  (= the proposed "free" mode: collapse across seams, movable junctions, per-wedge UV recomputation with the UV flip /
  stretch refusals kept) `10/3/11`, `20/24`, 0 flips**, mean `+0.25 dB` vs ours (`14W/4T/6L`), seam-band `+0.48 dB` mean
  but `-1.34 dB` on 2 non-stalled cells, and on the shuttle (8,350 UV charts) it crumples below ~27k faces (stall guard
  stops at 26,941: `13.45 dB`, `mean_vis 5.8e-3`); Blender's own rule replayed in ours (`ours_split` = no weld, charts
  as independent open patches) `7/3/14`, `22/24`, seams opened on 24/24 cells, seam-band `-1.98 dB` mean. Verdict: the
  seam lock explains the stalls (permissive / free modes reach budget where ours stops) but only 4 of the 15 losses
  (`protect_seams: false` turns boombox@10 into W and chair@25, water-bottle@4, boombox@4 into T); 8 of the 15 losses
  are at equal face count (no stall), and of the 7 stall losses only boombox@4 recovers: lantern@10 and shuttle@25
  reach budget and still lose (`-3.12`, `-1.38 dB`). Not built: a new seam mode; defaults unchanged. Follow-up brief in the FYM-X3 hand-back.
- **Later — remesh / quad / voxel:** attributes are legitimately DROPPED with a recorded reason
  (voxel/close synthesize new geometry). UVs return via transfer: closest-point bake in Blender
  (SPINE P4-bake, UV_SPIKE §5) or structure-derived UVs (P6-uv). Quad lane: `PolyMesh
  ::triangulate_with_map` (`quad/poly.rs:107`) already computes the face→2-tri map and discards it
  (`:144`) — retaining that map is the wedge bridge when quads need UVs.


### Step 3g (FYM-X3b): `seam_mode: "free"`, budgets without cracks (opt-in)
Follow-up of the X3 measurement (Blender's glTF import splits every UV seam into an open boundary, so its charts decimate
independently: cracks on 24/24 cells). `free` keeps seams welded (0 opened seams) without protected curves. Methods followed:
Hoppe 1996 progressive meshes (discontinuity curves keep their geometry: seam vertices keep their place / collapse onto an
end point; the junction rule), meshoptimizer v1.3 vertex-kind table (half-edge collapse of seam wedges, kept-wedge values),
Garland and Heckbert 1998 (tested as `seam_weight`: worse on the shuttle). Results (`out/seamstall_v02/`):
- Hoppe's junction rule as a REFUSAL makes the junction count invariant and floors the budget (shuttle 35,652 faces with
  24,088 refusals, lantern 612); `junction_rule: "price"` (default of `free`) merges junctions late at one seam-penalty unit.
- 24 cells: 21/24 budgets (main `slide` 16/24, `protect_seams: false` 20/24), 0 flips, 0 opened seams, seam band never more
  than 1 dB below main on a non-stalled cell (`protect_seams: false`: -1.24 / -1.34 dB on two). At main's own face count on
  the stalled cells mean_vis is 0.12..0.26x main's. Misses: lantern@4 (stall guard fires on priced merges at 226 / 215) and
  shuttle@10/@4 (25,960 faces, crushed: the welded shuttle has a legality floor; plain QEM without attributes stops at 17,896
  faces with mean_vis 1.1e-2 too).
- Stays opt-in (lane bar 22/24 not met). Equal-count losses: `normal_weight 0.03` (FYM-A9) explains lantern@25 / cone@10;
  chair@10 is the seam lock (free: -5.42 -> -1.74 dB vs Blender).

### Step 3h (FYM-A11): `clean.t210` cuts non-manifold edges under `--attributes` (closed bake meshes stay closed)
Problem (lane M7e, 5 game bake references of 1.2-2 M faces with 350k-425k UV-seam edges): the documented keep-UV recipe
(`clean.t210` weld only + `decimate.qem`) turned closed inputs (0-16 welded open edges) into outputs with 4,163-24,061 open
edges. Cause, by stage (`fymesher clean --report`, `info`): the welded inputs are closed but NON-MANIFOLD (857-12,266 edges
with 4 faces: sheets that touch at a shared triangle = an opposite-winding duplicate face pair, or at an edge). Clean's
duplicate drop removed one face of each pair (233-3,812 faces) and its manifold sanitize then dropped all but one face on
every edge with 3+ faces (2,063-22,600 faces), cascading into 4,504-32,971 open edges before decimation even ran. Charts,
f32 positions and per-chart vertex copies do NOT open anything (reproducer `scripts/attrs/a11_glued_atlas.py`: 1,216
charts stay closed; parts glued at a face / an edge open 0 -> 41 / 0 -> 21 edges).
Fix (Gueziec, Taubin, Lazarus, Horn 2001, "Cutting and stitching: converting sets of polygons to manifold surfaces"):
`clean.t210` param `cut_nonmanifold` (default false; ON under `run --attributes` unless the recipe sets it). Before the
passes: same-winding duplicate faces are dropped once; around each edge with 3+ faces the faces are sorted by angle, a
face running b->a is paired with the next unmatched face counter-clockwise running a->b (circular bracket matching, ties:
a->b first, so coincident opposite faces are never paired with each other); each end vertex is split per fan (fans joined
across manifold edges and across the pairs). Faces keep their order and their corners (the tables pass through). Edges the
cut cannot resolve (odd winding counts = fins, or fans joined elsewhere) keep their faces: under the switch the sanitize
drops fill faces only and the opposite-pair dedupe is off, so clean never opens a closed input (the output may keep
non-manifold edges; the decimator skips them). Measured: see the FYM-A11 hand-back and `out/attrs_v09/a11/`.
Stall (what is left): at the stop 57-67 % of the live edges fail the link condition, 25-35 % the normal-flip check,
3-5 % are non-manifold leftovers, 3-14 % pass every core rule; the cut leaves 99 (barrel) / 362 (crate) closed
components (each floors at a few faces); plain QEM without attributes on the same cut mesh reaches barrel's 508 but stops
crate at 7,763. Chart merging / tiny-chart removal (UV_PROBLEM_v02 mechanism 3) need a re-bake: not built.

### Step 3i (FYM-A12): the multi-part chain carries the tables (budgets on meshes of many small closed pieces; opt-in)
Problem (step 3h): after the cut a game bake mesh is many closed pieces (99 / 362 on two props); each piece floors at a
few faces, so a budget below the sum of the floors is unreachable for the single-mesh path, with or without attributes.
The position-only multi-part chain (FYM-D1 / FYM-MP1: `cull.hidden_components`, `cull.crumbs`,
`decimate.qem_multipart` with per-part budgets, anchor, trim, hull / box stand-ins) solves exactly this but dropped the
tables. Built (existing methods reused, nothing new invented): the two culls decide by the same rules and return a face
mask (`multipart::cull_hidden_mask` / `drop_crumbs_mask`) that the tables follow; `decimate_multipart_attrs` shares the
budget split / small-part plan / anchor / trim code of `decimate_multipart` (one implementation, `attrs: None` is the
position-only run) and runs `decimate_attrs` per component on its share; stand-ins get approximate tables by a planar
projection into the UV box of the piece's own largest chart (no re-bake; `proxy_uv: approximate`). Closed pieces stay
closed (dropped pieces are separate components, stand-ins are closed hulls / boxes, the per-part engine keeps
`stall_keep_closed`). Recipe `recipes/attrs/game_multipart_attrs.json` holds the stage order and thresholds; the run
report lists faces after each stage (`stages[]`). Measured: section below / the FYM-A12 hand-back, `out/attrs_v10/`.
Measured (CLI of 8c64869's code path, `scripts/attrs/a12_measure.py`; arms P1 = recipe, P1h = P1 + stand-ins
`--set decimate.part_fallback=hull`, S1 = single-mesh keep-UV recipe [clean + `decimate.qem` free], G0 =
`builtin:game-multipart` without attributes; budgets reached / cells):
| input | P1 | P1h | S1 | G0 | note |
|---|---|---|---|---|---|
| glued atlas 100 pieces (a11 generator, subdiv 2, 32,000 f) @640/160/80 | 3/3 | 3/3 | 1/3 | 3/3 | @640 P1 keeps 100 pieces, sil IoU 0.489 (S1 0.504; P1h 14 pieces, 0.146; G0 0.217, 150 open edges); @160/80 the crumbs rule keeps 1 piece (sil 0.013) |
| glued atlas 400 pieces (128,000 f) @2560/640/320 | 3/3 | 3/3 | 0/3 (error bound at 23,902) | 3/3 | @2560 P1 keeps 400 pieces, sil 0.482; @640/320 1 piece |
| toy car (108,936 f, open input) @5%/2%/1% | 0/3 (error bound, +77..+118 f) | 2/3 | 2/3 | 3/3 | sil IoU P1 0.986-0.998 |
| sunglasses (13,396 f, open input) | 1/3 | 3/3 | 1/3 | 3/3 | P1h fidelity lower (sil 0.60-0.80 vs P1 0.81-0.95) |
| flight helmet, drill press, cash register (.gltf) | - | - | - | 3/3 each | `--attributes` exit 2: the bench copies lack the image files (input side) |
All P1 / P1h / S1 outputs: 0 UV flips, 0 opened seams; reproducer outputs 0 welded open edges. Stand-ins (stage c) are OFF
in the recipe: on equal-size pieces they replace / drop most pieces (100 pieces @640: 13 boxes + 86 dropped).
game bake references (diagnosis only, numbers in the hand-back): after the hidden cull and the crumbs drop barrel and crate
are ONE piece (the many components were hidden bits and sub-scale crumbs), so the floor is that piece's own topology, not
the piece count; the pinch-vertex split of the position-only module is off under attributes (it let the split copies drift
apart: welded output opened, barrel 6 -> 12, crate 26 -> 184 open edges).

### Step 3j (FYM-A13): what the one-piece floor is, and two opt-in remedies
Diagnosis (opt-in `attributes.diagnose_floor`, `attrs/floor.rs`, runner `scripts/attrs/a13_floor.py`; numbers in the
FYM-A13 hand-back, `out/attrs_v11/`): after A12's culls each game bake reference is ONE edge-connected piece, but that
piece is 34 to 644 closed SHEETS glued at non-manifold edges A11's angle cut paired but could not separate (where parts
interpenetrate, the angular pairing joins faces of two different sheets) and at pinch vertices. Edge collapse never
removes a sheet, so the floor is the sum of the sheets' own minimum triangulations (sheet floor 147 to 3,600 faces;
handles add on three props), and the link condition blocks 53-67 % of the live edges at the stop. Not the cause: chart
count (seams free), the error bound (6-10 faces on two props). Reproducer: `scripts/attrs/a13_glued_sheets.py` (body +
crossing tetra studs glued at one edge each).
Remedies (published methods, opt-in): (1) `clean.t210` `cut_sheets`: Gueziec, Taubin, Lazarus, Horn 2001 cut finished at
the singular edges / vertices, stitched back by sheet (never a boundary edge), so the sheets become parts and A12's
hidden / crumb culls and per-part budgets apply; (2) `stall_guard.until_budget`: the error bound reports its trip and the
run goes on to the budget. Not built: Garland-Heckbert 1997 virtual-pair contraction and Wood et al. 2004 handle removal
(see the hand-back: the sheets, not the handles, are the first floor; pair contraction re-creates the non-manifold edges
the output must not have).

### Step 3k (FYM-A14): the outer skin carries the tables (sheets merged instead of floored; opt-in recipes)
A union only cuts input triangles and drops the pieces inside other solids (Zhou, Grinspun, Zorin, Jacobson 2016, the
method `skin.rs` follows: exact `orient3d` edge-face cuts, CDT re-triangulation, generalized winding number), so every
output triangle is a piece of ONE input triangle: `attrs/outer.rs` rebuilds the wedge tables from the recorded source
face + barycentric corners (UVs, normals, colours mixed; a source corner copied bit for bit; materials per source face;
skin influences interpolated per joint, truncated to 8, renormalised; tangents not carried, as at load). The texture
under every output point is the texture under the same input point (no re-bake); new seams only along the intersection
curves. Open sheets are kept as they are and reported (GM1b's rule). `skin.outer` `keep_vertex_ids` keeps A13's cut
sheets apart (the module's exact position weld would glue them back); their contacts are exact, so under that key the
perturbation retry starts at 32 f32 ulps of the largest coordinate (a 1e-9 diag move disappears in an f32 file).
Recipes `recipes/attrs/game_outer_skin_attrs.json` (hidden cull -> skin -> crumbs -> keep-UV QEM per part) and
`..._crumbs_first_attrs.json` (crumbs before the skin); numbers in the FYM-A14 hand-back (`out/attrs_v12/`).

## 5. Golden-hash risk per step

Legacy goldens are FNV-1a over output BYTES (`crates/fymesher-cli/tests/legacy_golden.rs:20,79-84`)
— byte-level, so any default-path change fails them loudly.

| step | risk | mitigation |
|---|---|---|
| 1 | a touched default `save_obj`/`save_glb` path (formatting, ordering) | new `*_attrs` functions only; default functions untouched; goldens + `io_roundtrip` must stay green unchanged |
| 1 | glTF reader now VALIDATES attribute accessors that used to be ignored | old behaviour only Err'd on out-of-range accessor INDEX; new validation must keep that error and only add type/range errors for files the flag asks attributes for (default load keeps ignoring) |
| 2 | face-mask refactor reorders faces | wedge arrays permute WITH the faces; attribute-free path byte-identical; goldens unaffected (golden inputs carry no attributes) |
| 3 | decimate output changes | both arms behind explicit flags; default QEM byte-identical; goldens unaffected |
| 1-3 | `Asset::content_hash` drift | hash gains wedge bytes only when tables are non-empty (new inputs, so no cache-visible change for attribute-free loads) |

## 6. Test plan

- **Step 1 (present, ignored):** `crates/fymesher-core/tests/attributes_step1.rs` — OBJ `vt`/`vn`/
  `usemtl` round-trip with two UV-seam wedges and a normal-seam corner inside one material run +
  glTF (TEXCOORD_0 + NORMAL + 2 materials, shared seam positions across primitives) round-trip
  through load -> write; geometry assertions pass today, attribute assertions fail today (right
  reason); un-ignore on landing. `cargo test -- --ignored attributes_step1` currently FAILS.
- **Step 1 (on landing):** byte-identity of default paths (goldens unchanged); f32-truncation test
  for high-precision OBJ UVs; malformed-attribute glTF (bad accessor type/span) errors, never panics
  (`io_malformed.rs` gains the attribute cases; its `NORMAL is ignored` pin flips behind the flag).
- **Step 2:** property test — clean/weld remaps permute wedge arrays exactly like the face masks
  (oracle = apply the mask to corners independently); UV-seam fixture keeps disagreeing corners.
- **Step 3:** meshopt arm: planted UV seams locked (0 flips); Hoppe arm: attribute error decreases
  monotonically per collapse; both on the pack harness per SPINE P3-attr acceptance.

## 7. Census action summary (full table in the hand-back)

| area | operation | wedge action |
|---|---|---|
| io `load_obj` / `load_gltf_with` | read | CARRY (+ normals: inverse-transpose per instance) |
| io `save_obj` / `save_glb`, `glb.visibility`, `quad.lod_dir` | write | EXTEND (new accessors / vt-vn-usemtl; per-material primitive split for glTF) |
| `mesh.rs` weld / remove_unreferenced / split_pinch | vertex remaps | corner arrays untouched (I3) |
| `clean.rs` passes, `fair.rs`, `multipart.rs`, `visibility.rs`, `topo.drop_hidden`, `drivers/remesh.rs` | face masks / compaction | RE-INDEX (permute corners with the face mask; flip = swap 1/2); Liepa fills INTERP/absent |
| `decimate.rs` (+ multipart / vis wrappers) | edge collapse | INTERP (arm A lock, arm B wedge quadrics) + RE-INDEX |
| `remesh/isotropic.rs` | split / collapse / smooth / flip / compact | INTERP + RE-INDEX (flip = CARRY) |
| `voxel/`, `close.rs` | synthesized geometry | DROP (recorded reason: no source corners) |
| `quad/` (PolyMesh lane) | second mesh type | DROP until P6-uv; bridge = `triangulate_with_map` retained |
| `fymesher-py` binding | fixed return tuples | EXTEND (new optional arrays; breaking for python consumers — version the API) |
| MCP (`tools.py`) | subprocess shim | none (flag surface only) |
| `Asset` / router | ownership + `content_hash` | EXTEND (hash wedges only when present) |

## 8. Open decisions (for the lead)

1. Step-3 arm order is already fixed by SPINE P3-attr (meshopt first): keep, unless the first pack
   numbers show seam locking alone reaches the acceptance thresholds — then Hoppe wedge quadrics may
   be demoted to optional.
2. `WedgeAttrs` inside `TriMesh` vs on `Asset`: re-decide at step 3 (census: `Arc<TriMesh>` makes the
   step-1 out-of-band choice cheap to reverse).
3. Multiple UV sets (`TEXCOORD_1+`) and COLOR_1+: drop with a recorded reason in step 1; revisit only
   if a delivery thread asks. **Revisited in FYM-W1 / FYM-W1v:** `TEXCOORD_1..3` are carried (`WedgeAttrs::uv_extra`)
   through clean and `decimate.qem` like `uv0` (including partial UV sets when no lacking face's material samples the
   set and the set or a higher contiguous carryable set is sampled by a carrying material), and a discontinuity in any
   carried set is a seam (protected curve); COLOR_1+ and TEXCOORD_4+ are still dropped with a note. `TANGENT` is never
   carried (stale after a geometry change; readers recompute MikkTSpace tangents when absent; `--tangents keep` is NOT
   built).
4. OBJ `.mtl` emission: write stub materials beside every attribute OBJ (name + Kd) — simplest
   loadable output; no MTL parsing in step 1 (tobj already returns materials; parsing full MTL is
   out of scope until a thread needs it). **Superseded in FYM-W1:** each used material's `.mtl` statements are
   carried verbatim (texture file names rewritten relative to the output); OBJ -> GLB maps `Kd`, `d`/`Tr`,
   `map_Kd`, `Ke`, `map_Ke`, `Pr`, `Pm` (embedding textures into `.glb` by default, or keeping non-`..` links with
   `--link-images`).
5. Material side of a glTF input (FYM-W1 / FYM-W1v): `materials` / `textures` / `images` / `samplers` are kept as JSON
   next to the tables (`WedgeAttrs::gltf_src`, shared by `Arc`, never interpreted; passthrough material / texture
   extensions in `extensionsRequired` incl. `EXT_texture_webp` without fallback `textures[].source` are accepted on the
   `--attributes` path, OQ2) and written back verbatim, compacted and re-indexed to the materials that survive; image
   bufferView bytes are copied, and external file-URI images are **embedded into `.glb` outputs by default** so every
   written `.glb` is self-contained and re-loadable by fymesher and Blender (`--link-images` keeps relative URIs and
   refuses when `..` would be needed; `.gltf` + sidecars output `--save x.gltf` is NOT built and refuses one-line,
   OQ1). Rules and refusals: `docs/API.md`, `run --attributes`, "Materials, textures and images".

## 9. Skins (FYM-SK1 / validated & patched in FYM-SK1v)

**Status:** BUILT and VALIDATED behind `--attributes` (glTF / GLB in, GLB out); measurements in `out/skin_v01/` and
`out/skin_v01/validate/` (`review FYM-SK1v`): round trip + 50 / 25 / 10 % `locked` and `slide`
decimation across 6 public rigged models (`Fox`, `CesiumMan`, `RiggedFigure`, `BrainStem`, `RiggedSimple`, `Michelle`)
plus `SimpleSkin.gltf`, a rotated + non-uniformly scaled mesh-node fixture, and `normal_weight` + `stall_guard`
combinations: Khronos `gltf-validator` `0` errors on `50/50` outputs, independent LBS posed mesh at rest + 5 animation
times equal to the input's within `<= 1.27e-7 x` bbox diagonal for weld-only, weight sums within `1.26e-7` of 1,
animations byte-equal, `0` new boundary edges / `0` opened seams on `36/36` decimated cells, `5/5` mutants killed,
`16/16` unskinned `--attributes` and `12/12` non-`--attributes` outputs `cmp`-identical to `main`, and byte-identical
repeats / `1` vs `16` threads. `skin_weight` 0.1 / 1.0 lowered posed mean error with `rest_mean_vis <= 1.1x` vs 0 on
only `1/12` / `3/12` (stalled) cells (`1/6` at `0.1` and `0/6` at `1.0` on re-measured `Fox` + `CesiumMan` x 50 / 25 /
10 %), so the default stays `0`. Code: `fymesher_core::attrs::skin`, `WedgeAttrs::skin` / `WedgeAttrs::skin_src`.

**Carried.** Per corner the joint influences of contiguous `JOINTS_0..k` / `WEIGHTS_0..k` sets (up to 8 influences;
`> 8` influences across `JOINTS_2+` are sorted largest-first, truncated to 8, and renormalised; written back as
`JOINTS_0..1` UNSIGNED_SHORT VEC4 + `WEIGHTS_0..1` FLOAT VEC4); the ONE skin of the input (`joints`, `skeleton`, `name`,
`extras`, inverse bind matrices) when every face is skinned by it, each skinned mesh is instanced at most once, and all
skinned instances share one node transform; the input's node array with its indices unchanged (so `skin.joints`,
`skin.skeleton` and animation targets stay valid; the old nodes lose `mesh`, `skin`, `camera`, `weights` and
`extensions`; the output mesh is a new root node `fymesher` with `mesh: 0, skin: 0`); the animations verbatim (channels
on `translation` / `rotation` / `scale`, their samplers re-indexed, sampler accessors copied byte for byte with `min` /
`max`, `extensions` stripped from animations, samplers and channels). The geometry loader bakes the skinned mesh node's
world matrix `W` into the positions; glTF skinning ignores that node's transform (glTF 2.0 3.7.3), so the written
inverse bind matrices are `IBM * W^-1` and the output poses identically to the input.

**Not carried (stated plainly).**
- **Morph targets** (`primitives[].targets`, `meshes[].weights`, `nodes[].weights`) and animation channels targeting
  morph `weights`: dropped with a one-line `warning: gltf: morph targets ... dropped` on stderr and a report note; the
  base mesh, its skin and its joint TRS animations are carried and remain Khronos-valid.
- **`TANGENT`**: never carried (dropped with a report note; stale after geometry changes, and glTF 2.0 §3.7.2.1 readers
  recompute MikkTSpace tangents when absent).
- **`TEXCOORD_4+` and `COLOR_1+`**: dropped with a report note.
- **Partial, multi-skin, multi-instanced, or differently-transformed skins** (a skin not covering every face, more than
  one skin such as 84-skin `RecursiveSkeletons`, one skinned mesh instanced by multiple nodes, or skinned nodes with
  differing world transforms) and **OBJ outputs**: skin and animations dropped with `warning: gltf: skin dropped: ...`
  (or `warning: obj: skin ... dropped`) on stderr and a report note; geometry and non-skin attributes are still written.
- **Cameras, lights, and node/skin/animation `extensions`**: stripped (noted when node entries are removed).

**Load rules (canonical influences & refusals).** Duplicate joints of a vertex are summed, zero weights dropped,
influences sorted by weight (largest first, gltfpack `filterBones`), `> 8` influences truncated to 8 (note `skin
influences of N vertices truncated to 8 (smallest dropped)`), and weights renormalised when truncated or off from sum 1
by more than `1e-6` (note `skin weights of N vertices renormalised to sum 1`); a zero-weight slot pointing outside the
joint list is cleared (note). Refused with exit 2 and one line (nothing written, input unchanged): a NaN / inf /
negative weight, a vertex whose weights are all 0, a weighted joint index `>= joints`, unpaired or non-contiguous
`JOINTS_n` / `WEIGHTS_n` sets (`JOINTS` without `WEIGHTS` or `WEIGHTS` without `JOINTS`), `JOINTS` / `WEIGHTS` /
`inverseBindMatrices` accessors of an invalid type (`JOINTS`: UNSIGNED_BYTE / UNSIGNED_SHORT VEC4; `WEIGHTS`: FLOAT or
normalized UNSIGNED_BYTE / UNSIGNED_SHORT VEC4; `inverseBindMatrices`: FLOAT MAT4), sparse, viewless, wrong count or
out-of-buffer span, duplicate or out-of-range joint/skeleton node indices, any cycle anywhere in `nodes` (including
disconnected joint cycles), or a singular mesh-node transform. A skin without `inverseBindMatrices` uses identity
matrices (the glTF default, adjusted by `W^-1`, note).

**Clean / decimate.** Skin influences are NOT a seam (no protected curve, no lock). Method followed: gltfpack /
meshoptimizer (`gltf/mesh.cpp`: meshoptimizer collapses onto an endpoint, so the kept vertex carries its influences;
`filterBones` keeps the largest weights first): a collapsed corner takes the influences of the KEPT endpoint (the one
nearer the placed position; the group's own corner there, else the kept vertex's first live corner); influences are
never interpolated, so no vertex gains joints and a corner never holds a blend the artist did not paint. At 10 %
decimation the largest posed error sits at bending joints on `5/5` smooth-skinned models (`1.39x..6.28x` rigid bone
interior; rigid multi-part `BrainStem` has `posed == rest`). Weld and the clean passes permute the influences with
their corners; a hole-fill corner copies its donor corner.

**Opt-in cost term `attributes.skin_weight`** (`decimate.qem`, finite `0..=1e3`, default `0` = position-only
behaviour, byte-identical; reported as `skin_weight` only when `> 0` on a skinned input): a collapse whose endpoints'
influences differ by the total-variation distance `D = 0.5 * sum_j |w_a(j) - w_b(j)|` pays
`(skin_weight * bbox_diag * D)^2 * A` (`A` = area of the live faces around both endpoints), a Hoppe 1996
(Progressive Meshes, scalar-attribute energy) style penalty with the `normal_weight` unit convention. Negative result:
fails to improve posed mean error across budgets (raises rest error up to `84x` on `CesiumMan`), so default stays `0`.
No effect on inputs without a skin.
