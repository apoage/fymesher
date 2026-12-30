# Attribute Transfer for Geometry-Rebuilding Modules

Design memo for carrying `WedgeAttrs` (`crates/fymesher-core/src/attrs/mod.rs:46-70`) through modules that drop or rebuild corners. Scope: `remesh.tri` (implemented behind `--attributes` as a post-pass) and `voxel.remesh` (implemented behind `--attributes` as a post-pass, `transfer::transfer_voxel`).

## 1. Identity Kept or Lost per Stage

### `remesh.tri` (`crates/fymesher-core/src/modules/remesh.rs`)

`RemeshTri::run` (`modules/remesh.rs:327`) delegates to `drivers::remesh::remesh_budgeted_with_features` (`modules/remesh.rs:379`), replacing the surface wholesale (`modules/remesh.rs:432`).

| Stage | Location | Vertex / face / corner identity |
|---|---|---|
| Optional `repair_input` | `drivers/remesh.rs:214` (`clean::repair_manifold`) | Lost: detaches non-manifold edges, flips faces, drops degenerate/duplicate tris, returns no face map. |
| Pinch split | `drivers/remesh.rs:263` (`split_pinch_vertices`) | Vertices split only; face order and corner ids `3*f+c` kept (same property as `attrs/clean.rs:106`). |
| Component retirement (guarded) | `drivers/remesh.rs:499,559` (`retire_subresolution_components`) | Lost: drops disconnected components, calls `remove_unreferenced`, returns no face map. |
| Pre-decimation | `drivers/remesh.rs:301` (legacy), `:579` (guarded) | Lost: calls plain `decimate::decimate` (not `attrs::decimate::decimate_attrs`) plus pinch split (`:590`). |
| Edge split | `remesh/isotropic.rs:195` (`split_pass`), `:535` (`split_pass_guarded`) | Lost: replaces `[u,v,w]` with `[u,m,w]` and appends `[m,v,w]`; no wedge table threaded. |
| Edge collapse | `remesh/isotropic.rs:248` (`collapse_pass`), `:590` (`collapse_pass_guarded`) | Lost: marks incident tris dead, rewrites `remove -> keep`, moves `pos[keep]`; no wedge table threaded. |
| Edge flip | `remesh/isotropic.rs:357` (`flip_pass`), `:881` (`flip_pass_guarded`) | Lost: overwrites both triangles' vertex triples in-place; no wedge table threaded. |
| Tangential smooth + project | `remesh/isotropic.rs:427` (`smooth_pass`), `:983` (`smooth_pass_guarded`) | Connectivity kept within pass, positions slide onto `surf`/`lines` BVH; input correspondence discarded. |
| Compaction | `remesh/isotropic.rs:478,1404,1415,1421` (`compact`) | Lost: drops dead faces/verts, densely renumbers all remaining vertices and faces. |
| Budget loop | `drivers/remesh.rs:327,339` (legacy), `:619,703` (guarded) | Repeats `remesh_isotropic_with_*` (guarded warm-starts from prior `out` and picks best). |
| Optional `qem_trim` (guarded) | `drivers/remesh.rs:736,748,761,762` | Lost: plain `decimate::decimate`, pinch split, and `polish_guarded_with_ref` (`isotropic.rs:1430,1465`). |

Result: **no** input vertex, face, edge, or corner identity survives `remesh.tri`.

### `voxel.remesh` (`crates/fymesher-core/src/modules/voxel.rs`)

`VoxelRemesh::run` (`modules/voxel.rs:251`) delegates to `voxel::voxel_remesh` (`voxel/mod.rs:277`) and replaces the surface (`modules/voxel.rs:253`).

| Stage | Location | Vertex / face / corner identity |
|---|---|---|
| Visibility pre-pass | `voxel/mod.rs:289` (`face_visibility`) | Read-only mask `visible` over input faces (`vis_ids` maps BVH `prim` to input face). |
| Sign field & cavity fill | `voxel/mod.rs:363,369,375,378,391,393` | Converts input to grid-space line crossings and brick signs; input faces discarded for extraction. |
| Band distance BVH | `voxel/mod.rs:419` (`Bvh::from_parts`) | Keeps `gpos` and visible input tris only for unsigned distance and projection queries. |
| Surface-nets extraction | `voxel/mod.rs:428`, `voxel/extract.rs:280,329,358` | Lost: synthesizes one vertex per sign-change cycle per cell and one quad (2 tris) per sign-changing edge. |
| Optional QEF sharp move | `voxel/mod.rs:437,449` (`guard::Guard::new`, `bvh.closest`) | Queries `bvh.closest` for input normals only; discards `h.prim`. |
| Optional projection | `voxel/mod.rs:437,472` (`guard::Guard::apply`, `bvh.closest`) | Moves vertices toward `h.point` (backed off or rejected by guard); discards `h.prim`. |
| World transform & pinch split | `voxel/mod.rs:495,497` (`to_world`, `split_pinch_vertices`) | Outputs brand-new `TriMesh` with no provenance array. |

Result: **no** input vertex, face, edge, or corner identity survives `voxel.remesh` (and topology itself can change: cavities vanish, thin features break, holes close).

## 2. Transfer Rule (Closest-Point, Seam-Free Patch, Per-Corner Source Face)

1. **Empty shortcut**: validate `w_in.validate(m_in.n_faces())`; if `w_in.is_empty()`, return `w_in.meta_only()` without building a BVH.
2. **Transfer BVH**: build `Bvh::from_parts` over the non-degenerate triangles of `m_ref` (`norm2(tri_normal_raw) > 0.0`), recording `face_ids: Vec<u32>` mapping `prim -> input face id` (same pattern as `metrics.rs:300-303`).
3. **Centroid seed**: for each output face `f_out = (p0, p1, p2)` in index order, compute centroid `c`, unit geometric normal `n_out` and `reach = max |p_k - c|`. Query `bvh.closest_oriented(c, n_out, 0.0, reach^2)` (rejects back-facing opposite walls, ties by lowest primitive id). If nothing front-facing lies within the face's own size (degenerate `n_out`, a sliver whose normal is noise, an inverted shell), fall back to `bvh.closest(c)` and increment `unoriented_fallbacks`. The hit is the *seed*: it decides the material.
4. **Seam-free patch**: two source faces continue each other when they share an edge and their corner `uv0`, every `uv_extra` set and material agree at both ends. From the seed, walk this adjacency through faces within `1.25 * reach + seed distance` of `c`. Keep the front-facing, non-degenerate ones (and always the seed). The radius matters: a whole chart can wrap round onto its own seam (a longitude cut), and a corner searched over the whole chart would take the far side's UV.
5. **Per-corner source face**: for each corner `p_k`, move the query point 0.001 of the way to `c` (so a corner on a hard normal crease picks its own side), take the closest face of the patch (ties by lowest face id) and project `p_k` itself onto it with `attrs::decimate::closest_bary`. If any weight is non-finite, snap to the nearest vertex of that face with weight `1.0`. Emit `(src_k, bary_k)`.
6. **Reuse existing attribute evaluation** (one pass per corner slot):
   - Call `zip::carry_attrs(w_in, &faces)` (`zip.rs:508`): interpolates `uv0`, every carried set in `uv_extra` (`TEXCOORD_1..3`), `normal` (renormalised; exact weight `1.0` copied bit-for-bit), and `color0`; assigns per-face `material = w_in.material[seed]` (the whole patch shares it); carries `materials`, `gltf_src`, `obj_src`, `skin_src`, `notes`.
   - If `!w_in.skin.is_empty()`, overwrite `attrs.skin` per corner via `attrs::outer::interpolate_skin` (`attrs/outer.rs:94`), matching `skin.outer` (exact copy on weight `1.0`, else per-joint sum sorted descending, truncated to 8, renormalised).
   - **Normal invariant (I6)**: for each carried normal corner, if non-finite, zero-length, or `dot(n, n_out) <= 0.0` (when `n_out` is non-zero), replace with `n_out` and increment `normals_replaced`.
7. **Validate**: run `attrs.validate(m_out.n_faces())` and append concise notes when `unoriented_fallbacks > 0` or `normals_replaced > 0`.

### Seams Policy

Post-pass transfer only: neither `remesh.tri` nor `voxel.remesh` locks UV seams or material borders during geometry rebuild. All three corners of an output face come from one seam-free patch, so no triangle interpolates across a UV seam or two materials, and per-corner `WedgeAttrs` keeps adjacent triangles on opposite sides of a seam as separate wedges. Non-`--attributes` output stays byte-identical.

A single source face per *output* face (the first version of this rule) is wrong whenever the output is coarser than the input: all three corners clamp onto one small triangle, everywhere, not only at seams (UV area out/in 0.01 to 0.15).

## 3. Failure Cases and What the Rule Does

| Case | Behaviour under the rule |
|---|---|
| **Output coarser than input** (no seam involved) | Each corner takes its own source face, so UVs, colours and normals follow the corner's position. |
| **UV seam straddling** (output triangle crosses a seam edge) | Corners beyond the seam clamp onto the patch boundary. **Trade-off**: a thin strip of UV is lost or repeated along the seam. |
| **Charts smaller than an output face** (atlas of many small islands) | The face can only show the seed's island: its corners clamp to that island and the UV area shrinks locally; a per-triangle atlas collapses as under the single-face rule. Re-unwrap and bake instead. |
| **Multi-UV-set** (`TEXCOORD_0..3` with distinct seam layouts) | A seam in any carried set bounds the patch, and every set uses the same `(src_k, bary_k)`, so no set mixes islands within a triangle. |
| **Material boundary** | Per-face material is the seed's and the patch stops at the border; borders stair-step to remesh triangle edges because remesh does not lock them. |
| **Hard / authored normal creases** | Normals do not bound the patch (flat shading would make every face its own patch). The inset query resolves a corner on a crease to its own side; a triangle straddling a crease interpolates each side's normals at its corners. Opposing or zero-length normals fall back to `n_out`. |
| **Thin walls / double shells** | `closest_oriented(..., min_cos = 0.0)` blocks opposite back-facing walls. If no front-facing triangle exists (flipped/isolated face), `bvh.closest` fallback may sample the opposite wall (`unoriented_fallbacks`). |
| **Vertex colours & skin weights** | Clamped barycentric interpolation on the corner's source face (`carry_attrs`, `interpolate_skin`, max 8 influences, renormalised). Colours are clamped at UV seams too, since the patch stops there. |
| **Tangents (`TANGENT`)** | Never carried (consistent with `docs/design/ATTRIBUTES_v01.md`); downstream readers recompute MikkTSpace tangents. |
| **Degenerate / collinear input faces** (e.g. `repair_input: true`) | Skipped when building the transfer BVH via `face_ids`; non-finite `closest_bary` falls back to nearest vertex of `src`. |
| **Retired components / repaired input (`remesh.tri`)** | Querying pre-remesh `m_ref` avoids threading face maps through `repair_manifold`, `retire_subresolution_components`, `decimate`, and `qem_trim`, but retired components stay in `m_ref` and can win a centroid query if closer than the surviving shell. |
| **`voxel.remesh` synthesized caps / cavities** | Capped open rims and filled holes have no direct source triangle; nearest face attributes clamp and stretch across the cap. Such faces (centroid or a corner farther than one mean output edge from every source triangle) are counted: `voxel[].faces_synthesized` / `synthesized_share` plus a `notes` line; no fidelity is claimed for them. **Source set (decided by measurement, below): visible input faces only when `visibility` and `fill_cavities` are on (the defaults); otherwise the whole input.** FYM-FIX312: the visibility pass also misses deep recess walls, so an output face farther than one mean edge from the visible set but within it of the full input is transferred from the full input, and only faces far from the full input count as synthesized. Hidden-skin sphere (inner skin at r 0.999), 2k / 20k: full input takes hidden attributes on 7.8 % of corners (uv error mean 1.38 chart widths), visible-only 0 % (0.0000). Sunken rowboat: full input takes 5.6 / 5.6 / 2.3 % of corners (direct faces) from hidden faces. With `fill_cavities: false` the cavity wall is real output: visible-only mis-sources 26 % of corners, full input 0 %. |

### `voxel.remesh` source-set measurement (FYM-INT297)

`cell` from `target_faces` 2000 / 20000 / 80000 (small budgets clamp to `max_cell_rel`). UV error on direct-source faces in chart widths (6-chart box atlas, analytic truth on the outer skin), mean / max; colour error mean on a linear position colour. "same" = both sets give identical numbers.

| shape (budget) | synthesized share | full input: uv err, colour err | visible only: uv err, colour err |
|---|---|---|---|
| sphere, cylinder, torus, cube, spool, filled cavity (all) | 0 % | <= 0.0001 / 0.012, <= 0.0002 | same |
| open head (all) | 11.1 - 11.9 % | <= 0.0002 / 0.030, <= 0.0003 | same |
| cube with a hole (2k / 20k, 80k) | 0.05 %, 0.09 % | 0.0000, 0.0001 | same |
| sphere + inner skin r 0.999 (2k / 20k) | 0 % | 1.38 / 17.8, 0.060 (7.8 % of corners hidden) | 0.0000 / 0.009, 0.0000 (0 %) |
| sphere + inner skin r 0.999 (80k) | 0 % | 0.005 / 17.8, 0.0002 (0.03 %) | 0.0000 / 0.006, 0.0000 (0 %) |
| sphere + inner skin r 0.98 (all) | 0 % | <= 0.0000 / 0.009 | same |

Real assets (no analytic truth): `oil_barrel_lod0` (all faces visible) is identical under both sets, UV area out/in 0.96 / 0.96 / 0.99. `swp_rowboat_sunken_lod0` (374 of 3,179 faces hidden), 2k / 20k / 80k: the sets differ on 5.1 / 5.1 / 1.7 % of corners (direct faces); UV area out/in 0.83 / 0.85 / 0.92 (full) against 0.80 / 0.82 / 0.90 (visible); the full set's extra area comes with 5.6 / 5.6 / 2.3 % of corners taken from hidden faces.

## 4. Cost and Alternatives

- **Memory**: holds one `m_ref` copy during `remesh` (moved into `Bvh::from_parts` afterward), the BVH (`pos * 24 + prims * 12 + ids * 4 + nodes * 32 + tri32 * 36` bytes), the seam adjacency (about 16 bytes per input corner while building, 8 to 12 after), one 4-byte visit mark per input face, and three `ZipFace` entries plus three temporary attribute tables per output face. Not measured on 19-31 M triangle inputs.
- **Compute**: one BVH build, one adjacency sort, then per output face one or two closest-point queries, a walk over the patch (about the number of input faces under the output face) and three scans of it; single-threaded and deterministic.
- **If crisp UV/material seams are required later**: two heavier alternatives exist — (a) lock UV/material seam edges as features inside `remesh` (changes geometry vs non-`--attributes` and stalls high-chart atlases), or (b) re-unwrap + bake (`docs/SPINE.md` P4-bake / P6-uv).
