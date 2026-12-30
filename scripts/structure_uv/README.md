# scripts/structure_uv: nice UVs from the function search (FYM-FS2)

The function search (`scripts/spikes/structure/`, being promoted to `scripts/structure/` by FYM-FS1) explains a mesh
as a program of terms: boxes, cylinders, cones, spheres, extrusions, revolutions, added or subtracted. Every term has a
known exact unwrap, and terms with the same function are known instances, so they can share UV space without any
symmetry detection (`docs/SPINE.md`, Pillar 6). This directory turns that into a working step. It does no texture
baking.

```
python3 scripts/structure_uv/unwrap.py --in DIR --out model_uv.glb [--unique] [--texel-density N]
```

`DIR` is the function arm's output: one mesh and one program file.

- Mesh: `mesh.glb`, `mesh.obj` or the first `*.obj` / `*.glb` in the directory.
- Program file, in any of these shapes:
  - `program.json` (FS1);
  - `analysis.json` (from `structure_arm.py --cache-json`);
  - `*_prog.json` (from `program_search.py`);
  - `*.truth.json` (bench-generator ground truth).

`tools/make_inputs.py` builds such directories.

The command writes the GLB and, next to it, `uv_report.json`:

- `TEXCOORD_0` = **UV0, the readable layer.** Each instance group gets one block holding the prototype's full chart
  set. A box always reads as a cross, and a cylinder as a strip with its caps above and below it. Instances are
  stacked on that block. Blocks are shelf-packed in term order. Faces that no term explains get their own band under
  a gap. All charts share one texel density.
- `TEXCOORD_1` = **UV1, the machine-efficient layer.** It keeps the same seams, but every chart is unique (no
  stacking). Charts are packed tightly by a deterministic raster bottom-left packer (4 rotations, 2-texel margin).
  Before either layer is laid out, corners of one vertex inside one chart that differ only by float noise
  (< 1e-5 x the chart extent) are welded to their mean, so UV1 cuts exactly where UV0 does.
- `uv_report.json` has one entry per chart: term id, class, 3D area, UV0 / UV1 area, stretch, instance group,
  stacked, mirrored and unfolded. It also lists the terms with their seams, the instance groups, the explained area
  share and the residual backend.

Exit codes: `0` ok; `2` bad input (no directory, mesh or program; output not `.glb`; `--texel-density <= 0`); `1`
internal error. Output is deterministic: two runs give byte-identical files (tested).

## The unwrap rule per term

All rules work in the term's canonical frame. `terms.canonicalise` picks it so that every instance of a group has the
same local shape.

| term | UV0 charts | seams | distortion |
|---|---|---|---|
| box | one unfolded cross: +z in the centre, +-x left / right, +-y above / below, -z after +y. Faces that are adjacent in 3D are adjacent in UV | the 7 cut edges of the cross | exactly 1.0 |
| cylinder | side = one rectangle (polygon perimeter x height); top and bottom caps = discs above and below it | ONE vertical seam, on the least visible side (lowest visible area by `fymesher visibility --scores`, snapped to a mesh edge line) | 1.0 (rigid unfolding of the facets) |
| cone | side = one fan sector (exact development of the frustum); caps = discs | one seam on the least visible side | 1.0 |
| extrusion | one strip per profile loop (perimeter x height); top and bottom caps = the profile polygon. A strip longer than 6 x its height (a plank's side) is cut at the profile's creases (> 30 deg, the hard edges) into straight pieces stacked under each other, so one long strip does not set the atlas size | one seam per loop on the least visible side, chosen for the whole instance group so stacked copies agree (cut strips: the creases) | 1.0 (tapered: rigid unfolding) |
| revolution | the profile is split at creases (> 20 deg) into runs. A straight band run is a frustum and is developed exactly. A curved band becomes a strip (u = mean radius x angle, v = profile arc length). A disc-like run (flatter than 1:2) becomes a polar disc | one seam angle per instance, on the least visible side | 1.0 on frustum bands; curved bands and sloped discs are not developable (measured Linf up to 1.66 on a lathe) |
| sphere | two hemispherical discs, Lambert azimuthal equal-area. They keep area (uniform texel density); the angle distortion grows to 1.41 at the rim. A lat-long strip was rejected: its two poles have unbounded stretch | the equator | area 1.0, Linf 1.41 |
| planar patch | the polygon | its border | 1.0 |

How a face is assigned to a term:

- Its three vertices must lie on the term's surface. For flat patches that means within 0.8 % of the bounding-box
  diagonal; the arm emits half and mirrors it, which moves surfaces up to ~0.4 % off the terms. For curved patches it
  means between the inscribed polygon and the true surface.
- Its normal must agree with the patch's outward normal: within 8 deg for flat patches and 40 deg for curved ones.
  Subtracted terms use the inward normal.
- A face that fits several terms (for example a coplanar face of two interpenetrating union shells) goes to the term
  that owns most of its connected shell.

On developable patches (box faces, caps, cylinder, cone and extrusion sides, revolution frustum bands), the analytic
chart is refined by rigidly unfolding the actual mesh facets. The unfolded result is then fitted onto the analytic
chart with a rotation and a translation. That is why the distortion on primitive faces is exactly 1.0 and not the
1-3 % chord / arc error of a parametric map.

**Instances.** Terms with the same type, op and canonical parameters, within 1.5 % of their size, form one group;
multipart programs keep their own repetition groups. The rules compare function parameters, never the mesh:

- Boxes: half extents, sorted.
- Cylinders and cones: radii and length.
- Extrusions: the profile in its principal frame. A profile that only matches after a reflection is a MIRRORED
  instance. Its UV winding is reversed on the shared chart; the metric counts this as a mirrored island, not as a flip.

Each group is stacked on one chart in UV0. `--unique` gives every term its own chart.

**Faces no term explains** go to `residual.placeholder_unwrap`, the single plug point for lane FYM-X1b's winner. It
runs Blender Smart UV Project at 66 deg in one leased Blender process when a Blender binary is found, and otherwise a
box projection. Each residual island is rescaled to the common texel density and placed in UV0's bottom band.

## Measuring

`tools/bench.py` scores every arm with ONE metric implementation (`uv_metrics.uv_metrics`, unit-tested on a cube and a
cylinder):

- islands;
- seam length (3D, also relative to sqrt(area));
- stretch L2 / Linf (Sander et al. 2001; global density normalised);
- per-island distortion;
- texel-density CV;
- flips;
- mirrored islands;
- undeclared overlap (1024^2 raster; declared instance stacking excluded);
- packing;
- straight-border share;
- reuse recall / precision against the program's instancing.

The arms are ours UV0, ours UV1, Blender Smart UV 66 deg, and Blender Cube or Cylinder Projection where applicable.
`uv_sheets.py` draws one JPEG per object: the UV layout coloured by term and labelled, next to a checker-textured
software render, with rows for ours UV0, ours UV1 and Smart UV.

`tools/u1_state.py` records what the FYM-U1 spike (`scripts/spikes/uv/`) does on the same kind of objects.

Results of the FYM-FS2 run: `out/funcuv_v01/` (`metrics.csv`, `results.json`, sheets, per-object reports). The
hand-back is `review FYM-FS2-uvs-from-functions`.

## Limits

- Only the term types above get structured charts. Capsules, tori and organic terms fall to the residual unwrap.
- UV0 keeps each function's whole chart (readable), so a term that is mostly buried wastes UV0 space. UV1 does not.
- The function search explains at least 30 % of the surface on only 2 of the 17 public real models tried: gopro clamp
  and cord spool. Everything else is residual.
- Dependencies: numpy and scipy for the step itself, trimesh to read meshes, Pillow for the sheets, and a Blender
  binary for the placeholder and the Blender arms. `tools/make_inputs.py` sets B / real need manifold3d (the spike's
  emitter).
