# THIRD_PARTY (fymesher-quadwild)

This crate (`crates/fymesher-quadwild`, `GPL-3.0-or-later`) ports algorithms and data structures
from the following upstream projects into pure Rust. Every upstream repository's licence file is
copied verbatim under `LICENSES/` (and GNU GPL-3.0 is copied verbatim as `LICENSE`).

## Upstream sources & commit provenance

| Crate module | Upstream project & paper | Repository & exact commit read | Upstream licence | Verbatim licence file |
|---|---|---|---|---|
| `src/dynmesh.rs`, `src/trace.rs`, `src/layout.rs` (rework-1, 2026-12-03) | **QuadWild** — Pietroni, Nuvoli, Alderighi, Cignoni, Tarini, *"Reliable Feature-Line Driven Quad-Remeshing"*, ACM TOG 40(4), SIGGRAPH 2021 (`quadwild/trace.cpp`, `components/quad_from_patches/quad_from_patches.cpp`, `tracing/vert_field_graph.h`, `tracing/tracer_interface.h`, `tracing/patch_tracer.h`) | `https://github.com/nicopietroni/quadwild` (`9d1f27ad3c6e8b2800df27e2c14f70c5baf0250e`); `https://github.com/cgg-bern/xfield_tracer_fork` (`2913b67607a2515bdc8019c582939fb32affbaa0`) | GPL-3.0-or-later | `LICENSE`, `LICENSES/GPL-3.0-quadwild-bimdf-libQEx.txt`, `LICENSES/GPL-3.0-xfield_tracer.txt` |
| `src/bimdf.rs` | **QuadWild Bi-MDF** — Heistermann, Warnett, Bommes, *"Min-Deviation-Flow in Bi-directed Graphs for T-Mesh Quantization"*, ACM TOG 42(4), SIGGRAPH 2023 (`libs/quadretopology/quadretopology/qr_flow.cpp`) | `https://github.com/cgg-bern/quadwild-bimdf` (`e722c7e961982cf61db7c10812329dd0fc7d60df`) | GPL-3.0-or-later | `LICENSE`, `LICENSES/GPL-3.0-quadwild-bimdf-libQEx.txt` |
| `src/bimdf.rs`, `src/mcf.rs` | **libsatsuma** — Martin Heistermann, Bi-MDF reductions & double-cover solver (`Extra/Highlevel.cc`, `Reductions/BiMDF_to_BiMCF.cc`, `Reductions/BiMCF_to_MCF.cc`, `Solvers/BiMDFDoubleCover.cc`) | `https://github.com/cgg-bern/libsatsuma` (`4e96979ecb11bbfe8d9c05e8f8be1ecb992ca5fd`) | MIT | `LICENSES/MIT-libsatsuma.txt` (reproduced verbatim below) |
| `src/grid.rs` (rework-1, 2026-12-03) | **libQEx** — Ebke, Bommes, Campen, Kobbelt, *"QEx: Robust Quad Mesh Extraction"*, ACM TOG 32(6), SIGGRAPH Asia 2013 (`src/MeshExtractorT.cc`, `src/TransitionFunction.hh`); and **quadretopology** mapping/patterns (`includes/qr_mapping.cpp`, `patterns/patchgen/`) | `https://github.com/hcebke/libQEx` (`517dcaa0cc87646baa89e52cfc8e23766776f6d5`); `https://github.com/cgg-bern/quadwild-bimdf` (`e722c7e961982cf61db7c10812329dd0fc7d60df`) | GPL-3.0-or-later | `LICENSE`, `LICENSES/GPL-3.0-libQEx.txt`, `LICENSES/GPL-3.0-quadwild-bimdf-libQEx.txt` |

**Rework-1 (2026-12-03, review V-FYMESHER-M3B):** the special-cased first version (`patch_layout.rs`, `qex_extract.rs`, `features_ext.rs`, `solidify.rs`) moved to `crates/fymesher-quadwild/attic_v01/` (not compiled, kept for the record). The general pipeline that replaced it (`dynmesh.rs`, `trace.rs`, `layout.rs`, `quantize.rs`, `grid.rs`, `driver.rs`) was written in this run from the methods of the papers above (motorcycle-style separatrix tracing inserted into the mesh, patch validity in field quarter turns, trace selection, Bi-MDF T-mesh quantisation with zero arcs, per-patch Tutte maps and grid / midpoint patterns); no upstream source file was opened in rework-1. `bimdf.rs` (solver part) and `mcf.rs` are the earlier port and keep their notices. The crate stays GPL-3.0-or-later; `fymesher-core` is unchanged.

## Upstream copyright notices

- **QuadWild & xfield_tracer**: Copyright (C) 2021 The authors of *Reliable Feature-Line Driven Quad-Remeshing* (Nico Pietroni, Stefano Nuvoli, Thomas Alderighi, Paolo Cignoni, Marco Tarini). Licensed under the GNU General Public License, version 3 or (at your option) any later version.
- **quadwild-bimdf (`qr_flow.cpp`)**: Copyright (C) 2023 Martin Heistermann `<martin.heistermann@unibe.ch>`. Licensed under the GNU General Public License, version 3 or (at your option) any later version.
- **libQEx**: Copyright (C) 2013 Computer Graphics Group, RWTH Aachen University (David Bommes, Hans-Christian Ebke). Licensed under the GNU General Public License, version 3 or (at your option) any later version.
- **libsatsuma**: Copyright (c) 2023 Martin Heistermann `<martin.heistermann@unibe.ch>`. Licensed under the MIT License (verbatim below).

## Verbatim MIT licence (`libsatsuma`)

```text
MIT License

Copyright (c) 2023 Martin Heistermann <martin.heistermann@unibe.ch>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Verbatim GNU GPL-3.0 licence (`QuadWild`, `quadwild-bimdf`, `xfield_tracer_fork`, `libQEx`)

The full verbatim text of the GNU General Public License Version 3 (29 June 2007) is stored in:
- `crates/fymesher-quadwild/LICENSE`
- `crates/fymesher-quadwild/LICENSES/GPL-3.0-quadwild-bimdf-libQEx.txt`
- `crates/fymesher-quadwild/LICENSES/GPL-3.0-xfield_tracer.txt`
- `crates/fymesher-quadwild/LICENSES/GPL-3.0-libQEx.txt`
