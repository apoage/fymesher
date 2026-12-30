# THIRD_PARTY

Code ported or translated from other projects, with origin, licence and the original notice.

**No third-party source file is copied or translated into `fymesher-core`, `fymesher-cli` or `fymesher-py` (checked 2026-12-02, M3 rework-1); the permissive vendored MikkTSpace crate `crates/fymesher-mikk` (`MIT OR Apache-2.0`, carrying Morten S. Mikkelsen's 2011 zlib-style notice) is covered in §MikkTSpace below, and the GPL route-B crate is covered in §M3B below.** Methods are
implemented from their papers (`docs/PAPERS.md`). The core stays MIT OR Apache-2.0 (`docs/LICENSE_DECISION.md`, FYM-Q1
option D): no GPL code in `crates/fymesher-core`; the GPL route-B crate `crates/fymesher-quadwild` is built separately (§M3B Route B below). M3 route A
(`crates/fymesher-core/src/quad/`) follows two methods whose reference code is permissive; their structure (not their
text) is what route A shares with them, so their notices are kept here in case a later reviewer or the owner treats the
method structure as a port. The licence texts below are the upstream `LICENSE.txt` files **verbatim** (fetched 2026-12-02 from
`raw.githubusercontent.com/<repo>/master/LICENSE.txt`; sha256 and last upstream commit to the file given per block).

| our file | method / reference code | upstream licence | what we share |
|---|---|---|---|
| `quad/posfield.rs` | Instant Meshes: Jakob, Tarini, Panozzo, Sorkine-Hornung, "Instant Field-Aligned Meshes", SIGGRAPH Asia 2015; code github.com/wjakob/instant-meshes | BSD-3-Clause + "Enhancements" grant-back clause (text below) | extrinsic 4-RoSy compatibility, the tangent-plane "middle point", the 4 x 4 lattice-candidate search, rounding to the lattice point nearest the vertex, a matching-based vertex hierarchy (coarse-to-fine). Written from the paper (the middle point re-derived, see the doc comment) |
| `quad/offsets.rs`, `quad/extract.rs` | QuadriFlow: Huang, Zhou, Niessner, Guibas, "QuadriFlow: A Scalable and Robust Method for Quadrangulation", SGP 2018; code github.com/hjwdzh/QuadriFlow | BSD-3-Clause + "Enhancements" grant-back clause (text below; see the README note) | integer edge offsets, consistency repaired by a min-cost flow on the dual graph, extraction by collapsing zero-offset edges, sharp-edge constraints. Our flow is solved by successive shortest paths (Dijkstra with 4 rotation states per face); no network-flow library or code |

Notes:
- **Authors.** Instant Meshes: Wenzel Jakob, Daniele Panozzo, Marco Tarini, Olga Sorkine-Hornung. QuadriFlow's
  copyright line names **Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and Leonidas Guibas** (the
  paper's author list has no Shewchuk; the licence file's holder list is what counts for the notice).
- **QuadriFlow README vs LICENSE.txt.** The upstream README ("## Licenses") says "QuadriFlow is released under MIT
  License" and links `LICENSE.txt`; the linked file is the BSD-3-Clause text with the Enhancements clause below. We
  follow the file (the stricter reading: keep the notice, the conditions and the disclaimer; no endorsement). Its
  third-party dependencies (Boost, Lemon, Eigen incl. LGPL sparse Cholesky, pcg32, parallel_stable_sort) are not used
  here.
- **The Enhancements clause** (both files): no duty to publish or send anything; if we publish an enhancement of *their
  software* (or send it to the authors) without a separate licence, the authors get a non-exclusive royalty-free licence
  to it. fymesher contains none of their source, so my reading (not legal advice) is that the clause binds only if a
  later change ports their code; it is kept here verbatim either way.
- If a binary of fymesher is distributed, this file ships with it (BSD-3 condition 2, in case the method structure is
  read as a derivative).

## Rust and Python dependencies (audited 2026-12-04, FYM-T4)

Source: `cargo metadata` over `Cargo.lock` (normal + build deps of all four workspace crates; 155 packages in the host x86_64-linux closure incl. the
workspace crates, checked with `cargo metadata --filter-platform x86_64-unknown-linux-gnu`; the whole `Cargo.lock` has 213 across all targets; recounted by FYM-F1 on 2026-12-16 with `cargo metadata --locked`: 220 packages, 5 of them the workspace crates) and the installed `requirements-dev.txt` pins. No source of these is copied into the repo; they are
linked / imported. Licence expressions are the crates' own `license` fields. **Among the Rust crates, no copyleft, non-commercial or unlicensed
dependency exists except our own `fymesher-quadwild` (GPL-3.0-or-later)** (the Python wheels below are a separate matter).

- Almost all crates are `MIT`, `MIT OR Apache-2.0` or similar (Unlicense OR MIT, Zlib, BSD-3-Clause OR Apache-2.0).
- Non-MIT/Apache-only ones: `numpy` (rust-numpy 0.30) and `atomic-wait` 1.1 are `BSD-2-Clause`; `r-efi` 5.3 / 6.0 are
  `MIT OR Apache-2.0 OR LGPL-2.1-or-later` (we use it under MIT / Apache-2.0, an OR choice); `unicode-ident` carries
  `Unicode-3.0` for its tables (an AND term, permissive); `Apache-2.0 WITH LLVM-exception` (target-lexicon, ar_archive_writer); `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` (wasip2 1.0.4, wit-bindgen 0.57.1: an OR choice, used under MIT / Apache-2.0; added to this list by FYM-F1 after review GLM-LC4); `BSD-3-Clause OR Apache-2.0` (moxcms, pxfm).
- Added by FYM-GM1 / GM1b (`fymesher-core`, used by `zip.rs` / `skin.rs`): `robust` 1.2.0 (`MIT OR Apache-2.0`; Rust port of Shewchuk's adaptive-precision predicates) and `spade` 2.15.1 (`MIT OR Apache-2.0`; constrained Delaunay triangulation); licences read from the crates' own `Cargo.toml` `license` fields (checked 2026-12-14). Both are linked, no source copied.
- Added by FYM-BK3 (`fymesher-core` internal baker): direct dependencies `image` 0.25.10 (`MIT OR Apache-2.0`, already in `Cargo.lock` via `gltf`, plus optional feature `webp` pulling `image-webp` 0.2.4, `MIT OR Apache-2.0`, and `byteorder-lite` / `quick-error`, `MIT OR Unlicense`) and `png` 0.18.1 (`MIT OR Apache-2.0`, already in `Cargo.lock`); optional feature `gpu` (off by default) adding `wgpu` 31.0.1 (`MIT OR Apache-2.0`; transitive `wgpu-*` / `naga` / `ash` / `khronos-egl` / `gpu-alloc` / `gpu-descriptor` / `spirv` closure audited via `cargo metadata`: all permissive `MIT`, `Apache-2.0`, `MIT OR Apache-2.0`, `ISC`, `Zlib`, or dual/triple with `MIT`, zero copyleft), `pollster` 1.0.3 (`MIT OR Apache-2.0`), and `bytemuck` 1.25.2 (`Zlib OR Apache-2.0 OR MIT`, already in `Cargo.lock`); plus our permissive workspace crate `fymesher-mikk` (§MikkTSpace below). Licences verified from each crate's `Cargo.toml` (2026-12-16).
- Generate notices for each CLI binary from the same checkout and build, adding the release feature flags to both
  Cargo commands. Keep the two JSON inputs private. From the repository root, stop on any error:

  ```sh
  cargo metadata --locked --format-version 1 > metadata.json &&
  cargo build --locked --release -p fymesher-cli --message-format=json > build.jsonl &&
  python3 scripts/release/build_notices.py metadata.json build.jsonl > NOTICES.txt
  ```

  `NOTICES.txt` is UTF-8: package/version, declared licence and features per line, then named licence and notice
  texts (including `scripts/release/MIT-supplement.txt` for specific crates missing standalone files). This is a
  conservative inventory of Cargo artifacts, including build tools, not a linker report. Review for additional
  embedded or native components, and ship the notices, GPL text and matching Corresponding Source together.
- Python (`requirements-dev.txt`, dev / test only, not shipped): jax, jaxlib Apache-2.0; numpy BSD-3-Clause (wheel bundles
  0BSD / MIT / Zlib / CC0 parts); scipy BSD-3-Clause; trimesh MIT; pytest MIT; maturin MIT OR Apache-2.0; mcp MIT. The wheel
  `fymesher` itself requires only `numpy` at run time.
- Bundled libraries inside the third-party pip wheels (per the wheels' own `LICENSE.txt`; installed by pip, not redistributed by us): numpy 2.5.5 `numpy.libs/libscipy_openblas*.so` carries OpenBLAS (BSD-3-Clause) and libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1); scipy 1.18.1 `scipy.libs/` carries libgfortran (same) and libquadmath (LGPL-2.1-or-later).

## Instant Meshes `LICENSE.txt` (verbatim)

Source: https://github.com/wjakob/instant-meshes/blob/master/LICENSE.txt, last changed upstream in commit
a9d40b19bf78483e366c0b49ecb86032739ef278 (2015-12-15); sha256 of the fetched file
a4b8fca34e796e6a25b38d4be0eb60a607ecc4e642e191e44eafaad3f4ba0dd0.

```text
Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini,
and Olga Sorkine-Hornung. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches, or
upgrades to the features, functionality or performance of the source code
("Enhancements") to anyone; however, if you choose to make your Enhancements
available either publicly, or directly to the authors of this software, without
imposing a separate written license agreement for such Enhancements, then you
hereby grant the following license: a non-exclusive, royalty-free perpetual
license to install, use, modify, prepare derivative works, incorporate into
other computer software, distribute, and sublicense such enhancements or
derivative works thereof, in binary and source code form.
```

## QuadriFlow `LICENSE.txt` (verbatim)

Source: https://github.com/hjwdzh/QuadriFlow/blob/master/LICENSE.txt, last changed upstream in commit
71b83a91d2842b7746709802b454ec47e371869a (2018-07-16); sha256 of the fetched file
14737a4779999eda6fcedaaa1f0d8180369dc9cbe2bdf300171a6fa8b6c44ee8 (the upstream file has no final newline).

```text
Copyright (c) 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner,
Jonathan Shewchuk and Leonidas Guibas. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches, or
upgrades to the features, functionality or performance of the source code
("Enhancements") to anyone; however, if you choose to make your Enhancements
available either publicly, or directly to the authors of this software, without
imposing a separate written license agreement for such Enhancements, then you
hereby grant the following license: a non-exclusive, royalty-free perpetual
license to install, use, modify, prepare derivative works, incorporate into
other computer software, distribute, and sublicense such enhancements or
derivative works thereof, in binary and source code form.
```

## `quad.quadriflow` (`crates/fymesher-quadriflow`, MIT OR Apache-2.0; FYM-QF2)

**Nothing is vendored, linked or translated.** Owner decision FYM-OQ-13 (2026-12-11): the upstream QuadriFlow C++ is
not vendored, not even behind an optional feature. The optional crate (CLI feature `quadriflow`, off by default) is
our own Rust: it writes the mesh as an OBJ, runs a QuadriFlow **executable the user built** (`FYMESHER_QUADRIFLOW`, or
`quadriflow` on `PATH`) as a separate process, and reads the quad OBJ back (`Licence::External` in the module
registry). `scripts/quadriflow/build_upstream.sh` downloads and builds that executable **outside the repository**;
what it fetches (pinned, checked by the script) and under which licence the user then holds it:

| fetched by `build_upstream.sh` | pin | sha256 | licence |
|---|---|---|---|
| github.com/hjwdzh/QuadriFlow | commit `810b7a0` (`LICENSE.txt` sha256 `14737a4779999eda6fcedaaa1f0d8180369dc9cbe2bdf300171a6fa8b6c44ee8`) | git commit pin | BSD-3-Clause + Enhancements clause (§QuadriFlow `LICENSE.txt` above); its `3rd/` LEMON (Boost-style) is built as an upstream subproject |
| Eigen 3.4.0 (`eigen-3.4.0.tar.gz`, gitlab.com/libeigen) | 3.4.0 | `8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72` | MPL-2.0 headers, plus Eigen's LGPL-2.1 `SimplicialLLT`, which upstream `optimizer.cpp` uses unless `EIGEN_MPL2_ONLY` is defined (the script builds upstream as is, the measured configuration) |
| Boost 1.86.0 headers (`boost_1_86_0.tar.bz2`, archives.boost.io) | 1.86.0 | `1bed88e40401b2cb7a1f76d4bab499e352fa4d0c5f31c0dbae64e24d34d7513b` | BSL-1.0 (headers only; Boost.Graph max-flow) |

A fymesher binary built with `--features quadriflow` contains no QuadriFlow code; distributing a QuadriFlow executable
next to it is the distributor's act under the licences above.

## M3B Route B (`crates/fymesher-quadwild`, GPL-3.0-or-later)

Added under owner decision `FYM-Q1 -> option D` (`docs/LICENSE_DECISION.md`): `crates/fymesher-quadwild` is an
independent pure-Rust workspace crate (`license = "GPL-3.0-or-later"`) linked optionally behind `fymesher-cli`'s
`route-b` feature flag (`--backend route-b`). `crates/fymesher-core` remains `MIT OR Apache-2.0` and untouched.
Full upstream provenance and verbatim licence texts live in `crates/fymesher-quadwild/THIRD_PARTY.md`,
`crates/fymesher-quadwild/LICENSE`, and `crates/fymesher-quadwild/LICENSES/`.

| our file (`crates/fymesher-quadwild/`) | upstream project, paper & commit read | upstream licence | verbatim licence file |
|---|---|---|---|
| `src/dynmesh.rs`, `src/trace.rs`, `src/layout.rs` (rework-1, 2026-12-03) | **QuadWild**: Pietroni, Nuvoli, Alderighi, Cignoni, Tarini, *"Reliable Feature-Line Driven Quad-Remeshing"*, ACM TOG 40(4) (SIGGRAPH 2021); `github.com/nicopietroni/quadwild` (`9d1f27ad3c6e8b2800df27e2c14f70c5baf0250e`) and `github.com/cgg-bern/xfield_tracer_fork` (`2913b67607a2515bdc8019c582939fb32affbaa0`) | GPL-3.0-or-later | `crates/fymesher-quadwild/LICENSE`, `crates/fymesher-quadwild/LICENSES/GPL-3.0-xfield_tracer.txt` |
| `src/bimdf.rs` | **QuadWild Bi-MDF**: Heistermann, Warnett, Bommes, *"Min-Deviation-Flow in Bi-directed Graphs for T-Mesh Quantization"*, ACM TOG 42(4) (SIGGRAPH 2023); `github.com/cgg-bern/quadwild-bimdf` (`e722c7e961982cf61db7c10812329dd0fc7d60df`, `qr_flow.cpp`) | GPL-3.0-or-later | `crates/fymesher-quadwild/LICENSES/GPL-3.0-quadwild-bimdf-libQEx.txt` |
| `src/bimdf.rs`, `src/mcf.rs` | **libsatsuma**: Martin Heistermann, Bi-MDF double-cover solver & reductions (`github.com/cgg-bern/libsatsuma`, `4e96979ecb11bbfe8d9c05e8f8be1ecb992ca5fd`) | MIT | `crates/fymesher-quadwild/LICENSES/MIT-libsatsuma.txt` |
| `src/grid.rs` (rework-1, 2026-12-03) | **libQEx**: Ebke, Bommes, Campen, Kobbelt, *"QEx: Robust Quad Mesh Extraction"*, ACM TOG 32(6) (SIGGRAPH Asia 2013); `github.com/hcebke/libQEx` (`517dcaa0cc87646baa89e52cfc8e23766776f6d5`) and `quadwild-bimdf` `qr_mapping.cpp` | GPL-3.0-or-later | `crates/fymesher-quadwild/LICENSES/GPL-3.0-libQEx.txt` |

**Rework-1 (2026-12-03, review V-FYMESHER-M3B):** the special-cased first version (`patch_layout.rs`, `qex_extract.rs`, `features_ext.rs`, `solidify.rs`) moved to `crates/fymesher-quadwild/attic_v01/` (not compiled, kept for the record). The general pipeline that replaced it (`dynmesh.rs`, `trace.rs`, `layout.rs`, `quantize.rs`, `grid.rs`, `driver.rs`) was written in this run from the methods of the papers above (motorcycle-style separatrix tracing inserted into the mesh, patch validity in field quarter turns, trace selection, Bi-MDF T-mesh quantisation with zero arcs, per-patch Tutte maps and grid / midpoint patterns); no upstream source file was opened in rework-1. `bimdf.rs` (solver part) and `mcf.rs` are the earlier port and keep their notices. The crate stays GPL-3.0-or-later; `fymesher-core` is unchanged.

Notices (`crates/fymesher-quadwild`):
- **QuadWild & xfield_tracer** (GPL-3.0-or-later): Copyright (C) 2021 Nico Pietroni, Stefano Nuvoli, Thomas Alderighi, Paolo Cignoni, Marco Tarini.
- **quadwild-bimdf** (GPL-3.0-or-later): Copyright (C) 2023 Martin Heistermann `<martin.heistermann@unibe.ch>`.
- **libQEx** (GPL-3.0-or-later). Upstream file header, verbatim (fetched 2026-12-03 from
  `https://raw.githubusercontent.com/hcebke/libQEx/517dcaa0cc87646baa89e52cfc8e23766776f6d5/src/MeshExtractorT.hh`, commit
  `517dcaa0cc87646baa89e52cfc8e23766776f6d5`, the commit `src/grid.rs` cites; FYMESHER-M4 step 0, closes the M3B open item):
  ```
  /*
   * Copyright 2013 Computer Graphics Group, RWTH Aachen University
   * Authors: David Bommes <bommes@cs.rwth-aachen.de>
   *          Hans-Christian Ebke <ebke@cs.rwth-aachen.de>
   *
   * This file is part of QEx.
   *
   * QEx is free software: you can redistribute it and/or modify it under
   * the terms of the GNU General Public License as published by the Free
   * Software Foundation, either version 3 of the License, or (at your
   * option) any later version.
   *
   * QEx is distributed in the hope that it will be useful, but WITHOUT ANY
   * WARRANTY; without even the implied warranty of MERCHANTABILITY or
   * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
   * for more details.
   *
   * You should have received a copy of the GNU General Public License
   * along with QEx.  If not, see <http://www.gnu.org/licenses/>.
   */
  ```
- **libsatsuma** (MIT): Copyright (c) 2023 Martin Heistermann `<martin.heistermann@unibe.ch>`. Full MIT licence text reproduced verbatim in `crates/fymesher-quadwild/LICENSES/MIT-libsatsuma.txt` and `crates/fymesher-quadwild/THIRD_PARTY.md`.

## Test fixtures (mesh data under `crates/*/tests/data/`, not shipped in any crate)

| file | what it is | source | upstream licence |
|---|---|---|---|
| `crates/fymesher-core/tests/data/a4_f1_component.glb` | a 1,205-face component of the Khronos ToyCar sample model, extracted by the reviewer of GLM-R9 as the reproducer of finding F1 and committed by FYM-A4 (`f9bee38`, hand-backs FYM-A4 / FYM-A4v); FYM-F1 checked that all its vertices are vertices of ToyCar.glb in world coordinates (5 decimals) | Khronos glTF-Sample-Assets, `Models/ToyCar` (https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar) | CC0-1.0 (`metadata.json`, fetched 2026-12-16: "Initial car model", Guido Odendahl, 2020; "Extensions and scene composition", Eric Chadwick, 2020) |

## Template assets (`templates/<id>/`) — mesh data, not code

Added by FYM-T2 (`3e3c812`); bookkeeping completed in GLM-D2 (2026-12-10, review R4 A8 / B3). These are third-party **mesh data** shipped in the repo — not code, not in any crate, not linked: `lod0..lod2.obj` are reduced LODs of the source meshes below and `meta.npz` holds derived per-vertex tables. Every template asset, with licence and source (sources opened on the web by review R4, 2026-12-10; the ICT-FaceKit, OpenGameArt and MakeHuman licence files were fetched again the same day for this table, the Blender bundle quotes are review R4's):

| template (`templates/<id>/`) | what is shipped | source | upstream licence | author / notice |
|---|---|---|---|---|
| `human_head` | 3 LODs of `FaceXModel/generic_neutral_mesh.obj` (first 11,144 faces); the PCA basis compiled from the repo's `identity*.obj` / `jawOpen.obj` stays outside the repo (`external_assets`) | https://github.com/USC-ICT/ICT-FaceKit (README: "ICT-FaceKit is released under the MIT license.") | MIT | Copyright (c) 2020 USC Institute for Creative Technologies — the full copyright + permission notice ships unmodified as `templates/human_head/LICENSE` and is quoted below |
| `human_body` | 3 LODs of `makehuman/data/3dobjs/base.obj`, group `body` | https://github.com/makehumancommunity/makehuman (`LICENSE.md` §C, `LICENSE.ASSETS.md`) | CC0-1.0 | "The base mesh and proxies ... These assets have been released under CC0 1.0 Universal." (the MakeHuman code is AGPL; only the mesh data is used) |
| `hand`, `foot` | 3 LODs of `Hand - Realistic` / `Foot - Realistic` (multires level 1) | Blender Studio Human Base Meshes bundle v1.4.1, https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip | CC0-1.0 | README inside the .blend: "All provided assets are public domain under the CC0 license."; asset data `license='CC0' author='Dan Ulrich'` |
| `stylized_head` | 3 LODs of `Head - Stylized` (neck cap opened) | same bundle | CC0-1.0 | asset data `author='Julien Kaspar' license='CC0'` |
| `quadruped_body`, `animal_head` | 3 LODs of the `Plane` body / of the head + muzzle + ears submesh of `riggedHorse.blend` (1-level Catmull-Clark) | OpenGameArt "Rigged Horse", https://opengameart.org/content/rigged-horse | CC0-1.0 | page: "License(s): CC0"; Author field "Lyndon Daniels (Submitted by ChadM)", 2012-05-20; the submitter writes "The model itsself is exactly how Lyndon created it, however I have added a skeleton" and "The license is same as Lyndon's"; Lyndon Daniels' pack (https://opengameart.org/content/realtime-ranchers-3d-model-pack) is CC0 too |
| `primitive_capsule`, `primitive_rounded_box` | procedurally generated by `scripts/spikes/template/build_library.py` | none (fymesher's own meshes) | declared CC0-1.0 by FYM-T2 | no upstream notice; the CC0 declaration inside this MIT OR Apache-2.0 repo is an open owner decision (`docs/LICENSE_DECISION.md`, last section) |

Author note for the horse (re-measured, review R4 B3): the review names "Iconoclast" as the author; on the page as fetched 2026-12-10 Iconoclast is a commenter, and the Author field reads "Lyndon Daniels (Submitted by ChadM)".

## ICT-FaceKit `LICENSE` (verbatim)

Source: https://github.com/USC-ICT/ICT-FaceKit/blob/master/LICENSE, last changed upstream in commit
87af44e6e0c29e8a813a0b9ab558995b1fcbeca8 (2020-02-21); sha256 of the fetched file
b20a78d8fc51657e14f3e00c8abb538d786ad00aa63210328c22565e583167e1 (21 lines, ends with a newline). The same file is
shipped unmodified as `templates/human_head/LICENSE` with the derived `human_head` mesh.

```text
MIT License

Copyright (c) 2020 USC Institute for Creative Technologies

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

## Python-side optional runtime decoders of the `.uasset` reader (`scripts/bench/ue/uasset_read.py`)

The editor-free `.uasset` reader decodes Oodle (Kraken) compressed UE5 payloads through one of two OPTIONAL backends, tried in
this order (see `scripts/bench/ue/README.md`): (a) the pip package `kraken_decompressor`, which wraps the open-source `ooz`
decoder (GPL-3.0), when it is importable; (b) the Epic Oodle shared library, loaded through ctypes from `--oodle-lib` or
`$UE_OODLE_LIB` (the user supplies it, e.g. from an engine source tree; it is loaded in place and never copied). Neither is vendored,
neither is in `requirements*.txt` or `pyproject.toml`, and nothing in the repository links or imports them unless the user
installs / points to them in their own environment. LZ4 and zlib payloads need no extra decoder. This reader is a benchmark
tool and is not part of the permissive crates or the Python wheel.

## UV unwrapper (`crates/fymesher-core/src/uv/`, FYM-UV1): methods re-written from permissive sources

No code was copied verbatim and no new dependency was added (`faer` 0.24 was already a dependency). Two stages were
re-written in Rust after reading permissively licensed source; the published papers are named in the module docs and
docs/design/UV_UNWRAP_v01.md:

- xatlas (Jonathan Young, after Ignacio Castaño's thekla_atlas; MIT): the chart-growing cost terms and their default
  weights (`ClusteredCharts`: normal deviation, normal seam, roundness, straightness, `maxCost`) in `uv/charts.rs`, and
  the idea of the bitmap chart packer with dilated chart bitmaps in `uv/pack.rs`.
- farthing 0.24.0 (MIT-0, crates.io): the neighbour-chart merge pass (`uv::param::merge_charts`: pairs ranked by
  shared border over the smaller perimeter, matched batches, rectangle-fill guard) in `uv/mod.rs` `merge`, and the
  texels-per-unit search of `parameterize` in `uv/pack.rs` `pack`.

Measurement-only Python packages used by the FYM-UV1 comparison (own venv under $TMPDIR, not in the repository's
requirements): uvunwrap 0.3.0 (MIT), xatlas 0.0.11 (MIT), trimesh 5.2.5 (MIT), scipy 1.18.1 (BSD), numpy 2.5.5 (BSD),
pillow 13.0.0 (MIT-CMU).

## MikkTSpace (`crates/fymesher-mikk`, MIT OR Apache-2.0; FYM-BK3)

Vendored as its own small, dependency-free permissive workspace crate (`license = "MIT OR Apache-2.0"`) for tangent-space
normal and bent-normal baking in `fymesher-core::bake`. Adapted from `mikktspace` v0.3.0 (`github.com/gltf-rs/mikktspace`,
`Cargo.toml` `license = "MIT/Apache-2.0"`, verbatim licence files in `crates/fymesher-mikk/LICENSE-MIT` and
`crates/fymesher-mikk/LICENSE-APACHE`), which translates Morten S. Mikkelsen's 2011 C reference implementation
(`mikktspace.h` / `mikktspace.c`, 3-clause zlib-style permissive notice preserved verbatim in
`crates/fymesher-mikk/src/generated.rs` and `crates/fymesher-mikk/NOTICE`, plainly marked as an altered source version
per clause 2 to replace external `glam`/`nalgebra` vector types with an internal minimal `Vec3`).

| our file (`crates/fymesher-mikk/`) | upstream source | upstream licence | verbatim notice / licence files |
|---|---|---|---|
| `src/lib.rs`, `src/generated.rs`, `src/vec.rs` | `gltf-rs/mikktspace` 0.3.0 (`Copyright (c) 2017 The mikktspace Library Developers`), derived from Morten S. Mikkelsen's MikkTSpace (`Copyright (C) 2011 by Morten S. Mikkelsen`) | `MIT OR Apache-2.0` + Mikkelsen 2011 zlib-style permissive notice | `crates/fymesher-mikk/NOTICE`, `crates/fymesher-mikk/LICENSE-MIT`, `crates/fymesher-mikk/LICENSE-APACHE` |
