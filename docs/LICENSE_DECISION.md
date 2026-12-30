# LICENSE_DECISION

## Distribution decision (owner, 2026-12-29): option D

Project CLI binaries and the Blender extension ship under **GPL-3.0-or-later** (`LICENSE-GPL`).
This is a distribution policy, not a change to the MIT OR Apache-2.0 grant on our own source
(`LICENSE-MIT`, `LICENSE-APACHE`). `crates/fymesher-quadwild` itself remains GPL-3.0-or-later.

| Artefact | Links `fymesher-quadwild`? | Distribution |
|---|---|---|
| Default CLI (`route-b` feature) | Yes, even when running route A | GPL-3.0-or-later |
| CLI built without `route-b` | No | Project releases GPL-3.0-or-later by choice; independent builds can stay permissive |
| `fymesher-py` wheel | No: uses core, not CLI | MIT OR Apache-2.0; any future wheel linking GPL code must switch to GPL-3.0-or-later |
| Blender extension | No: imports a separately installed wheel or invokes the CLI; bundles neither | GPL-3.0-or-later |

Ship the applicable licence texts and upstream notices (`THIRD_PARTY.md`, including the linked
dependencies' notices) with releases. For downloads of GPL binaries provide equivalent access
to the matching Corresponding Source including build scripts alongside the binaries (GPL §6d).
Mesh data retains its own terms. The earlier deliberations below are historical.

## Original licensing goal

Choose a licence compatible with the reference implementations so the project can reuse them.
The feature-aligned implementations use **GPL-3.0**: QuadWild, Bi-MDF, libQEx, CoMISo and vcglib (`docs/PAPERS.md` rows 5-8).

## The licences the code we would port actually carry (verified, `docs/research/LIT_SWEEP_v01.md`)

| permissive (portable under either choice) | copyleft (portable only under GPL-3.0) | unusable either way |
|---|---|---|
| Instant Meshes BSD-3; QuadriFlow BSD-3 / MIT; pmp-library MIT; meshoptimizer MIT; xatlas MIT; BFF MIT; OptCuts MIT; faer MIT; JAX Apache-2.0; PyO3 / gltf / serde MIT-or-Apache | QuadWild GPL-3; Bi-MDF (quadwild-bimdf) GPL-3; libQEx GPL-3; CoMISo GPL-3; vcglib GPL-3; libigl `copyleft/` GPL; Directional MPL-2.0 (file-level) | NeurCross AGPL-3 (reference only either way unless AGPL); MeshAnything S-Lab non-commercial; BPT (Tencent licence excludes the EU); Gurobi (commercial) |

## The options

| option | what it gives | what it costs |
|---|---|---|
| **A. MIT OR Apache-2.0** (current) | Anyone, including the owner later, can use, sell or embed fymesher with no conditions. It matches the Rust ecosystem and can be relicensed to GPL later by us, since we own all the code today. | QuadWild, Bi-MDF and QEx must be clean-room reimplemented from the papers: nobody on fymesher may read that code closely. That is the slowest route to feature-aligned quads. |
| **B. GPL-3.0-or-later** | A direct port of QuadWild + Bi-MDF + libQEx + CoMISo offers the fastest route to feature-line quads. The strokes-as-feature-lines design plugs straight into its patch-layout stage. It also matches Blender's GPL stance for add-ons. | The whole of fymesher becomes GPL-3, and that is **one-way** once GPL code is merged. A closed or proprietary plugin is impossible, while a GPL plugin can still be sold. Apache-2.0 deps stay fine (compatible with GPL-3). The game is unaffected: fymesher's licence does not cover its output meshes. Decision 2026-11-08: offline tools may be GPL or proprietary. |
| C. MPL-2.0 | File-level copyleft; Directional could be ported. | It cannot take GPL code, so the main reason for copyleft is gone. Not recommended. |
| D. Split: core MIT/Apache, a separate GPL-3 crate `fymesher-quadwild` | The core stays permissive. The GPL crate holds the ported QuadWild / Bi-MDF / QEx code, and the CLI binary that links it is GPL-3. | Two licences to track. The permissive core cannot use the GPL crate. |

## Recommendation

**Keep A (MIT OR Apache-2.0) until M3. Then the owner picks A, B or D** (D if he wants the ported QuadWild code
without making the core GPL). Picking B now buys nothing before M3: M0-M2 (isotropic remeshing, features, cross field,
Instant-Meshes-style field) all come from permissive sources or the papers. Staying permissive keeps every door open.
Going GPL later is a one-line change for code we own; going back from GPL is not possible once GPL code is merged.

**The switch:** the first commit that ports GPL code must also change `LICENSE` (B) or add the GPL crate (D).
`THIRD_PARTY.md` lists every ported file with its origin and notice. (Fact update 2026-12-04: GPL-derived code is now in the repo, `crates/fymesher-quadwild`, option D; see the FYM-Q1 answer below. The text above is the original pre-M3 recommendation.)

## Blender add-on note (historical; superseded by the distribution decision above)

The Blender Foundation treats add-ons that import `bpy` as GPL-bound when distributed. `blender_addon/` is our own code
under MIT OR Apache-2.0. Both are GPL-compatible (Apache-2.0 with GPL-3), so distributing it to run inside Blender is fine.
If we ever publish it on Blender's extensions platform, it should be labelled GPL-3.0-or-later there. That is a per-folder
change and does not touch the core.

## M3 lead ruling (2026-12-02, brief FYMESHER-M3): build route A now, FYM-Q1 stays open

FYM-Q1 is still open with the owner. So that M3 does not wait, the lead ruled: **build route A** (an Instant-Meshes-style
position field, BSD-3 upstream, plus QuadriFlow-style min-cost-flow integer offsets, upstream MIT / BSD; notices in
`THIRD_PARTY.md`). Route A is valid under EITHER answer: permissive code can later ship inside a GPL build (A -> B or D
needs no rewrite), and nothing GPL / AGPL / NC was read or copied (QuadWild, libQEx, CoMISo, Bi-MDF, vcglib stay out).

How M3 keeps the door open for route B: the extraction sits behind a trait, `fymesher_core::quad::QuadBackend`
(`extract(work, work_bvh, face_dirs, snaps, scale, params) -> quad-dominant PolyMesh`). Route A is `quad::RouteA`. A
route-B backend (QuadWild-style patch layout + Bi-MDF quantisation + QEx-style extraction) would be a separate crate
implementing the same trait: GPL-3 in that crate only (option D) or the whole project (option B). The rest of the
chain (working copy, cross-field, cleanup, refit, LODs, gate tools) does not change. `LICENSE` is unchanged (MIT OR
Apache-2.0).

## FYM-Q1 (owner)

**FYM-Q1:** Should the project use a **permissive** licence (A, MIT OR Apache-2.0, today's LICENSE) or **non-permissive /
copyleft** (B GPL-3.0-or-later, so we can port QuadWild / Bi-MDF / libQEx code directly)?
- A: open for anything, including selling closed. Feature-aligned quads must be written from the papers (slower).
- B: fastest kickstart for feature-line quads. fymesher can then only ever ship as GPL; the game is unaffected.
- D: permissive core + a separate GPL crate for the ported QuadWild code.
- Recommendation: A now; decide A, B or D before M3. Work continues on A.

**Decision 2026-12-02:** Prefer MIT, but allow GPL when it provides a technical advantage.
**Lead reading: option D.** We do gain (V-FYMESHER-M3: route A at game budgets ignores hoops/rims and loses to the project’s voxel lane on
3 of 4 props; a patch-layout method is the known fix). So:
- the core (`fymesher-core`, `fymesher-py`, CLI glue) stays **MIT OR Apache-2.0**;
- a new crate `fymesher-quadwild` (**GPL-3.0-or-later**) ports QuadWild's patch layout + Bi-MDF quantisation + libQEx-style
  extraction behind the existing `QuadBackend` trait, upstream notices + licence texts verbatim;
- any build that links it (today only the default `fymesher` CLI, feature `route-b`; `fymesher-py` / the Python wheel depends on
  `fymesher-core` only and does NOT link it; the Blender add-on calls the wheel in-process, else the CLI) is distributed as
  GPL-3.0-or-later; Blender add-ons are GPL anyway. The game only uses output meshes, so the game is unaffected.
- the runtime flag `--backend route-a` does not change the licence of a binary that links `fymesher-quadwild`; only `cargo build -p fymesher-cli --no-default-features` gives a permissive-only CLI.

## Template assets under `templates/` (open owner decision — not decided here)

`templates/` carries mesh DATA with its own licences; every asset is listed with licence and source in `THIRD_PARTY.md`
("Template assets"). Seven organic templates come from upstream MIT (`human_head`, ICT-FaceKit; its copyright +
permission notice ships verbatim as `templates/human_head/LICENSE`) or CC0-1.0 sources. **The two procedural templates,
`primitive_capsule` and `primitive_rounded_box`, are fymesher's own meshes (generated by
`scripts/spikes/template/build_library.py`) and are declared CC0-1.0 in their manifests — inside a repo whose licence is
MIT OR Apache-2.0** (option D above). The declaration is FYM-T2's (`3e3c812`); no owner decision on it is recorded in
this file. It is recorded here, not changed (re-measured, review R4 B3). Owner decision needed: keep the CC0-1.0
declaration for these two meshes, or relabel them MIT OR Apache-2.0 like the rest of fymesher's own output. Until then
the manifests keep `CC0-1.0`.
