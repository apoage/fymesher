# fymesher user guide: what works today

Plain answers for a game developer with a terminal, Blender and big scans. The examples below link to
commands, measured results and limitations. See “How this guide is checked” for the test conditions.

| I have ... | I want ... | read |
|---|---|---|
| a 5-50 M triangle scan | to see what is wrong with it, and what to run first | [BIG_MESHES.md, step 1](BIG_MESHES.md#step-1-look-first-info-diagnose) |
| a 5-50 M triangle scan | a clean, closed mesh | [BIG_MESHES.md, step 2](BIG_MESHES.md#step-2-clean) |
| a 5-50 M triangle scan | game LODs, quads, UVs | [BIG_MESHES.md, step 3](BIG_MESHES.md#step-3-reduce) |
| a 20-50 M triangle scan | the fast first stage, and what it costs | [BIG_MESHES.md, pre-pass](BIG_MESHES.md#the-fast-first-stage-the-pre-pass) |
| a long run | a progress bar, or to stop it safely | [BIG_MESHES.md, step 4](BIG_MESHES.md#step-4-progress-and-cancel) |
| a big mesh | to know what will not work at that size | [BIG_MESHES.md, limits](BIG_MESHES.md#what-does-not-work-at-this-size-limits) |
| a small textured model | LODs that keep the texture | [EVERYDAY.md, LOD chain](EVERYDAY.md#lod-chain) |
| any mesh | fewer triangles / quads / new UVs | [EVERYDAY.md](EVERYDAY.md) |
| a CAD part or a hard-surface prop | flat UV pieces, or UVs that follow quad loops | [EVERYDAY.md, five more uv switches](EVERYDAY.md#five-more-opt-in-switches) |
| a high mesh and a low mesh with UVs | the detail baked into textures: which baker, which command | [BAKING.md](BAKING.md) |
| a size budget (KiB) for one asset | to know: triangles, or textures? | [WHERE_THE_BITS_GO.md](WHERE_THE_BITS_GO.md) |
| an AI-generated mesh | to know what the tool does with it, and what it does not | [GENERATED_MESHES.md](GENERATED_MESHES.md) |
| an AI-generated mesh | one closed skin | [EVERYDAY.md, generated meshes](EVERYDAY.md#generated-meshes-consolidate-into-one-closed-skin-opt-in) |
| any mesh | the tool to pick the method | [EVERYDAY.md, router](EVERYDAY.md#the-router-let-it-pick) |
| Blender 5.3 | buttons instead of commands | [BLENDER.md](BLENDER.md) |
| Blender 5.3 and a big scan | to keep it out of Blender's memory, with a progress bar | [BLENDER.md, big mesh](BLENDER.md#a-big-mesh-in-blender) |
| a switch I saw in a doc | to know why it is off and when to use it | [WHAT_IS_OPT_IN_AND_WHY.md](WHAT_IS_OPT_IN_AND_WHY.md) |
| a default that changed | to know what it was and why it changed | [WHAT_IS_OPT_IN_AND_WHY.md, defaults that changed](WHAT_IS_OPT_IN_AND_WHY.md#defaults-that-changed-since-the-last-version-of-this-page) |
| a result that looks wrong | to know if it is a known problem | [KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md) |

Get the binary: `cargo build --locked --release -p fymesher-cli` gives `target/release/fymesher`. There is no download yet.
Inputs: `.obj`, `.glb`, `.gltf`, `.ply`. Outputs: `.glb`, `.obj`. Mesh commands report JSON on stdout. Exit 0 ok, 2
error, 3 written but a closed input became open, 4 written but over budget, 130 cancelled.

**How this guide is checked.** On 2026-12-27 every command in EVERYDAY.md, the README quickstart, BAKING.md,
BIG_MESHES.md and KNOWN_PROBLEMS.md was run again, exactly as written, against the release build available that day
(the guide-truth pass; BIG_MESHES.md on a 0.9 M-face stand-in scan), the two bakes of BAKING.md ran as bakes, and
BLENDER.md was checked against the add-on source, name by name. What that pass found is recorded in the pages.

Earlier measurements are historical, not guarantees for this preview. Some features were checked against
source and help text rather than run at full scale. See the [measurement records](../status/INDEX.md).

Reference for exact flags and JSON fields: `docs/API.md`. What `main` does, in short: `docs/STATUS.md`.
