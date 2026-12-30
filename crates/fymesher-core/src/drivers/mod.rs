//! FYM-L1b-2 (ROUTER_v02 0.1, 1.5, 1.8; lane L1b-2): the logic that lived in the CLI around each core stage, moved
//! verbatim into core functions. The legacy CLI subcommand and (from L1b-3 on) the module wrapper call the SAME
//! function, so `fymesher X` and `fymesher run builtin:X` cannot drift apart.
//!
//! | stage | function | was (crates/fymesher-cli/src/main.rs before L1b-2) |
//! |---|---|---|
//! | load + weld | [`load::load`], [`load::weld`] (`Weld`) over `io::load_checked` | `load_raw`, `load`, `weld_keep_faces` call |
//! | decimate | [`decimate()`] | `Cmd::Decimate`: pinch split, `--work` branch, crease deg / weight only |
//! | remesh (tri) | [`remesh_budgeted`] | `Cmd::Remesh` tri: refusals, pinch split, pre-decimate, budget loop |
//! | field | [`field_chain`] | `Cmd::Field`: pre-decimate, features, thin bands, parallel NMS, cross-field |
//! | visibility | [`visibility_checked`] | `run_visibility`: view check, load, keep-faces weld, scores, hidden share |
//! | quad (route A) | [`quad::run_route_a`] | `run_quad`: `quad_remesh_guided` + per-LOD guide checks |
//!
//! What stays in the CLI: flag parsing and bounds (`bounds.rs`, checked before any work), output-path checks,
//! file names and layouts, stdout JSON, timings that start before the driver, `peak_rss_mb`. Route B (PARKED, W2)
//! stays a CLI path. [`base_io`] holds the base loaders / writers the registry lists.
//!
//! Inputs the CLI parses or reads lazily (guides, JSON params) are passed as closures that the driver calls at the
//! point where the CLI used to, so an input with two faults reports the same one first as before.

#![warn(missing_docs)]

pub mod base_io;
pub mod decimate;
pub mod field;
pub mod load;
pub mod quad;
pub mod remesh;
pub mod visibility;

pub use decimate::decimate;
pub use field::field_chain;
pub use remesh::remesh_budgeted;
pub use visibility::visibility_checked;
