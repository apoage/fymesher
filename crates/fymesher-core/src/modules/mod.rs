//! Router modules (ROUTER_v02 1.2, 1.5, 6.2 / LC10). One `pub mod <name>;` line per module file, append-only: lanes
//! add lines here and one registry line each in `registry.rs` (`Registry::builtin`).

pub mod clean;
pub mod decimate;
pub mod features;
pub mod field;
pub mod metrics;
pub mod quad;
pub mod remesh;
pub mod topo;
pub mod visibility;
pub mod decimate_vis;
pub mod cull_hidden;
pub mod cull_crumbs;
pub mod decimate_multipart;
pub mod voxel;
pub mod uv;
pub mod weld_components;
pub mod outer_skin;
pub mod bake;
pub mod self_shell;
