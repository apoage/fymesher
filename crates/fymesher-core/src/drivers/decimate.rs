//! FYM-L1b-2: the `fymesher decimate` driver (ROUTER_v02 0.1 "decimate"; the design's working name was
//! `decimate_cli_equivalent`).

#![warn(missing_docs)]

use crate::decimate::{DecimateParams, DecimateStats, VolumeReport, WorkParams, WorkStats};
use crate::mesh::TriMesh;

/// Which decimation runs after the pinch split.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // one value per run
pub enum DecimateMode {
    /// Plain QEM: the crease angle, the crease / boundary weight, the normal-turn guard and the stall recovery are
    /// set, every other `DecimateParams` field is its default. `fymesher decimate` defaults to the
    /// [`DecimateMode::plain_cli`] constants (or explicit CLI flags); `decimate.qem` passes [`DecimateMode::plain_legacy`]-style values.
    Plain {
        /// crease angle in degrees (`--crease-deg`)
        crease_deg: f64,
        /// crease / boundary constraint-plane weight (`--crease-weight`)
        crease_weight: f64,
        /// refuse a collapse that turns a face normal by more than this (`--max-normal-turn-deg`; degrees)
        max_normal_turn_deg: f64,
        /// FYM-DC1: staged stall recovery (FYM-D1 passes 2-4, WATERTIGHT RULE kept) when strict QEM stalls above the
        /// budget (`--stall-recovery on|off`)
        stall_recovery: bool,
        /// Sample visible back faces before accepting late collapses.
        guard_folds: bool,
        /// FYM-FIX319: [`DecimateParams::volume_floor`] (binds each closed component; FYM-FIX333).
        volume_floor: Option<f64>,
        /// FYM-FIX333: [`DecimateParams::volume_scale`] (after a pre-pass only).
        volume_scale: Option<Vec<f64>>,
    },
    /// The S1b working copy (`decimate::working_copy`); its `target_faces` is overridden by the driver's.
    Work(WorkParams),
}

/// FYM-DC1: the defaults of plain `fymesher decimate` (measured against Blender's Decimate COLLAPSE on 8 + 8 public
/// models, docs/research/dc1/DC1_DECIMATE_DEFAULT.md): crease planes only above 60 deg, crease / boundary plane weight
/// 0.5 (the old 100 let weight-100 crease planes on every edge above 35 deg outrank the surface error: scans lost to
/// Blender by up to 2x), normal-turn guard 90 deg (no inversion), stall recovery on.
pub const CLI_CREASE_DEG: f64 = 60.0;
/// FYM-DC1: see [`CLI_CREASE_DEG`].
pub const CLI_CREASE_WEIGHT: f64 = 0.5;
/// FYM-DC1: see [`CLI_CREASE_DEG`].
pub const CLI_MAX_NORMAL_TURN_DEG: f64 = 90.0;
/// FYM-DC1: see [`CLI_CREASE_DEG`].
pub const CLI_STALL_RECOVERY: bool = true;

impl DecimateMode {
    /// FYM-DC1: plain QEM with the `fymesher decimate` defaults ([`CLI_CREASE_DEG`] ...).
    pub fn plain_cli() -> Self {
        DecimateMode::Plain {
            crease_deg: CLI_CREASE_DEG,
            crease_weight: CLI_CREASE_WEIGHT,
            max_normal_turn_deg: CLI_MAX_NORMAL_TURN_DEG,
            stall_recovery: CLI_STALL_RECOVERY,
            guard_folds: false,
            volume_floor: None,
            volume_scale: None,
        }
    }
    /// Plain QEM with the pre-DC1 values: the given crease angle and weight, `DecimateParams`' default normal-turn
    /// guard (60 deg), no stall recovery (byte-identical to the pre-DC1 plain path).
    pub fn plain_legacy(crease_deg: f64, crease_weight: f64) -> Self {
        DecimateMode::Plain {
            crease_deg,
            crease_weight,
            max_normal_turn_deg: DecimateParams::default().max_normal_turn_deg,
            stall_recovery: false,
            guard_folds: false,
            volume_floor: None,
            volume_scale: None,
        }
    }
}

/// What ran, with its stats.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // one value per run
pub enum DecimateRun {
    /// plain QEM
    Plain(DecimateStats),
    /// the working copy: the params as run (`target_faces` overridden) and its stats
    Work {
        /// the params as run
        params: WorkParams,
        /// `working_copy`'s stats
        stats: WorkStats,
    },
}

/// The decimated mesh and what the CLI reports about it.
#[derive(Clone, Debug)]
pub struct DecimateOut {
    /// the decimated mesh
    pub mesh: TriMesh,
    /// vertices `split_pinch_vertices` split before decimating
    pub pinch_vertices_split: usize,
    /// the run and its stats
    pub run: DecimateRun,
    /// FYM-FIX303: the plain QEM's volume report (`None` for the working copy)
    pub volume: Option<VolumeReport>,
    /// FYM-FIX312: whole input parts with no face left (`None` when none, and for the working copy)
    pub vanished: Option<VanishedParts>,
}

/// FYM-FIX312: whole vertex-connected parts of a decimation input that have no face in the output, open or closed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VanishedParts {
    /// parts of the input
    pub input_parts: usize,
    /// parts with no face left
    pub count: usize,
    /// their share (0..=1) of the input surface area
    pub area_share: f64,
}

/// The parts of a decimation input, taken before the run consumes the mesh.
pub struct PartAreas {
    label: Vec<u32>,
    area: Vec<f64>,
}

impl PartAreas {
    /// Label the vertex-connected parts of `m` and sum their areas.
    pub fn of(m: &TriMesh) -> Self {
        let (label, faces) = crate::edges::face_components_by_vertex(&m.triangles, m.positions.len(), |_| true);
        let mut area = vec![0.0; faces.len()];
        for (f, &k) in label.iter().enumerate() {
            area[k as usize] += m.face_area(f);
        }
        PartAreas { label, area }
    }

    /// The parts with no face in `face_alive` ([`crate::decimate::DecimateDetail::face_alive`]).
    pub fn vanished(&self, face_alive: &[bool]) -> Option<VanishedParts> {
        let mut gone = vec![true; self.area.len()];
        for (&k, _) in self.label.iter().zip(face_alive).filter(|(_, &alive)| alive) {
            gone[k as usize] = false;
        }
        let count = gone.iter().filter(|&&g| g).count();
        let total: f64 = self.area.iter().sum();
        let lost: f64 = self.area.iter().zip(&gone).filter(|(_, &g)| g).map(|(a, _)| a).sum();
        (count > 0).then(|| VanishedParts {
            input_parts: self.area.len(),
            count,
            area_share: if total > 0.0 { lost / total } else { 0.0 },
        })
    }
}

/// `fymesher decimate` on an exactly welded mesh: `split_pinch_vertices` first (pinch vertices defeat the collapse
/// link condition), then plain QEM to `target_faces` or the working copy with `target_faces` set. Infallible, like
/// `decimate::decimate` and `working_copy`.
pub fn decimate(mut m: TriMesh, target_faces: usize, mode: DecimateMode) -> DecimateOut {
    let pinch = m.split_pinch_vertices();
    match mode {
        DecimateMode::Work(mut wp) => {
            wp.target_faces = target_faces;
            let (d, st) = crate::decimate::working_copy(&m, &wp);
            DecimateOut { mesh: d, pinch_vertices_split: pinch, run: DecimateRun::Work { params: wp, stats: st }, volume: None, vanished: None }
        }
        DecimateMode::Plain { crease_deg, crease_weight, max_normal_turn_deg, stall_recovery, guard_folds, volume_floor, volume_scale } => {
            decimate_params(
                m,
                false,
                // FYM-D3: zero-cost ties by edge length (the `fymesher decimate` default)
                &DecimateParams {
                    target_faces,
                    crease_deg,
                    crease_weight,
                    max_normal_turn_deg,
                    stall_recovery,
                    guard_folds,
                    volume_floor,
                    volume_scale,
                    zero_ties_by_length: true,
                    report_volume: true,
                    ..Default::default()
                },
                pinch,
            )
        }
    }
}

/// Plain QEM driver over full [`DecimateParams`] (for `decimate.qem` when extra fields or a bound `Features` crease
/// slot are supplied). When `split_pinch` is true, `split_pinch_vertices` runs first; `already_split` carries any
/// pinch split count already performed by the caller.
pub fn decimate_params(mut m: TriMesh, split_pinch: bool, dp: &DecimateParams, already_split: usize) -> DecimateOut {
    let pinch = already_split + if split_pinch { m.split_pinch_vertices() } else { 0 };
    let parts = PartAreas::of(&m);
    // FYM-D3: the owned mesh's buffers become the working arrays (one copy of the input alive, same bytes)
    let (d, st, det) = crate::decimate::try_decimate_owned(m, dp)
        .expect("invalid DecimateParams (face_weights / locked); use decimate::try_decimate for typed validation");
    let vanished = parts.vanished(&det.face_alive);
    DecimateOut { mesh: d, pinch_vertices_split: pinch, run: DecimateRun::Plain(st), volume: det.volume, vanished }
}

/// FYM-DC3f: what the independent output check of [`decimate_keep_components`] verified.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct KeptPartsCheck {
    /// the positions the check used: `"f64"` (OBJ writes them exactly) or `"f32"` (what a GLB stores)
    pub precision: &'static str,
    /// closed, not flat input parts verified present, closed on their own and with their input volume sign
    pub parts_checked: usize,
    /// FYM-DC3g: of those, the parts also verified closed by POSITION at `precision` (the ones that were in the input)
    pub parts_position_checked: usize,
    /// FYM-DC3g: present when the decimator ran on its f32 seam-welded copy of the input: the parts of THAT mesh (the
    /// ones its in-loop guard protected and the `keep_components` report counts) were checked as well
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seam_weld: Option<WeldedPartsCheck>,
}

/// FYM-DC3g: the output check of the parts of the f32 seam-welded mesh the decimator ran on.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct WeldedPartsCheck {
    /// input faces the weld removed (two corners at one f32 point); none of them belonged to a guarded input part
    pub faces_dropped: usize,
    /// vertex-connected parts of the welded mesh
    pub parts: usize,
    /// of those, closed parts (all of them not flat: a flat one is refused before decimating)
    pub closed_parts: usize,
    /// welded parts verified present, closed (by index and by position) and with their volume sign at `precision`
    pub parts_checked: usize,
}

/// FYM-DC3g: refuse a closed flat part of `c` (`stage`: which mesh it is) before decimating.
fn refuse_flat(c: &crate::decimate::PartCensus, stage: &str) -> crate::Result<()> {
    match (0..c.n_parts()).find(|&k| c.closed[k] && c.flat[k]) {
        None => Ok(()),
        Some(k) => Err(crate::Error::Invalid(format!(
            "closed part {k} {stage} ({} faces, signed volume {:.6e}) is flat (|volume| <= {:e} x its bbox diagonal cubed): \
             its orientation cannot be protected; refused before decimating, nothing written",
            c.faces[k],
            c.volume[k],
            crate::decimate::PART_FLAT_REL
        ))),
    }
}

/// FYM-DC3g: every guarded part of the input must map to exactly one guarded part of the seam-welded mesh with no
/// other faces and no face lost in the weld; anything else (the weld drops, splits or merges a closed part, or opens
/// it) leaves its membership ambiguous: refused before decimating (fail closed, no guessing which part to protect).
fn check_weld_membership(pre: &crate::decimate::PartCensus, welded: &crate::decimate::PartCensus, face_map: &[usize]) -> crate::Result<()> {
    let (np, nw) = (pre.n_parts(), welded.n_parts());
    let mut kept = vec![0usize; np];
    let mut target: Vec<Option<u32>> = vec![None; np];
    let mut split = vec![false; np];
    let mut source: Vec<Option<u32>> = vec![None; nw];
    let mut mixed = vec![false; nw];
    for (k, &f) in face_map.iter().enumerate() {
        let (c, w) = (pre.label[f] as usize, welded.label[k]);
        kept[c] += 1;
        match target[c] {
            None => target[c] = Some(w),
            Some(x) if x != w => split[c] = true,
            Some(_) => {}
        }
        match source[w as usize] {
            None => source[w as usize] = Some(c as u32),
            Some(x) if x as usize != c => mixed[w as usize] = true,
            Some(_) => {}
        }
    }
    for c in (0..np).filter(|&c| pre.guarded(c)) {
        let why = if kept[c] != pre.faces[c] {
            Some(format!("{} of its faces get two corners at one f32 point and are removed", pre.faces[c] - kept[c]))
        } else if split[c] {
            Some("its faces fall into several welded parts".to_string())
        } else {
            let w = target[c].expect("a part with faces left has a welded part") as usize;
            if mixed[w] {
                Some("it merges with faces of other parts".to_string())
            } else if !welded.guarded(w) {
                Some("it is no longer a closed surface".to_string())
            } else {
                None
            }
        };
        if let Some(why) = why {
            return Err(crate::Error::Invalid(format!(
                "closed part {c} of the input ({} faces) changes in the f32 seam weld the decimator runs on this input ({why}): \
                 which part it belongs to afterwards is ambiguous; refused before decimating, nothing written",
                pre.faces[c]
            )));
        }
    }
    Ok(())
}

/// FYM-DC3: `fymesher decimate --keep-components`: [`decimate`] in [`DecimateMode::Plain`] with stall recovery ON and
/// [`DecimateParams::stall_keep_components`] set, so no stage deletes a closed part of the (pinch-split) input or loses
/// its volume sign. Same pinch split, same QEM settings and tie order as the plain path.
///
/// FYM-DC3f, fail closed: an input with a closed part of (near) zero volume is refused before the QEM (no orientation to
/// protect), and the result must pass [`crate::decimate::check_kept_parts`] against the census of the input, at the
/// precision the output is written with (`f32_positions`: GLB). That check is independent of the in-loop guard and also
/// covers what the loop cannot see (the f32 weld of seam inputs, f32 rounding of the written positions). A failure is
/// [`crate::Error::Invalid`]: the caller writes nothing. A budget the guard cannot reach is NOT an error (the caller
/// reports the miss).
pub fn decimate_keep_components(
    m: TriMesh,
    target_faces: usize,
    crease_deg: f64,
    crease_weight: f64,
    max_normal_turn_deg: f64,
    f32_positions: bool,
) -> crate::Result<(DecimateOut, crate::decimate::PartsReport, KeptPartsCheck)> {
    decimate_keep_components_bounded(m, target_faces, crease_deg, crease_weight, max_normal_turn_deg, f32_positions, None)
}

/// FYM-FIX319: [`decimate_keep_components`] with [`DecimateParams::volume_floor`].
#[allow(clippy::too_many_arguments)]
pub fn decimate_keep_components_bounded(
    mut m: TriMesh,
    target_faces: usize,
    crease_deg: f64,
    crease_weight: f64,
    max_normal_turn_deg: f64,
    f32_positions: bool,
    volume_floor: Option<f64>,
) -> crate::Result<(DecimateOut, crate::decimate::PartsReport, KeptPartsCheck)> {
    let pinch = m.split_pinch_vertices();
    let census = crate::decimate::PartCensus::of(&m.positions, &m.triangles);
    refuse_flat(&census, "of the input")?;
    // FYM-DC3g (GPT-DC3fr finding 1): when the decimator will run on its f32 seam-welded copy, the parts it guards are
    // the WELDED parts: a part open before the weld can be closed after it. Census them too (flat veto, unambiguous
    // membership of every guarded input part), and check them at the end; the welded copy itself is not kept.
    let welded = match crate::decimate::seam_weld_lineage(&m) {
        None => None,
        Some((w, face_map)) => {
            let wc = crate::decimate::PartCensus::of(&w.positions, &w.triangles);
            drop(w);
            refuse_flat(&wc, "after the f32 seam weld")?;
            check_weld_membership(&census, &wc, &face_map)?;
            Some((wc, face_map))
        }
    };
    let dp = DecimateParams {
        target_faces,
        crease_deg,
        crease_weight,
        max_normal_turn_deg,
        stall_recovery: true,
        zero_ties_by_length: true,
        stall_keep_components: true,
        report_volume: true,
        volume_floor,
        ..Default::default()
    };
    let (d, st, det) = crate::decimate::try_decimate_owned(m, &dp)?;
    let parts = det.parts.expect("stall_keep_components reports parts");
    // FYM-DC3g: the decimator must have run on exactly the mesh the censuses describe (same weld, same parts)
    let qem = welded.as_ref().map_or(&census, |(wc, _)| wc);
    let qem_closed = qem.closed.iter().filter(|&&c| c).count();
    let predicted = welded.as_ref().map(|(_, fm)| fm.as_slice());
    if det.seam_weld_face_map.as_deref() != predicted || parts.parts_in != qem.n_parts() || parts.closed_parts_in != qem_closed {
        return Err(crate::Error::Invalid(format!(
            "the parts the decimator guarded do not match the census of the mesh it ran on (seam weld predicted {}, ran {}; \
             parts {} vs {}, closed {} vs {}); nothing written",
            predicted.is_some(),
            det.seam_weld_face_map.is_some(),
            parts.parts_in,
            qem.n_parts(),
            parts.closed_parts_in,
            qem_closed
        )));
    }
    let checked = crate::decimate::check_kept_parts(&census, &det.face_alive, &d, f32_positions)
        .map_err(|e| crate::Error::Invalid(format!("{e}; nothing written")))?;
    let seam_weld = match &welded {
        None => None,
        Some((wc, fm)) => {
            // survival per welded face (the welded faces keep the input order, so the output order is the same)
            let walive: Vec<bool> = fm.iter().map(|&f| det.face_alive[f]).collect();
            let n = crate::decimate::check_kept_parts(wc, &walive, &d, f32_positions)
                .map_err(|e| crate::Error::Invalid(format!("after the f32 seam weld: {e}; nothing written")))?;
            Some(WeldedPartsCheck {
                faces_dropped: census.label.len() - fm.len(),
                parts: wc.n_parts(),
                closed_parts: wc.closed.iter().filter(|&&c| c).count(),
                parts_checked: n,
            })
        }
    };
    let parts_position_checked = (0..census.n_parts()).filter(|&c| census.guarded(c) && census.pos_closed.get(c).copied().unwrap_or(true)).count();
    let check = KeptPartsCheck { precision: if f32_positions { "f32" } else { "f64" }, parts_checked: checked, parts_position_checked, seam_weld };
    Ok((DecimateOut { mesh: d, pinch_vertices_split: pinch, run: DecimateRun::Plain(st), volume: det.volume, vanished: None }, parts, check))
}
