"""Curated 8-model public gallery set for FYM-G1 (read-only under ~/.cache/fymesher-bench).

All 8 models are PUBLIC (CC0, CC-BY, CC-BY-SA, or MIT); nothing from `private/` is referenced anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class GalleryModel:
    id: str
    short: str
    category: str
    rel_path: str
    licence: str
    why: str
    run_quad: bool
    # Camera spherical angles in degrees (azimuth around Z from -Y front, elevation from XY plane)
    az_deg: float = 35.0
    el_deg: float = 25.0
    # Optional rotation applied equally to input + all outputs in Blender (deg XYZ) so model sits upright
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Close-up detail region (relative to input bbox center & half-extents) + zoom factor
    closeup_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    closeup_zoom: float = 2.6
    closeup_note: str = ""
    # Cutaway plane normal + offset (in normalized bbox units along normal; clears > offset side)
    cutaway_normal: tuple[float, float, float] = (0.0, -1.0, 0.0)
    cutaway_offset: float = 0.0
    cutaway_az_deg: float = 20.0
    cutaway_el_deg: float = 18.0
    cutaway_note: str = ""
    look_at: str = ""


# 8 public models covering all 6 required categories:
#   2 photoscans (dense, noisy), 2 hard-surface props, 1 organic/character-like,
#   1 thin-sheet / open-boundary, 1 multi-part with hidden interior, 1 CAD with sharp creases.
GALLERY_MODELS: tuple[GalleryModel, ...] = (
    GalleryModel(
        id="ph-coast-rocks-01",
        short="coast_rocks",
        category="photoscan-1 (dense noisy open)",
        rel_path="raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf",
        licence="CC0-1.0 (Poly Haven)",
        why="680k-tri dense noisy coastal-rock photogrammetry scan with 1,228 open skirt boundary edges",
        run_quad=False,
        az_deg=40.0,
        el_deg=46.0,
        look_at="work beats plain QEM by 30% on noisy rock; remesh stalls 31x over budget (427 s); voxel seals open skirt (ndev 86 deg); clean creates 46% slivers.",
    ),
    GalleryModel(
        id="si-lincoln-life-mask",
        short="lincoln_mask",
        category="photoscan-2 (dense noisy closed)",
        rel_path="raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
        licence="CC0-1.0 (Smithsonian Open Access)",
        why="150k-tri structured-light facial scan (closed manifold; facial shading makes triangulation defects obvious)",
        run_quad=True,
        az_deg=28.0,
        el_deg=15.0,
        look_at="quad yields crisp 86-91% facial loops beating QEM 2x (620 s); work/voxel/decimate-vis all beat QEM; remesh collapses face into a pinched cubist pyramid (25x over budget).",
    ),
    GalleryModel(
        id="khr-flight-helmet",
        short="flight_helmet",
        category="hard-surface-1 (manifold multi-part)",
        rel_path="raw/khr-flight-helmet/FlightHelmet.gltf",
        licence="CC0-1.0 (Khronos glTF-Sample-Assets)",
        why="95k-tri hard-surface prop (85 parts, 0 non-manifold edges, thin straps/goggles/lenses, 30.7% hidden interior)",
        run_quad=False,
        az_deg=32.0,
        el_deg=18.0,
        closeup_offset=(0.0, -0.35, 0.22),
        closeup_zoom=2.8,
        closeup_note="Goggles, straps, leather seam & nose bridge",
        cutaway_normal=(1.0, 0.0, 0.0),
        cutaway_offset=0.02,
        cutaway_az_deg=72.0,
        cutaway_el_deg=16.0,
        cutaway_note="Sagittal X-cut exposing inner helmet liner, goggle housings & interior tube walls",
        look_at="decimate/decimate-vis shatter helmet & stand into torn orange shards at 0.5% (3.5x stall, iou 0.36); voxel 10-2% holds solid form; remesh stalls 57x over budget.",
    ),
    GalleryModel(
        id="ph-drill-press-01",
        short="drill_press",
        category="hard-surface-2 (industrial soup)",
        rel_path="raw/ph-drill-press-01/drill_press_01_1k.gltf",
        licence="CC0-1.0 (Poly Haven)",
        why="58.5k-tri workshop machine prop (190 parts, thin levers/chuck, sharp flanges, 13 non-manifold edges, 13.8% hidden)",
        run_quad=False,
        az_deg=38.0,
        el_deg=20.0,
        look_at="voxel shatters thin top levers into floating confetti clouds (iou 0.42-0.59); clean deletes the top belt housing & base plate (iou 0.67); QEM stalls 5.8x with torn hood; remesh refused (13 NM).",
    ),
    GalleryModel(
        id="arena-instantmesh-nerdy-bear",
        short="nerdy_bear",
        category="organic / character-like",
        rel_path="raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb",
        licence="MIT (3D-Arena / InstantMesh)",
        why="79.5k-tri bipedal character with thin glasses frames, bowtie, closed manifold + 18 interior FlexiCubes bubbles",
        run_quad=True,
        az_deg=210.0,
        el_deg=18.0,
        look_at="decimate, voxel, and quad (91% quads at 10%) hold bear silhouette, glasses & bowtie cleanly; remesh pinches torso into an origami cone while stalling 13x over budget.",
    ),
    GalleryModel(
        id="obja-curtain-024b7a",
        short="cloth_curtain",
        category="thin-sheet / open-boundary",
        rel_path="raw/obja-curtain-024b7a/024b7af4893a438abeafa86bf13d09ab.glb",
        licence="CC-BY-4.0 (Objaverse 1.0)",
        why="230k-tri single-sided draped cloth curtain (1 component, 1,440 boundary edges, zero volume)",
        run_quad=True,
        az_deg=35.0,
        el_deg=16.0,
        look_at="QEM arms keep crisp draped folds down to 1,152 tris (iou 0.986, 27% slivers); voxel shreds single-sided cloth into jagged strips (ndev 97 deg); quad balloons/inverts it into an orange quilt (ndev 71 deg).",
    ),
    GalleryModel(
        id="t10k-134705-napier-deltic-engine",
        short="deltic_engine",
        category="multi-part hidden interior",
        rel_path="converted/t10k-134705-napier-deltic-engine.obj",
        licence="CC-BY-SA-3.0 (Thingi10K)",
        why="131.5k-tri multi-part engine assembly (33 parts, 39.7% hidden interior pistons/cranks, 175 non-manifold edges)",
        run_quad=False,
        az_deg=38.0,
        el_deg=24.0,
        rot_xyz_deg=(-90.0, 0.0, 0.0),
        closeup_offset=(0.25, -0.25, 0.15),
        closeup_zoom=2.7,
        closeup_note="Cylinder bank ribs, mounting flanges & thin external brackets",
        cutaway_normal=(0.0, -1.0, 0.0),
        cutaway_offset=0.0,
        cutaway_az_deg=25.0,
        cutaway_el_deg=26.0,
        cutaway_note="Mid-plane Y-cut exposing 39.7% hidden internal cylinders, pistons & shafts",
        look_at="voxel 2% hits exact budget & cuts hidden area 39.7%->9.0% (beating QEM) while rounding gear teeth; QEM/decimate-vis stall 5.8x at ~3.8k tris keeping 18-20% hidden interior; remesh refused (175 NM).",
    ),
    GalleryModel(
        id="t10k-1483721-gopro-longboard-clamp",
        short="gopro_clamp",
        category="CAD sharp creases",
        rel_path="converted/t10k-1483721-gopro-longboard-clamp.obj",
        licence="CC-BY-SA-3.0 (Thingi10K)",
        why="47.4k-tri closed manifold machined CAD clamp with sharp 90-deg flanges, thin mounting fingers & bolt holes",
        run_quad=True,
        az_deg=38.0,
        el_deg=28.0,
        rot_xyz_deg=(-90.0, 0.0, 0.0),
        look_at="decimate/decimate-vis hold crisp CAD creases & bolt holes down to 500 tris (iou 0.984, 19-28% slivers); work pinches bolt rings & flips faces; remesh collapses bolt rings; quad undershoots 70% with flipped faces.",
    ),
)

# 2 most interesting models for close-up detail + cut-away interior sheets
SPECIAL_SHEET_MODELS: tuple[str, ...] = (
    "t10k-134705-napier-deltic-engine",
    "khr-flight-helmet",
)

# Ordered arms for sheets and CSV
ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("decimate", "decimate (plain QEM)"),
    ("decimate-vis", "builtin:decimate-vis (vis-QEM)"),
    ("work", "builtin:work (S1b work + fair)"),
    ("voxel", "voxel ladder (vc_ours)"),
    ("remesh", "remesh (isotropic tri)"),
    ("quad", "builtin:quad (route A quad-dom)"),
    ("clean", "builtin:clean (T210, unbudgeted)"),
)

BUDGET_FRACTIONS: tuple[tuple[str, float], ...] = (
    ("10%", 0.10),
    ("2%", 0.02),
    ("0.5%", 0.005),
)
MIN_BUDGET = 500


def budgets_for(input_tris: int) -> list[tuple[str, int]]:
    """Return [(label, tris), ...] for 10%, 2%, 0.5% of `input_tris` (clamped to min 500)."""
    return [(lbl, max(MIN_BUDGET, int(round(input_tris * frac)))) for lbl, frac in BUDGET_FRACTIONS]


def select_models(only: Sequence[str] | None = None) -> list[GalleryModel]:
    if not only:
        return list(GALLERY_MODELS)
    want = set(only)
    out = [m for m in GALLERY_MODELS if m.id in want or m.short in want]
    missing = want - {m.id for m in out} - {m.short for m in out}
    if missing:
        raise ValueError(f"unknown model id(s): {', '.join(sorted(missing))}")
    return out
