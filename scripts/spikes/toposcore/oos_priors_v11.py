"""Pre-registered modeller preferences (prior labels) for FYM-TQ2 out-of-sample selection-rule test.

METHODOLOGY (committed BEFORE generating or scoring ANY out-of-sample candidates):
  - TQ1 fitted its error band (`mean_vis <= best + 0.0010*d`, `haus_vis <= best + 0.035*d`) in-sample
    on 8 models at B = 5,000 tri-equivalents. Those 8 cases are retained ONLY as `in_sample=True`
    reference rows and are never counted in out-of-sample accuracy.
  - Out-of-sample (OOS) test comprises 34 model-budget cases:
      (1) Budget shift on TQ1's 8 models: B = 1,500 and B = 20,000 tri-eq (16 OOS cases).
      (2) 10 NEW models NOT used by TQ1 (6 public models from ~/.cache/fymesher-bench, 1 public CAD
          mesh, and 3 independently re-tessellated posed synthetic copies of template-library classes)
          at B = 5,000 (10 OOS cases) plus budget sweeps at 1,500 & 20,000 on 4 diverse new models
          (`schleich_lion`, `crane_blub`, `rocker_arm`, `synth_body_01`; 8 OOS cases).
  - ZERO paths from `private/` are used anywhere.
  - Every `prior_arm` and `rationale` below is written strictly from inspecting the INPUT surface
    geometry and target triangle-equivalent budget for a deforming / editable asset use case.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

BENCH_ROOT = Path.home() / ".cache/fymesher-bench"

# Model registry (public / synthetic ONLY — zero private/ paths)
OOS_MODELS: dict[str, dict[str, Any]] = {
    # --- TQ1's 8 models (in-sample @ 5k; OOS budget-shift @ 1.5k & 20k) ---
    "synth_face": {
        "source": "synth_face",
        "path": None,
        "category": "organic_head",
        "is_new_model": False,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 18.0,
        "elev_deg": 8.0,
    },
    "lincoln_mask": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb"),
        "category": "human_head",
        "is_new_model": False,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 20.0,
        "elev_deg": 10.0,
    },
    "helen_bust": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb"),
        "category": "human_bust_open",
        "is_new_model": False,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 22.0,
        "elev_deg": 10.0,
    },
    "armadillo": {
        "source": "public",
        "path": str(BENCH_ROOT / "converted/stanford-armadillo.obj"),
        "category": "creature",
        "is_new_model": False,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 180.0),
        "azim_deg": 24.0,
        "elev_deg": 14.0,
    },
    "crane_spot": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/crane-spot/spot_triangulated.obj"),
        "category": "animal",
        "is_new_model": False,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 50.0,
        "elev_deg": 15.0,
    },
    "spar3d_fox": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/arena-spar3d-fox/a_fox.glb"),
        "category": "animal",
        "is_new_model": False,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 40.0,
        "elev_deg": 16.0,
    },
    "nerdy_bear": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb"),
        "category": "stylized_animal",
        "is_new_model": False,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 180.0),
        "azim_deg": 24.0,
        "elev_deg": 12.0,
    },
    "gopro_clamp": {
        "source": "public",
        "path": str(BENCH_ROOT / "converted/t10k-1483721-gopro-longboard-clamp.obj"),
        "category": "cad_hardsurface",
        "is_new_model": False,
        "use_rings": False,
        "use_template": False,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 35.0,
        "elev_deg": 22.0,
    },
    # --- 10 NEW models NOT used by TQ1 (100% out-of-sample!) ---
    "poseable_hand": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/t10k-444166-poseable-hand/444166.obj"),
        "category": "hand_mechanical",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 22.0,
        "elev_deg": 14.0,
    },
    "schleich_lion": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/gso-schleich-lion-action-figure/model.obj"),
        "category": "animal_quadruped",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 45.0,
        "elev_deg": 18.0,
    },
    "crane_blub": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/crane-blub/blub_triangulated.obj"),
        "category": "character_animal",
        "is_new_model": True,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 45.0,
        "elev_deg": 15.0,
    },
    "stanford_bunny": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/stanford-bunny/bun_zipper.ply"),
        "category": "animal_asymmetric",
        "is_new_model": True,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 45.0,
        "elev_deg": 16.0,
    },
    "baby_penguin": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/arena-triposr-baby-penguin/a_baby_penguin.glb"),
        "category": "character_animal",
        "is_new_model": True,
        "use_rings": True,
        "use_template": False,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 25.0,
        "elev_deg": 14.0,
    },
    "unique3d_cat": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/arena-unique3d-cat/a_cat.glb"),
        "category": "animal_sitting",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (90.0, 0.0, 0.0),
        "azim_deg": 40.0,
        "elev_deg": 16.0,
    },
    "rocker_arm": {
        "source": "public",
        "path": str(BENCH_ROOT / "raw/rocker-arm/rocker-arm.obj"),
        "category": "cad_filleted",
        "is_new_model": True,
        "use_rings": False,
        "use_template": False,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 35.0,
        "elev_deg": 20.0,
    },
    "synth_body_01": {
        "source": "synth_template",
        "template_id": "human_body",
        "path": None,  # built into $TMPDIR via build_library.py's posed re-tessellation
        "category": "character_human_body",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 18.0,
        "elev_deg": 10.0,
    },
    "synth_hand": {
        "source": "synth_template",
        "template_id": "hand",
        "path": None,  # posed + mirrored chiral copy of templates/hand
        "category": "character_hand",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 22.0,
        "elev_deg": 14.0,
    },
    "synth_stylized_head": {
        "source": "synth_template",
        "template_id": "stylized_head",
        "path": None,  # morphed copy of templates/stylized_head
        "category": "character_stylized_head",
        "is_new_model": True,
        "use_rings": True,
        "use_template": True,
        "view_rot_deg": (0.0, 0.0, 0.0),
        "azim_deg": 22.0,
        "elev_deg": 10.0,
    },
}

# Pre-registered modeller prior preference for EVERY (model, budget) case!
# Arms: "decimate" | "remesh_qd" | "rings_quad" | "template" | "quadriflow"
PRIOR_LABELS: list[dict[str, Any]] = [
    # --- TQ1 8 models @ 5,000 (IN-SAMPLE reference for TQ1's band) ---
    {
        "model": "synth_face", "budget": 5000, "in_sample": True,
        "prior_arm": "rings_quad",
        "rationale": "Smooth bilateral synthetic face with deep orbital/mouth cavities; rings_quad uniquely supplies concentric eye/mouth loops.",
    },
    {
        "model": "lincoln_mask", "budget": 5000, "in_sample": True,
        "prior_arm": "quadriflow",
        "rationale": "Closed-eyelid sculpted human cast mask with large static back; at 5k QuadriFlow preserves facial likeness with uniform pure quads.",
    },
    {
        "model": "helen_bust", "budget": 5000, "in_sample": True,
        "prior_arm": "quadriflow",
        "rationale": "Open-back classical bust (~80% hair/drapery/plinth, closed eyelids); QuadriFlow preserves the full bust cleanly in pure quads.",
    },
    {
        "model": "armadillo", "budget": 5000, "in_sample": True,
        "prior_arm": "remesh_qd",
        "rationale": "High-detail armored creature with small claws/ears; at 5k adaptive quad-dominant keeps claws & ears intact without uniform-quad collapse.",
    },
    {
        "model": "crane_spot", "budget": 5000, "in_sample": True,
        "prior_arm": "rings_quad",
        "rationale": "Smooth cartoon quadruped with crisp horns, ears, snout, and legs; rings_quad supplies anatomical loops around all major features.",
    },
    {
        "model": "spar3d_fox", "budget": 5000, "in_sample": True,
        "prior_arm": "remesh_qd",
        "rationale": "Sitting AI-generated fox with sharp ear tips & curled paws; remesh_qd preserves ear/tail silhouette robustly when raw topology rejects QF.",
    },
    {
        "model": "nerdy_bear", "budget": 5000, "in_sample": True,
        "prior_arm": "remesh_qd",
        "rationale": "Stylized bear with thin glasses rims & crisp bowtie; adaptive remesh_qd preserves thin accessories that uniform quad/ring arms crush.",
    },
    {
        "model": "gopro_clamp", "budget": 5000, "in_sample": True,
        "prior_arm": "remesh_qd",
        "rationale": "Genus-5 hard-surface CAD clamp with sharp 90-deg creases and planar walls; remesh_qd keeps crisp CAD edges in quad-dominant form.",
    },
    # --- TQ1 8 models @ 1,500 (OUT-OF-SAMPLE coarse budget shift) ---
    {
        "model": "synth_face", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "At 750Q total, additive Reeb-tree rings starve the chin/snout; QuadriFlow delivers clean, uniform low-poly quads with accurate silhouette.",
    },
    {
        "model": "lincoln_mask", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "1.5k is below human_head template LOD0 (2.4k); QuadriFlow hits 750Q cleanly over the entire mask with smooth face proportions.",
    },
    {
        "model": "helen_bust", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Open bust at 750Q needs clean all-quad allocation across face + drapery + plinth without collapsing the open boundary.",
    },
    {
        "model": "armadillo", "budget": 1500, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Complex 4-limb creature with claws & ears at 750Q; uniform quad remeshers severely blur extremities while remesh_qd preserves form.",
    },
    {
        "model": "crane_spot", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "At 750Q, QuadriFlow cleanly represents all 4 legs, horns, ears, and snout in pure quads without additive waist inflation.",
    },
    {
        "model": "spar3d_fox", "budget": 1500, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Coarse 1.5k sitting fox needs adaptive sizing to keep pointed ears and curled tail intact on imperfect AI-scan topology.",
    },
    {
        "model": "nerdy_bear", "budget": 1500, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "At 1.5k, thin glasses frames and bowtie collapse under uniform quad/ring arms; remesh_qd is the only quad arm keeping facial features legible.",
    },
    {
        "model": "gopro_clamp", "budget": 1500, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Hard-surface CAD clamp at coarse 1.5k requires explicit sharp-crease preservation across flat walls and bolt holes.",
    },
    # --- TQ1 8 models @ 20,000 (OUT-OF-SAMPLE fine budget shift) ---
    {
        "model": "synth_face", "budget": 20000, "in_sample": False,
        "prior_arm": "rings_quad",
        "rationale": "At 10kQ, rings_quad has ample resolution for both high-accuracy surface fit and concentric orbital eye/mouth/ear animation loops.",
    },
    {
        "model": "lincoln_mask", "budget": 20000, "in_sample": False,
        "prior_arm": "template",
        "rationale": "At 20k budget, stitched human_head LOD1/LOD2 gets exact semantic eyelid/lip/nasolabial loops on the face plus high-res remainder.",
    },
    {
        "model": "helen_bust", "budget": 20000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "80% drapery/plinth/hair bust; at 10kQ QuadriFlow yields uniform high-fidelity pure quads over the entire bust without seam transitions.",
    },
    {
        "model": "armadillo", "budget": 20000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "At 10kQ, QuadriFlow has sufficient resolution to resolve claws, ears, and armor plates cleanly in 100% pure {3,4,5} quads.",
    },
    {
        "model": "crane_spot", "budget": 20000, "in_sample": False,
        "prior_arm": "rings_quad",
        "rationale": "At 10kQ, rings_quad keeps exact concentric loops on horns/ears/legs/snout while matching the smooth surface tightly.",
    },
    {
        "model": "spar3d_fox", "budget": 20000, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Raw AI scan may cancel QuadriFlow; at 20k remesh_qd delivers crisp high-density quad-dominant flow on ears/snout/tail without ring waist distortion.",
    },
    {
        "model": "nerdy_bear", "budget": 20000, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Sharp thin glasses rims and bowtie require crease-aware quad-dominant edges even at 20k, and raw AI scan can reject QuadriFlow.",
    },
    {
        "model": "gopro_clamp", "budget": 20000, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Machined CAD clamp at 20k still requires sharp 90-deg edge capture and flat planar faces; remesh_qd preserves mechanical edges.",
    },
    # --- 10 NEW models NOT used by TQ1 @ 5,000 (OUT-OF-SAMPLE) ---
    {
        "model": "poseable_hand", "budget": 5000, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "289k multi-part articulated mechanical hand (9k boundary edges, 6 nm edges, sharp pin joints); remesh_qd preserves mechanical finger joints.",
    },
    {
        "model": "schleich_lion", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Watertight manifold 15k sculpted quadruped lion with detailed mane; QuadriFlow delivers clean 2.5k pure quads preserving mane and all 4 legs.",
    },
    {
        "model": "crane_blub", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Watertight smooth stylized fish with thin dorsal/pectoral/caudal fins; QuadriFlow produces clean all-quad flow without crushing thin fins.",
    },
    {
        "model": "stanford_bunny", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Classic smooth organic animal scan in asymmetric resting pose (small base holes); QuadriFlow delivers clean pure quads across body & ears.",
    },
    {
        "model": "baby_penguin", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Manifold stylized compact penguin with beak, flippers, and feet; QuadriFlow provides clean uniform all-quad topology with accurate silhouette.",
    },
    {
        "model": "unique3d_cat", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Manifold sitting cat with pointed ears and curled tail; QuadriFlow yields clean pure quads without additive ring distortion on the seated torso.",
    },
    {
        "model": "rocker_arm", "budget": 5000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Watertight smooth-filleted mechanical rocker arm with cylindrical bores (classic pure-quad benchmark); QuadriFlow aligns clean quad loops around bores.",
    },
    {
        "model": "synth_body_01", "budget": 5000, "in_sample": False,
        "prior_arm": "template",
        "rationale": "Posed A-pose human character body; template arm fits artist-authored human_body LOD0 (2.9k tri-eq) with exact joint/limb/torso deformation loops.",
    },
    {
        "model": "synth_hand", "budget": 5000, "in_sample": False,
        "prior_arm": "template",
        "rationale": "Posed chiral human hand; template arm fits artist-authored hand LOD1 (2.6k tri-eq) with exact knuckle, finger, and thumb loops.",
    },
    {
        "model": "synth_stylized_head", "budget": 5000, "in_sample": False,
        "prior_arm": "template",
        "rationale": "Morphed stylized character head; template arm fits artist-authored stylized_head LOD1 (3.2k tri-eq) with exact orbital eye & mouth animation loops.",
    },
    # --- Budget sweeps (1.5k & 20k) on 4 diverse NEW models (OUT-OF-SAMPLE) ---
    {
        "model": "schleich_lion", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Clean watertight quadruped at 750Q; QuadriFlow keeps uniform pure quads across torso/mane/legs cleanly.",
    },
    {
        "model": "schleich_lion", "budget": 20000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Watertight lion at 10kQ; QuadriFlow resolves sculpted mane ripples, ears, and paws in 100% pure quads.",
    },
    {
        "model": "crane_blub", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Smooth stylized fish at 750Q; QuadriFlow produces clean curvature-following quads while keeping fins intact.",
    },
    {
        "model": "crane_blub", "budget": 20000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Smooth stylized fish at 10kQ; QuadriFlow matches the smooth body and thin fins tightly in 100% pure quads.",
    },
    {
        "model": "rocker_arm", "budget": 1500, "in_sample": False,
        "prior_arm": "remesh_qd",
        "rationale": "Genus>0 mechanical rocker arm at coarse 750Q; remesh_qd preserves bore rims and ridges without over-smoothing.",
    },
    {
        "model": "rocker_arm", "budget": 20000, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "Smooth-filleted mechanical rocker arm at 10kQ; QuadriFlow yields ultra-clean pure-quad flow around cylindrical bores.",
    },
    {
        "model": "synth_body_01", "budget": 1500, "in_sample": False,
        "prior_arm": "quadriflow",
        "rationale": "1.5k budget is well below human_body LOD0 (2.9k); QuadriFlow strictly respects the 750Q budget with clean uniform quads.",
    },
    {
        "model": "synth_body_01", "budget": 20000, "in_sample": False,
        "prior_arm": "template",
        "rationale": "Posed human body at 20k budget fits human_body LOD1 (7.4k) cleanly with exact artist joint/torso/face deformation topology.",
    },
]
