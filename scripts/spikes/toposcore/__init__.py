"""FYM-TQ1 Topology Quality Score: FOLLOWS (structure adherence) + USABLE (topological cleanliness).

Frozen score definition (v1.0) — zero learned weights, zero candidate-fitted weights.
Works on pure quad, quad-dominant, and pure triangle meshes.
"""
from __future__ import annotations

from .input_analysis import InputAnalysis, analyze_input
from .mesh_io import PolyMeshData, load_poly_mesh, make_poly_mesh
from .score import SCORE_VERSION, score_mesh

__all__ = [
    "SCORE_VERSION",
    "InputAnalysis",
    "PolyMeshData",
    "analyze_input",
    "load_poly_mesh",
    "make_poly_mesh",
    "score_mesh",
]
