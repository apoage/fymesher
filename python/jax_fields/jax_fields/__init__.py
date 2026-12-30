"""fymesher JAX side: differentiable cross-field (4-RoSy) energies on triangle meshes.

Arrays in and out are plain numpy (vertices float64 (N,3), faces int (M,3)), the same layout the Rust core
(`fymesher` PyO3 module) returns, so the two sides exchange data without conversion (docs/API.md §exchange).
"""

from .crossfield import (  # noqa: F401
    MeshFrames,
    crossfield_directions,
    feature_constraints,
    mesh_frames,
    optimize_crossfield,
    smoothness_energy,
    total_energy,
)
from .meshes import grid_mesh  # noqa: F401
