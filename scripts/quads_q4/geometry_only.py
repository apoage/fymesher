"""FYM-Q4: geometry-only OBJ of a GLB the CLI refuses for its textures (trellis2: EXT_texture_webp).
Usage: python geometry_only.py <in.glb> <out.obj>   (trimesh, own venv)"""
import sys

import trimesh

s = trimesh.load(sys.argv[1], force="scene", skip_materials=True, process=False)
m = s.to_geometry() if hasattr(s, "to_geometry") else s.dump(concatenate=True)
trimesh.Trimesh(m.vertices, m.faces, process=False).export(sys.argv[2])
print(sys.argv[2], len(m.faces))
