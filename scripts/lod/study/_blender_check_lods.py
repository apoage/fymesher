"""FYM-LOD1 step 5: does every LOD of a make_lods.py chain load in Blender with its textures?

    blender -b --factory-startup -P _blender_check_lods.py -- <lods_dir> <out.json>

Per LODn.glb (fresh scene each): mesh objects, triangles, materials, image-texture nodes, and images whose pixels
actually loaded (size > 0 and has_data after a pixel read).
"""
import json
import sys
from pathlib import Path

import bpy


def check(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    tris = 0
    for o in meshes:
        o.data.calc_loop_triangles()
        tris += len(o.data.loop_triangles)
    mats = {m.name: m for o in meshes for m in o.data.materials if m is not None}
    tex_nodes, loaded, images = 0, 0, set()
    for m in mats.values():
        if not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                tex_nodes += 1
                images.add(n.image.name)
    for name in images:
        im = bpy.data.images[name]
        ok = im.size[0] > 0 and im.size[1] > 0 and len(im.pixels) > 0
        loaded += int(ok)
    return {"file": path.name, "meshes": len(meshes), "triangles": tris, "materials": len(mats),
            "texture_nodes": tex_nodes, "images": len(images), "images_loaded": loaded}


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    d, out = Path(args[0]), Path(args[1])
    rows = [check(p) for p in sorted(d.glob("LOD*.glb"), key=lambda p: int(p.stem[3:]))]
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
