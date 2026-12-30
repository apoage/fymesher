"""fymesher Blender add-on (FYM-B4: the Mesh panel at the top of the sidebar tab with LOD chain, quads, voxel, decimate,
clean, UV, consolidate, function search and the router, Live re-run on value change, add-on preferences; M4: surface strokes with snapping, loop picker, pole empties, density paint, low-budget preview; tested headless in Blender 5.3). Install the extension zip from disk (see blender_addon/README.md).

Calls the Rust core in-process through the `fymesher` Python module when Blender's Python can import it (a wheel
built for Blender's Python version), else falls back to the `fymesher` CLI (docs/API.md §blender).
"""

bl_info = {
    "name": "fymesher",
    "author": "Lukas Langsadl",
    "version": (0, 0, 1),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > fymesher; Node Editor > Fymesher Nodes",
    "description": "Remesh meshes with guides, named mesh attributes, Geometry Nodes groups, and Fymesher Nodes",
    "category": "Mesh",
}

try:  # only inside Blender
    import bpy  # noqa: F401

    from . import attributes, cli_ops, mesh_panel, nodes, operators, panels

    _modules = (operators, attributes, nodes, mesh_panel, panels, cli_ops)

    def register():
        for m in _modules:
            m.register()

    def unregister():
        for m in reversed(_modules):
            m.unregister()

except ImportError:  # imported by pytest outside Blender: the pure-python parts stay testable
    def register():
        raise RuntimeError("fymesher_blender.register() must run inside Blender")

    def unregister():
        pass
