"""Map a fymesher output (in the HIGH's frame) into the project's bench frame (the 2 M copy's frame:
p_copy = (p_high - offset) * scale, from <bench cache>/<prop>/bakeref_v01.json "frame").
python3 -I to_bench_frame.py <bakeref_v01.json> <in.glb> <out.glb (new)>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402
import numpy as np  # noqa: E402

fr = json.load(open(sys.argv[1]))["frame"]
V, F = glb_np.load(sys.argv[2])
V2 = (V - np.array(fr["offset"])) * fr["scale"]
glb_np.save(sys.argv[3], V2, F)
print(json.dumps({"in": sys.argv[2], "out": sys.argv[3], "frame": fr, "bbox": [V2.min(0).round(4).tolist(), V2.max(0).round(4).tolist()]}))
