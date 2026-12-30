"""Convert a sheet PNG to a JPEG <= 300 KB (downscale by halves until it fits at quality >= 60). Never overwrites.
python3 -I png_to_jpg_le300k.py <in.png> <out.jpg>"""
import os, sys
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
if os.path.exists(out):
    raise SystemExit("exists: " + out)
im = Image.open(src).convert("RGB")
w, h = im.size
for s in (1.0, 0.8, 0.65, 0.5):
    im2 = im.resize((int(w * s), int(h * s)), Image.LANCZOS) if s < 1 else im
    for q in (85, 75, 65):
        tmp = out + ".part"
        im2.save(tmp, "JPEG", quality=q)
        if os.path.getsize(tmp) <= 300_000:
            os.rename(tmp, out)
            print(out, os.path.getsize(out), im2.size, q)
            raise SystemExit(0)
raise SystemExit("could not fit 300 KB")
