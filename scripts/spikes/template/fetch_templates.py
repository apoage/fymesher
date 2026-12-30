#!/usr/bin/env python3
"""Fetch verified open-licensed raw base-mesh sources into ~/.cache/fymesher-bench-templates/.

Downloads ONLY redistributable open assets (MIT / CC0-1.0) and saves primary licence files:
  - USC-ICT ICT-FaceKit (MIT): head + 20 identity PCA modes + jawOpen + 68 landmarks
  - MakeHuman base.obj (CC0-1.0): full human body + joint groups
  - Blender Studio Human Base Meshes v1.4.1 (CC0-1.0): realistic hand, foot, stylized head
  - OpenGameArt rigged-horse (CC0-1.0): quadruped body + animal head (muzzle + ears) + armature
  - Keenan Crane CMU Spot (CC0-1.0): reference quad cow (optional cache)
"""
from __future__ import annotations

import argparse
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fymesher-bench-templates"

ICT_BASE_URL = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel"
ICT_LICENSE_URL = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/LICENSE"
MH_BASE_URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj"
MH_LICENSE_URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/LICENSE.md"
BLENDER_HBM_URL = "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip"
OGA_HORSE_URL = "https://opengameart.org/sites/default/files/riggedHorse.blend"
CMU_SPOT_URL = "https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/spot.zip"

USER_AGENT = "fymesher-template-library/0.2 (+https://github.com/fymesher)"


def _download(url: str, dst: Path, min_bytes: int = 200) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return f"cached:{dst.name}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        if tmp.stat().st_size < min_bytes:
            raise RuntimeError(f"download too small ({tmp.stat().st_size} B) from {url}")
        os.replace(tmp, dst)
        return f"fetched:{dst.name}({dst.stat().st_size}B)"
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_all_raw_sources(cache_dir: Path = DEFAULT_CACHE_DIR, n_identity: int = 20) -> dict[str, Path]:
    raw = Path(cache_dir) / "raw"
    ict_dir = raw / "ict"
    mh_dir = raw / "makehuman"
    oga_dir = raw / "oga"
    ict_dir.mkdir(parents=True, exist_ok=True)
    mh_dir.mkdir(parents=True, exist_ok=True)
    oga_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path, int]] = [
        (ICT_LICENSE_URL, ict_dir / "LICENSE", 200),
        (MH_LICENSE_URL, mh_dir / "LICENSE.md", 200),
        (MH_BASE_URL, mh_dir / "base.obj", 100_000),
        (BLENDER_HBM_URL, raw / "human-base-meshes-bundle-v1.4.1.zip", 10_000_000),
        (OGA_HORSE_URL, oga_dir / "riggedHorse.blend", 1_000_000),
        (CMU_SPOT_URL, raw / "spot.zip", 50_000),
    ]
    ict_names = (
        ["generic_neutral_mesh.obj", "vertex_indices.json", "jawOpen.obj", "mouthClose.obj"]
        + [f"identity{i:03d}.obj" for i in range(n_identity)]
    )
    for name in ict_names:
        jobs.append((f"{ICT_BASE_URL}/{name}", ict_dir / name, 1000))

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda it: _download(*it), jobs))
    for r in results:
        if r.startswith("fetched:"):
            print(f"[fetch] {r}", flush=True)

    # Extract zip archives if not yet extracted
    hbm_blend = raw / "human-base-meshes-bundle-v1.4.1" / "human_base_meshes_bundle.blend"
    if not hbm_blend.is_file():
        with zipfile.ZipFile(raw / "human-base-meshes-bundle-v1.4.1.zip") as zf:
            zf.extractall(raw)
    spot_quad = raw / "spot" / "spot_quadrangulated.obj"
    if not spot_quad.is_file():
        with zipfile.ZipFile(raw / "spot.zip") as zf:
            zf.extractall(raw)

    return {
        "raw_dir": raw,
        "ict_dir": ict_dir,
        "mh_obj": mh_dir / "base.obj",
        "hbm_blend": hbm_blend,
        "oga_horse_blend": oga_dir / "riggedHorse.blend",
        "spot_quad_obj": spot_quad,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch verified open-licensed raw template sources.")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--n-identity", type=int, default=20)
    args = ap.parse_args()
    paths = ensure_all_raw_sources(args.cache_dir, n_identity=args.n_identity)
    for k, v in paths.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
