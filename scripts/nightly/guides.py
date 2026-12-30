#!/usr/bin/env python3
"""G1 / G13: run what the documents say, as they say it.

  guides.py quickstart <clone>                 README "Quickstart" + examples/README quickstart; checks the stated results
  guides.py everyday <clone> <work> <fymesher> every command line of the bash blocks of docs/guide/EVERYDAY.md, on inputs
                                               made from the quickstart sphere; names in prose must exist
Exit 0 = every command exited 0 and said what the document says."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path


def bash_blocks(text: str) -> list[str]:
    return re.findall(r"^```bash\n(.*?)^```", text, re.M | re.S)


def section(text: str, heading: str) -> str:
    m = re.search(rf"^## {heading}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise SystemExit(f"FAIL no `## {heading}` section")
    return m.group(1)


def commands(block: str) -> list[str]:
    lines = block.replace("\\\n", " ").splitlines()
    return [re.sub(r"\s+#.*$", "", ln).strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def sh(cmd: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(["timeout", "-k", "10", str(timeout), "bash", "-c", cmd], cwd=cwd, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, errors="replace")
    print(r.stdout[-3000:] + r.stderr[-2000:], flush=True)
    return r


def quickstart(clone: Path) -> int:
    text = section((clone / "README.md").read_text(), "Quickstart")
    blocks = [b for b in bash_blocks(text)]
    bad: list[str] = []

    def step(cmd: str) -> str:
        r = sh(cmd, clone, 600)
        if r.returncode:
            bad.append(f"`{cmd}` exited {r.returncode}: {r.stderr.strip().splitlines()[-1:]}")
        return r.stdout

    info = step(commands(blocks[0])[0])
    if info and json.loads(info) != json.loads((clone / "examples/quickstart/expected_info.json").read_text()):
        bad.append("`info` output differs from examples/quickstart/expected_info.json")
    outs = [step(c) for c in commands(blocks[1])]
    said_faces = int(re.search(r'"output_faces": (\d+)', text).group(1))
    said_haus = float(re.search(r"Hausdorff distance of about\s+([0-9.]+)", text).group(1))
    remesh = next((o for c, o in zip(commands(blocks[1]), outs) if " remesh " in c and o), None)
    if remesh:
        j = json.loads(remesh)
        flat = json.dumps(j)
        got = re.search(r'"output_faces": (\d+)', flat)
        haus = re.search(r'"hausdorff[a-z_]*": ([0-9.e-]+)', flat)
        if not got or int(got.group(1)) != said_faces:
            bad.append(f"README says output_faces {said_faces}, got {got and got.group(1)}")
        if not haus or abs(float(haus.group(1)) - said_haus) > 0.1 * said_haus:
            bad.append(f"README says Hausdorff about {said_haus}, got {haus and haus.group(1)}")
        for want in ('"closed_manifold": true', '"components": 1'):
            if want not in flat:
                bad.append(f"README says {want}; not in the remesh report")
    # the "More" block names placeholders ("replace prop.glb / prop.obj with your own mesh"): the sphere stands in
    ico = "examples/quickstart/icosphere.obj"
    for c in (c for b in blocks[2:] for c in commands(b)):
        step(c.replace("prop.glb", ico).replace("prop.obj", ico).replace("python -m", ".venv/bin/python -m"))
    for c in commands(bash_blocks(section((clone / "examples/README.md").read_text(), "quickstart"))[0]):
        step(c)
    for b in bad:
        print(f"FAIL {b}")
    print(f"quickstart: {len(bad)} problems")
    return 1 if bad else 0


INPUTS = ("model.glb", "generated.glb", "in.glb", "prop.glb", "part.glb", "symmetric.glb", "nested.glb")


def everyday(clone: Path, work: Path, binary: Path) -> int:
    work.mkdir(parents=True, exist_ok=True)
    text = (clone / "docs/guide/EVERYDAY.md").read_text()
    bad: list[str] = []
    # inputs: a textured 20 480-triangle sphere (big enough for every LOD budget the guide asks for) and its quads
    subprocess.run([sys.executable, Path(__file__).with_name("icosphere.py"), work / "ico.ply", "5"], check=True)
    seed = work / "model.glb"  # "a small textured game model": UVs from the CLI, then a checker base colour
    subprocess.run([binary, "uv", work / "ico.ply", "-o", seed], check=True, capture_output=True, timeout=300)
    subprocess.run([sys.executable, Path(__file__).with_name("icosphere.py"), "--texture", seed], check=True)
    for name in INPUTS[1:]:
        (work / name).write_bytes(seed.read_bytes())
    subprocess.run([binary, "quad", seed, "--out", work / "q0", "--budgets", "3000"], check=True, capture_output=True,
                   timeout=600)
    (work / "quads.obj").write_bytes(next((work / "q0").glob("lod0_quads*.obj")).read_bytes())

    cmds = [c for b in bash_blocks(text) for c in commands(b)]
    for i, cmd in enumerate(cmds):
        argv = shlex.split(cmd)
        outdir = work / f"c{i:02d}"
        outdir.mkdir()
        for k, tok in enumerate(argv):
            if tok in INPUTS or tok == "quads.obj":
                argv[k] = str(work / tok)
            elif k and argv[k - 1] in ("-o", "--out", "--report"):
                argv[k] = str(outdir / tok)
        if argv[0] == "fymesher":
            argv[0] = str(binary)
        elif argv[0] == "python3":
            argv[0] = str(clone / ".venv/bin/python")  # the scripts read $FYMESHER_BIN, as the guide says to set it
        r = sh(shlex.join(argv), clone, 900)
        if r.returncode:
            tail = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1:]
            bad.append(f"`{cmd}` exited {r.returncode}: {tail}")

    # prose: every subcommand, script and recipe the guide names exists
    help_text = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=60).stdout
    known = set(re.findall(r"^  ([a-z][a-z-]*)\s", help_text.split("Commands:")[1].split("Options:")[0], re.M))
    for sub in sorted(set(re.findall(r"`fymesher ([a-z][a-z-]*)", text)) - known):
        bad.append(f"the guide names `fymesher {sub}`, which is no subcommand")
    for path in sorted(set(re.findall(r"(?:scripts|recipes)/[A-Za-z0-9_./-]+\.(?:py|json|md)", text))):
        if not (clone / path).is_file():
            bad.append(f"the guide names {path}, which does not exist")
    for b in bad:
        print(f"FAIL {b}")
    print(f"everyday: {len(cmds)} commands run, {len(bad)} problems")
    return 1 if bad or not cmds else 0


if __name__ == "__main__":
    a = [Path(x).resolve() for x in sys.argv[2:]]
    sys.exit(quickstart(*a) if sys.argv[1] == "quickstart" else everyday(*a))
