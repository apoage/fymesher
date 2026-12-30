"""FYM-STR4: scripts/structure is Tier 2 (opt-in marker `structure_tier2`, like `blender` / `factsreal`).

The default run (pytest.ini addopts) must not collect it; `-m structure_tier2` must. It runs on a path trigger
(scripts/structure/tier2_paths.txt, read by the merge script) and nightly (the nightly runner).
Sentinel #6 (test_cli_sentinels.py, the function search on a box + cylinder) stays in Tier 1 and is NOT a structure test.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _collect(*args):
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
                       cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300, start_new_session=True)
    ids = [l for l in p.stdout.splitlines() if "::" in l]
    return p, ids


def test_default_run_does_not_collect_scripts_structure():
    p, ids = _collect("scripts/structure/tests/test_terms.py")
    assert not ids, f"scripts/structure is in the default run (Tier 1): {ids[:3]} ..."


def test_tier2_marker_selects_scripts_structure_and_nothing_else():
    p, ids = _collect("-m", "structure_tier2", "scripts/structure/tests/test_terms.py", "python/fymesher_py_tests/test_cli_sentinels.py")
    assert ids, p.stdout[-400:]
    assert all(i.startswith("scripts/structure/") for i in ids), [i for i in ids if not i.startswith("scripts/structure/")][:3]


def test_sentinel_six_stays_in_tier_one():
    p, ids = _collect("python/fymesher_py_tests/test_cli_sentinels.py")
    assert any("sentinel_structure_run" in i for i in ids), ids


def test_trigger_path_list_covers_the_tree_and_the_cli():
    paths = [l.strip() for l in (ROOT / "scripts/structure/tier2_paths.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert "scripts/structure/" in paths
    assert "crates/fymesher-cli/src/" in paths
    assert "pytest.ini" in paths and "conftest.py" in paths
    # GLM-STR4v: the code behind the commands the structure tests spawn. `fymesher quad` is route-b = crates/fymesher-quadwild (the CLI's
    # default feature), whose tangent spaces come from crates/fymesher-mikk; the workspace Cargo.toml carries the profile / feature defaults.
    for p in ("crates/fymesher-quadwild/", "crates/fymesher-mikk/", "Cargo.toml", "Cargo.lock", "crates/fymesher-core/src/",
              "scripts/guides_quads/", "scripts/quads_bench/", "scripts/spikes/"):
        assert p in paths, p
    for pth in paths:
        assert (ROOT / pth).exists(), pth
        assert " " not in pth and not pth.endswith(" "), pth   # the merge.sh trigger reads the file line by line (read -r)


# The `fymesher <subcommand>` calls the Tier 2 tests make (scripts/structure: fym_io.py, common.py, output_guard.py, terms/, owner_scene/,
# patch_bench/, tests/), checked against the CLI's `enum Cmd` and against the trigger list: a new command or a new crate behind one
# must come with a path in scripts/structure/tier2_paths.txt, else the merge gate runs Tier 2 without exercising it.
STRUCTURE_CLI_SUBCOMMANDS = ("bench-score", "clean", "decimate", "dist", "features", "info", "quad", "remesh", "validate-guides", "visibility", "voxel")
CRATES_BEHIND_THEM = ("crates/fymesher-cli/src/", "crates/fymesher-core/src/", "crates/fymesher-quadwild/", "crates/fymesher-mikk/")   # quad = route-b (default feature) + its tangent spaces


def test_every_subcommand_the_structure_tests_spawn_is_real_and_its_code_is_on_the_trigger_list():
    import re
    src = (ROOT / "crates/fymesher-cli/src/main.rs").read_text()
    body = src[src.index("enum Cmd {"):]
    body = body[: body.index("\n}\n")]                      # the enum body (top-level variants are indented 4 spaces)
    variants = re.findall(r"^    ([A-Z][A-Za-z0-9]*)\s*(?:\{|\(|,)", body, re.M)
    real = {re.sub(r"(?<!^)(?=[A-Z])", "-", v).lower() for v in variants}
    assert {"info", "quad", "decimate"} <= real, sorted(real)   # the parse found the enum (else the check below is vacuous)
    for cmd in STRUCTURE_CLI_SUBCOMMANDS:
        assert cmd in real, f"scripts/structure calls `fymesher {cmd}`: not a subcommand of the CLI any more (renamed? update the callers)"
    paths = [l.strip() for l in (ROOT / "scripts/structure/tier2_paths.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    for p in CRATES_BEHIND_THEM:
        assert p in paths, p
