import asyncio
import errno
import itertools
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fymesher_mcp import tools
from scripts._test_process import survivor

CUBE = """v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5
v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 4 8 7\nf 4 7 3\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf 2 7 6
"""


def _need_bin():
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit and not Path(explicit).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit} (typo? unset it to fall through to the lookup)")
    try:
        tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _need_sdk():
    """The MCP Python SDK is a pinned dev requirement (requirements-dev.txt: mcp==2.3.0): absent = a failure, not a skip."""
    try:
        import mcp.server.mcpserver  # noqa: F401  (not plain `mcp`: that name is also this repo's own mcp/ directory)
    except ImportError as e:
        pytest.fail(f"the MCP Python SDK is missing ({e}); pip install -r requirements-dev.txt")


def test_remesh_info_score_via_cli(tmp_path):
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    out = tmp_path / "cube_fym.obj"
    r = tools.remesh(str(src), str(out), target_faces=600)
    assert "error" not in r, r
    assert out.exists() and 400 < r["stats"]["output_faces"] < 900
    assert r["quality"]["closed_manifold"]
    i = tools.info(str(out))
    assert i["topology"]["euler"] == 2
    s = tools.score(str(src), str(out))
    assert s["distance"]["hausdorff"] < 1e-6


def test_guides_validation_and_errors(tmp_path):
    _need_bin()
    ex = Path(__file__).resolve().parents[2] / "examples/guides/barrel_v01.json"
    assert tools.validate_guides(str(ex))["valid"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 7}))
    assert "error" in tools.validate_guides(str(bad))
    assert "error" in tools.remesh(str(tmp_path / "missing.obj"), str(tmp_path / "o.obj"), target_faces=10)


def test_vlm_tools_are_stubs():
    rv = tools.render_views("a.glb", "out_v")
    assert "not implemented" in rv["error"] and rv["planned"] == {"input": "a.glb", "out_dir": "out_v", "views": 6}
    pg = tools.propose_guides("a.glb", "views")
    assert "not implemented" in pg["error"] and pg["planned"] == {
        "input": "a.glb", "views": "views", "model": "local",
    }
    import inspect
    assert inspect.signature(tools.render_views).parameters["views"].default == 6
    assert inspect.signature(tools.propose_guides).parameters["model"].default == "local"
    assert inspect.signature(tools.propose_guides).parameters["brief"].default == ""


def test_server_registers_tools():
    _need_sdk()
    from fymesher_mcp.server import build_server

    names = {t.name for t in asyncio.run(build_server().list_tools())}
    assert {"remesh", "quad", "info", "score", "validate_guides", "visibility", "render_views", "propose_guides"} <= names


# ---- structured errors (never a traceback), incl. a missing/unrunnable CLI --------------------------------

def _call(name, args):
    """Go through the real MCP server dispatch (what an agent hits), returning the tool's JSON result."""
    _need_sdk()
    from fymesher_mcp.server import build_server

    res = asyncio.run(build_server().call_tool(name, args))
    assert not res.is_error, res
    return json.loads(res.content[0].text)


ALL_TOOL_CALLS = {
    "quad": {"input_path": "/nonexistent/x.obj", "out_dir": "/nonexistent/qd", "budgets": [100]},
    "remesh": {"input_path": "/nonexistent/x.obj", "output_path": "/nonexistent/o.obj", "target_faces": 10},
    "info": {"input_path": "/nonexistent/x.obj"},
    "score": {"reference_path": "/nonexistent/a.obj", "candidate_path": "/nonexistent/b.obj"},
    "validate_guides": {"guides_path": "/nonexistent/g.json"},
    "visibility": {"input_path": "/nonexistent/x.obj"},
    "render_views": {"input_path": "a.glb", "out_dir": "v"},
    "propose_guides": {"input_path": "a.glb", "views_dir": "v"},
}


def test_every_server_tool_has_an_error_path_case():
    from fymesher_mcp.server import TOOLS

    assert {f.__name__ for f in TOOLS} == set(ALL_TOOL_CALLS)


@pytest.mark.parametrize("name", sorted(ALL_TOOL_CALLS))
def test_cli_missing_is_a_structured_error_not_a_traceback(name, monkeypatch):
    monkeypatch.setenv("FYMESHER_BIN", "/nonexistent/fymesher")
    monkeypatch.setattr(tools, "_candidates", lambda: ["/nonexistent/fymesher"])
    r = getattr(tools, name)(**ALL_TOOL_CALLS[name])
    assert isinstance(r, dict) and isinstance(r.get("error"), str) and r["error"]
    if name not in ("render_views", "propose_guides"):
        assert "CLI not found" in r["error"] or "not found" in r["error"]


def test_cli_unrunnable_and_timeout_are_structured(tmp_path, monkeypatch):
    junk = tmp_path / "fymesher"
    junk.write_text("not an executable")
    junk.chmod(0o755)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(junk)])
    r = tools.info("x.obj")  # OSError: exec format error
    assert isinstance(r.get("error"), str)
    slow = tmp_path / "slow"
    slow.write_text("#!/bin/sh\nsleep 5\n")
    slow.chmod(0o755)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(slow)])
    r = tools._run(["info", "x"], timeout=0.2)
    assert "timed out" in r["error"]


def _grandchild_survivor(pid: int) -> str | None:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    if Path("/proc/self/stat").exists():
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):  # ENOENT at the open, ESRCH at the read: gone
            return None
        if raw.rsplit(")", 1)[1].split()[0] == "Z":
            return None
    return survivor(pid)


def _stat_read_gives(monkeypatch, pid: int, outcome) -> None:
    """`/proc/<pid>/stat` raises `outcome` (an exception) or reads as `outcome` (a string); no real race."""
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if str(self) != f"/proc/{pid}/stat":
            return real(self, *args, **kwargs)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="simulates reads of Linux /proc")
@pytest.mark.parametrize("outcome, expected", [
    pytest.param(FileNotFoundError(errno.ENOENT, 'gone before the open'), True, id='enoent'),
    pytest.param(OSError(errno.ESRCH, 'gone between open and read'), True, id='esrch'),
    pytest.param(PermissionError(errno.EACCES, 'denied'), PermissionError, id='eacces'),
    pytest.param('no closing paren', IndexError, id='malformed'),
])
def test_pid_gone_or_zombie_when_the_stat_read_goes_wrong(monkeypatch, outcome, expected):
    pid = os.getpid()  # alive, so a signal probe passes and only the simulated read decides
    _stat_read_gives(monkeypatch, pid, outcome)
    if isinstance(expected, type):
        with pytest.raises(expected):
            _grandchild_survivor(pid)
    else:
        assert (_grandchild_survivor(pid) is None) is expected


def test_timeout_kills_background_grandchild(tmp_path, monkeypatch):
    pidfile = tmp_path / "grandchild.pid"
    slow = tmp_path / "slow_grandchild"
    slow.write_text(f"#!/bin/sh\nsleep 5 &\necho $! > {shlex.quote(str(pidfile))}\nwait\n")
    slow.chmod(0o755)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(slow)])
    t0 = time.monotonic()
    r = tools._run(["info", "x"], timeout=0.5)
    elapsed = time.monotonic() - t0
    assert "timed out" in r["error"], r
    assert elapsed < 2.0, f"_run took {elapsed:.3f}s (expected < 2s)"
    assert pidfile.exists(), "grandchild pidfile was not written before timeout"
    pid = int(pidfile.read_text().strip())
    try:
        deadline = time.monotonic() + 2.0
        while (live := _grandchild_survivor(pid)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not live, f"grandchild still alive after timeout: {live}"
    finally:
        if _grandchild_survivor(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_cli_json_error_and_nonjson_failure_are_passed_through(tmp_path, monkeypatch):
    fake = tmp_path / "fake"
    fake.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(fake)])
    assert tools.info("x.obj") == {"error": "boom"}
    fake.write_text("#!/bin/sh\necho '{\"ok\":1}'\nexit 4\n")
    assert tools.info("x.obj") == {"ok": 1, "error": "exit 4"}
    # Exit 3 (FYM-WT1): report JSON on stdout (no `error` key) + human message on stderr -> both preserved
    fake.write_text("#!/bin/sh\necho '{\"watertight_check\":{\"opened\":true}}'\necho 'fymesher: watertight rule broken' >&2\nexit 3\n")
    assert tools.info("x.obj") == {"watertight_check": {"opened": True}, "error": "fymesher: watertight rule broken"}


@pytest.mark.parametrize("name", ["remesh", "quad", "info", "score", "validate_guides", "visibility"])
def test_cli_tools_missing_file_via_mcp_dispatch(name):
    _need_bin()
    r = _call(name, ALL_TOOL_CALLS[name])
    assert "not found" in r["error"] or "does not exist" in r["error"], r
    assert "Traceback" not in r["error"]


def test_mcp_dispatch_stubs_return_error_json():
    for name in ("render_views", "propose_guides"):
        assert "not implemented" in _call(name, ALL_TOOL_CALLS[name])["error"]


def test_mcp_dispatch_bad_args_are_rejected_without_crashing():
    _need_sdk()
    from fymesher_mcp.server import build_server

    srv = build_server()
    with pytest.raises(Exception) as ei:  # pydantic validation -> MCP error result, not a hang/traceback in the tool
        asyncio.run(srv.call_tool("info", {"input_path": "x", "weld": "abc"}))
    assert "Traceback" not in str(ei.value)


def test_cli_bad_args_structured(tmp_path):
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    r = tools.remesh(str(src), str(tmp_path / "o.obj"), target_faces=100, mode="bogus")
    assert "mode bogus" in r["error"]
    empty = tmp_path / "empty.obj"
    empty.write_text("v 0 0 0\n")
    assert "no faces" in tools.info(str(empty))["error"]
    notjson = tmp_path / "g.json"
    notjson.write_text("nope")
    assert "g.json" in tools.validate_guides(str(notjson))["error"]


def test_remesh_target_edge_guides_and_score_dispatch(tmp_path):
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    out = tmp_path / "o.obj"
    r = _call("remesh", {"input_path": str(src), "output_path": str(out), "target_edge": 0.2})
    assert "error" not in r and out.exists() and r["quality"]["closed_manifold"], r
    assert 200 < r["stats"]["output_faces"] < 600, r  # target_edge honoured (default w/o a target is ~44k faces)
    i = _call("info", {"input_path": str(out)})
    assert i["topology"]["euler"] == 2
    s = _call("score", {"reference_path": str(src), "candidate_path": str(out)})
    assert s["distance"]["hausdorff"] < 1e-6
    ex = Path(__file__).resolve().parents[2] / "examples/guides/barrel_v01.json"
    assert _call("validate_guides", {"guides_path": str(ex)})["valid"]
    r2 = tools.remesh(str(src), str(tmp_path / "g.obj"), target_faces=300, guides_path=str(tmp_path / "noguides.json"))
    assert "error" in r2  # guides path forwarded to the CLI, which rejects it


# ---- mutation killers (each was RED under one tools.py mutant, see FYM-T11b hand-back) -----------------------

def _soup(path):
    """Unwelded cube: 36 verts, each triangle nudged 1e-7 so a weld tolerance is required to get 8 verts."""
    V = [l.split()[1:] for l in CUBE.splitlines() if l.startswith("v ")]
    F = [l.split()[1:] for l in CUBE.splitlines() if l.startswith("f ")]
    vs, fs = [], []
    for k, f in enumerate(F):
        for i in f:
            x, y, z = map(float, V[int(i) - 1])
            vs.append(f"v {x + 1e-7 * k} {y} {z}")
        fs.append(f"f {3 * k + 1} {3 * k + 2} {3 * k + 3}")
    path.write_text("\n".join(vs + fs) + "\n")


def _fake_cli(p, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(0o755)
    return p


def test_score_is_asymmetric_in_reference_and_candidate(tmp_path):  # M1
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    out = tmp_path / "o.obj"
    r = tools.remesh(str(src), str(out), target_faces=300)
    s = tools.score(str(src), str(out))
    assert s["reference"] == str(src) and s["candidate"] == str(out)
    assert s["quality"]["faces"] == r["stats"]["output_faces"] != 12  # quality describes the candidate


def test_weld_is_forwarded_by_info_and_score(tmp_path):  # M2
    _need_bin()
    soup = tmp_path / "soup.obj"
    _soup(soup)
    assert tools.info(str(soup))["quality"]["vertices"] == 36
    assert tools.info(str(soup), weld=1e-5)["quality"]["vertices"] == 8
    assert tools.score(str(soup), str(soup))["quality"]["vertices"] == 36  # default weld=0.0 keeps 1e-7-nudged soup
    assert tools.score(str(soup), str(soup), weld=1e-5)["quality"]["vertices"] == 8


def test_target_edge_wins_over_target_faces(tmp_path, meshfile):  # M3
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    r = tools.remesh(str(src), str(tmp_path / "o.obj"), target_faces=20, target_edge=0.2)
    assert "error" not in r, r
    assert 200 < r["stats"]["output_faces"] < 600
    m = meshfile(tmp_path / "o.obj")  # the written file, not the report (FYM-STR1)
    assert m.faces == r["stats"]["output_faces"] and 200 < m.faces < 600 and m.boundary_edges == 0, (m.faces, r)


def test_cli_lookup_order(tmp_path, monkeypatch):  # M4, M6
    env = _fake_cli(tmp_path / "env/fymesher", "echo '{\"who\":\"env\"}'")
    repo = tmp_path / "repo"
    _fake_cli(repo / "target/release/fymesher", "echo '{\"who\":\"repo\"}'")
    ctd = tmp_path / "ctd"
    _fake_cli(ctd / "debug/fymesher", "echo '{\"who\":\"ctd-debug\"}'")
    monkeypatch.setattr(tools, "REPO", repo)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(ctd))
    monkeypatch.setenv("FYMESHER_BIN", str(env))
    assert tools.info("x")["who"] == "env"
    monkeypatch.delenv("FYMESHER_BIN")
    assert tools.info("x")["who"] == "repo"
    (repo / "target/release/fymesher").unlink()
    assert tools.info("x")["who"] == "ctd-debug"


def test_non_dict_json_is_wrapped(tmp_path, monkeypatch):  # M5
    f = _fake_cli(tmp_path / "f", "echo '[1, 2]'")
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    assert tools.info("x") == {"result": [1, 2]}
    _fake_cli(f, "echo '[1, 2]'; exit 3")
    assert tools.info("x") == {"result": [1, 2], "error": "exit 3"}


def test_remesh_accepts_a_valid_guides_file(tmp_path, meshfile):  # M8 (--guides -> --guide)
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    ex = Path(__file__).resolve().parents[2] / "examples/guides/barrel_v01.json"
    r = tools.remesh(str(src), str(tmp_path / "g.obj"), target_faces=300, guides_path=str(ex))
    assert "error" not in r and (tmp_path / "g.obj").exists(), r
    m = meshfile(tmp_path / "g.obj")  # closed cube in: a closed mesh near the 300 budget out (FYM-STR1)
    assert 200 <= m.faces <= 330 and m.boundary_edges == 0 and abs(m.volume - 1.0) < 0.05, (m.faces, m.volume)


def test_remesh_forwards_weld(tmp_path, meshfile):  # M9 (remesh hard-codes --weld 0.0)
    _need_bin()
    soup = tmp_path / "soup.obj"
    _soup(soup)
    r = tools.remesh(str(soup), str(tmp_path / "w.obj"), target_faces=300, weld=1e-5)
    assert "error" not in r, r
    assert r["quality"]["closed_manifold"] and r["quality"]["components"] == 1, r
    m = meshfile(tmp_path / "w.obj")  # welded: fewer vertices than faces, closed, near the budget (FYM-STR1)
    assert len(m.positions) < m.faces and 200 <= m.faces <= 330 and m.boundary_edges == 0, (len(m.positions), m.faces)


# ---- FYM-T16: M11 / M17 killers, quad-mode contract, non-manifold refusal -----------------------------------

def _argv_cli(tmp_path, monkeypatch):
    f = _fake_cli(
        tmp_path / "argv/fymesher",
        f'{sys.executable} -c \'import json,sys;print(json.dumps({{"argv":" ".join(sys.argv[1:])}}))\' "$@"',
    )
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])


def _grid_cube(path, n=6):
    """Cube with each face an n x n quad grid (2 tris per quad): 90 deg edges, flat interior."""
    vid, vs, fs = {}, [], []

    def v(p):
        k = tuple(round(c, 9) for c in p)
        if k not in vid:
            vid[k] = len(vs) + 1
            vs.append(k)
        return vid[k]

    for axis in range(3):
        for s in (-0.5, 0.5):
            for i in range(n):
                for j in range(n):
                    def P(a, b):
                        p = [0.0, 0.0, 0.0]
                        p[axis] = s
                        p[(axis + 1) % 3] = -0.5 + a / n
                        p[(axis + 2) % 3] = -0.5 + b / n
                        return v(p)
                    q = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                    if s < 0:
                        q = q[::-1]
                    fs.append((q[0], q[1], q[2]))
                    fs.append((q[0], q[2], q[3]))
    path.write_text("\n".join(f"v {x} {y} {z}" for x, y, z in vs) + "\n" +
                    "\n".join(f"f {a} {b} {c}" for a, b, c in fs) + "\n")


def test_remesh_forwards_feature_angle_argv(tmp_path, monkeypatch):  # M11 (fake argv-echo CLI)
    _argv_cli(tmp_path, monkeypatch)
    assert "--feature-angle=100.0" in tools.remesh("a.obj", "b.obj", target_faces=10, feature_angle=100.0)["argv"]


def test_remesh_feature_angle_changes_real_cli_features(tmp_path):  # M11 (real CLI)
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    lo = tools.remesh(str(src), str(tmp_path / "a.obj"), target_faces=400, feature_angle=35.0)
    hi = tools.remesh(str(src), str(tmp_path / "b.obj"), target_faces=400, feature_angle=100.0)
    assert "error" not in lo and "error" not in hi, (lo, hi)
    assert lo["stats"]["feature_edges_in"] > 0
    assert hi["stats"]["feature_edges_in"] < lo["stats"]["feature_edges_in"], (lo["stats"], hi["stats"])
    # FYM-STR8P (GPT STR5p 30: `feature_edges_in` is a stat of the INPUT, so a remesh that wrote the input back
    # unchanged passed both): open both written files — each is a real remesh of this box inside its bounds. At 35
    # degrees the 90-degree edges are features: all 8 cube corners stay (within 1e-6) and the crease length is the
    # cube's 12 edges. At 100 degrees they are not features: no corner survives. Measured 2026-12-27: a.obj 432 faces,
    # 8/8 corners at distance 0.0, 8 feature corners, length 12.000000000000012; b.obj 360 faces, 0/8 corners, the
    # nearest vertex 0.0751..0.1048 away.
    import numpy as np
    trimesh = pytest.importorskip("trimesh")
    mi = trimesh.load(str(src), force="mesh", process=False)
    ma = trimesh.load(str(tmp_path / "a.obj"), force="mesh", process=False)
    mb = trimesh.load(str(tmp_path / "b.obj"), force="mesh", process=False)
    eps = 0.005 * float(np.linalg.norm(mi.bounds[1] - mi.bounds[0]))
    for tag, m in (("a", ma), ("b", mb)):
        assert 0 < len(m.faces) <= 480, (tag, len(m.faces))
        assert np.all(m.bounds[0] >= mi.bounds[0] - eps) and np.all(m.bounds[1] <= mi.bounds[1] + eps), \
            (tag, m.bounds.tolist(), mi.bounds.tolist())
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
    da, db = (np.linalg.norm(m.vertices[None] - corners[:, None], axis=2).min(axis=1) for m in (ma, mb))
    assert np.all(da < 1e-6), ("35 degrees must keep all 8 cube corners", da.tolist())
    assert np.all(db > 1e-6), ("100 degrees must not treat the 90-degree corners as features", db.tolist())
    p = subprocess.run([tools._bin(), "features", str(tmp_path / "a.obj"), "--angle", "35"], capture_output=True,
                       text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr
    crease = json.loads(p.stdout)
    assert crease["corners"] == 8 and abs(crease["feature_length"] - 12.0) < 1e-4, crease
    # equal face counts with unequal vertex arrays cannot be compared element-wise: fail with the shapes, not ValueError
    assert len(ma.faces) != len(mb.faces) or (
        ma.vertices.shape == mb.vertices.shape
        and float(np.abs(np.sort(ma.vertices, axis=0) - np.sort(mb.vertices, axis=0)).max()) > 1e-4), \
        ("the feature angle did not change the written geometry", ma.vertices.shape, mb.vertices.shape)


def test_cli_path_fallback(tmp_path, monkeypatch):  # M17 (only a fake `fymesher` on PATH)
    d = tmp_path / "pathbin"
    _fake_cli(d / "fymesher", "echo '{\"who\":\"path\"}'")
    monkeypatch.setattr(tools, "REPO", tmp_path / "norepo")
    monkeypatch.delenv("FYMESHER_BIN", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setenv("PATH", str(d))
    assert tools.info("x")["who"] == "path"


def test_quad_mode_omits_ignored_flags_but_tri_keeps_them(tmp_path, monkeypatch):
    _argv_cli(tmp_path, monkeypatch)
    for mode in ("quad", "quad-dominant"):
        a = tools.remesh("a.obj", "qout", target_faces=10, mode=mode)["argv"]
        assert "--feature-angle" not in a and "--weld" not in a, a
        assert f"--mode={mode}" in a and "--target-faces=10" in a and "-o qout" in a, a
    t = tools.remesh("a.obj", "b.obj", target_faces=10)["argv"]
    assert t == "remesh a.obj -o b.obj --feature-angle=35.0 --mode=tri --weld=0.0 --target-faces=10", t


@pytest.mark.parametrize("mode", ["quad", "quad-dominant"])
def test_quad_mode_file_output_is_a_structured_error(tmp_path, mode):
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    r = _call("remesh", {"input_path": str(src), "output_path": str(tmp_path / "x.obj"), "target_faces": 200,
                         "mode": mode})
    assert set(r) == {"error"}, r
    assert "directory" in r["error"] and "no extension" in r["error"], r
    assert "Traceback" not in r["error"]
    assert not (tmp_path / "x.obj").exists() and not (tmp_path / "x").exists()


def test_quad_mode_directory_output_end_to_end(tmp_path, meshfile):
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    out = tmp_path / "qout"
    r = tools.remesh(str(src), str(out), target_faces=200, mode="quad-dominant")
    assert "error" not in r, r  # route-a is always compiled in: a quad failure is a failure, never a skip
    # the CLI's own stdout JSON is surfaced unchanged: it names the directory and the per-LOD report
    assert Path(r["out"]) == out and r["mode"] == "quad-dominant" and r["lods"], r
    assert out.is_dir() and (out / "quad_report.json").exists()
    m = meshfile(out / "lod0_quads_v01.obj")  # the written LOD: within the 200-triangle budget, closed (FYM-STR1)
    assert m.tris <= 200 and m.quads >= 0.8 * m.faces and m.boundary_edges == 0, (m.faces, m.quads, m.tris)


def test_quad_modes_send_target_faces_not_target_edge(tmp_path, monkeypatch):
    _argv_cli(tmp_path, monkeypatch)
    for mode in ("quad", "quad-dominant"):
        a = tools.remesh("a.obj", "qout", target_faces=10, target_edge=0.5, mode=mode)["argv"]
        assert "--target-faces=10" in a and "--target-edge" not in a, a
    t = tools.remesh("a.obj", "b.obj", target_faces=10, target_edge=0.5)["argv"]
    assert "--target-edge=0.5" in t and "--target-faces" not in t, t


def _nonmanifold(path):
    """Three triangles sharing the edge 1-2 (a non-manifold edge)."""
    path.write_text("v 0 0 0\nv 1 0 0\nv 0.5 1 0\nv 0.5 -1 0\nv 0.5 0 1\nf 1 2 3\nf 1 2 4\nf 1 2 5\n")


def test_nonmanifold_input_is_a_structured_error(tmp_path):
    # T15 refusal is tri-mode only: quad modes do not refuse non-manifold input (reported in the FYM-T16 hand-back)
    _need_bin()
    src = tmp_path / "nm.obj"
    _nonmanifold(src)
    r = _call("remesh", {"input_path": str(src), "output_path": str(tmp_path / "o.obj"), "target_faces": 50})
    assert "error" in r and "non-manifold" in r["error"], r
    assert "fymesher clean" in r["error"], r
    assert not (tmp_path / "o.obj").exists()


@pytest.mark.parametrize("mode", ["quad", "quad-dominant"])
@pytest.mark.parametrize("kw", [{}, {"target_edge": 0.5}])
def test_quad_without_target_faces_is_a_structured_error_before_the_cli(tmp_path, monkeypatch, mode, kw):
    marker = tmp_path / "cli_ran"
    f = _fake_cli(tmp_path / "spy/fymesher", f"touch {marker}; echo '{{}}'")
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    r = tools.remesh("a.obj", "qout", mode=mode, **kw)
    assert "target_faces" in r["error"] and mode in r["error"], r
    assert not marker.exists(), "CLI must not be invoked"


def test_need_bin_set_but_missing_fymesher_bin_is_a_hard_error(tmp_path, monkeypatch):
    monkeypatch.setenv("FYMESHER_BIN", str(tmp_path / "typo"))
    monkeypatch.setattr(tools, "_candidates", lambda: [])  # a fall-through would end in a skip: that is the bug
    try:
        _need_bin()
    except pytest.fail.Exception as e:
        assert "FYMESHER_BIN is set but does not exist" in str(e)
    except pytest.skip.Exception:
        raise AssertionError("set-but-missing FYMESHER_BIN fell through to a skip")
    else:
        raise AssertionError("_need_bin did not fail")
    monkeypatch.delenv("FYMESHER_BIN")
    monkeypatch.setattr(tools, "_candidates", lambda: [])
    with pytest.raises(pytest.skip.Exception):  # unset + nothing found -> skip as before
        _need_bin()


# ---- FYM-T16u: `visibility` (fymesher visibility, docs/API.md section 2) ------------------------------------------

ICO = Path(__file__).resolve().parents[2] / "examples/quickstart/icosphere.obj"
DS_GEN = Path(__file__).resolve().parents[2] / "scripts/perf/double_shell_ico.py"
DS_AREA_SHARE = 0.97 ** 2 / (1 + 0.97 ** 2)  # inner shell (scaled 0.97) is never seen: 0.4848 of the area


def _double_shell(tmp_path, sub=2):
    out = tmp_path / f"ds{sub}.obj"
    r = subprocess.run([sys.executable, "-I", str(DS_GEN), str(out), str(sub)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def test_visibility_icosphere_via_mcp(tmp_path, meshfile):
    _need_bin()
    scores, glb = tmp_path / "s.json", tmp_path / "vis.glb"
    r = _call("visibility", {"input_path": str(ICO), "scores_path": str(scores), "glb_path": str(glb)})
    assert "error" not in r, r
    hs = r["hidden_share"]
    assert r["faces"] == 1280 and r["directions"] == 64 and hs["mean_score"] == 1.0, r
    assert [h["faces"] for h in hs["hidden"]] == [0, 0, 0] and hs["components"] == 1, hs
    assert r["scores"] == str(scores) and r["glb"] == str(glb), r
    # FYM-STR8P (GPT STR5p 31: four glTF magic bytes and 1280 scores of any value passed): the convex icosphere is
    # fully visible, so every score is exactly 1.0, and the written GLB is the mesh itself (1280 triangles) carrying
    # the all-1 _VISIBILITY attribute (crates/fymesher-cli/src/main.rs: "the float attribute _VISIBILITY").
    sc = json.loads(scores.read_text())["score"]
    assert len(sc) == 1280 and min(sc) == 1.0 and max(sc) == 1.0, (len(sc), min(sc), max(sc))
    m = meshfile(glb)
    assert m.tris == 1280, m.tris
    vis = m.attribute("_VISIBILITY")
    # _VISIBILITY is a per-vertex attribute (642 on the icosphere), all exactly 1.0 when every face is seen
    assert vis is not None and vis.size > 0 and vis.min() == 1.0 and vis.max() == 1.0, \
        "the visibility GLB does not carry _VISIBILITY == 1 on every vertex"


def test_visibility_double_shell_hidden_share(tmp_path, meshfile):  # direct call: runs without the mcp SDK too
    _need_bin()
    glb = tmp_path / "ds_vis.glb"
    src = _double_shell(tmp_path)
    ds = tools.visibility(str(src), glb_path=str(glb))
    assert "error" not in ds, ds
    # FYM-STR1: the written visibility GLB carries every input face, two closed shells
    m, i = meshfile(glb), meshfile(src)
    assert m.faces == i.faces == ds["faces"] and m.boundary_edges == 0, (m.faces, i.faces)
    never = ds["hidden_share"]["hidden"][0]
    assert never["rule"] == "score == 0" and never["count_share"] == 0.5, never
    assert abs(never["area_share"] - DS_AREA_SHARE) < 1e-6, never  # ~0.485
    assert ds["hidden_share"]["components"] == 2 and ds["hidden_share"]["components_fully_hidden"] == 1, ds


def test_visibility_forwards_every_argument_argv(tmp_path, monkeypatch):
    _argv_cli(tmp_path, monkeypatch)
    assert tools.visibility("a.obj")["argv"] == "visibility a.obj --dirs=64 --weld=0.0"
    a = tools.visibility("a.obj", dirs=32, cone="-x,30", ground_z=-0.5, weld=1e-5, scores_path="s.json",
                         glb_path="v.glb")["argv"]
    assert a == "visibility a.obj --dirs=32 --weld=1e-05 --cone=-x,30 --ground-z=-0.5 --scores s.json --glb v.glb", a


def test_visibility_dirs_cone_ground_weld_reach_the_real_cli(tmp_path):
    _need_bin()
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    r = tools.visibility(str(src), dirs=32, cone="z,60", ground_z=-0.5)
    assert "error" not in r, r
    assert r["directions"] == 32 and r["params"]["views"]["kind"] == "cone", r["params"]
    assert r["params"]["ground_z"] == -0.5 and r["hidden_share"]["ground_faces"] == 2, r  # the cube's 2 bottom tris
    soup = tmp_path / "soup.obj"
    _soup(soup)
    assert tools.visibility(str(soup))["hidden_share"]["components"] == 12
    assert tools.visibility(str(soup), weld=1e-5)["hidden_share"]["components"] == 1


@pytest.mark.parametrize("kw,needle", [
    ({"dirs": 7}, "--dirs 7"),                       # the full sphere needs an even count
    ({"dirs": 5000}, "--dirs 5000"),                 # over the 4096 cap
    ({"dirs": 0}, "'0'"),                            # clap rejects it: stderr only, no JSON on stdout
    ({"cone": "q,60"}, "unknown axis"),
    ({"cone": "z,200"}, "half angle"),
    ({"ground_z": float("nan")}, "--ground-z"),
    ({"glb_path": "{tmp}/v.obj"}, "written as .glb"),
    ({"scores_path": "{ico}"}, "is the input file"),
    ({"scores_path": "{tmp}/same.glb", "glb_path": "{tmp}/same.glb"}, "name the same file"),
    ({"scores_path": "{tmp}/nodir/s.json"}, "does not exist"),
    ({"glb_path": "a\x00b"}, "glb_path: a path cannot contain a NUL byte"),
    ({"glb_path": "-h"}, "written as .glb"),
    ({"glb_path": "{tmp}/../nonexistent_t39v/esc.glb"}, "cannot contain a '..' component"),
    ({"scores_path": "a\x00b"}, "scores_path: a path cannot contain a NUL byte"),
    ({"scores_path": "{tmp}/../nonexistent_t39v/esc.json"}, "cannot contain a '..' component"),
])
def test_visibility_bad_arguments_are_structured_errors(tmp_path, kw, needle):
    _need_bin()
    kw = {k: v.format(tmp=tmp_path, ico=ICO) if isinstance(v, str) else v for k, v in kw.items()}
    r = tools.visibility(str(ICO), **kw)
    assert set(r) == {"error"} and needle in r["error"] and "Traceback" not in r["error"] and "Usage:" not in r["error"], r
    assert sorted(p.name for p in tmp_path.iterdir()) == [], "nothing may be written on an error"


# ---- FYM-T21: hostile arguments never raise, never become CLI flags (D3 P2-2) -----------------------------

PATH_ARGS = {  # tool -> (call builder with the hostile value in ONE path argument, path argument names)
    "remesh": ("input_path", "output_path", "guides_path"),
    "quad": ("input_path", "out_dir", "guides_path"),
    "info": ("input_path",),
    "score": ("reference_path", "candidate_path"),
    "validate_guides": ("guides_path",),
    "visibility": ("input_path", "scores_path", "glb_path"),
}
BASE_CALL = {
    "remesh": {"input_path": "a.obj", "output_path": "b.obj", "target_faces": 10},
    "quad": {"input_path": "a.obj", "out_dir": "qd", "budgets": [10]},
    "info": {"input_path": "a.obj"},
    "score": {"reference_path": "a.obj", "candidate_path": "b.obj"},
    "validate_guides": {"guides_path": "g.json"},
    "visibility": {"input_path": "a.obj"},
}
HOSTILE = ["a\x00b", "\x00", "", "\udcff\udcfe", "\ud800", "x" * 10000, "-h", "--help", "-o", "-r1.obj"]


def _hostile_cases():
    for tool, names in PATH_ARGS.items():
        for n in names:
            for h in HOSTILE:
                yield tool, n, h


def _argv(tool, name, value):
    kw = dict(BASE_CALL[tool])
    kw[name] = value
    return kw


@pytest.mark.parametrize("tool,name,value", list(_hostile_cases()))
def test_hostile_path_direct_call_returns_error_object_never_raises(tool, name, value):
    _need_bin()
    r = getattr(tools, tool)(**_argv(tool, name, value))
    assert isinstance(r, dict) and isinstance(r.get("error"), str) and r["error"], r
    assert "Usage:" not in r["error"], r  # a path never reaches clap as a flag (no CLI help text)


# FYM-STR1: was 104 cases, each identical to a direct-call case above (AOA1 3a); one per CLI tool goes through the
# server's call_tool dispatch (in-process; the real stdio transport is _stdio_session / test_real_stdio_*)
@pytest.mark.parametrize("tool,name,value", [(t, names[0], "-h") for t, names in PATH_ARGS.items()])
def test_hostile_path_via_server_call_tool_returns_error_object(tool, name, value):
    _need_bin()
    r = _call(tool, _argv(tool, name, value))
    assert isinstance(r.get("error"), str) and "Usage:" not in r["error"], r


def test_surrogate_path_over_stdio(tmp_path):
    # JSON-RPC carries the lone surrogate as \udcff; whichever layer rejects it, the client gets a result, not a hang.
    # FYM-STR8P (GPT STR5p 29: `except Exception: assert no Traceback; return` accepted ANY crash, and the call was
    # in-process, never stdio): the direct call must return a structured error or raise an exception that names the
    # encoding problem, and a REAL stdio session must survive the surrogate call and answer the next valid one.
    _need_bin()
    _need_sdk()
    from fymesher_mcp.server import build_server

    try:
        res = asyncio.run(build_server().call_tool("info", {"input_path": "\udcff"}))
    except Exception as e:  # transport-level rejection is acceptable — when it NAMES the encoding problem
        msg = str(e).lower()
        assert any(w in msg for w in ("surrogate", "encode", "unicode", "utf")), \
            f"the surrogate crashed the tool call with an unnamed error ({type(e).__name__}: {e})"
        res = None
    if res is not None:
        assert json.loads(res.content[0].text)["error"]
    # the real stdio transport (what an agent hits): the surrogate may go unanswered (the SDK drops it), but the
    # server must still answer the next valid call, id 11, in whatever order the answers arrive (30 s of grace)
    out, err = _stdio_session([("info", {"input_path": "\udcff"}), ("info", {"input_path": str(ICO)})], tmp_path,
                              wait_for=11, timeout_s=30)
    assert "Traceback" not in err, err
    assert 11 in out, "the server never answered the valid info call after the surrogate (a hang or a crash)"
    ok = _text(out[11])
    assert "error" not in ok and ok["quality"]["faces"] == 1280, ok
    if 10 in out:  # the surrogate was answered: a structured error or an isError result, never a traceback
        assert "Traceback" not in json.dumps(out[10]), out[10]
        if "error" in out[10]:  # a JSON-RPC error object has no "result"
            assert out[10]["error"].get("message"), out[10]
        else:
            assert out[10]["result"].get("isError") or _text(out[10]).get("error"), out[10]


def test_leading_dash_path_is_prefixed_not_a_flag(tmp_path, monkeypatch):
    _argv_cli(tmp_path, monkeypatch)
    t = tools.remesh("-i.obj", "-r1.obj", target_faces=10, guides_path="-g.json")["argv"]
    assert t.startswith("remesh ./-i.obj -o ./-r1.obj ") and "--guides ./-g.json" in t, t
    q = tools.quad("-i.obj", "-qd", [50], guides_path="-g.json")["argv"]
    assert q.startswith("quad ./-i.obj --out ./-qd ") and "--guides ./-g.json" in q, q
    assert tools.info("-h")["argv"] == "info ./-h --weld=0.0"
    assert tools.score("-a", "-b")["argv"] == "score ./-a ./-b --weld=0.0"
    assert tools.validate_guides("-h")["argv"] == "validate-guides ./-h"
    v = tools.visibility("-v", scores_path="-s.json", glb_path="-g.glb")["argv"]
    assert "visibility ./-v " in v and "--scores ./-s.json" in v and "--glb ./-g.glb" in v, v


def test_leading_dash_file_is_really_read(tmp_path, monkeypatch, meshfile):
    _need_bin()
    monkeypatch.chdir(tmp_path)
    Path("-cube.obj").write_text(CUBE)
    assert tools.info("-cube.obj")["topology"]["euler"] == 2
    r = tools.remesh("-cube.obj", "-out.obj", target_faces=100)
    assert "error" not in r and Path("-out.obj").exists(), r
    m = meshfile(tmp_path / "-out.obj")  # the cube was really read and remeshed: closed, near 100 faces (FYM-STR1)
    assert 60 <= m.faces <= 110 and m.faces != 12 and m.boundary_edges == 0, m.faces


@pytest.mark.parametrize("tool,kw,name", [
    ("visibility", {"input_path": str(ICO), "scores_path": 0}, "scores_path"),
    ("visibility", {"input_path": str(ICO), "glb_path": []}, "glb_path"),
    ("remesh", {"input_path": str(ICO), "output_path": "o.obj", "target_faces": 10, "guides_path": False}, "guides_path"),
    ("quad", {"input_path": str(ICO), "out_dir": "qd", "budgets": [10], "guides_path": False}, "guides_path")])
def test_falsy_non_string_optional_path_is_an_error(tool, kw, name, tmp_path, monkeypatch):
    # real input file: a falsy non-string (0, [], False) must not be taken for "not given" (`if x:` vs `is not None`)
    monkeypatch.chdir(tmp_path)
    r = getattr(tools, tool)(**kw)
    assert r["error"].startswith(f"invalid argument: {name}: expected a path string"), r


@pytest.mark.parametrize("bad", [5, None, 1.5, ["a"], {"a": 1}, b"x"])
def test_wrong_typed_path_is_an_error_object(bad):
    for tool, names in PATH_ARGS.items():
        for n in names:
            r = getattr(tools, tool)(**_argv(tool, n, bad))
            if bad is None and n in BASE_CALL[tool]:
                # a required path: refused by the tool layer before the CLI (FYM-STR1: pin the message)
                assert r["error"] == f"invalid argument: {n}: expected a path string, got NoneType", (tool, n, r)
            elif bad is None:
                # None is a valid "not given" for an optional path: the call reaches the real CLI, which reports the
                # missing input (a.obj / g.json do not exist); pinned so a broken CLI cannot pass (FYM-STR1)
                _need_bin()
                assert "not found" in r["error"], (tool, n, r)
            else:
                assert r["error"].startswith(f"invalid argument: {n}:"), (tool, n, r)


@pytest.mark.parametrize("kw", [{"weld": "abc"}, {"weld": float("nan")}, {"weld": 1e400}, {"weld": None}, {"weld": [1]}])
def test_numeric_args_direct_never_raise(kw):
    _need_bin()
    r = tools.info("a.obj", **kw)
    # the real CLI's value refusal for --weld (FYM-STR1: not just any error object)
    assert isinstance(r.get("error"), str) and r["error"].startswith("fymesher: --weld ") and "(see --help)" in r["error"], r


@pytest.mark.parametrize("kw", [{"dirs": 7}, {"dirs": -2}, {"dirs": 10**12}, {"cone": "z,abc"}, {"cone": "--help"},
                                {"cone": "a\x00"}, {"cone": 5}, {"ground_z": float("nan")}, {"weld": -1},
                                {"dirs": "x"}])
def test_visibility_other_args_never_raise(kw):
    _need_bin()
    r = tools.visibility("a.obj", **kw)
    assert isinstance(r.get("error"), str) and "Usage:" not in r["error"], r


@pytest.mark.parametrize("kw,needle", [  # needle = the start of the exact refusal (tool layer or the real CLI)
    ({"mode": "hex"}, "mode hex: tri | quad | quad-dominant"), ({"mode": "--help"}, "mode --help: "),
    ({"mode": "a\x00"}, "invalid argument for the fymesher CLI: embedded null byte"),
    ({"target_faces": -5}, "fymesher: invalid value '-5' for '--target-faces"),
    ({"target_faces": 10**30}, "fymesher: invalid value '1000000000000000000000000000000' for '--target-faces"),
    ({"target_faces": "x"}, "fymesher: invalid value 'x' for '--target-faces"),
    ({"target_edge": 0}, "fymesher: invalid value '0' for '--target-edge"),
    ({"target_edge": float("nan")}, "fymesher: invalid value 'nan' for '--target-edge"),
    ({"feature_angle": float("inf")}, "fymesher: --feature-angle must be a finite number"),
    ({"weld": "q"}, "fymesher: --weld expects a number, got 'q'")])
def test_remesh_other_args_never_raise(kw, needle):
    _need_bin()
    base = {"input_path": "a.obj", "output_path": "b.obj", "target_faces": 10}
    r = tools.remesh(**{**base, **kw})
    assert isinstance(r.get("error"), str) and "Usage:" not in r["error"], r
    assert r["error"].startswith(needle), r  # FYM-STR1: pin the refusal, so a crashing CLI cannot pass


def test_directory_as_path_is_an_error_object(tmp_path):
    _need_bin()
    d = str(tmp_path)
    for r in (tools.info(d), tools.validate_guides(d), tools.score(d, d), tools.visibility(d),
              tools.remesh(d, str(tmp_path / "o.obj"), target_faces=10), tools.quad(d, str(tmp_path / "qd"), [10])):
        # the real CLI's refusal, not just any error object (FYM-STR1: a crashing CLI also returns an error)
        assert isinstance(r.get("error"), str) and "is a directory, expected a file" in r["error"], r


def test_non_utf8_cli_output_is_not_a_raise(tmp_path, monkeypatch):
    f = _fake_cli(tmp_path / "f", "printf '\\377\\376 bad' >&2; exit 2")
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    r = tools.info("x")
    assert "bad" in r["error"] and "codec" not in r["error"], r  # stderr decoded with errors="replace" (M6)


def test_decorated_tools_keep_their_signature_and_name():
    import inspect

    assert tools.info.__name__ == "info" and list(inspect.signature(tools.info).parameters) == ["input_path", "weld"]


# ---- FYM-T21r: NUL never reaches the CLI, `_run` ValueError path, leading-dash values, real stdio ----------

NUL_CALLS = {  # one path argument per tool, each with a NUL; the call is otherwise made of real files
    "remesh": ("output_path", {"input_path": str(ICO), "output_path": "o.obj", "target_faces": 10}),
    "quad_out": ("out_dir", {"input_path": str(ICO), "out_dir": "qd", "budgets": [100]}),
    "quad_guides": ("guides_path", {"input_path": str(ICO), "out_dir": "qd", "budgets": [100], "guides_path": "g.json"}),
    "info": ("input_path", {"input_path": str(ICO)}),
    "score": ("candidate_path", {"reference_path": str(ICO), "candidate_path": str(ICO)}),
    "validate_guides": ("guides_path", {"guides_path": str(ICO)}),
    "visibility": ("glb_path", {"input_path": str(ICO), "glb_path": "v.glb"}),
}


@pytest.mark.parametrize("case", sorted(NUL_CALLS))
def test_nul_path_is_refused_with_the_exact_message_and_the_cli_is_not_called(case, tmp_path, monkeypatch):  # M1
    marker = tmp_path / "called"
    f = _fake_cli(tmp_path / "fake/fymesher", f'echo x > "{marker}"; echo "{{}}"')
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    tool = "quad" if case.startswith("quad_") else case
    name, kw = NUL_CALLS[case]
    kw = {**kw, name: "a\x00b"}
    assert getattr(tools, tool)(**kw) == {"error": f"invalid argument: {name}: a path cannot contain a NUL byte"}
    assert not marker.exists(), "the CLI was called with a NUL path"
    # control: the same fake CLI IS called for a clean call, so the marker proves something
    getattr(tools, tool)(**NUL_CALLS[case][1])
    assert marker.exists()


DOTDOT_CALLS = {
    "remesh": ("output_path", {"input_path": str(ICO), "output_path": "o.obj"}),
    "quad": ("out_dir", {"input_path": str(ICO), "out_dir": "qd", "budgets": [100]}),
    "visibility_scores": ("scores_path", {"input_path": str(ICO), "scores_path": "s.json"}),
    "visibility_glb": ("glb_path", {"input_path": str(ICO), "glb_path": "v.glb"}),
}


@pytest.mark.parametrize("case", sorted(DOTDOT_CALLS))
@pytest.mark.parametrize("bad", ["qd/..", "..", "a/../b", "../x.obj", "a\\..\\b"])
def test_output_path_with_a_dotdot_component_is_refused_before_the_cli(case, bad, tmp_path, monkeypatch):  # FYM-T38 P3-9
    marker = tmp_path / "called"
    f = _fake_cli(tmp_path / "fake/fymesher", f'echo x > "{marker}"; echo "{{}}"')
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    tool = case.split("_")[0]
    name, kw = DOTDOT_CALLS[case]
    r = getattr(tools, tool)(**{**kw, name: bad})
    assert r == {"error": f"invalid argument: {name}: an output path cannot contain a '..' component"}, r
    assert not marker.exists(), "the CLI was called with a '..' output path"
    # control: the same tool with a clean path, and with names that merely contain dots, reaches the CLI
    for ok in ("out", "a..b", "..x", "x..", "./o.obj"):
        marker.unlink(missing_ok=True)
        getattr(tools, tool)(**{**kw, name: ok})
        assert marker.exists(), ok


@pytest.mark.parametrize("bad", ["a\x00", "\ud800"])
def test_run_value_error_path_is_a_structured_error(bad, tmp_path, monkeypatch):  # M3
    f = _fake_cli(tmp_path / "fake/fymesher", 'echo "{}"')
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    assert tools._run(["info", bad])["error"].startswith("invalid argument for the fymesher CLI")


# MUST 3 audit: every value argument is sent as --flag=value. tool.arg -> form
#   remesh: feature_angle, mode, weld, target_faces, target_edge -> --flag=value; guides_path -> `--guides PATH` (./-prefixed), output_path -> `-o PATH` (./-prefixed)
#   info/score: weld -> --weld=V      visibility: dirs, cone, ground_z, weld -> --flag=V; scores_path/glb_path -> `--flag PATH` (./-prefixed)
def test_negative_and_dash_values_are_sent_in_the_equals_form(tmp_path, monkeypatch):
    _argv_cli(tmp_path, monkeypatch)
    a = tools.visibility("a.obj", cone="-x,30", ground_z=-0.5, weld=-1.0)["argv"]
    assert "--cone=-x,30" in a and "--ground-z=-0.5" in a and "--weld=-1.0" in a, a
    r = tools.remesh("a.obj", "b.obj", target_faces=10, feature_angle=-5.0, weld=-1.0, mode="-x")["argv"]
    assert "--feature-angle=-5.0" in r and "--weld=-1.0" in r and "--mode=-x" in r, r
    assert "--target-edge=-0.5" in tools.remesh("a.obj", "b.obj", target_edge=-0.5)["argv"]
    assert "--weld=-2.0" in tools.info("a.obj", weld=-2.0)["argv"]
    assert "--weld=-2.0" in tools.score("a.obj", "b.obj", weld=-2.0)["argv"]


@pytest.mark.parametrize("cone", ["-x,30", "-0.1,0,1,45"])
def test_cone_with_leading_dash_works_and_equals_the_cli(cone):
    _need_bin()
    r = tools.visibility(str(ICO), cone=cone)
    assert "error" not in r, r
    cli = subprocess.run([tools._bin(), "visibility", str(ICO), f"--cone={cone}"], capture_output=True, text=True)
    assert cli.returncode == 0, cli.stderr
    volatile = ('seconds', 'peak_rss_mb')
    assert {k: v for k, v in r.items() if k not in volatile} == {k: v for k, v in json.loads(cli.stdout).items() if k not in volatile}


def test_negative_numbers_do_not_become_flags_for_the_real_cli(tmp_path, monkeypatch):
    _need_bin()
    seen: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy(cmd, *a, **kw):
        seen.append(list(cmd))
        return real_popen(cmd, *a, **kw)

    monkeypatch.setattr(tools.subprocess, "Popen", spy)
    for r in (tools.visibility(str(ICO), ground_z=-0.5), tools.info(str(ICO), weld=-1.0), tools.visibility(str(ICO), weld=-1.0)):
        assert "Usage:" not in r.get("error", ""), r  # a negative value is read as a value (the CLI may still refuse it)
    assert "error" not in tools.visibility(str(ICO), ground_z=-0.5)
    assert any("--ground-z=-0.5" in c for c in seen) and any("--weld=-1.0" in c for c in seen), seen
    # Every negative value reaches the real CLI as --flag=value, never split into `--flag -1.0` (GLM-R10 P3-1 / M6).
    assert all("--weld" not in c and "--ground-z" not in c for c in seen), seen


# ---- one REAL stdio session: subprocess server + raw newline-delimited JSON-RPC ---------------------------

def _stdio_session(calls, cwd, wait_for=None, timeout_s=None):
    """One real stdio session. Default (wait_for/timeout_s None): block until every call is answered, as before.
    With `timeout_s`, stop reading at the deadline, or as soon as the answer with id `wait_for` is in — for calls the
    SDK may drop without answering (FYM-STR8P: a lone surrogate request is answered by nothing, so the next VALID
    call is what must be answered)."""
    _need_sdk()
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    msgs += [{"jsonrpc": "2.0", "id": 10 + i, "method": "tools/call", "params": {"name": n, "arguments": a}}
             for i, (n, a) in enumerate(calls)]
    env = {**os.environ, "PYTHONPATH": str(Path(tools.__file__).resolve().parents[1])}
    proc = subprocess.Popen([sys.executable, "-m", "fymesher_mcp.server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=cwd, env=env)
    want = len(calls) + 1
    out = {}
    try:
        for m in msgs:  # stdin stays open until every answer is in: EOF would stop the server mid-call
            proc.stdin.write(json.dumps(m) + "\n")
        proc.stdin.flush()
        if timeout_s is None:
            while len(out) < want:
                line = proc.stdout.readline()
                assert line, "server closed stdout early: " + proc.stderr.read()
                m = json.loads(line)
                if "id" in m:
                    out[m["id"]] = m
        else:
            import select
            import time

            buf, deadline = "", time.monotonic() + timeout_s
            while len(out) < want and wait_for not in out and time.monotonic() < deadline:
                if not select.select([proc.stdout], [], [], 1.0)[0]:
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break  # the server died: whatever arrived is what the client saw
                buf += chunk.decode("utf-8", "replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    if line.strip():
                        m = json.loads(line)
                        if "id" in m:
                            out[m["id"]] = m
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return out, proc.stderr.read()


def _text(msg):
    return json.loads(msg["result"]["content"][0]["text"])


def test_real_stdio_initialize_reports_version(tmp_path):
    """E5: MCP initialize must report a non-empty serverInfo.version matching Cargo.toml's workspace version."""
    import tomllib

    cargo = tomllib.loads((Path(__file__).resolve().parents[2] / "Cargo.toml").read_text(encoding="utf-8"))
    expected = cargo["workspace"]["package"]["version"]
    out, err = _stdio_session([], tmp_path)
    assert "Traceback" not in err, err
    info = out[1]["result"]["serverInfo"]
    assert info["name"] == "fymesher", info
    assert info["version"] and info["version"] == expected, info


def test_real_stdio_nul_dash_and_valid_info(tmp_path):
    _need_bin()
    out, err = _stdio_session([("info", {"input_path": "a\u0000b"}), ("info", {"input_path": "-h"}),
                               ("info", {"input_path": str(ICO)})], tmp_path)
    assert "Traceback" not in err, err
    assert _text(out[10]) == {"error": "invalid argument: input_path: a path cannot contain a NUL byte"}
    e = _text(out[11])["error"]
    assert "'./-h' not found" in e and "Usage:" not in e, e
    ok = _text(out[12])
    assert "error" not in ok and ok["quality"]["faces"] == 1280, ok


def test_real_stdio_malformed_requests_keep_server_alive(tmp_path):
    _need_bin()
    out, err = _stdio_session([
        ("no_such_tool", {}),
        ("info", {"input_path": str(ICO), "weld": "not-a-float"}),
        ("quad", {"input_path": str(ICO), "out_dir": str(tmp_path / "qd")}),  # missing required `budgets`
        ("info", {"input_path": str(ICO)}),
    ], tmp_path)
    assert "Traceback" not in err, err
    for rid in (10, 11, 12):
        res = out[rid]["result"]
        assert res.get("isError") is True, res
        assert "Traceback" not in res["content"][0]["text"], res
    ok = _text(out[13])
    assert "error" not in ok and ok["quality"]["faces"] == 1280, ok


# ---- FYM-G11: the `quad` tool (fymesher quad: mode quad|quad-dominant, integer_solver greedy|flow) ------------

def test_quad_argv_defaults_and_every_argument(tmp_path, monkeypatch):
    f = _fake_cli(tmp_path / "argvj/fymesher",
                  """python3 -c 'import json,sys;print(json.dumps({"argv":" ".join(sys.argv[1:])}))' "$@" """)
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    a = tools.quad("a.obj", "qd", [300, 100])["argv"]
    assert a == 'quad a.obj --out qd --budgets=300,100 --mode=quad-dominant --params={"integer_solver": "greedy"}', a
    b = tools.quad("-a.obj", "qd", [50], mode="quad", integer_solver="flow", guides_path="g.json")["argv"]
    assert b == 'quad ./-a.obj --out qd --budgets=50 --mode=quad --params={"integer_solver": "flow"} --guides g.json', b


@pytest.mark.parametrize("kw, needle", [
    ({"mode": "tri"}, "quad | quad-dominant"),
    ({"mode": "Quad"}, "quad | quad-dominant"),
    ({"integer_solver": "qem"}, "greedy | flow"),
    ({"integer_solver": ""}, "greedy | flow"),
    ({"budgets": []}, "budgets"),
    ({"budgets": [0]}, "budgets"),
    ({"budgets": [-5]}, "budgets"),
    ({"budgets": [True]}, "budgets"),
    ({"budgets": [1.5]}, "budgets"),
    ({"budgets": "100"}, "budgets"),
    ({"budgets": None}, "budgets"),
])
def test_quad_rejections_are_structured_and_never_reach_the_cli(tmp_path, monkeypatch, kw, needle):
    marker = tmp_path / "cli_ran"
    f = _fake_cli(tmp_path / "spy/fymesher", f"touch {marker}; echo '{{}}'")
    monkeypatch.setattr(tools, "_candidates", lambda: [str(f)])
    args = {"input_path": "a.obj", "out_dir": "qd", "budgets": [100], **kw}
    r = tools.quad(**args)
    assert set(r) == {"error"} and needle in r["error"], r
    assert not marker.exists(), "CLI must not be invoked"


@pytest.mark.parametrize("name", ["input_path", "out_dir", "guides_path"])
@pytest.mark.parametrize("bad", ["a\x00b", 5, None])
def test_quad_hostile_paths_are_errors(name, bad):
    if bad is None and name == "guides_path":
        bad = 7  # None is the legal "no guides" value of the optional guides_path
    args = {"input_path": "a.obj", "out_dir": "qd", "budgets": [10], "guides_path": "g.json", name: bad}
    r = tools.quad(**args)
    assert set(r) == {"error"} and r["error"].startswith(f"invalid argument: {name}:"), r


@pytest.mark.parametrize("mode", ["quad", "quad-dominant"])
@pytest.mark.parametrize("solver", ["greedy", "flow"])
def test_quad_each_mode_and_solver_on_a_generated_mesh(tmp_path, mode, solver, meshfile):
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    out = tmp_path / "qd"
    r = _call("quad", {"input_path": str(src), "out_dir": str(out), "budgets": [200], "mode": mode,
                       "integer_solver": solver})
    assert "error" not in r, r
    assert r["mode"] == mode and r["lods"], r
    assert (out / "quad_report.json").exists() and (out / "lod0_quads_v01.obj").exists()
    assert (out / "lod0_v01.glb").exists()
    rep = json.loads((out / "quad_report.json").read_text())
    assert rep["params"]["mode"] == mode, rep["params"]
    # greedy is the default and is omitted from the recorded params; flow is recorded
    assert rep["params"].get("integer_solver") == ("flow" if solver == "flow" else None), rep["params"]
    # the written meshes (FYM-STR1): closed cube in -> closed quads within the 200-triangle budget out
    q, g = meshfile(out / "lod0_quads_v01.obj"), meshfile(out / "lod0_v01.glb")
    assert 100 <= q.tris <= 200 and q.quads >= 0.8 * q.faces and q.boundary_edges == 0, (q.faces, q.quads, q.tris)
    assert g.tris == q.tris and g.boundary_edges == 0, (g.tris, q.tris)


def test_quad_flow_changes_the_cli_report_vs_greedy(tmp_path, meshfile):
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    g = tools.quad(str(src), str(tmp_path / "g"), [200], integer_solver="greedy")
    f = tools.quad(str(src), str(tmp_path / "f"), [200], integer_solver="flow")
    assert "error" not in g and "error" not in f, (g, f)
    rg = json.loads((tmp_path / "g/quad_report.json").read_text())
    rf = json.loads((tmp_path / "f/quad_report.json").read_text())
    assert rg["params"].get("integer_solver") is None and rf["params"]["integer_solver"] == "flow"
    # the solvers write different meshes, both closed and within the budget (FYM-STR1: not only the echoed param)
    qg, qf = meshfile(tmp_path / "g/lod0_quads_v01.obj"), meshfile(tmp_path / "f/lod0_quads_v01.obj")
    assert qg.boundary_edges == 0 and qf.boundary_edges == 0 and max(qg.tris, qf.tris) <= 200, (qg.tris, qf.tris)
    assert (qg.faces, qg.quads) != (qf.faces, qf.quads), (qg.faces, qg.quads)


def test_quad_missing_input_and_output_file_are_cli_errors(tmp_path):
    _need_bin()
    r = tools.quad(str(tmp_path / "nope.obj"), str(tmp_path / "qd"), [100])
    assert set(r) == {"error"} and "not found" in r["error"], r
    src = tmp_path / "cube.obj"
    src.write_text(CUBE)
    f = tmp_path / "afile"
    f.write_text("x")
    r = tools.quad(str(src), str(f), [100])
    assert set(r) == {"error"} and "directory" in r["error"], r
    assert f.read_text() == "x"


def test_quad_output_path_safety_never_overwrites_the_input(tmp_path):
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    before = src.read_bytes()
    # an out directory that equals the input's own path (a file) is refused; the input is untouched
    r = tools.quad(str(src), str(src), [100])
    assert set(r) == {"error"} and "writes a directory" in r["error"] and "is a file" in r["error"], r
    assert src.read_bytes() == before
    # a guides file inside the out dir that the run would overwrite is refused
    qd = tmp_path / "qd"
    qd.mkdir()
    g = qd / "lod0_seams_v01.json"
    g.write_text("{}")
    r = tools.quad(str(src), str(qd), [100], guides_path=str(g))
    assert "error" in r and g.read_text() == "{}", r
    assert "output path is the input file" in r["error"], r  # the CLI's own refusal (FYM-STR1)


def test_quad_accepts_a_valid_guides_file(tmp_path, meshfile):
    _need_bin()
    src = tmp_path / "g.obj"
    _grid_cube(src)
    ex = Path(__file__).resolve().parents[2] / "examples/guides/barrel_v01.json"
    out = tmp_path / "qdg"
    r = tools.quad(str(src), str(out), [200], guides_path=str(ex))
    assert "error" not in r, r
    assert (out / "lod0_guides_check_v01.json").exists() and (out / "lod0_seams_v01.json").exists()
    q = meshfile(out / "lod0_quads_v01.obj")  # FYM-STR1: the guided LOD itself is closed and within the budget
    assert 50 <= q.tris <= 200 and q.boundary_edges == 0, (q.faces, q.tris)
