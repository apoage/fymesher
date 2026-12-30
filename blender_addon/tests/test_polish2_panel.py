"""FYM-POLISH2: static (AST) checks of the mesh_panel lifecycle fixes F1/F3/F4. mesh_panel needs bpy, so it is parsed, not imported."""
import ast
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "fymesher_blender" / "mesh_panel.py"
TREE = ast.parse(SRC.read_text(encoding="utf-8"))


def _func(name):
    return next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_timer_catches_exception_and_keeps_polling():
    t = ast.walk(_func("_timer"))
    tries = [n for n in t if isinstance(n, ast.Try)]
    assert tries, "_timer must use try"
    tr = tries[0]
    names = [ast.unparse(h.type) for h in tr.handlers]
    assert names == ["Exception"]  # never bare / BaseException: KeyboardInterrupt propagates
    assert tr.finalbody and "_redraw" in ast.unparse(tr.finalbody[0])


def test_timer_stays_registered_after_a_tick_raises(capsys):
    """_timer run with stubs: a float return keeps the Blender timer, None stops it."""
    redrawn = []

    def tick():
        raise RuntimeError("injected tick failure")

    ns = {"SCHED": SimpleNamespace(tick=tick), "live": SimpleNamespace(TICK_S=0.25),
          "_redraw": lambda: redrawn.append(1)}
    exec(compile(ast.Module(body=[_func("_timer")], type_ignores=[]), str(SRC), "exec"), ns)
    assert ns["_timer"]() == 0.25 and redrawn == [1]
    assert "injected tick failure" in capsys.readouterr().err


def test_unregister_resets_running_before_unregister_class():
    src = ast.unparse(_func("unregister"))
    assert "FYM_OT_watch_jobs._running = False" in src
    assert src.index("_running = False") < src.index("unregister_class")


def test_unregister_tolerates_missing_props():
    src = ast.unparse(_func("unregister"))
    assert "delattr" in src and "AttributeError" in src
    assert "del bpy.types.Scene.fymesher_wire" not in src
    assert "del bpy.types.Object.fymesher_mesh" not in src
