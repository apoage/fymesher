"""FYM-FIX322: the decision rules of the add-on's safety pass (no bpy import; blender_addon/tests/test_safety_fix322.py).

What the panel must say or refuse so that work is not lost and warnings are not dropped: CLI notes, the Keep UVs /
Protect weights conflict, the UV set of the unwrap and of the bake, Live's keep-or-replace rule, the bake folder, the
over-budget line."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from . import commands, meshing

# the narrow old panels draw one label per line, so the lines break between words
CONSOLIDATE_WARNING_LINES = ("Consolidate removes enclosed parts (eyes,",
                             "bulbs and anything else inside the outer skin).")
CONSOLIDATE_WARNING = " ".join(CONSOLIDATE_WARNING_LINES)
EXPORT_GUIDES_WHY_LINES = ("Writes no file from this button; the quad",
                           "box, Preview and Remesh pass guides themselves.")
EXPORT_GUIDES_WHY = " ".join(EXPORT_GUIDES_WHY_LINES)
UV_PROTECT_NOTE = ("Keep UVs and Protect weights exclude each other (weighted decimation writes geometry only, without "
                   "UVs or materials): ticking one unticks the other.")

# ---- T3 / T8: what the CLI said ------------------------------------------------------------------------------------

_STDERR_NOTE = re.compile(r"^(?:fymesher(?: bake)?: )?(?:warning|note): (.+)$")


def cli_notes(doc, stderr: str) -> list[str]:
    """Every `notes` / `warnings` string of the report and every `note:` / `warning:` line of stderr, once each."""
    found: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("notes", "warnings") and isinstance(v, list):
                    found.extend(x for x in v if isinstance(x, str))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(doc)
    for line in (stderr or "").splitlines():
        m = _STDERR_NOTE.match(line.strip())
        if m:
            found.append(m.group(1))
    return list(dict.fromkeys(found))


def geometry_only_note(carried) -> str:
    """The result has positions and faces only: name what the source has that it lacks ('' when nothing)."""
    if not carried:
        return ""
    return f"the result is geometry only: the source's {', '.join(carried)} are not on it (the source keeps them)"


def over_budget(returncode, stderr: str) -> str:
    """'' unless the CLI exited 4; then its own `budget missed` line."""
    return commands.budget_missed_message(stderr) if returncode == commands.BUDGET_MISSED_EXIT else ""


def volume_stop(returncode, doc) -> str:
    """'' unless the CLI exited 4 because it stopped at the volume bound (the report's `stats.volume_floor`); then what
    happened, with the faces kept (`budget_check`), in the user's words."""
    if returncode != commands.BUDGET_MISSED_EXIT or not ((doc or {}).get("stats") or {}).get("volume_floor"):
        return ""
    kept = int(doc["budget_check"]["missed"][0]["reached"])
    return (f"Budget not met: the shape would have been destroyed, so {kept:,} faces were kept. "
            "Tick 'Allow volume loss' to force it.")


def result_icon(line: str) -> str:
    """The icon of a result line: a missed budget is not a success."""
    return "ERROR" if "OVER BUDGET (exit 4)" in line else "CHECKMARK"


def uv_set_note(n: int, preview: bool = False) -> str:
    """Where the unwrap wrote, and what the bake will take."""
    return (f"the new UVs are in set {n}" + (" of the full result" if preview else "")
            + ("; set 0 is unchanged" if n else "")
            + ("" if preview else f"; Bake ('From the UV step') uses set {n}"))


# ---- T1: Keep UVs vs Protect weights -------------------------------------------------------------------------------


def uv_protect_ticks(changed: str, keep_uvs: bool, protect: bool) -> tuple[bool, bool]:
    """(keep_uvs, protect) after the user ticked or unticked `changed` ('keep' or 'protect'): never both."""
    if keep_uvs and protect:
        return (True, False) if changed == "keep" else (False, True)
    return keep_uvs, protect


def uv_protect_problem(keep_uvs: bool, protect_active: bool) -> str:
    """Both ticks on (a file saved before the ticks excluded each other): refuse before anything runs."""
    if keep_uvs and protect_active:
        return "Keep UVs and Protect weights cannot both be on (the weighted path drops UVs and materials): untick one"
    return ""


# ---- T2: the UV set the unwrap writes ------------------------------------------------------------------------------


def file_uv_sets(path) -> int | None:
    """How many UV sets a mesh file holds (glTF: TEXCOORD_n; OBJ: `vt`; PLY: texture properties); None = unreadable."""
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext in (".glb", ".gltf"):
            doc = meshing._gltf_json(p)
            n = 0
            for mesh in doc.get("meshes") or []:
                for prim in mesh.get("primitives") or []:
                    for a in prim.get("attributes") or {}:
                        if a.startswith("TEXCOORD_"):
                            n = max(n, int(a[9:]) + 1)
            return n
        with open(p, "rb") as fh:
            if ext == ".obj":
                return int(any(line.startswith((b"vt ", b"vt\t")) for line in fh))
            if ext == ".ply":
                found = set()  # a vertex pair (by its first name) and / or per-corner face `texcoord` lists
                for line in fh:
                    words = line.split()
                    if words[:1] == [b"property"] and words[-1] in (b"s", b"u", b"texture_u", b"texture_s",
                                                                    b"texcoord"):
                        found.add(words[-1])
                    if words == [b"end_header"]:
                        return len(found)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None
    return None


def resolve_uv_set(choice: str, n_sets: int | None) -> int:
    """'0' / '1' as chosen (an explicit choice replaces that set); 'AUTO' = the first free one, never a used one."""
    if choice != "AUTO":
        return int(choice)
    if n_sets is None:
        raise RuntimeError("cannot tell which UV sets the input uses: choose Set 0 or Set 1 (that set is replaced)")
    if n_sets >= 2:
        raise RuntimeError("UV sets 0 and 1 are both in use: choose Set 0 or Set 1 (that set is replaced)")
    return n_sets


# ---- T4: the UV set the bake writes into ---------------------------------------------------------------------------


def bake_uv_index(choice: str, written, layer_names) -> int:
    """The low mesh's UV set to bake into. 'AUTO': the set the UV step wrote (`written`, stored on its result), else a
    `fym_uv<n>` map carried through a later box, else set 0."""
    if choice != "AUTO":
        idx = int(choice)
    elif written is not None:
        idx = int(written)
    else:
        idx = max((i for i, nm in enumerate(layer_names) if nm == f"fym_uv{i}"), default=0)
    if not 0 <= idx < len(layer_names):
        raise RuntimeError(f"the low mesh has no UV set {idx}: choose a set it has in the Bake box")
    return idx


def put_first(seq, idx: int) -> list:
    """`seq` with item `idx` moved to the front (the baker reads the first UV set only)."""
    return [seq[idx], *seq[:idx], *seq[idx + 1:]]


# ---- T5: what Live may delete --------------------------------------------------------------------------------------


def fingerprint(parts) -> str:
    """Hash of (label, str | bytes-like) pairs."""
    h = hashlib.sha256()
    for label, value in parts:
        data = value.encode("utf-8", "surrogatepass") if isinstance(value, str) else memoryview(value).tobytes()
        for chunk in (label.encode("utf-8", "surrogatepass"), data):
            h.update(len(chunk).to_bytes(8, "little"))
            h.update(chunk)
    return h.hexdigest()


def untouched(stored, current) -> bool:
    """True only when both stamps exist and agree; anything unknown counts as edited."""
    return bool(stored) and bool(current) and stored == current


def bake_material_problem(owner, obj_name: str, users: int, stored, current) -> str:
    """'' when the bake of `obj_name` may rebuild this material in place; else why it must be left alone."""
    if owner != obj_name:
        return "is not owned by this object"
    if users > 1:
        return "is also used elsewhere"
    if not untouched(stored, current):
        return "was edited since the last bake"
    return ""


# ---- T7: where the maps go -----------------------------------------------------------------------------------------


def bake_folder(bake_dir: str, out_dir: str, blend_path: str) -> str:
    """The chosen folder (Bake folder, else Output folder), else next to a saved .blend; refuses otherwise. A
    '//' path means nothing while the file is unsaved."""
    for chosen in (bake_dir, out_dir):
        if chosen and (blend_path or not chosen.startswith("//")):
            return chosen
    if blend_path:
        return "//fymesher_out"
    raise RuntimeError("choose a 'Bake folder' or save the .blend first (an unsaved file's maps would go to Blender's "
                       "temporary folder and be lost)")
