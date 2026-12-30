#!/usr/bin/env python3
"""The algorithm catalogue: docs/CATALOGUE.json (source of truth) and docs/CATALOGUE.md (generated from it).

    python3 scripts/docs/catalogue.py --check     validate the JSON and confirm docs/CATALOGUE.md is current (exit 1 if not)
    python3 scripts/docs/catalogue.py --render    validate, then write docs/CATALOGUE.md
    python3 scripts/docs/catalogue.py --stats     print counts per status, family and verification level
    python3 scripts/docs/catalogue.py --format    rewrite the JSON in its canonical layout (one row per line)

Schema (one object per row, keys in this order): see FIELDS. Rules checked by --check:
- every field present, no extra field, keys in FIELDS order;
- `family`, `input_connectivity`, `verified`, `status` take their enum values; `id` is a family prefix + number and
  matches the family; ids unique; rows sorted by id (prefix, then number);
- `paper_url`, `code_url`, `bench`: null, an http(s) URL, or a repo-relative path that exists (optional #anchor);
  free-text references (a venue, "not checked", ...) go into `notes` as "paper: ..." / "code: ...";
- `implemented` rows name a `module` or cite a file:line in `notes`;
- a cite with a directory part (`crates/.../x.rs:12`) in `notes` / `repo_overlap` / `expected_gain` / `inputs_outputs`
  names an existing file and a line inside it; repo paths in link fields carry no `#fragment`;
- the file is in canonical layout (what --format writes), so diffs stay one line per changed row.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
DEFAULT_JSON = REPO / "docs" / "CATALOGUE.json"
DEFAULT_MD = REPO / "docs" / "CATALOGUE.md"

FIELDS = (
    "id", "family", "name", "year", "paper_url", "code_url", "licence", "inputs_outputs", "problem_class",
    "repo_overlap", "cost", "dependencies", "input_connectivity", "expected_gain", "isolation_test", "verified",
    "status", "module", "lane", "bench", "notes",
)
# Non-empty strings.
TEXT_FIELDS = (
    "id", "family", "name", "licence", "inputs_outputs", "problem_class", "repo_overlap", "cost", "dependencies",
    "input_connectivity", "expected_gain", "isolation_test", "verified", "status",
)
NULLABLE_TEXT = ("module", "lane")
LINK_FIELDS = ("paper_url", "code_url", "bench")

# Family -> (id prefix, section title), in render order.
FAMILIES = {
    "hidden": ("H", "Hidden geometry, shells and solids"),
    "repair": ("RP", "Repair"),
    "simplify": ("S", "Simplification and LOD"),
    "voxel": ("V", "Voxel / isosurface fallback"),
    "features": ("F", "Features and curves"),
    "structure": ("P", "Structure: segmentation, primitives, programs"),
    "relations": ("RG", "Relation regularisation"),
    "template": ("T", "Templates"),
    "stitch": ("J", "Stitching"),
    "quad": ("Q", "Quads and fields"),
    "learned-gen": ("G", "Learned generators (bench arms)"),
    "uv-bake": ("U", "UV and bake"),
    "eval": ("U", "Evaluation"),
}
STATUSES = ("implemented", "planned", "candidate", "rejected")
CONNECTIVITY = ("surface-only", "neighbourhood", "preserving")
VERIFIED = ("VERIFIED", "VERIFIED-REPO", "SNIPPET", "FROM MEMORY")
COST_RE = re.compile(r"^(S|M|L|XL|have|ref|bench arm)\b")
ID_RE = re.compile(r"^([A-Z]{1,2})(\d{1,2})$")
PATH_RE = re.compile(r"^[A-Za-z0-9_.][A-Za-z0-9_./-]*(#[A-Za-z0-9_.-]+)?$")
CITE_RE = re.compile(r"[A-Za-z0-9_./-]+\.(?:rs|py|md|toml|yml):\d+")


def id_key(row_id: str) -> tuple[str, int]:
    m = ID_RE.match(row_id)
    return (m.group(1), int(m.group(2))) if m else (row_id, -1)


def dump(data: dict) -> str:
    """Canonical layout: meta pretty-printed, one row per line, rows and keys in the order given."""
    meta = json.dumps(data.get("meta"), indent=2, ensure_ascii=False).replace("\n", "\n  ")
    rows = [json.dumps(r, ensure_ascii=False) for r in data.get("rows", [])]
    body = ",\n    ".join(rows)
    return '{\n  "meta": ' + meta + ',\n  "rows": [\n    ' + body + "\n  ]\n}\n"


def check_link(value, root: Path) -> str | None:
    """None when fine, else the reason."""
    if value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip() or any(c.isspace() for c in value):
        return "must be null, an http(s) URL or a repo path (no spaces)"
    if value.startswith(("http://", "https://")):
        u = urlsplit(value)
        if not u.netloc or "." not in u.netloc or any(c in value for c in '<>"'):
            return "not a valid http(s) URL"
        return None
    if "://" in value:
        return "only http(s) URLs are allowed"
    if not PATH_RE.match(value) or ".." in value.split("#")[0].split("/"):
        return "not a valid repo-relative path"
    if "#" in value:
        return "a repo path cannot carry a #fragment (nothing checks it); name the section in 'notes'"
    if not (root / value.split("#")[0]).exists():
        return f"repo path does not exist: {value.split('#')[0]}"
    return None


# A cite that starts at a top-level repo directory (`crates/x/src/y.rs:12`): the file must exist and the line must be
# inside it. A short form (`y.rs:12`, `quad/mod.rs:894`, after a full cite in the same text) is not resolved.
FULL_CITE_RE = re.compile(r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:rs|py|md|toml|yml)):(\d+)")


def check_cites(text, root: Path) -> list[str]:
    errs = []
    if not isinstance(text, str):
        return errs
    for m in FULL_CITE_RE.finditer(text):
        rel, line = m.group(1), int(m.group(2))
        if not (root / rel.split("/")[0]).is_dir():
            continue  # short form relative to an earlier cite (`quad/mod.rs:894`)
        p = root / rel
        if ".." in rel.split("/") or not p.is_file():
            errs.append(f"cites a file that does not exist: {rel}")
            continue
        n = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        if not 1 <= line <= n:
            errs.append(f"cites line {line} of {rel}, which has {n} lines")
    return errs


def validate(data, text: str | None, root: Path) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict) or set(data) != {"meta", "rows"}:
        return ["top level must be an object with exactly the keys 'meta' and 'rows'"]
    if not isinstance(data["meta"], dict):
        errs.append("'meta' must be an object")
    rows = data["rows"]
    if not isinstance(rows, list) or not rows:
        return errs + ["'rows' must be a non-empty list"]
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            errs.append(f"row {i}: not an object")
            continue
        rid = r.get("id") if isinstance(r.get("id"), str) else f"#{i}"
        where = f"row {i} ({rid})"
        missing = [f for f in FIELDS if f not in r]
        extra = [k for k in r if k not in FIELDS]
        if missing:
            errs.append(f"{where}: missing field(s) {', '.join(missing)}")
        if extra:
            errs.append(f"{where}: unknown field(s) {', '.join(extra)}")
        if not missing and not extra and tuple(r) != FIELDS:
            errs.append(f"{where}: keys not in schema order")
        for f in TEXT_FIELDS:
            if f in r and (not isinstance(r[f], str) or not r[f].strip()):
                errs.append(f"{where}: '{f}' must be a non-empty string")
        for f in NULLABLE_TEXT:
            if f in r and r[f] is not None and (not isinstance(r[f], str) or not r[f].strip()):
                errs.append(f"{where}: '{f}' must be null or a non-empty string")
        if "notes" in r and not isinstance(r["notes"], str):
            errs.append(f"{where}: 'notes' must be a string")
        y = r.get("year")
        if "year" in r and (not isinstance(y, int) or isinstance(y, bool) or not 1900 <= y <= 2100):
            errs.append(f"{where}: 'year' must be an integer in 1900..2100")
        for f, allowed in (("family", tuple(FAMILIES)), ("input_connectivity", CONNECTIVITY), ("verified", VERIFIED),
                           ("status", STATUSES)):
            if isinstance(r.get(f), str) and r[f] not in allowed:
                errs.append(f"{where}: '{f}' = {r[f]!r} not in {list(allowed)}")
        if isinstance(r.get("cost"), str) and not COST_RE.match(r["cost"]):
            errs.append(f"{where}: 'cost' must start with S, M, L, XL, have, ref or 'bench arm'")
        if isinstance(r.get("id"), str):
            m = ID_RE.match(r["id"])
            if not m:
                errs.append(f"{where}: 'id' must be a family prefix + number (e.g. S01)")
            elif r.get("family") in FAMILIES and FAMILIES[r["family"]][0] != m.group(1):
                errs.append(f"{where}: id prefix {m.group(1)!r} does not match family {r['family']!r}")
            if r["id"] in seen:
                errs.append(f"{where}: duplicate id (also row {seen[r['id']]})")
            seen.setdefault(r["id"], i)
        for f in LINK_FIELDS:
            if f in r:
                why = check_link(r[f], root)
                if why:
                    errs.append(f"{where}: '{f}' {why}")
        for f in ("notes", "repo_overlap", "expected_gain", "inputs_outputs"):
            for why in check_cites(r.get(f), root):
                errs.append(f"{where}: '{f}' {why}")
        if r.get("status") == "implemented" and not r.get("module") and not CITE_RE.search(r.get("notes") or ""):
            errs.append(f"{where}: 'implemented' needs a 'module' or a file:line cite in 'notes'")
    ids = [r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]
    if ids != sorted(ids, key=id_key):
        errs.append("rows are not sorted by id (prefix, then number)")
    if text is not None and not errs and text != dump(data):
        errs.append("file is not in canonical layout (one row per line); run --format")
    return errs


def md_cell(s) -> str:
    return "" if s is None else str(s).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def md_link(label: str, target: str | None) -> str | None:
    if target is None:
        return None
    href = target if target.startswith(("http://", "https://")) else "../" + target
    return f"[{label}]({href})"


def render(data: dict, json_name: str = "CATALOGUE.json") -> str:
    rows = data["rows"]
    out = [
        "# Algorithm catalogue",
        "",
        "<!-- GENERATED FILE - do not edit. Source: docs/CATALOGUE.json. Regenerate: python3 scripts/docs/catalogue.py"
        " --render; verify: --check. -->",
        "",
        f"Generated from [`{json_name}`]({json_name}) by `python3 scripts/docs/catalogue.py --render` (do not edit by "
        "hand; `--check` fails when this file is stale). Every algorithm, paper and tool considered for fymesher, one "
        "row each, with its status in this repo. Origin: research survey, 2026-12-06 "
        "([`research/SURVEY_2026-12.md`](research/SURVEY_2026-12.md)); the survey's verification level is kept in "
        "column *ver*.",
        "",
        "Status: **implemented** = the repo implements the algorithm (module or file:line in the notes); **planned** = "
        "in the survey's ranked first modules (rank in the notes); **candidate** = not started (\"partial: ...\" when "
        "the repo has a part of it); **rejected** = decided against (reason in the notes).",
        "",
        "## Counts",
        "",
        "| status | rows |",
        "|---|---|",
    ]
    by_status = Counter(r["status"] for r in rows)
    out += [f"| {s} | {by_status.get(s, 0)} |" for s in STATUSES]
    out += [f"| **total** | **{len(rows)}** |", "", "| family | rows | " + " | ".join(STATUSES) + " |",
            "|---|---|" + "---|" * len(STATUSES)]
    for fam in FAMILIES:
        fr = [r for r in rows if r["family"] == fam]
        c = Counter(r["status"] for r in fr)
        out.append(f"| {fam} | {len(fr)} | " + " | ".join(str(c.get(s, 0)) for s in STATUSES) + " |")
    for fam, (prefix, title) in FAMILIES.items():
        fr = [r for r in rows if r["family"] == fam]
        if not fr:
            continue
        out += ["", f"## {title} (`{fam}`, ids {prefix}..)", "",
                "| id | name | year | problem class | cost | status | ver | links | notes |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in fr:
            links = [x for x in (md_link("paper", r["paper_url"]), md_link("code", r["code_url"]),
                                 md_link("bench", r["bench"])) if x]
            if r["module"]:
                links.append(f"`{md_cell(r['module'])}`")
            cells = [r["id"], md_cell(r["name"]), str(r["year"]), md_cell(r["problem_class"]), md_cell(r["cost"]),
                     r["status"], md_cell(r["verified"]), " ".join(links), md_cell(r["notes"])]
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def load(path: Path) -> tuple[object, str]:
    text = path.read_text(encoding="utf-8")
    return json.loads(text), text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate the JSON and that the markdown is current")
    mode.add_argument("--render", action="store_true", help="validate, then write the markdown")
    mode.add_argument("--stats", action="store_true", help="print counts per status, family and verification level")
    mode.add_argument("--format", action="store_true", help="rewrite the JSON in canonical layout")
    ap.add_argument("--catalogue", type=Path, default=DEFAULT_JSON, help="catalogue JSON (default docs/CATALOGUE.json)")
    ap.add_argument("--markdown", type=Path, default=DEFAULT_MD, help="markdown output (default docs/CATALOGUE.md)")
    ap.add_argument("--root", type=Path, default=REPO, help="repo root for repo-path links (default: this repo)")
    a = ap.parse_args(argv)

    try:
        data, text = load(a.catalogue)
    except (OSError, json.JSONDecodeError) as e:
        print(f"catalogue: cannot read {a.catalogue}: {e}", file=sys.stderr)
        return 1
    if a.format:
        a.catalogue.write_text(dump(data), encoding="utf-8")
        return 0
    errs = validate(data, text, a.root)
    if errs:
        for e in errs:
            print(f"catalogue: {e}", file=sys.stderr)
        print(f"catalogue: {len(errs)} error(s) in {a.catalogue}", file=sys.stderr)
        return 1
    md = render(data)
    if a.render:
        a.markdown.write_bytes(md.encode("utf-8"))
        print(f"catalogue: wrote {a.markdown} ({len(data['rows'])} rows)")
        return 0
    if a.check:
        current = a.markdown.read_bytes().decode("utf-8") if a.markdown.exists() else None
        if current != md:
            print(f"catalogue: {a.markdown} is stale or missing; run --render", file=sys.stderr)
            return 1
        print(f"catalogue: OK ({len(data['rows'])} rows; {a.markdown.name} current)")
        return 0
    rows = data["rows"]
    for label, key, order in (("status", "status", STATUSES), ("family", "family", tuple(FAMILIES)),
                              ("verified", "verified", VERIFIED)):
        c = Counter(r[key] for r in rows)
        print(f"{label}: " + ", ".join(f"{k} {c.get(k, 0)}" for k in order))
    print(f"total: {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
