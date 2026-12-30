#!/usr/bin/env python3
"""Guard test for recipe counts stated in docs/ROADMAP.md and docs/STATUS.md (stdlib unittest, also runnable via pytest).

Prevents Audit D7 P2-2 regressions where `recipes/game/*.json` or `recipes/tree/*.json` gain/lose files while
`docs/ROADMAP.md` or `docs/STATUS.md` still state an older count.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

NON_TREE_TABLES = frozenset({"budgets.json", "budgets_crowd.json", "topology_rules.json"})

GAME_COUNT_RE = re.compile(r"\b(\d+)\s+game\s+recipes(?:\s*[\(\[](\d+)\s+[^\)\]+]*\+\s*(\d+)\s+[^\)\]]*[\)\]])?")
TREE_FILES_PATTERNS = (
    re.compile(r"`recipes/tree/\*\.json`\s+holds\s+(\d+)\s+files"),
    re.compile(r"\b(\d+)\s+`recipes/tree/\*\.json`\s+files"),
)
TREE_BREAKDOWN_RE = re.compile(
    r"\((\d+)\s+search-tree\s+files\s*/\s*(\d+)\s+leaves\s*\+\s*(\d+)\s+budget/rule\s+tables\b"
)


def count_disk_recipes(repo: Path) -> dict[str, int]:
    """Count live JSON files under `recipes/game/` and `recipes/tree/` (including search-tree leaves)."""
    game_files = sorted((repo / "recipes/game").glob("*.json"))
    has_routing = any(p.name == "routing_v0.json" for p in game_files)
    game_recipes = [p for p in game_files if p.name != "routing_v0.json"]

    tree_files = sorted((repo / "recipes/tree").glob("*.json"))
    table_files = [p for p in tree_files if p.name in NON_TREE_TABLES]
    search_tree_files = [p for p in tree_files if p.name not in NON_TREE_TABLES]

    leaves: set[str] = set()
    for p in search_tree_files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        tid = p.stem.replace("_tree", "")
        if isinstance(raw.get("root"), dict):
            def walk(node: dict) -> None:
                if node.get("candidates") or not node.get("branches"):
                    leaves.add(f"{tid}:{node['id']}")
                for br in node.get("branches") or []:
                    if isinstance(br.get("node"), dict):
                        walk(br["node"])
            walk(raw["root"])
        elif isinstance(raw.get("nodes"), list):
            for node in raw["nodes"]:
                if node.get("candidates") or not node.get("branches"):
                    leaves.add(f"{tid}:{node['id']}")

    return {
        "game_json_total": len(game_files),
        "has_routing_v0": int(has_routing),
        "game_recipes": len(game_recipes),
        "tree_json_total": len(tree_files),
        "tree_search_files": len(search_tree_files),
        "tree_table_files": len(table_files),
        "tree_leaves": len(leaves),
    }


def check_doc_counts(doc_label: str, text: str, disk: dict[str, int]) -> list[str]:
    """Return all count mismatches (or missing count statements) for a single doc string."""
    errors: list[str] = []

    game_matches = list(GAME_COUNT_RE.finditer(text))
    if not game_matches:
        errors.append(f"{doc_label}: found no '<N> game recipes' statement (fail-closed guard)")
    for m in game_matches:
        stated = int(m.group(1))
        if stated != disk["game_recipes"]:
            errors.append(
                f"{doc_label}: states '{m.group(0)}' ({stated} game recipes), "
                f"but recipes/game/*.json has {disk['game_recipes']} recipes (+ routing_v0.json = {disk['game_json_total']})"
            )
        if m.group(2) is not None and m.group(3) is not None:
            part_a, part_b = int(m.group(2)), int(m.group(3))
            if part_a + part_b != stated:
                errors.append(
                    f"{doc_label}: game recipe breakdown '{m.group(0)}' ({part_a} + {part_b} = {part_a + part_b}) "
                    f"does not sum to {stated}"
                )

    tree_matches = [m for pat in TREE_FILES_PATTERNS for m in pat.finditer(text)]
    if not tree_matches:
        errors.append(f"{doc_label}: found no 'recipes/tree/*.json' file-count statement (fail-closed guard)")
    for m in tree_matches:
        stated_files = int(m.group(1))
        if stated_files != disk["tree_json_total"]:
            errors.append(
                f"{doc_label}: states '{m.group(0)}' ({stated_files} files), "
                f"but recipes/tree/*.json has {disk['tree_json_total']} files"
            )

    breakdown_matches = list(TREE_BREAKDOWN_RE.finditer(text))
    if not breakdown_matches:
        errors.append(f"{doc_label}: found no '(S search-tree files / L leaves + B budget/rule tables)' breakdown")
    for m in breakdown_matches:
        s_files, s_leaves, s_tables = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if (s_files, s_leaves, s_tables) != (
            disk["tree_search_files"],
            disk["tree_leaves"],
            disk["tree_table_files"],
        ):
            errors.append(
                f"{doc_label}: states '{m.group(0)}', but recipes/tree/*.json has "
                f"({disk['tree_search_files']} search-tree files / {disk['tree_leaves']} leaves + "
                f"{disk['tree_table_files']} budget/rule tables)"
            )
        if s_files + s_tables != disk["tree_json_total"]:
            errors.append(
                f"{doc_label}: breakdown {s_files} + {s_tables} != {disk['tree_json_total']} total recipes/tree/*.json files"
            )

    return errors


class TestRecipeCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.disk = count_disk_recipes(REPO)

    def test_disk_invariants(self) -> None:
        self.assertEqual(self.disk["has_routing_v0"], 1, "recipes/game/routing_v0.json must exist")
        self.assertEqual(self.disk["game_recipes"] + 1, self.disk["game_json_total"])
        self.assertEqual(
            self.disk["tree_search_files"] + self.disk["tree_table_files"],
            self.disk["tree_json_total"],
        )
        self.assertGreaterEqual(self.disk["game_recipes"], 29)
        self.assertGreaterEqual(self.disk["tree_json_total"], 17)
        # 133 since FYM-FIX306 (2026-12-26): the decimate tree was refitted on a tessellation-invariant crease measure
        # and two tris leaves merged; live wins, ties and losses were unchanged on v1, v2 and v3. Floor re-based by the lead.
        self.assertGreaterEqual(self.disk["tree_leaves"], 133)

    def test_roadmap_and_status_match_disk_recipe_counts(self) -> None:
        roadmap = (REPO / "docs/ROADMAP.md").read_text(encoding="utf-8")
        status = (REPO / "docs/STATUS.md").read_text(encoding="utf-8")
        errs = check_doc_counts("docs/ROADMAP.md", roadmap, self.disk) + check_doc_counts(
            "docs/STATUS.md", status, self.disk
        )
        self.assertEqual(errs, [], "\n" + "\n".join(errs))

    def test_detects_stale_game_and_tree_counts_and_bad_sums(self) -> None:
        g = self.disk["game_recipes"]
        t = self.disk["tree_json_total"]
        s = self.disk["tree_search_files"]
        lv = self.disk["tree_leaves"]
        tb = self.disk["tree_table_files"]

        valid_roadmap = (
            f"Recipe families: `recipes/game` ({g} game recipes [25 FYM-B1/I1 + {g - 25} FYM-MP1] + `routing_v0.json`); "
            f"`recipes/tree/*.json` holds {t} files ({s} search-tree files / {lv} leaves + {tb} budget/rule tables)."
        )
        self.assertEqual(check_doc_counts("probe_ok", valid_roadmap, self.disk), [])

        # Audit D7 P2-2 broken states: '25 game recipes' and 'holds 16 files' / '132 leaves' (any number but the true one)
        stale_game = valid_roadmap.replace(f"{g} game recipes [25 FYM-B1/I1 + {g - 25} FYM-MP1]", "25 game recipes")
        self.assertTrue(any("game recipes" in e for e in check_doc_counts("probe_game", stale_game, self.disk)))

        bad_sum = valid_roadmap.replace(f"[25 FYM-B1/I1 + {g - 25} FYM-MP1]", "[25 FYM-B1/I1 + 2 FYM-MP1]")
        self.assertTrue(any("does not sum" in e for e in check_doc_counts("probe_sum", bad_sum, self.disk)))

        stale_tree = valid_roadmap.replace(f"holds {t} files", "holds 16 files")
        self.assertTrue(any("16 files" in e for e in check_doc_counts("probe_tree", stale_tree, self.disk)))

        stale_leaves = valid_roadmap.replace(f"{lv} leaves", "132 leaves")
        self.assertTrue(any("132 leaves" in e for e in check_doc_counts("probe_leaves", stale_leaves, self.disk)))

        # STATUS-style phrasing
        valid_status = (
            f"**beat-Blender** ({g} game recipes + `routing_v0.json`); "
            f"**recipe families and {t} `recipes/tree/*.json` files** "
            f"({s} search-tree files / {lv} leaves + {tb} budget/rule tables)."
        )
        self.assertEqual(check_doc_counts("status_ok", valid_status, self.disk), [])
        stale_status = valid_status.replace(f"{t} `recipes/tree/*.json` files", "16 `recipes/tree/*.json` files")
        self.assertTrue(any("16 files" in e for e in check_doc_counts("status_tree", stale_status, self.disk)))

    def test_fails_closed_when_count_phrases_missing(self) -> None:
        errs = check_doc_counts("empty_doc", "No counts mentioned here.", self.disk)
        self.assertEqual(len(errs), 3)


if __name__ == "__main__":
    unittest.main()
