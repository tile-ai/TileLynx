"""Check local documentation links and the pinned TileOPs workload catalog."""

import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "tileops"))
import fixed_cases
from catalog import markdown

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "tests/tileops"


class DocumentationTests(unittest.TestCase):
    def test_catalog_freezes_each_op_once(self):
        catalog = json.loads((HERE / "cases/repository.json").read_text())
        self.assertEqual(len(catalog["cases"]), 213)
        self.assertEqual(len({c["op"] for c in catalog["cases"]}), len(catalog["cases"]))
        self.assertEqual(len({c["id"] for c in catalog["cases"]}), len(catalog["cases"]))
        table = markdown(catalog)
        self.assertIn(catalog["tileops_revision"], table)
        self.assertIn(f"seed `{catalog['seed']}`", table)
        rows = table.splitlines()
        rows = rows[rows.index("| --- | --- | --- | --- | --- |") + 1 :]
        self.assertEqual(len(rows), len(catalog["cases"]))
        for case, row in zip(catalog["cases"], rows):
            for value in (
                case["op"],
                case["id"],
                case["workload"],
                case["op_source"],
                *case["kernel_sources"],
            ):
                self.assertIn(value, row)
            self.assertGreaterEqual(case["row_index"], 0)
            self.assertTrue(case["workload"])
            self.assertIsInstance(case["dtype_case"], dict)
            self.assertTrue(case["op_source"].startswith("src/tileops/"))
            self.assertEqual(
                set(case["source_sha256"]), {case["op_source"], *case["kernel_sources"]}
            )
            self.assertTrue(all(len(h) == 64 for h in case["source_sha256"].values()))

    def test_frozen_suite_matches_catalog_and_reviewed_cases(self):
        catalog = json.loads((HERE / "cases/repository.json").read_text())
        frozen = fixed_cases.load(HERE / "cases/repository-observations.json")
        reviewed = fixed_cases.default_suite()
        entries = json.loads((HERE / "cases/kernel-entries.json").read_text())
        for doc in (frozen, reviewed, entries):
            self.assertEqual(doc["tileops_revision"], catalog["tileops_revision"])
        actual = {c["id"]: c for c in frozen["cases"]}
        self.assertEqual(set(actual), {c["id"] for c in catalog["cases"]})
        self.assertTrue(set(entries["cases"]) <= set(actual))
        self.assertEqual(frozen["seed"], catalog["seed"])
        for selection in catalog["cases"]:
            case = actual[selection["id"]]
            for field in ("op", "workload", "row_index", "dtype_case"):
                self.assertEqual(case[field], selection[field], (case["id"], field))
        ids = [row["id"] for row in catalog["cases"] if "reviewed_case" in row]
        self.assertEqual(len(ids), 12)
        self.assertEqual(reviewed["cases"], [actual[key] for key in ids])
        row = next(row for row in catalog["cases"] if "reviewed_case" in row)
        row["reviewed_case"] = ids[1]
        with self.assertRaisesRegex(ValueError, "Invalid reviewed_case"):
            fixed_cases.reviewed_plans(catalog, actual)

    def test_local_documentation_links(self):
        pages = list(ROOT.glob("*.md"))
        for directory in ("docs", "tests", "examples"):
            pages.extend((ROOT / directory).rglob("*.md"))
        for page in pages:
            text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
            for link in re.findall(r'(?:\]\(|(?:src|href)=")([^)"\s]+)', text):
                if "://" in link or link.startswith("mailto:"):
                    continue
                path, _, anchor = link.partition("#")
                target = (page.parent / path).resolve() if path else page
                with self.subTest(page=page.relative_to(ROOT), link=link):
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists(), link)
                    if anchor and target.suffix == ".md":
                        headings = re.findall(
                            r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M
                        )
                        self.assertIn(
                            anchor,
                            {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings},
                        )


if __name__ == "__main__":
    unittest.main()
