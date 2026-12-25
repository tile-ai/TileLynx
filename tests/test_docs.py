import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_local_documentation_links(self):
        pages = list(ROOT.glob("*.md"))
        for directory in ("docs", "tests", "examples", "docker"):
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
