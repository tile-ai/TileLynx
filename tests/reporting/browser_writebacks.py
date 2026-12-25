"""Check offline CTA result reports, expandable evidence and narrow screens."""

import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser, headless=True)
        context = browser.new_context(viewport=dict(width=1400, height=900), offline=True)
        for folder in sorted(args.reports.glob("*-location")):
            result = json.loads((folder / "location.json").read_text(encoding="utf-8"))
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((folder / "report.html").resolve().as_uri())
            assert page.locator("tbody tr").count() == len(result["preview"])
            expected = result["preview"][0]["attribution"]
            assert expected["status"] in page.locator("details summary").first.inner_text()
            page.locator("details summary").first.click()
            assert json.loads(page.locator("details pre").first.inner_text()) == expected
            for link in page.locator("a").evaluate_all(
                '(links)=>links.map(a=>a.getAttribute("href"))'
            ):
                assert (folder / link).is_file()
            page.locator("details summary").first.click()
            if folder.name in {"copy-0-location", "truncated-0-location"}:
                page.screenshot(path=str(args.output / (folder.name + ".png")), full_page=True)
            page.set_viewport_size(dict(width=480, height=800))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            results.append(dict(report=folder.name, status=expected["status"], passed=True))
            page.close()
        browser.close()
    assert results, "no result reports found"
    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{len(results)} writeback HTML reports passed")


if __name__ == "__main__":
    main()
