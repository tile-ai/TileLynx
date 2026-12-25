"""Verify portable result-location report rendering and download targets."""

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
        context = browser.new_context(viewport=dict(width=1400, height=1000), offline=True)
        for case in ("shared", "tma", "fragment", "padding", "gemm", "pipeline"):
            for mode in ("nonfinite", "exact", "mismatch"):
                folder = args.reports / case / mode
                result = json.loads((folder / "location.json").read_text(encoding="utf-8"))
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto((folder / "report.html").resolve().as_uri())
                heading = page.locator("h2").inner_text()
                assert {
                    "nonfinite": "does not establish numeric correctness",
                    "exact": "Matches reference",
                    "mismatch": "Reference differences found",
                }[mode] in heading
                assert "CTA attribution has not been performed" in page.locator("main").inner_text()
                if result["anomalies"]:
                    assert page.locator("tbody tr").count() == len(result["preview"])
                    assert page.locator("tbody tr").first.locator(
                        "td"
                    ).first.inner_text() == json.dumps(result["preview"][0]["coordinates"])
                for link in page.locator("a").evaluate_all(
                    '(links)=>links.map(a=>a.getAttribute("href"))'
                ):
                    assert (folder / link).is_file()
                if case == "gemm" and mode == "mismatch":
                    page.screenshot(path=str(args.output / "gemm.png"), full_page=True)
                page.set_viewport_size(dict(width=480, height=800))
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert not errors, errors
                results.append(dict(case=case, mode=mode, passed=True))
                page.close()
        browser.close()
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"{len(results)} offline browser reports passed")


if __name__ == "__main__":
    main()
