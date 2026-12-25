"""Offline browser acceptance against real layout captures."""

import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", required=True)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.reports).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser, headless=True)
        context = browser.new_context(viewport=dict(width=1600, height=1000), offline=True)
        for case in ("identity", "padding", "swizzle", "gemm", "pipeline"):
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((root / (case + "-report/report.html")).as_uri())
            page.wait_for_selector(".point")
            for index in range(page.locator(".point").count()):
                page.locator(".point").nth(index).click()
                page.locator('[data-tab="layouts"]').click()
                if case != "pipeline":
                    assert (
                        "Linked to this observation by buffer identity"
                        in page.locator("#detail").inner_text()
                    )
                    page.wait_for_function(
                        "[...document.querySelectorAll('.layout-image')].every(i => i.complete && i.naturalWidth > 0)"
                    )
                page.get_by_label("Layout compilation version").select_option("baseline")
                assert (
                    "linkage to the selected source observation is unconfirmed"
                    in page.locator("#detail").inner_text()
                )
                page.get_by_label("Layout compilation version").select_option("instrumented")
            page.locator(".point").first.click()
            page.locator('[data-tab="layouts"]').click()
            if case in ("identity", "padding", "swizzle"):
                assert page.locator(".layout-selected").count() == 128
                assert page.get_by_label("Layout access record").count() == 1
                if case == "padding":
                    assert "unused positions" in page.locator("#detail").inner_text()
            page.screenshot(path=str(output / (case + ".png")), full_page=True)
            page.set_viewport_size(dict(width=600, height=900))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            results.append(dict(case=case, passed=True, errors=errors))
            page.close()
        browser.close()
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
