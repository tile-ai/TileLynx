"""Check main-report result selection, source/IR jumps and offline evidence."""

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
        context = browser.new_context(viewport=dict(width=1440, height=1000), offline=True)
        for path in sorted(args.reports.glob("*/report.html")):
            model = json.loads((path.parent / "report.json").read_text(encoding="utf-8"))
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(path.resolve().as_uri())
            assert page.locator("#result-selector option").count() == len(model["locations"])
            for entry in model["locations"]:
                page.locator("#result-selector").select_option(entry["id"])
                page.locator("#result-comparison > summary").click()
                r = entry["result"]
                a = r["preview"][0].get("attribution")
                assert page.locator(".result-errors tbody tr").count() == len(r["preview"])
                if a and a["candidates"]:
                    candidate = a["candidates"][0]
                    page.locator("#result-writebacks button").filter(
                        has_text="Source / Access"
                    ).first.click()
                    assert page.locator("#source li.selected").get_attribute("data-line") == str(
                        candidate["line"]
                    )
                    assert page.locator("#launch-filter").input_value() == str(
                        r["target"]["launch"]
                    )
                    assert page.locator('[data-filter="block"]').input_value() == json.dumps(
                        candidate["block"], separators=(",", ":")
                    )
                    page.locator("#result-writebacks button").filter(
                        has_text="IR / CUDA"
                    ).first.click()
                    if candidate["ir_source_ids"]:
                        assert (
                            page.locator('[aria-label="Source tile operation"]').input_value()
                            in candidate["ir_source_ids"]
                        )
                        assert page.locator(".ir-line-linked").count() > 0
                    else:
                        assert (
                            "Layered provenance was not captured"
                            in page.locator("#detail").inner_text()
                            or "No associated operation is selected"
                            in page.locator("#detail").inner_text()
                        )
                for href in page.locator("#results a").evaluate_all(
                    '(links)=>links.map(a=>a.getAttribute("href"))'
                ):
                    assert (path.parent / href).is_file()
            page.locator("#result-selector").select_option("0")
            if path.parent.name in {"copy", "truncated", "copy-ir"}:
                page.screenshot(path=str(args.output / (path.parent.name + ".png")), full_page=True)
            page.set_viewport_size(dict(width=480, height=850))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                path.parent.name
            )
            assert not errors, errors
            results.append(
                dict(case=path.parent.name, locations=len(model["locations"]), passed=True)
            )
            page.close()
        browser.close()
    assert results
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"{len(results)} main reports passed browser integration checks")


if __name__ == "__main__":
    main()
