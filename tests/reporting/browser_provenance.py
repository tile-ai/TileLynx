"""Offline interaction checks for real source-to-IR reports."""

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
        context = browser.new_context(viewport=dict(width=1600, height=1000), offline=True)
        for case in ("shared", "tma", "fragment", "padding", "gemm", "pipeline"):
            model = json.loads(
                (args.reports / (case + "-report/report.json")).read_text(encoding="utf-8")
            )
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((args.reports / (case + "-report/report.html")).resolve().as_uri())
            page.wait_for_selector(".point")
            page.locator('[data-tab="compiler"]').click()
            for mode in ("baseline", "instrumented"):
                evidence = next(c["provenance"] for c in model["compiler"] if c["mode"] == mode)
                native = evidence.get("backend") == "native_span"
                page.get_by_label("Compilation version", exact=True).select_option(mode)
                selector = page.get_by_label("Source tile operation", exact=True)
                assert selector.count() == 1
                ids = selector.locator("option").evaluate_all("(options)=>options.map(o=>o.value)")
                tile_highlights = []
                for identity in ids:
                    selector.select_option(identity)
                    for stage in ("tile", "expanded", "device"):
                        page.get_by_label("Provenance level", exact=True).select_option(stage)
                        code = page.get_by_label("Full kernel IR", exact=True)
                        assert "def main" in code.inner_text()
                        assert code.locator(".ir-line").evaluate_all(
                            "(rows)=>rows.every(r=>r.childNodes.length===2)"
                        )
                        assert code.evaluate(
                            "(node)=>[...node.childNodes].every(n=>n.nodeType===1)"
                        )
                        assert (
                            code.locator(
                                ".ir-line:not(.ir-line-linked):not(.ir-line-related)"
                            ).count()
                            > 10
                        )
                        highlights = code.locator(".ir-line-linked,.ir-line-related")
                        count = highlights.count()
                        if native:
                            operation = next(
                                o for o in evidence["operations"] if o["id"] == identity
                            )
                            expected = operation["stages"][stage]["views"][0]["highlights"]
                            assert count == len(expected), (case, mode, identity, stage)
                            if operation["stages"][stage]["status"] == "unmapped":
                                assert count == 0
                            # These fixtures have distinguishable leaves; native
                            # links must actually navigate to their snapshot.
                            if operation["stages"][stage]["fragments"]:
                                assert count > 0, (case, mode, identity, stage)
                        elif stage != "device" or case in ("shared", "tma", "fragment", "gemm"):
                            assert count > 0, (case, mode, identity, stage)
                        if not native and stage == "device" and case == "padding":
                            assert count == 0
                            assert (
                                "No confirmed associated lines"
                                in page.locator("#detail").inner_text()
                            )
                        jump = page.get_by_role("button", name="Jump to highlight", exact=True)
                        assert jump.is_enabled() == bool(count)
                        if count:
                            jump.click()
                            assert highlights.first.evaluate(
                                "(row)=>{const a=row.getBoundingClientRect(),b=row.parentElement.getBoundingClientRect();return a.top>=b.top && a.top<b.bottom;}"
                            )
                        if stage == "tile":
                            tile_highlights.append(
                                highlights.evaluate_all(
                                    '(rows)=>rows.map(r=>r.dataset.line).join(",")'
                                )
                            )
                assert len(set(tile_highlights)) == len(ids)
                page.get_by_label("Compilation stage", exact=True).select_option("device")
                assert "T." in page.locator("#detail pre").inner_text()
                page.get_by_label("Compilation stage", exact=True).select_option("provenance")
            page.get_by_label("Provenance level", exact=True).select_option("expanded")
            target = next(
                o
                for o in evidence["operations"]
                if o["stages"]["expanded"]["views"][0]["highlights"]
            )
            page.get_by_label("Source tile operation", exact=True).select_option(target["id"])
            page.get_by_role("button", name="Jump to highlight", exact=True).click()
            page.screenshot(path=str(args.output / (case + ".png")), full_page=True)
            page.set_viewport_size(dict(width=600, height=900))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            results.append(dict(case=case, passed=True, errors=errors))
            page.close()
        browser.close()
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
