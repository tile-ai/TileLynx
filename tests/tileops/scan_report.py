"""Offline campaign overview and a badge derived from the same evidence."""

import html
import json


def write(output):
    summary = json.loads((output / "summary.json").read_text())
    results = json.loads((output / "results.json").read_text())

    def escape(v):
        return html.escape(str(v))

    ratio = f"{summary['covered_files']}/{summary['total_files']} ({summary['percent']:.2f}%)"
    badge = f"""<svg xmlns="http://www.w3.org/2000/svg" width="305" height="22" role="img" aria-label="TileOPs capture files: {escape(ratio)}"><title>TileOPs capture files: {escape(ratio)}</title><rect width="305" height="22" rx="3" fill="#414b5a"/><path fill="#247e96" d="M165 0h140v22H165z"/><g fill="white" font-family="Verdana,sans-serif" font-size="11" text-anchor="middle"><text x="82" y="15">TileOPs capture files</text><text x="235" y="15">{escape(ratio)}</text></g></svg>"""
    (output / "coverage.svg").write_text(badge)
    rows = []
    for r in sorted(results, key=lambda v: (v["op"], v.get("case_id") or "")):
        reference = r.get("reference", {})
        ref = (
            "matched"
            if reference.get("passed") is True
            else "different"
            if reference.get("passed") is False
            else "not verified"
        )
        error = r.get("error", "") or "\n".join(
            f.get("worker_error", f.get("error", ""))
            for f in r.get("files", [])
            if f["status"] != "passed"
        )
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(v)}</td>" for v in (r["op"], r.get("case_id", ""), r["status"], ref)
            )
            + "<td><details><summary>Evidence / error</summary><pre>"
            + escape(error or json.dumps(r.get("files", []), indent=2))
            + "</pre></details></td></tr>"
        )
    file_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(v)}</td>"
            for v in (f["path"], f["status"], len(f["passes"]), len(f["failures"]))
        )
        + "</tr>"
        for f in summary["files"]
    )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>TileLynx · TileOPs scan</title><style>body{font:15px/1.5 system-ui,sans-serif;margin:36px auto;max-width:1250px;padding:0 24px;color:#172b43;background:#f8fafc}h1{font-size:30px}section{background:white;padding:20px;margin:18px 0;border:1px solid #dce4ee;border-radius:8px}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:9px;text-align:left;border-bottom:1px solid #e2e8f0;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-width:650px;max-height:300px;overflow:auto}input{padding:10px;width:300px;max-width:90%;border:1px solid #aaa}small{color:#52647a}</style><h1>TileLynx · TileOPs scan</h1>"""
    page += f"<p><strong>Verified capture files: {escape(ratio)}</strong></p><p>Revision <code>{escape(summary['revision'])}</code> · Workloads: {escape(summary['workload_mode'])} · Scan complete: {escape(summary['complete'])}</p>"
    page += "<p>Capture fidelity compares printed values with the same instrumented execution. Independent references and cross-run differences are separate evidence. Unresolved comparisons and mixed pass/fail files are excluded from accepted coverage.</p>"
    page += (
        "<section><h2>Outcomes</h2><pre>"
        + escape(json.dumps(summary["outcomes"], indent=2))
        + "</pre><small>Manifest: "
        + str(summary["manifest_ops"])
        + " ops / "
        + str(summary["manifest_calls"])
        + " calls. Resource limits and unavailable backends remain explicit.</small></section>"
    )
    page += (
        '<section><h2>Cases</h2><input id="filter" placeholder="Filter by op, case or status"><table id="cases"><thead><tr><th>Op</th><th>Case</th><th>Outcome</th><th>Reference</th><th>Details</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></section>"
    )
    page += (
        "<section><h2>Kernel file inventory</h2><table><tr><th>File</th><th>Status</th><th>Passed</th><th>Failed</th></tr>"
        + file_rows
        + '</table></section><script>document.querySelector("#filter").addEventListener("input",e=>document.querySelectorAll("#cases tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase())));</script></html>'
    )
    (output / "report.html").write_text(page, encoding="utf-8")
