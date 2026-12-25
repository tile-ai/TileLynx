"""File-level evidence; discovered or compiled-only files are not passing coverage."""


def summarize(files, executed, checked, passed):
    known = {f["path"] for f in files}
    if not known or not set(checked) <= set(executed) <= known:
        raise ValueError("Coverage identities do not belong to the source inventory")
    rows = [
        dict(
            f,
            status=("passed" if passed else "failed")
            if f["path"] in checked
            else "executed_not_checked"
            if f["path"] in executed
            else "not_tested",
        )
        for f in files
    ]
    count = sum(r["status"] == "passed" for r in rows)
    return dict(
        covered_files=count,
        total_files=len(rows),
        percent=round(count / len(rows) * 100, 2),
        files=rows,
    )
