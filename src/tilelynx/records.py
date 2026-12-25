"""Store verified capture records as JSON lines."""

import json


def write_records(path, records):
    path.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records), encoding="utf-8"
    )
