"""Build combined reports from saved writeback acceptance outputs; no GPU."""

import argparse
import json
from pathlib import Path
from tilelynx.reporting.render import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for item in json.loads((args.captures / "summary.json").read_text()):
        case = item["case"]
        result = generate(
            args.captures / case,
            args.output / case,
            locations=[args.captures / f"{case}-{i}-location" for i in range(2)],
        )
        model = json.loads((args.output / case / "report.json").read_text(encoding="utf-8"))
        assert len(model["locations"]) == 2
        for i, entry in enumerate(model["locations"]):
            assert entry["result"]["target"]["launch"] == i
            a = entry["result"]["preview"][0]["attribution"]
            assert a["status"] == item["launches"][i]["status"]
            assert all(c["point_key"].startswith(f"{i}:") for c in a["candidates"])
        results.append(dict(case=case, status=result["status"]))
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"{len(results)} combined reports generated")


if __name__ == "__main__":
    main()
