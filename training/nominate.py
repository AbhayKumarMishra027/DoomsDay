"""Freeze a candidate using development matches before reading final-test results."""
import argparse
import json
from pathlib import Path


def paired_ids(report):
    return [(row["task"], row["wad"], row["map"], row["seed"], row["tick_cap"])
            for row in report["rows"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--screen", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    release = baseline["models"]["release"]
    ids = paired_ids(release)
    records = {}
    for path in args.screen:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["split"] != "dev" or report["profiles"] != baseline["profiles"]:
            parser.error(f"{path} is not a compatible development report")
        for name, model in report["models"].items():
            if paired_ids(model) != ids or name in records:
                parser.error(f"Unpaired or duplicate candidate {name}")
            gain = {k: v - release["summary"]["score"][k] for k, v in model["summary"]["score"].items()}
            public_base = release["tasks"]["public"]["score"]
            public = model["tasks"]["public"]["score"]
            retention = sum((public[k] - public_base[k]) / max(1, abs(public_base[k]))
                            for k in public_base) / len(public_base)
            records[name] = dict(gain=gain, minimum_gain=min(gain.values()), public_change=retention,
                                 eligible=min(gain.values()) > 0 and retention >= -.15,
                                 temperature=model["temperature"])
    eligible = [key for key, value in records.items() if value["eligible"]]
    selected = max(eligible, key=lambda key: records[key]["minimum_gain"]) if eligible else "release"
    result = dict(selected=selected, all_candidates=records)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(selected, records.get(selected))


if __name__ == "__main__":
    main()
