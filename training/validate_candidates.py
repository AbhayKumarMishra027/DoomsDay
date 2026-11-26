"""Run the official validator on candidate weights without changing the submission."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from training.maps import ROOT
from submission.agent import WEIGHTS as DEPLOYED_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", required=True, help="label=checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for item in args.candidate:
        label, checkpoint = item.split("=", 1)
        with tempfile.TemporaryDirectory(prefix="doomsday-candidate-") as scratch:
            repo = Path(scratch)
            submission = repo / "submission"
            (submission / "weights").mkdir(parents=True)
            for filename in ("agent.py", "policy.py", "requirements.txt"):
                shutil.copyfile(ROOT / "submission" / filename, submission / filename)
            shutil.copyfile(checkpoint, submission / "weights" / DEPLOYED_WEIGHTS.name)
            result = subprocess.run([sys.executable, str(ROOT / "validate.py"), "--repo", str(repo),
                                     "--device", "cpu"], cwd=ROOT, capture_output=True,
                                    encoding="utf-8", timeout=120, check=False)
            text = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout + result.stderr).replace(scratch, label)
            results[label] = dict(returncode=result.returncode, report=text)
            print(label, "passed" if result.returncode == 0 else "failed", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return int(any(result["returncode"] for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
