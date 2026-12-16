"""Rebuild the Mistral-7B CSQA comparison from private prediction files."""
import argparse
import csv
import json
from pathlib import Path
from mistral_compare import compare, PAPER

REFERENCES = {
    "ROME": PAPER,
    "MEMIT": {1:.6896, 5:.6937, 10:.6912, 20:.6912, 50:.6945, 100:.3178},
    "PMET": {1:.6904, 5:.6937, 10:.3792, 20:0, 50:0, 100:0},
    "KN": {10:.6536, 50:0, 100:0},
}


def load(path):
    return json.loads(path.read_text())


def labels(path):
    with path.open(newline="") as f:
        return [(r["id"], r["gold"]) for r in csv.DictReader(f)]


def audit(folders):
    base = folders["ROME"]
    inputs = load(base / "validated7.json")
    cases = load(base / "edits.json")["case_ids"]
    assert len(set(cases)) == len(cases) == 100
    # Check each method against the same question IDs and answer key.
    questions = labels(base / "qa-0.csv")
    for method, folder in folders.items():
        meta = load(folder / "edits.json")
        assert meta["case_ids"] == cases and meta["seed"] == 592
        assert meta.get("method", "ROME") == method
        assert load(folder / "validated7.json") == inputs
        expected = set(REFERENCES[method]) - {0}
        assert set(map(int, meta["snapshots"])) == expected
        if method in ("MEMIT", "PMET"):
            assert len(meta["updates"]) == 100 and min(meta["updates"]) == 5
        for row in compare(folder, REFERENCES[method]):
            n = row["edits"]
            assert labels(folder / f"qa-{n}.csv") == questions
            row["unknown_kn_targets"] = (sum(i <= n for i in meta["unknown_targets"])
                                         if method == "KN" else "")
            yield dict(method=method if n else "Unedited", **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    for name in REFERENCES:
        p.add_argument("--" + name, type=Path, required=name == "ROME")
    args = p.parse_args()
    folders = {key:getattr(args, key) for key in REFERENCES if getattr(args, key)}
    rows = list(audit(folders))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
