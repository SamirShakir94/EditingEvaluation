"""Verify the independent dense-solver reruns against the four-method table."""
import csv
from pathlib import Path
import sys
from table2 import labels, load, REFERENCES
from mistral_compare import compare


def check(folder, method, original, rerun, steps):
    primary = folder / str(original) / method
    repeat = folder / str(rerun) / method
    a, b = [load(p / "edits.json") for p in (primary, repeat)]
    end = max(steps)
    assert b["original_solve"] and b["case_ids"] == a["case_ids"][:end]
    assert b["config"] == a["config"] and b["seed"] == a["seed"]
    assert len(b["before"]) == len(b["after"]) == len(b["updates"]) == end
    assert all(n == 5 for n in b["updates"])
    assert load(primary / "validated7.json") == load(repeat / "validated7.json")
    reference = {n: REFERENCES[method][n] for n in steps}
    for main, test in zip(compare(primary, reference), compare(repeat, reference)):
        n = test["edits"]
        assert labels(primary / f"qa-{n}.csv") == labels(repeat / f"qa-{n}.csv")
        yield dict(method=method, edits=n, questions=test["questions"], paper_pct=test["paper_pct"],
                   fast_L40S_pct=main["reproduced_pct"], original_A100_pct=test["reproduced_pct"],
                   original_correct=test["correct"],
                   before_prefer_new=sum(x > 0 for x in b["before"]) if n == end else "",
                   after_prefer_new=sum(x > 0 for x in b["after"]) if n == end else "")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = list(check(folder, "PMET", 3134136, 3135071, [10, 20]))
    rows.extend(check(folder, "MEMIT", 3134135, 3135070, [100]))
    with Path(sys.argv[2]).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
