"""Audit the follow-up runs, preserving the first reproduction as a separate table."""
import csv
from pathlib import Path
import sys
from table2 import load, labels, REFERENCES
from mistral_compare import compare

JOBS = [3135268, 3135269, 3135270, 3135271, 3135272, 3135281, 3135280, 3135279,
        3135273, 3135274, 3135293, 3135294, 3135295, 3135306]


def audit(root):
    split = load(Path(__file__).with_name("easyedit_ids.json"))
    question_ids = labels(root / "3135268/PMET/qa-10.csv")
    inputs = load(root / "3135268/PMET/validated7.json")
    for job in JOBS:
        if not (root / str(job)).exists():
            print(job, "not archived")
            continue
        folder, = (root / str(job)).iterdir()
        method = folder.name
        if not (folder / "edits.json").exists():
            print(job, "no snapshot")
            continue
        meta = load(folder / "edits.json")
        assert load(folder / "validated7.json") == inputs
        count = len(meta["case_ids"])
        variant = meta.get("diagnostic") or "seed42"
        easy = meta.get("easy_split", False)
        ids = split[:count] if easy else list(range(count))
        assert meta["case_ids"] == (ids[::-1] if variant == "reverse" else ids)
        left = variant.startswith("released") or variant == "left"
        steps = sorted(int(p.stem[3:]) for p in folder.glob("qa-*.csv"))
        if not steps:
            print(job, "no evaluation")
        for r in compare(folder, {n: REFERENCES[method][n] for n in steps}):
            n = r["edits"]
            assert labels(folder / f"qa-{n}.csv") == question_ids
            before = after = ""
            if n == count and "before" in meta:
                before, after = (sum(x > 0 for x in meta[k]) for k in ("before", "after"))
            yield dict(job=job, method=method, gpu=meta["gpu"],
                       context_mode="fixed_control" if job == 3135306 else "generated",
                       split="EasyEdit" if easy else "ROME raw",
                       order="reverse" if variant == "reverse" else "forward",
                       seed=meta["seed"], padding="left" if left else "right",
                       omit_pmet_bos=int(variant == "no_bos"), **r,
                       prefer_new_before=before, prefer_new_after=after)


if __name__ == "__main__":
    out = list(audit(Path(sys.argv[1])))
    with Path(sys.argv[2]).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
