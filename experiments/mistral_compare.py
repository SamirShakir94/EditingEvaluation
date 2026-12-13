"""Validate all private generations and export aggregate Table 2 comparison."""
import csv
import gzip
import json
from pathlib import Path
import sys

from mistral_eval import parse

# https://arxiv.org/pdf/2410.18785#page=23, Mistral-7B, ROME, CSQA
PAPER = {0: .6953, 1: .6945, 5: .7027, 10: .6863, 20: .6757, 50: .4185, 100: 0.}


def compare(folder, reference=PAPER):
    keys = None
    for step, paper in reference.items():
        with (folder / f"qa-{step}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        with gzip.open(folder / f"raw-{step}.jsonl.gz", "rt", encoding="utf8") as f:
            raw = [json.loads(line) for line in f]
        assert len(raw) == len(rows) == len({r["id"] for r in rows}) == 1221
        for r, (qid, answer) in zip(rows, raw):
            assert r["id"] == qid and r["gold"] in list("ABCDE")
            assert (r["pred"], r["strict"]) == parse(answer)
        labels = [(r["id"], r["gold"]) for r in rows]
        if keys is None:
            keys = labels
        assert labels == keys
        n = len(rows)
        correct = sum(r["gold"] == r["pred"] for r in rows)
        strict = sum(r["gold"] == r["strict"] for r in rows)
        yield dict(edits=step, questions=n, paper_pct=f"{paper*100:.2f}",
                   correct=correct, reproduced_pct=f"{100*correct/n:.2f}",
                   gap_pp=f"{100*(correct/n-paper):+.2f}",
                   missing=sum(not r["pred"] for r in rows),
                   explicit_correct=strict, explicit_pct=f"{100*strict/n:.2f}",
                   missing_explicit=sum(not r["strict"] for r in rows),
                   length_limit=sum(r["finish"] == "length" for r in rows))


if __name__ == "__main__":
    data = list(compare(Path(sys.argv[1])))
    with Path(sys.argv[2]).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
