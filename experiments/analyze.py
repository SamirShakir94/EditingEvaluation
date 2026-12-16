"""Validate Unity results and compare matched cases across orders. Standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys


def read_cases(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def parse_run(path):
    meta = json.loads((path/"meta.json").read_text())
    order = meta["case_ids"]
    assert len(order) == len(set(order))
    summaries = [json.loads(line) for line in (path/"summary.jsonl").read_text().splitlines()]
    assert summaries[-1]["step"] == len(order), f"Incomplete run at {path}"
    base = read_cases(path/"cases-0.csv")
    for row in summaries:
        step = row["step"]
        rows = read_cases(path/f"cases-{step}.csv")
        ids = set(order[:step or len(order)])
        assert {int(x["case_id"]) for x in rows} == ids
        assert all(order[int(x["position"])-1] == int(x["case_id"]) for x in rows)
        # Use the same facts for the before and after scores at each checkpoint.
        matched = [x for x in base if int(x["case_id"]) in ids]
        line = dict(order=meta["order"], edits=step, n=len(ids), ppl=round(row["ppl"], 4))
        for kind in ("direct", "para", "neighbor"):
            # For a related subject we want the original answer, so a negative margin wins.
            sign = -1 if kind == "neighbor" else 1
            def success(group):
                values = [sign * float(x["new_minus_true"]) for x in group if x["kind"] == kind]
                assert len(values) == len(ids)*(1 if kind == "direct" else 2)
                assert all(map(math.isfinite, values))
                return mean(v > 0 for v in values)
            assert math.isclose(success(rows), row[kind], abs_tol=1e-7)
            line[kind + "_pre"] = round(success(matched), 5)
            line[kind] = round(success(rows), 5)
        direct = [x for x in rows if x["kind"] == "direct"]
        hit = [x for x in direct if step and float(x["immediate_margin"]) > 0]
        kept = [x for x in hit if float(x["new_minus_true"]) > 0]
        if step:
            assert (len(hit), len(kept)) == (row["immediate"], row["retained"])
        line.update(immediate=len(hit) if step else "", retained=len(kept) if step else "")
        yield line, direct, meta


def main(root):
    runs = [p.parent for p in root.glob("*/*/meta.json")]
    comparison, results = {}, []
    for path in sorted(runs):
        for line, cases, meta in parse_run(path):
            results.append(line)
            if line["edits"] == 50:
                label = line["order"]
                assert label not in comparison
                comparison[label] = (cases, meta, (path/"contexts.json").read_bytes())
    if not results:
        raise ValueError("Provide the runs directory containing JOBID/order subfolders")
    with (root/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    if len(comparison) < 2:
        return
    original, ref, templates = comparison["original"]
    first = {x["case_id"]: float(x["new_minus_true"]) > 0 for x in original}
    with (root/"order_effect.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order","lost_vs_original","gained_vs_original","first10_hits","last10_hits"])
        for label, (cases, meta, context) in comparison.items():
            assert all(meta[k] == ref[k] for k in ("inputs","config_sha256","seed","git"))
            assert templates == context
            hits = {x["case_id"]: float(x["new_minus_true"]) > 0 for x in cases}
            assert hits.keys() == first.keys()
            w.writerow([label, sum(first[k] and not hits[k] for k in first),
                        sum(hits[k] and not first[k] for k in first),
                        sum(list(hits.values())[:10]), sum(list(hits.values())[-10:])])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
