"""Compute per-case sensitivity to order and descriptive paired statistics."""
import csv
from pathlib import Path
from statistics import mean, median
import sys
from analyze import parse_run

LABELS = ("original", "reverse", "shuffle42", "shuffle123", "shuffle456")


def export_table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def collect(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    conditions = {}
    originals = []
    rows = []
    contexts = set()
    provenance = set()
    for path in sorted(root.glob("*/*/meta.json")):
        for summary, cases, meta in parse_run(path.parent):
            if len(meta["case_ids"]) == 1:
                continue
            if summary["order"] == "original":
                originals.append(summary)
            # The original run continues to 100. All five orders share the first 50 facts.
            if summary["edits"] != 50:
                continue
            label = summary["order"]
            assert label in LABELS and label not in conditions
            contexts.add((path.parent/"contexts.json").read_bytes())
            provenance.add((meta["git"], meta["config_sha256"], meta["seed"], meta["inputs"]["cf"]))
            # Match by case ID across runs. Position 1 can be a different fact each time.
            conditions[label] = {int(c["case_id"]): c for c in cases}
            rows.append(summary)
    assert len(contexts) == len(provenance) == 1
    assert set(conditions) == set(LABELS)
    ids = list(conditions["original"])
    assert len(ids) == 50
    assert all(set(c) == set(ids) for c in conditions.values())
    assert len({tuple(c) for c in conditions.values()}) == 5
    assert list(conditions["reverse"]) == ids[::-1]
    detail = []
    for i in ids:
        hit = {label: int(float(conditions[label][i]["new_minus_true"]) > 0) for label in LABELS}
        detail.append(dict(case_id=i, **hit, orders_favoring_target=sum(hit.values())))

    # Same facts, different positions. A tie in position uses the first order listed.
    positions = []
    for i in ids:
        obs = [conditions[k][i] for k in LABELS]
        earliest = min(obs, key=lambda r: int(r["position"]))
        latest = max(obs, key=lambda r: int(r["position"]))
        positions.append(dict(case_id=i,
                              earliest=int(earliest["position"]), latest=int(latest["position"]),
                              early_hit=int(float(earliest["new_minus_true"]) > 0),
                              late_hit=int(float(latest["new_minus_true"]) > 0)))
    # Pool ten positions from each of five runs at the 50-edit checkpoint.
    # These are 50 observations per bin, potentially including a fact more than once.
    bins = []
    for start in range(1, 51, 10):
        batch = [r for group in conditions.values() for r in group.values()
                 if start <= int(r["position"]) < start+10]
        assert len(batch) == 50
        bins.append(dict(first=start,last=start+9,n=len(batch),
                         final_hits=sum(float(r["new_minus_true"]) > 0 for r in batch)))
    export_table(dest/"position_bins.csv", bins)
    export_table(dest/"matched_positions.csv", positions)
    print("Same facts at earliest and latest observed positions:",
          sum(x["early_hit"] for x in positions), sum(x["late_hit"] for x in positions))

    def contrast(label):
        data = list(conditions[label].values())
        def retained(batch):
            return sum(float(c["new_minus_true"]) > 0 for c in batch)
        return dict(order=label,
                    lost=sum(r["original"] and not r[label] for r in detail),
                    gained=sum(not r["original"] and r[label] for r in detail),
                    first10=retained(data[:10]), last10=retained(data[-10:]),
                    median_margin=round(median(float(c["new_minus_true"]) for c in data), 5))
    export_table(dest/"checkpoints.csv", originals)
    export_table(dest/"orders.csv", sorted(rows,key=lambda r: LABELS.index(r["order"])))
    export_table(dest/"matched_cases.csv", detail)
    export_table(dest/"paired_changes.csv", [contrast(label) for label in LABELS])
    # Only counts 1 through 4 mean the answer depended on the order.
    counts = [sum(r["orders_favoring_target"] == n for r in detail) for n in range(6)]
    print("Counts by number of orders favoring the edit (0–5):", counts)
    print("Mixed outcomes:", sum(counts[1:5]))
    print("Mean direct success, three shuffles:", mean(r["direct"] for r in rows if r["order"].startswith("shuffle")))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
