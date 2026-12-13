"""Compare paired benchmark runs, checking matched input IDs, answers and scores."""
import csv
import json
from pathlib import Path
import sys

from analyze import parse_run, read_cases


def compare(rome, memit):
    paths = [rome, memit]
    summaries = [list(parse_run(path)) for path in paths]
    a, b = [rows[0][2] for rows in summaries]
    assert (a["method"], b["method"]) == ("ROME", "MEMIT")
    assert all(a[k] == b[k] for k in ("case_ids", "inputs", "seed"))
    assert (rome/"qa-inputs.json").read_bytes() == (memit/"qa-inputs.json").read_bytes()
    assert [row["edits"] for row,_,_ in summaries[0]] == [0,10,50,100]
    assert [row["edits"] for row,_,_ in summaries[1]] == [0,10,50,100]
    reference = read_cases(rome/"qa-0.csv")
    assert len(reference) == len({x["id"] for x in reference}) == 1221
    assert all(x["answer"] in list("ABCDE") for x in reference)
    for path, runs in zip(paths, summaries):
        for row, _, meta in runs:
            items = read_cases(path/f'qa-{row["edits"]}.csv')
            assert [(x["id"],x["answer"]) for x in items] == [(x["id"],x["answer"]) for x in reference]
            if not row["edits"]:
                assert reference == items
            result = dict(method=meta["method"], **row)
            for field in ("greedy", "forced_choice"):
                result[field + "_correct"] = sum(x[field] == x["answer"] for x in items)
                result[field + "_accuracy"] = round(result[field + "_correct"]/len(items), 6)
            for letter in "ABCDE":
                result["answers_" + letter] = sum(x["greedy"] == letter for x in items)
            result["valid_letters"] = sum(x["greedy"] != "-" for x in items)
            result["changed_choices"] = sum(x["forced_choice"] != y["forced_choice"]
                                            for x,y in zip(items, reference))
            yield result


if __name__ == "__main__":
    results = list(compare(Path(sys.argv[1]), Path(sys.argv[2])))
    w = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(results)
