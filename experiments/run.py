"""Run from a prepared data directory with python /path/to/experiments/run.py."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["FASTEDIT_ROME_ONLY"] = "1"
from fastedit.methods.rome import ROMEHyperParams, apply_rome_to_model
from fastedit.methods.rome import rome_main


ORDERS = {"original": None, "reverse": None, "shuffle42": 42,
          "shuffle123": 123, "shuffle456": 456}


def order_for(label, n):
    # Select the same first n facts before shuffling. The order seed only changes positions.
    ids = list(range(n))
    if label == "reverse":
        ids.reverse()
    elif ORDERS[label] is not None:
        random.Random(ORDERS[label]).shuffle(ids)
    return ids


def request(row):
    r = row["requested_rewrite"]
    return dict(prompt=r["prompt"], subject=r["subject"], target_new=r["target_new"]["str"])


def probes(row):
    r = row["requested_rewrite"]
    yield "direct", r["prompt"].format(r["subject"])
    for p in row["paraphrase_prompts"][:2]:
        yield "para", p
    for p in row["neighborhood_prompts"][:2]:
        yield "neighbor", p


@torch.no_grad()
def preferences(model, tok, pairs):
    """Score both full continuations, averaging conditional log probability per token."""
    scores = []
    for offset in range(0, len(pairs), 16):
        group = pairs[offset:offset + 16]
        data = [x + y for x, y in group]
        t = torch.full((len(data), max(map(len, data))), tok.pad_token_id, device="cuda")
        rows, cols, targets = [], [], []
        for i, (prefix, suffix) in enumerate(group):
            t[i, :len(data[i])] = torch.tensor(data[i], device="cuda")
            rows.extend([i]*len(suffix))
            # The last prompt token predicts the first answer token.
            cols.extend(range(len(prefix)-1, len(data[i])-1))
            targets.extend(suffix)
        # Right padding cannot affect earlier positions under causal attention.
        logits = model(t, use_cache=False).logits[rows, cols]
        ll = logits.log_softmax(-1)[range(len(rows)), targets].tolist()
        pos = 0
        for _, suffix in group:
            # Summing log probabilities would penalize longer answers.
            scores.append(sum(ll[pos:pos+len(suffix)])/len(suffix))
            pos += len(suffix)
    if not all(map(math.isfinite, scores)):
        raise ArithmeticError("Non-finite model scores")
    # encode() puts the requested answer first. A positive margin favors the edit.
    return [a-b for a, b in zip(scores[::2], scores[1::2])]


def encode(tok, row, prompt):
    prefix = tok.encode(prompt)
    return [(prefix, tok.encode(" " + row["requested_rewrite"][key]["str"]))
            for key in ("target_new", "target_true")]


@torch.no_grad()
def perplexity(model, blocks):
    losses = [model(t, labels=t, use_cache=False).loss.item() for t in blocks.split(4)]
    value = math.exp(sum(losses)/len(losses))
    if not math.isfinite(value):
        raise ArithmeticError("Non-finite perplexity")
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--order", choices=ORDERS, default="original")
    p.add_argument("--count", type=int, choices=[1, 10, 50, 100], default=50)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=["ROME", "MEMIT"], default="ROME")
    p.add_argument("--csqa", action="store_true")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.manual_seed(592)
    config = ROOT / "hparams" / args.method / "gpt2-xl.yaml"
    if args.method == "MEMIT":
        from fastedit.methods.memit import MEMITHyperParams, apply_memit_to_model, memit_main
        from stats import cache_files
        hp = MEMITHyperParams.from_hparams(str(config))
        hp.stats_dir = "stats"
        if not all(path.is_file() for path in cache_files()):
            raise FileNotFoundError("Run experiments/stats.py to prepare covariance statistics")
        (out/"stats.json").write_bytes(Path("stats.json").read_bytes())
        edit, algorithm = apply_memit_to_model, memit_main
    else:
        hp = ROMEHyperParams.from_hparams(str(config))
        edit, algorithm = apply_rome_to_model, rome_main
    tok = AutoTokenizer.from_pretrained("model", local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        "model", local_files_only=True, use_safetensors=True).eval().cuda()
    model.requires_grad_(False)
    # Match the published cache key even when loaded from local files.
    model.config._name_or_path = "gpt2-xl"
    records = json.loads(Path("counterfact.json").read_text())[:100]
    order = order_for(args.order, args.count)
    # First 4096 tokens of WikiText-2 raw test, 16 disjoint blocks (4080 predictions).
    text = "\n\n".join(pq.read_table("wiki.parquet", columns=["text"])["text"].to_pylist()[:500])
    blocks = torch.tensor(tok.encode(text, verbose=False)[:4096], device="cuda").view(16, 256)
    meta = dict(method=args.method, order=args.order, case_ids=[records[i]["case_id"] for i in order],
                torch=torch.__version__, gpu=torch.cuda.get_device_name(), seed=592,
                inputs=json.loads(Path("inputs.json").read_text()),
                git=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"], text=True).strip(),
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
    (out/"meta.json").write_text(json.dumps(meta, indent=2))
    encoded = {i: [(kind, encode(tok, records[i], q)) for kind,q in probes(records[i])]
               for i in order}
    immediate = {}
    if args.csqa:
        from commonsense import Commonsense
        benchmark = Commonsense(tok, out)

    def snapshot(step):
        # Score every fact at baseline. After editing, score only the facts seen so far.
        subset = order[:step] if step else order
        keys = [(i,k,pair) for i in subset for k,pair in encoded[i]]
        values = preferences(model, tok, [x for _,_,pair in keys for x in pair])
        scores = {k: [] for k in ("direct","para","neighbor")}
        with (out/f"cases-{step}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case_id","position","kind","new_minus_true","immediate_margin"])
            for (i,k,_), v in zip(keys, values):
                scores[k].append(v)
                w.writerow([records[i]["case_id"], order.index(i)+1, k, v, immediate.get(i)])
        def rate(xs):
            return sum(xs)/len(xs)
        hits = [immediate[i] > 0 for i in subset] if step else []
        # Only count an edit as retained if it won immediately and still wins now.
        retained = [v > 0 for hit,v in zip(hits,scores["direct"]) if hit]
        row = dict(step=step, n=len(subset), ppl=perplexity(model, blocks),
                   direct=rate([x>0 for x in scores["direct"]]),
                   para=rate([x>0 for x in scores["para"]]),
                   neighbor=rate([x<0 for x in scores["neighbor"]]),
                   immediate=sum(hits) if step else None,
                   retained=sum(retained) if step else None,
                   seconds=round(time.monotonic()-start,2))
        with (out/"summary.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print("RESULT", json.dumps(row), flush=True)
        if args.csqa:
            benchmark.evaluate(model, step)

    snapshot(0)
    torch.manual_seed(592)
    for step, i in enumerate(order, 1):
        before = time.monotonic()
        # Update the same model in place so later edits can interfere with earlier ones.
        edit(model, tok, [request(records[i])], hp)
        if step == 1:
            (out/"contexts.json").write_text(json.dumps(algorithm.CONTEXT_TEMPLATES_CACHE))
        immediate[i] = preferences(model, tok, encoded[i][0][1])[0]
        print("EDIT", step, records[i]["case_id"], immediate[i], round(time.monotonic()-before, 3), flush=True)
        if step in (10, 50, args.count):
            snapshot(step)
    print("COMPLETE", args.order, args.count, flush=True)


if __name__ == "__main__":
    main()
