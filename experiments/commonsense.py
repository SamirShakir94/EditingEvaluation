"""Optional seven-example CommonsenseQA probe. Predict the next answer letter.
We use a fixed answer-only template rather than reproducing chain-of-thought decoding.
"""
from pathlib import Path
import csv
import json

import pyarrow.parquet as pq
import torch
from prepare import fetch

REVISION = "94630fe30dad47192a8546eb75f094926d47e155"


def prepare():
    hashes = {}
    for split in ["train", "validation"]:
        url = (f"https://huggingface.co/datasets/tau/commonsense_qa/resolve/{REVISION}"
               f"/data/{split}-00000-of-00001.parquet")
        hashes[split] = fetch(url, f"qa-{split}.parquet")
    Path("qa-inputs.json").write_text(json.dumps(hashes, indent=2))


def question(row):
    choices = row["choices"]
    assert choices["label"] == list("ABCDE")
    answers = " ".join(f"({k}) {v}" for k,v in zip(choices["label"], choices["text"]))
    return f'Question: {row["question"]}\n{answers}\nAnswer:'


class Commonsense:
    def __init__(self, tok, out):
        train = pq.read_table("qa-train.parquet").slice(0, 7).to_pylist()
        self.rows = pq.read_table("qa-validation.parquet").to_pylist()
        assert len(self.rows) == 1221
        prefix = "".join(question(x) + " " + x["answerKey"] + "\n\n" for x in train)
        self.prefix = torch.tensor([tok.encode(prefix)], device="cuda")
        self.examples = [tok.encode(question(x)) for x in self.rows]
        self.tok = tok
        self.labels = [tok.encode(" " + a)[0] for a in "ABCDE"]
        self.out = out
        (out/"qa-inputs.json").write_bytes(Path("qa-inputs.json").read_bytes())

    @torch.no_grad()
    def evaluate(self, model, step):
        # Cache the seven fixed examples once per snapshot, never across edits.
        past = model.transformer(self.prefix, use_cache=True).past_key_values
        hits = forced = 0
        with (self.out/f"qa-{step}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id","answer","top_token","greedy","forced_choice"])
            for offset in range(0, len(self.examples), 16):
                batch = self.examples[offset:offset+16]
                n = len(batch)
                t = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(q) for q in batch], batch_first=True,
                    padding_value=self.tok.pad_token_id).cuda()
                kv = tuple(tuple(x.expand(n,-1,-1,-1) for x in layer) for layer in past)
                hidden = model.transformer(t, past_key_values=kv, use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[range(n), [len(q)-1 for q in batch]])
                # Compare the unrestricted next token with the best of A through E.
                top = logits.argmax(-1).tolist()
                choice = logits[:,self.labels].argmax(-1).tolist()
                for j, token in enumerate(top):
                    row = self.rows[offset+j]
                    greedy = self.tok.decode([token]).strip()
                    answer = row["answerKey"]
                    forced_answer = "ABCDE"[choice[j]]
                    hits += greedy == answer
                    forced += forced_answer == answer
                    w.writerow([row["id"], answer, token, greedy if greedy in list("ABCDE") else "-", forced_answer])
        print("CSQA", step, hits, forced, len(self.rows), flush=True)


if __name__ == "__main__":
    prepare()
