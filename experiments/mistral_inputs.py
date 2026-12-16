"""Prepare the seven Active-Prompt examples and validate Mistral v0.1."""
from pathlib import Path
import hashlib
import json

REV = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
ACTIVE = "6d3dacdce1bcb39268431f434d31dbfeda5c1eff"
WEIGHT = "model.layers.5.mlp.down_proj.weight"
STEPS = (1, 5, 10, 20, 50, 100)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def get(path, url, expected=None):
    import requests
    path = Path(path)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".tmp")
        with requests.get(url, stream=True, timeout=180) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for block in response.iter_content(1048576):
                    f.write(block)
        tmp.replace(path)
    sha = digest(path)
    if expected and sha != expected:
        raise ValueError(f"Hash mismatch for {path}: {sha}")
    print(path, sha, flush=True)
    return sha


def prompts():
    demos = json.loads(Path("demos7.json").read_text())["prompt"]
    assert len(demos) == 7
    prefix = "".join(x["question"] + " " + x["rationale"] + " The answer is "
                     + x["pred_ans"] + ".\n\n" for x in demos)
    rows = []
    for line in Path("dev7.jsonl").read_text().splitlines():
        r = json.loads(line)
        q = r["question"]
        assert "".join(c["label"] for c in q["choices"]) == "ABCDE"
        options = "".join(f" ({c['label']}) {c['text']}" for c in q["choices"])
        query = "Q: " + q["stem"].strip() + " Answer Choices:" + options + "\nA:"
        # Keep the answer key separate. Only the seven examples include solutions.
        rows.append((r["id"], r["answerKey"], prefix + query))
    assert len(rows) == len({r[0] for r in rows}) == 1221
    return rows


if __name__ == "__main__":
    base = f"https://raw.githubusercontent.com/shizhediao/active-prompt/{ACTIVE}/"
    hashes = {}
    for dest, src, sha in [
        ("dev7.jsonl", "dataset/CSQA/dev_rand_split.jsonl",
         "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a"),
        ("demos7.json", "basic_cot_prompts/csqa_problems",
         "6269c0cbad34de112b4c7fd03eacbd6860d16a68dffe4711b3e4a62e706ec2d5")]:
        hashes[dest] = get(dest, base + src, sha)
    rows = prompts()
    hashes["prompts"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    hashes["counterfact.json"] = digest("counterfact.json")
    Path("mistral").mkdir(exist_ok=True)
    base = f"https://huggingface.co/mistralai/Mistral-7B-v0.1/resolve/{REV}/"
    for name, sha in [
        ("config.json", None), ("tokenizer.model", None), ("tokenizer_config.json", None),
        ("model.safetensors.index.json", None),
        ("model-00001-of-00002.safetensors",
         "9742cb4764964155b7a5f35eefad651f590006091ddeb536863d6c5865cca1b9"),
        ("model-00002-of-00002.safetensors",
         "9bcf56354ec0c68b5f8e97b4f3b02d16af899a65b0868d6dba5a51c1b30f01cb")]:
        hashes[name] = get("mistral/" + name, base + name, sha)
    Path("validated7.json").write_text(json.dumps(dict(model=REV, active=ACTIVE,
                                                      hashes=hashes), indent=2))
