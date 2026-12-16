"""Seven-shot CSQA generation with vLLM 0.7.3, single GPU, v0 engine."""
import csv
import gzip
import os
import json
from pathlib import Path
import re
import sys
import time

from mistral_inputs import prompts, STEPS, WEIGHT, digest


def parse(text):
    # A stray capital in a word like Dutch can score as D. Keep the explicit
    # answer separately so we can spot this when generation breaks down.
    letters = re.findall("[A-E]", text)
    explicit = re.findall(r"(?i:\banswer is)\s*\(?([A-E])\b", text)
    return (letters or [""])[-1], (explicit or [""])[-1]


def evaluate(out, steps):
    import torch
    from safetensors.torch import load_file
    from vllm import LLM, SamplingParams

    rows = prompts()
    engine = LLM(model=str(Path("mistral").resolve()), dtype="bfloat16",
                 enforce_eager=True, enable_prefix_caching=True, disable_sliding_window=True, seed=592,
                 max_model_len=2048, max_num_seqs=128, gpu_memory_utilization=0.87)
    params = SamplingParams(temperature=0, max_tokens=256, stop=["\n"])
    queries = [r[2] for r in rows]
    for step in steps:
        start = time.monotonic()
        if step:
            # No attention state from a different weight snapshot may be reused.
            if not engine.llm_engine.reset_prefix_cache():
                raise RuntimeError('Failed to clear prior checkpoint cache')
            path = Path(os.environ.get("SNAPSHOTS", out)) / f"layer-{step}.safetensors"
            meta = json.loads((out / "edits.json").read_text())
            assert digest(path) == meta["snapshots"][str(step)]
            model = engine.llm_engine.model_executor.driver_worker.model_runner.model
            tensors = load_file(str(path))
            assert sorted(tensors) == sorted(meta.get("weights", [WEIGHT]))
            with torch.inference_mode():
                for name, tensor in tensors.items():
                    weight = model.get_parameter(name)
                    source = tensor.to(weight)
                    assert source.shape == weight.shape
                    weight.copy_(source)
                    assert torch.equal(weight, source)
                torch.cuda.synchronize()
            del tensors
        print("GENERATING", step, flush=True)
        answers = engine.generate(queries, params, use_tqdm=False)
        assert len(answers) == len(rows)
        scores = []
        with gzip.open(out / f"raw-{step}.jsonl.gz", "wt", encoding="utf8") as stream:
            for (qid, gold, prompt), answer in zip(rows, answers):
                assert answer.prompt == prompt
                result = answer.outputs[0]
                print(json.dumps([qid, result.text]), file=stream)
                pred, strict = parse(result.text)
                scores.append(dict(id=qid, gold=gold, pred=pred, strict=strict,
                                   tokens=len(result.token_ids), finish=result.finish_reason))
        with (out / f"qa-{step}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
        print("SCORED", step, len(scores),
              *(sum(r[k] == r["gold"] for r in scores) for k in ("pred", "strict")),
              round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    mode = sys.argv[2]
    steps = {"edited": STEPS, "MEMIT": STEPS, "PMET": STEPS, "KN": (10, 50, 100)}
    if os.getenv("ORIGINAL_SOLVE") == "1" or os.getenv("PMET_CHECK"):
        steps.update(PMET=(10, 20), MEMIT=(100,))
    # Use the saved steps for diagnostic runs with a single checkpoint.
    if mode in steps and (os.getenv("MEMIT_CHECK") or os.getenv("PMET_CHECK")):
        meta = json.loads((Path(sys.argv[1]) / "edits.json").read_text())
        steps[mode] = tuple(sorted(map(int, meta["snapshots"])))
    evaluate(Path(sys.argv[1]), steps[mode] if mode in steps else [int(mode)])
