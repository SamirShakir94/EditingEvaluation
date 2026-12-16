"""Collect shared MEMIT and PMET second moments in one pass through layers 0-8."""
from pathlib import Path
import json
import time
import torch
import pyarrow.parquet as pq
from run import AutoModelForCausalLM
from fastedit.util.runningstats import CombinedStat, SecondMoment, save_cached_state
from mistral_inputs import digest

layers = range(4, 9)
folder = Path("stats/mistralai_Mistral-7B-v0.1/wikipedia_stats")
folder.mkdir(exist_ok=True, parents=True)
meta = json.loads(Path("wiki7.json").read_text())
assert digest("wiki7.parquet") == meta["sha"]
articles = pq.read_table("wiki7.parquet", columns=["tokens"])["tokens"].to_pylist()
assert len(articles) == 100000
# All examples are right padded. Causal attention never sees padding at a valid token.
articles.sort(key=len, reverse=True)
torch.backends.cuda.matmul.allow_tf32 = True
model = AutoModelForCausalLM.from_pretrained(
    "mistral", local_files_only=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="sdpa").model
model.layers = model.layers[:9]
model.eval().requires_grad_(False).cuda()
stats = {i: CombinedStat(mom2=SecondMoment()) for i in layers}
start = 0
if Path("progress7.json").exists():
    progress = json.loads(Path("progress7.json").read_text())
    assert progress["source"] == meta["sha"]
    start = progress["done"]
    for i in layers:
        stats[i].load(f"stats/partial7-{start}-{i}.npz")
        stats[i].mom2.to_("cuda")


def capture(i):
    def hook(module, inputs):
        x = inputs[0].reshape(-1, 14336).index_select(0, indices).float()
        stat = stats[i].mom2
        if stat.mom2 is None:
            stat.mom2 = x.new_zeros(14336, 14336)
        # Sum X.T @ X across batches so each real token has equal weight.
        stat.mom2.addmm_(x.T, x)
        stat.count += len(x)
    return hook


for i in layers:
    model.layers[i].mlp.down_proj.register_forward_pre_hook(capture(i))
begin = time.monotonic()
checkpoint = start
with torch.inference_mode():
    while start < len(articles):
        n = min(12288 // len(articles[start]), 500 - start % 500)
        batch = [torch.tensor(t, dtype=torch.long) for t in articles[start:start+n]]
        ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        lengths = torch.tensor([len(t) for t in batch])
        mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
        indices = mask.flatten().nonzero().flatten().cuda()
        model(input_ids=ids.cuda(), use_cache=False)
        start += len(batch)
        if start % 500 == 0 or start < 12:
            torch.cuda.synchronize()
            print("ARTICLES", start, "TOKENS", stats[4].mom2.count,
                  "SECONDS", round(time.monotonic() - begin, 1), flush=True)
        if start in (500, 10000, 35000, 65000, 90000):
            for i in layers:
                stats[i].save(f"stats/partial7-{start}-{i}.npz")
            tmp = Path("progress7.tmp")
            tmp.write_text(json.dumps(dict(source=meta["sha"], done=start)))
            tmp.replace("progress7.json")
            if checkpoint:
                for i in layers:
                    Path(f"stats/partial7-{checkpoint}-{i}.npz").unlink()
            checkpoint = start
hashes = {}
for i, obj in stats.items():
    assert obj.mom2.count == meta["tokens"] and torch.isfinite(obj.mom2.mom2).all()
    path = folder / f"model.layers.{i}.mlp.down_proj_float32_mom2_100000.npz"
    save_cached_state(str(path), obj, {"sample_size": 100000})
    hashes[path.name] = digest(path)
    print(path, hashes[path.name], flush=True)
Path("moments7.json").write_text(json.dumps(dict(source=meta, hashes=hashes,
    forward="BF16", accumulation="FP32 with TF32 enabled", gpu=torch.cuda.get_device_name()), indent=2))
