"""Run an additional Table 2 editor on a fresh base model."""
from pathlib import Path
import json
import os
import random
import sys
import time
import torch
from safetensors.torch import save_file
from run import ROOT, AutoTokenizer, AutoModelForCausalLM, request
from mistral_inputs import STEPS, digest
from run import preferences


def main(method, out):
    easy = os.getenv("EASY_SPLIT") == "1"
    direct = os.getenv("ORIGINAL_SOLVE") == "1"
    limit = 20 if direct and method == "PMET" else 100
    if method == "KN":
        from fastedit.methods.kn import KNHyperParams as Params, apply_kn_to_model as edit
    elif method == "MEMIT":
        from fastedit.methods.memit import MEMITHyperParams as Params, apply_memit_to_model as edit
    elif method == "PMET":
        from fastedit.methods.pmet import PMETHyperParams as Params, apply_pmet_to_model as edit
    else:
        raise ValueError(method)
    diagnostic = os.getenv("PMET_CHECK") or os.getenv("MEMIT_CHECK")
    if diagnostic:
        assert method in ("PMET", "MEMIT") and not direct
        assert diagnostic in ("seed42", "reverse", "no_bos", "left", "control", "released", "released50", "released100")
        limit = 20 if method == "PMET" else 100
    if diagnostic in ("released50", "released100"):
        limit = int(diagnostic[8:])
    seed = 42 if easy or diagnostic in ("seed42", "released", "released50", "released100") else 592
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = ROOT / f"hparams/{method}/mistral-7b.yaml"
    hp = Params.from_hparams(str(cfg))
    if method != "KN":
        hp.stats_dir = "stats"
        # MEMIT spreads an update across layers. PMET optimizes attention and
        # MLP targets, then writes the MLP weights. Both reuse Wikipedia statistics.
        hp.fixed_moments = not direct
        assert hp.layers == [4, 5, 6, 7, 8]
        for layer in hp.layers:
            p = Path(hp.stats_dir) / hp.model_name.replace("/", "_") / "wikipedia_stats"
            assert (p / f"model.layers.{layer}.mlp.down_proj_float32_mom2_100000.npz").exists()
    records = json.loads(Path("counterfact.json").read_text())[:100]
    if easy:
        ids = json.loads(Path(__file__).with_name("easyedit_ids.json").read_text())
        full = json.loads(Path("counterfact.json").read_text())
        records = [full[i] for i in ids]
        assert [r["case_id"] for r in records] == ids
    tok = AutoTokenizer.from_pretrained("mistral", local_files_only=True)
    tok.pad_token = tok.eos_token
    print("TOKENIZER", type(tok).__name__, tok.padding_side, flush=True)
    # The 'released' runs keep Mistral's default left padding for PMET.
    # The original comparison used right padding for every method.
    tok.padding_side = "left" if diagnostic in ("left", "released", "released50", "released100") else "right"
    if diagnostic == "reverse":
        # Slice first so reversing a 20-edit run still uses the same 20 facts.
        records = records[:limit][::-1]
    if diagnostic == "no_bos":
        hp.omit_target_bos = True
    model = AutoModelForCausalLM.from_pretrained(
        "mistral", torch_dtype=torch.float32, local_files_only=True,
        use_safetensors=True).eval().cuda()
    model.requires_grad_(False)
    model.config._name_or_path = hp.model_name
    layers = range(32) if method == "KN" else hp.layers
    params = {k: model.get_parameter(k) for k in
              (f"model.layers.{i}.mlp.down_proj.weight" for i in layers)}
    meta = dict(easy_split=easy, method=method, seed=seed, diagnostic=diagnostic, config=digest(cfg), case_ids=[r["case_id"] for r in records[:limit]],
                weights=list(params), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                snapshots={}, updates=[], unknown_targets=[])
    if direct or diagnostic:
        meta["original_solve"] = direct
        pairs = []
        for row in records[:limit]:
            r = row["requested_rewrite"]
            prefix = tok.encode(r["prompt"].format(r["subject"]))
            for key in ("target_new", "target_true"):
                pairs.append((prefix, tok.encode(r[key]["str"], add_special_tokens=False)))
        meta["before"] = preferences(model, tok, pairs)
    start = time.monotonic()
    for n, row in enumerate(records[:limit], 1):
        item = request(row)
        item["case_id"] = row["case_id"]
        if method == "KN":
            item["prompt"] = item["prompt"].format(item["subject"])
            item["ground_truth"] = row["requested_rewrite"]["target_true"]["str"]
            # KN selects neurons by attribution. Its single-token lookup can map
            # a whole answer to the unknown token, so record these cases separately.
            if tok.convert_tokens_to_ids(item["target_new"]) == tok.unk_token_id:
                meta["unknown_targets"].append(n)
        versions = [w._version for w in params.values()]
        edit(model, tok, [item], hp)
        changed = sum(w._version != v for w, v in zip(params.values(), versions))
        meta["updates"].append(changed)
        print("EDIT", n, changed, round(time.monotonic()-start, 1), flush=True)
        if (direct or diagnostic) and n == limit:
            meta["after"] = preferences(model, tok, pairs)
        save_steps = (10, 50, 100) if method == "KN" else STEPS
        if direct or diagnostic:
            save_steps = (10, 20) if method == "PMET" else (100,)
        if diagnostic in ("released50", "released100"):
            save_steps = (limit,)
        if n in save_steps:
            path = Path(os.environ["SNAPSHOTS"]) / f"layer-{n}.safetensors"
            tensors = {k: w.detach().bfloat16().cpu().contiguous() for k, w in params.items()}
            assert all(torch.isfinite(t).all() for t in tensors.values())
            save_file(tensors, str(path))
            del tensors
            meta["snapshots"][n] = digest(path)
            (out / "edits.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
