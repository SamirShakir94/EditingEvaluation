"""Sequential ROME. Save the single modified parameter at each Table 2 step."""
from pathlib import Path
import json
import os
import random
import sys
import time

import torch
from safetensors.torch import save_file
from run import ROOT, AutoTokenizer, AutoModelForCausalLM, ROMEHyperParams
from run import apply_rome_to_model, request, rome_main
from mistral_inputs import WEIGHT, STEPS, digest


def main(out):
    easy = os.getenv("EASY_SPLIT") == "1"
    seed = 42 if easy else 592
    random.seed(seed)
    torch.manual_seed(seed)
    config = ROOT / "hparams/ROME/mistral-7b.yaml"
    hp = ROMEHyperParams.from_hparams(str(config))
    assert hp.layers == [5] and hp.rewrite_module_tmp.format(5) + ".weight" == WEIGHT
    records = json.loads(Path("counterfact.json").read_text())[:100]
    if easy:
        full = json.loads(Path("counterfact.json").read_text())
        records = [full[i] for i in json.loads(Path(__file__).with_name("easyedit_ids.json").read_text())][:50]
    assert len({r["case_id"] for r in records}) == (50 if easy else 100)
    tok = AutoTokenizer.from_pretrained("mistral", local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        "mistral", torch_dtype=torch.float32, local_files_only=True,
        use_safetensors=True).eval().cuda()
    model.requires_grad_(False)
    model.config._name_or_path = hp.model_name
    weight = model.get_parameter(WEIGHT)
    meta = dict(seed=seed, easy_split=easy, config=digest(config), case_ids=[r["case_id"] for r in records],
                weight=WEIGHT, dtype=str(weight.dtype), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, snapshots={})
    start = time.monotonic()
    for n, row in enumerate(records, 1):
        before = weight.detach().clone()
        # ROME makes a rank-one update to the layer 5 MLP output matrix.
        # Saving that matrix is enough to replay this checkpoint on the base model.
        apply_rome_to_model(model, tok, [request(row)], hp)
        change = torch.linalg.vector_norm(weight - before).item()
        assert 0 < change < float("inf"), (n, change)
        print("EDIT", n, row["case_id"], change, round(time.monotonic()-start, 1), flush=True)
        if n in ((50,) if easy else STEPS):
            path = out / f"layer-{n}.safetensors"
            save_file({WEIGHT: weight.detach().cpu().contiguous()}, str(path))
            meta["snapshots"][n] = digest(path)
            (out / "edits.json").write_text(json.dumps(meta, indent=2))
            if n == 1:
                (out / "contexts.json").write_text(json.dumps(rome_main.CONTEXT_TEMPLATES_CACHE))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
