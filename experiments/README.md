# Running the experiments

Use Linux, Bash, Git, Python 3.12 with venv, and a CUDA GPU. The Mistral runs used a 48 GB L40S or 80 GB A100. Allow space for model weights, intermediate snapshots and, for MEMIT and PMET on Mistral, a Wikipedia download. No Unity account is needed for these commands.

## Setup

Run in a fresh directory. Keep the same shell open so `E` points to the scripts. Each experiment writes under `work/`, outside the clone. Use a fresh output directory when repeating a run.

```bash
git clone https://github.com/SamirShakir94/EditingEvaluation.git
E="$PWD/EditingEvaluation/experiments"
mkdir work && cd work
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r "$E/mistral-edit.txt"
python -m pip check
python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

The editing environment includes the [GPT-2 XL packages](unity-freeze.txt) plus the tokenizer and KN dependencies. For GPT-2 XL alone, you can install `unity-freeze.txt` instead. Use a separate environment for Mistral generation because vLLM uses a different Transformers version.

## GPT-2 XL

Download GPT-2 XL, CounterFact and WikiText-2. Try one edit first. Check `smoke/summary.jsonl` for the baseline and the first edit.

```bash
python "$E/prepare.py"
python "$E/run.py" --count 1 --out smoke
```

**Order experiment.** The original run supplies the 50-edit checkpoint and continues to 100. Each other run starts from fresh weights. Keep all five runs on the same Git revision.

```bash
python "$E/run.py" --count 100 --out runs/base/original
for order in reverse shuffle42 shuffle123 shuffle456; do
  python "$E/run.py" --count 50 --order "$order" --out "runs/extension/$order"
done
python "$E/sensitivity.py" runs summary
```

Check `summary/orders.csv` for the retained count in each run and `summary/position_bins.csv` for the pooled counts. The final comparison uses step 50 throughout.

**Optional ROME and MEMIT comparison.** Download the Wikipedia statistics and CommonsenseQA inputs. This probe compares the next token with the best answer restricted to A through E.

```bash
python "$E/stats.py"
python "$E/commonsense.py"
for method in ROME MEMIT; do
  python "$E/run.py" --method "$method" --count 100 --csqa --out "probe/$method"
done
python "$E/compare.py" probe/ROME probe/MEMIT > comparison.csv
```

## Mistral-7B v0.1

Start from Setup. Fetch CounterFact if you skipped GPT-2 XL. The input script downloads the model and seven worked examples and checks the evaluation prompts.

```bash
test -f counterfact.json || curl -fL https://rome.baulab.info/data/dsets/counterfact.json -o counterfact.json
python "$E/mistral_inputs.py"
python3.12 -m venv infer7
infer7/bin/python -m pip install -r "$E/mistral-inference.txt"
infer7/bin/python -m pip check
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
```

### ROME at 50 edits

Use the EasyEdit ordering of CounterFact records, seed 42 and right padding. The [case IDs](easyedit_ids.json) select the records from the raw download. Run the following commands after the Mistral setup above.

```bash
mkdir rome50
cp validated7.json rome50/
EASY_SPLIT=1 python "$E/mistral_edit.py" rome50
infer7/bin/python "$E/mistral_eval.py" rome50 50
```

### PMET at 20 and 100 edits

Prepare the Wikipedia statistics once. The original tests used an L40S for PMET and an A100 for ROME.

```bash
curl -fL https://huggingface.co/datasets/SamuelYang/wikipedia_20200501.en/resolve/f8ad15cc0cd358256733bf541c06f7571c894a20/wikipedia-train.arrow -o wiki.arrow
python "$E/wiki7.py" wiki.arrow
python "$E/moments7.py"
```

Start two independent runs. The `released` and `released100` settings select seed 42 and left padding. The numeric evaluation argument selects one checkpoint from each run.

```bash
for step in 20 100; do
  out="pmet$step"
  mkdir "$out"
  cp validated7.json "$out/"
  mode=released
  if [ "$step" = 100 ]; then mode=released100; fi
  EASY_SPLIT=0 PMET_CHECK="$mode" SNAPSHOTS="$PWD/$out" python "$E/mistral_more.py" PMET "$out"
  infer7/bin/python "$E/mistral_eval.py" "$out" "$step"
done
```

### Check the scores

Each evaluation prints `SCORED`, the edit count, question count, two correct counts and elapsed seconds. To calculate accuracy from the saved predictions, run this in the same working directory. It skips any checkpoints you did not run.

```bash
python - <<'PY'
import csv
from pathlib import Path

for folder, step in [("rome50", 50), ("pmet20", 20), ("pmet100", 100)]:
    path = Path(folder) / f"qa-{step}.csv"
    if path.exists():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1221
        for field in ("pred", "strict"):
            hits = sum(row[field] == row["gold"] for row in rows)
            print(folder, field, f"{hits}/{len(rows)}", f"{hits/len(rows):.2%}")
PY
```

The README reports `pred`, the last capital A–E in the output. This rule can count a letter inside a word. The `strict` column requires an explicit answer such as “The answer is B”. Inspect `raw-*.jsonl.gz` to see what the model generated.

<details>
<summary>Optional full sweep with the default settings</summary>

Run after Mistral setup and Wikipedia preparation. This uses seed 592, raw CounterFact and right padding. Keep these outputs separate from the follow-ups above.

```bash
mkdir ROME
cp validated7.json ROME/
infer7/bin/python "$E/mistral_eval.py" ROME 0
python "$E/mistral_edit.py" ROME
infer7/bin/python "$E/mistral_eval.py" ROME edited
python "$E/table2.py" rome.csv --ROME ROME
```

```bash
for method in KN MEMIT PMET; do
  mkdir "$method"
  cp validated7.json "$method/"
  export SNAPSHOTS="$PWD/$method"
  python "$E/mistral_more.py" "$method" "$method"
  infer7/bin/python "$E/mistral_eval.py" "$method" "$method"
done
unset SNAPSHOTS
python "$E/table2.py" table2.csv --ROME ROME --KN KN --MEMIT MEMIT --PMET PMET
```

Omit flags for methods you skipped. Keep ROME for the baseline. Each folder contains raw generations, per-question predictions and edit metadata. The final table checks the question IDs and rescoring against the saved text. These commands reproduce the primary settings. See the [follow-up tests](../results/discrepancy_findings.md) for changes to padding, seed and fact selection.

</details>
