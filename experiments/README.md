# Experiment commands

Complete [steps 1 and 2](../README.md#1-check-the-requirements) first. Run these commands in the same Bash session from the work directory with the editing environment active. Use a fresh output directory for each run.

## Mistral-7B v0.1

Fetch CounterFact if you skipped GPT-2 XL. The input script downloads the model and seven worked examples and checks the evaluation prompts.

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

The `pred` column uses the last capital A–E in the output. This rule can count a letter inside a word. The `strict` column requires an explicit answer such as “The answer is B”. Inspect `raw-*.jsonl.gz` to see what the model generated.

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

Omit flags for methods you skipped. Keep ROME for the baseline. Each folder contains raw generations, per-question predictions and edit metadata. The final table checks the question IDs and rescoring against the saved text.

</details>

## Optional GPT-2 XL comparison

Run the [GPT-2 XL download step](../README.md#a-gpt-2-xl-edit-order) first. Download the Wikipedia statistics and CommonsenseQA inputs. This probe compares the next token with the best answer restricted to A through E.

```bash
python "$E/stats.py"
python "$E/commonsense.py"
for method in ROME MEMIT; do
  python "$E/run.py" --method "$method" --count 100 --csqa --out "probe/$method"
done
python "$E/compare.py" probe/ROME probe/MEMIT > comparison.csv
```
