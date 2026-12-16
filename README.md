# Running knowledge editing experiments

CSC 592 · University of Rhode Island · Fork of [EditingEvaluation](https://github.com/lqinfdim/EditingEvaluation)

Use this repository to test how edit order affects GPT-2 XL or reproduce selected Mistral-7B results from [Table 2 of the paper](https://arxiv.org/pdf/2410.18785#page=23). Both experiments use CounterFact and the authors’ [FastEdit implementations](fastedit/methods/).

## Quick start

Use Linux with Bash, Git, Python 3.12, venv and a CUDA GPU. Start in a fresh directory. The commands keep downloads and outputs in `work/`, outside the repository.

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

Keep this shell open. For Mistral only, skip to the [Mistral instructions](experiments/README.md#mistral-7b-v01).

## Run the edit-order experiment

Download GPT-2 XL, CounterFact and WikiText-2. Run one ROME edit to check the setup. The two records in `smoke/summary.jsonl` show the model before and after that edit.

```bash
python "$E/prepare.py"
python "$E/run.py" --count 1 --out smoke
cat smoke/summary.jsonl
```

Start from fresh weights for each order. The original run continues to 100 edits for a separate comparison. The analysis uses its **50-edit checkpoint** so all five runs include the same 50 facts.

```bash
python "$E/run.py" --count 100 --out runs/base/original
for order in reverse shuffle42 shuffle123 shuffle456; do
  python "$E/run.py" --count 50 --order "$order" --out "runs/extension/$order"
done
python "$E/sensitivity.py" runs summary
cat summary/position_bins.csv
```

Open [orders.csv](results/orders.csv) to compare runs or [position_bins.csv](results/position_bins.csv) to compare editing positions. An edit counts as retained if the requested answer scores higher than the original immediately and again after 50 edits. We compare mean log probability per token.

Across the five runs, **32 of 50** edits in the first ten positions survived, compared with **50 of 50** in the last ten. Each group includes ten observations per run. [View the position chart](results/positions.png).

## Run the Mistral follow-ups

[Prepare Mistral and run ROME or PMET](experiments/README.md#mistral-7b-v01). The guide includes the separate inference environment, checkpoint settings and scoring commands.

| Selected CommonsenseQA checkpoints | Paper | Follow-up |
|---|---:|---:|
| ROME, 50 edits | 41.85% | 42.42% |
| PMET, 20 edits | 0.00% | 0.00% |
| PMET, 100 edits | 0.00% | 0.00% |

Both methods used seed 42. ROME used the EasyEdit fact order and PMET used raw CounterFact with left padding. At both PMET checkpoints, the parser found no answer choice in any of the 1,221 responses. Other checkpoints and methods differed from the paper. See the [full follow-up data](results/diagnostics.csv) for context.
