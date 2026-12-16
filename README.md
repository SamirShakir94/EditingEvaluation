# How to run the knowledge editing experiments

This CSC 592 project uses [FastEdit](https://github.com/lqinfdim/EditingEvaluation) from [Should We Really Edit Language Models?](https://arxiv.org/abs/2410.18785). Choose the GPT-2 XL edit-order experiment or the Mistral-7B reproduction after setup.

## 1. Check the requirements

Use Linux, Bash, Git, curl, Python 3.12 with venv, and an NVIDIA GPU with a CUDA-compatible driver. For Mistral we used a 48 GB L40S or an 80 GB A100.

| Environment | Key versions | Full package list |
|---|---|---|
| GPT-2 XL and Mistral editing | PyTorch 2.5.1, Transformers 4.39.3, NumPy 1.26.4, PyArrow 18.1.0 | [Editing packages](experiments/mistral-edit.txt) |
| Mistral generation only | PyTorch 2.5.1, Transformers 4.48.3, vLLM 0.7.3 | [Inference packages](experiments/mistral-inference.txt) |

## 2. Clone and install

Run these commands in a new directory. The [requirements file](experiments/requirements.txt) installs the pinned editing packages. Keep the same terminal open so `$E` points to the scripts.

```bash
git clone https://github.com/SamirShakir94/EditingEvaluation.git
E="$PWD/EditingEvaluation/experiments"
mkdir work && cd work
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r "$E/requirements.txt"
python -m pip check
python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

The last command should print your GPU name. Downloads and generated files stay in `work/`.

## 3. Choose an experiment

### A. GPT-2 XL edit order

Download GPT-2 XL, CounterFact and WikiText-2. Test one ROME edit before starting the full run.

```bash
python "$E/prepare.py"
python "$E/run.py" --count 1 --out smoke
cat smoke/summary.jsonl
```

Run the same 50 facts in five orders. Each command loads fresh weights. The original run continues to 100 edits for a separate comparison. The order analysis reads its 50-edit checkpoint.

```bash
python "$E/run.py" --count 100 --out runs/base/original
for order in reverse shuffle42 shuffle123 shuffle456; do
  python "$E/run.py" --count 50 --order "$order" --out "runs/extension/$order"
done
python "$E/sensitivity.py" runs summary
```

Open `summary/orders.csv` for the per-run counts and `summary/position_bins.csv` for counts grouped by edit position. Use fresh output directories for repeat runs.

### B. Mistral-7B reproduction

Continue in `work/` with the [Mistral setup](experiments/README.md#mistral-7b-v01). It creates a second environment for generation because the Transformers versions differ. Then choose [ROME](experiments/README.md#rome-at-50-edits) or [PMET](experiments/README.md#pmet-at-20-and-100-edits) and [score the predictions](experiments/README.md#check-the-scores).
