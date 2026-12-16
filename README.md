# Should We Really Edit Language Models? On the Evaluation of Edited Language Models

For my CSC 592 project at the University of Rhode Island, I used the authors’ [FastEdit code](https://github.com/lqinfdim/EditingEvaluation) to reproduce selected experiments from [Li et al. (NeurIPS 2024)](https://arxiv.org/abs/2410.18785). I edited facts in Mistral-7B and tested how well it answered CommonsenseQA questions afterward.

My extension asks whether the order of edits affects which facts a model retains. I used ROME to apply the same 50 CounterFact edits to GPT-2 XL in five different orders.

## Step-by-step guide

1. Check the [system requirements](#system-requirements).
2. [Clone the repository and install the packages](#software-installation).
3. In the same terminal, follow the steps for [GPT-2 XL](#gpt-2-xl-edit-order) or [Mistral-7B](#mistral-7b-reproduction).

## Software installation

Run these commands in Bash from a fresh directory. The scripts read and write files in `work/`.

```bash
git clone https://github.com/SamirShakir94/EditingEvaluation.git
E="$PWD/EditingEvaluation/experiments"
mkdir work && cd work
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r "$E/requirements.txt"
python -m pip check
```

The [requirements file](experiments/requirements.txt) installs the [editing environment](experiments/mistral-edit.txt) with PyTorch 2.5.1, Transformers 4.39.3, NumPy 1.26.4 and PyArrow 18.1.0. Mistral generation uses Transformers 4.48.3 and vLLM 0.7.3 in a [separate environment](experiments/mistral-inference.txt).

## Models and datasets

### GPT-2 XL edit order

Start with a single edit to check the installation. The preparation script downloads GPT-2 XL, CounterFact and WikiText-2.

```bash
python "$E/prepare.py"
python "$E/run.py" --count 1 --out smoke
cat smoke/summary.jsonl
```

Each run starts from fresh weights. The original run continues to 100 edits. The script compares all five orders at 50 edits.

```bash
python "$E/run.py" --count 100 --out runs/base/original
for order in reverse shuffle42 shuffle123 shuffle456; do
  python "$E/run.py" --count 50 --order "$order" --out "runs/extension/$order"
done
python "$E/sensitivity.py" runs summary
```

See `summary/orders.csv` for retention by run and `summary/position_bins.csv` for retention by edit position. Use fresh output directories if you repeat the experiment.

### Mistral-7B reproduction

Follow the [Mistral setup](experiments/README.md#mistral-7b-v01) to download Mistral-7B v0.1, CounterFact and CommonsenseQA. Choose [ROME](experiments/README.md#rome-at-50-edits) or [PMET](experiments/README.md#pmet-at-20-and-100-edits), then [score the predictions](experiments/README.md#check-the-scores). PMET also uses Wikipedia to estimate activation statistics.

## System requirements

Linux, Bash, Git, curl, Python 3.12 with venv and an NVIDIA GPU with a CUDA-compatible driver. I ran GPT-2 XL on an A100 (80 GB) and Mistral on an L40S (48 GB) or A100 (80 GB).
