# Does the order of knowledge edits matter?

CSC 592 · University of Rhode Island

## Overview

This fork uses the authors’ FastEdit code to reproduce part of [Table 2](https://arxiv.org/pdf/2410.18785#page=23) on Mistral-7B and test a separate question on GPT-2 XL. If we teach a model the same 50 facts in different orders, which edits survive?

## Installation

[Follow the setup guide](experiments/README.md#setup) for Linux, Python 3.12 and a CUDA GPU. It includes pinned packages, model and dataset downloads, and a one-edit check. You can inspect the [saved results](results/) without installing anything.

## Reproduction

[Run the Mistral comparison](experiments/README.md#mistral-7b-v01) to apply CounterFact edits one at a time, then evaluate on 1,221 CommonsenseQA questions. The [editing scripts](experiments/) use the authors’ [method implementations](fastedit/methods/) and [hyperparameters](hparams/).

| Mistral-7B v0.1 | Paper | This run |
|---|---:|---:|
| Before editing | 69.53% | 69.29% |
| ROME, 100 edits | 0.00% | 0.08% |
| MEMIT, 100 edits | 31.78% | 55.12% |
| PMET, 100 edits | 0.00% | 69.53% |
| KN, 100 edits | 0.00% | 0.00% |

The [primary scores](results/table2.csv) use the last capital A–E in each response. This can count a letter inside a word. KN also mapped 92 of 100 targets to an unknown token. In a [follow-up test](results/discrepancy_findings.md), switching PMET from right to left padding changed its **20-edit** score from 69.12% to 0%. The table keeps the initial settings.

## Novelty

[Run the order experiment](experiments/README.md#gpt-2-xl) to compare five ROME sequences on GPT-2 XL. Each run starts with fresh weights and uses the same 50 CounterFact records in original order, reverse order or one of three seeded shuffles.

We [score both answers](experiments/run.py) immediately after each edit and again at the 50-edit checkpoint. An edit counts as retained when the model prefers the requested answer over the original both times, using mean log probability per token.

## Results

All 250 edits succeeded immediately. After 50 edits, retention ranged from **37/50 to 44/50** across runs. For [23 of the 50 facts](results/matched_cases.csv), the preferred answer varied with the order.

![Across five runs, retention rose from 64% for the first ten positions to 100% for the last ten.](results/positions.png)

Each group pools ten positions from each run. Earlier edits faced more subsequent updates. The experiment measures answer preference on these prompts, so it cannot establish how often the model would freely generate the requested answer.

[Results by order](results/orders.csv) · [Fact-by-fact chart](results/order.png) · [Position analysis](experiments/sensitivity.py) · [GPT-2 XL benchmark comparison](results/comparison.csv)

## References

[Should We Really Edit Language Models? On the Evaluation of Edited Language Models](https://arxiv.org/abs/2410.18785) (NeurIPS 2024) · [Original repository and instructions](https://github.com/lqinfdim/EditingEvaluation/tree/d4fad5fd0633af07a60e2dd4931bc3ea21f04f32)
