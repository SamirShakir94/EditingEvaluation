# Why the Mistral results changed

Follow-up to [Table 2](https://arxiv.org/pdf/2410.18785#page=23), Mistral-7B-v0.1, CounterFact edits and all 1,221 CommonsenseQA development questions. The [initial scores](table2.csv) are preserved separately from the [13 completed follow-ups](diagnostics.csv). Percentages below use the last uppercase A–E anywhere in the output unless stated otherwise.

## PMET and padding

Our initial runner forced right padding for every editor and used seed 592. The [released editor](https://github.com/lqinfdim/EditingEvaluation/blob/d4fad5fd0633af07a60e2dd4931bc3ea21f04f32/fastedit/editors/editor.py#L123-L128) leaves PMET at the tokenizer default, measured as left on our model. The [code sets seed 42](https://github.com/lqinfdim/EditingEvaluation/blob/d4fad5fd0633af07a60e2dd4931bc3ea21f04f32/fastedit/editors/editor.py#L51). These defaults do not establish the authors' exact run configuration.

| PMET at 20 edits, same L40S GPU model | Accuracy |
|---|---:|
| Original control, repeated | 69.12% |
| Change seed alone to 42 | 69.29% |
| Omit initial target special token alone | 69.78% |
| Reverse edit order alone | 69.62% |
| Change padding alone to left | 0.00% |
| Left padding with original control context templates frozen | 0.00% |
| Paper | 0.00% |

Control predictions matched the initial run byte for byte at 10 and 20 edits. The frozen test reused the exact same context templates as the control. All 1,221 outputs in that test lacked an extractable choice. Padding was sufficient to cause the collapse here.

The likely mechanism is [PMET's position calculation](https://github.com/lqinfdim/EditingEvaluation/blob/d4fad5fd0633af07a60e2dd4931bc3ea21f04f32/fastedit/methods/pmet/compute_zs.py#L61-L117). Left padding adds filler before shorter prompts. The code uses positions that omit this offset. In the [position audit](../experiments/padding_audit.py) of 20 facts with six prompts each, subject and target positions shifted on 100/120 rows with left padding versus 0/120 with right padding. Subject positions landed inside padding on 33 rows at seed 592 and 48 at seed 42. We did not separately repair each index to isolate its effect.

With left padding and seed 42, PMET at 10 edits scored 28.09% versus 37.92% in the paper. At 20 and 100 it scored zero. At 50 the parser returned A for every question (19.57%), including from repetitive text like AdAdAd. No output contained an explicit answer at 50.

## MEMIT and scoring

At 100 edits the paper reports 31.78%. With the original facts, seed 592 gave 55.12% and reversing their order gave 51.02%. Changing just the seed to 42 gave 20.48%. All 1,221 outputs hit the token limit and none matched the explicit answer pattern. The parser extracted D 1,217 times, including from Dutch in repetitive text, and found no choice four times. The resulting 250 correct guesses provide no evidence of successful reasoning. See the [two extraction rules](../experiments/mistral_eval.py#L14-L17).

## Edit selection and ROME

The [upstream loader](https://github.com/lqinfdim/EditingEvaluation/blob/d4fad5fd0633af07a60e2dd4931bc3ea21f04f32/fastedit/dataset/counterfact.py#L23-L55) takes the first records from counterfact-edit.json. The [EasyEdit file](https://drive.google.com/file/d/1WRo2SqqgNtZF11Vq0sF5nL_-bHi18Wi4/view) shares only 39 of its first 100 fact IDs with our raw CounterFact slice. We [verified](../experiments/verify_split.py) all 100 by ID, prompt, subject and old/new targets.

Using EasyEdit, seed 42 and an A100 brought ROME at 50 edits from 47.91% to 42.42% (paper 41.85%). Since three factors changed, the improvement cannot be assigned to one. PMET with this split and left padding scored 69.45% at 10 edits and zero at 20. We stopped the EasyEdit MEMIT run after 37 edits before scheduled maintenance. It produced no score.

The [dense solver checks](dense_checks.csv) retained the initial discrepancies. The authors' exact edit file, evaluation parser and run settings remain unverified ([upstream discussion](https://github.com/lqinfdim/EditingEvaluation/issues/1)). These experiments explain sensitivity in our reproduction. They cannot establish why the authors obtained each number or distinguish loss of reasoning from failure to generate usable answers.
