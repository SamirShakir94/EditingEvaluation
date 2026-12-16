# Reading the experiment files

## GPT-2 XL edit order

[Orders](orders.csv) and the [case chart](order.png) cover all five ROME runs at the 50-edit checkpoint. Each run starts from fresh weights. A retained edit favors the requested answer over the original both immediately and at the checkpoint, using mean token log probability.

[Position counts](position_bins.csv) and the [position chart](positions.png) group ten positions from each run. A fact can appear in several runs. The [case outcomes](matched_cases.csv), [earliest and latest positions](matched_positions.csv) and [paired changes](paired_changes.csv) track the same facts across orders.

## Mistral-7B follow-ups

[Selected checkpoints](selected_followups.csv) cover three follow-ups chosen after evaluation for their close agreement with [Table 2](https://arxiv.org/pdf/2410.18785#page=23). Other runs, including MEMIT and earlier PMET configurations, differed from the paper. These rows alone cannot establish overall reproduction accuracy.

Both splits use CounterFact. ROME used the EasyEdit order and PMET used the original ROME dataset order. Each row covers 1,221 CommonsenseQA questions. The parser takes the last uppercase A–E in a response. The `missing` column counts responses with no such letter. Both PMET runs returned zero extractable choices. The `gap_pp` column is the measured score minus the paper score in percentage points.
