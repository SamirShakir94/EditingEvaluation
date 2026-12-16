"""Check PMET indices against actual padded input positions without changing training."""
import ast
import json
from pathlib import Path
from run import AutoTokenizer, request
from fastedit.methods.pmet.compute_zs import find_fact_lookup_idx

tok = AutoTokenizer.from_pretrained("mistral", local_files_only=True)
tok.pad_token = tok.eos_token
print("Native tokenizer", type(tok).__name__, tok.padding_side)
data = json.loads(Path("counterfact.json").read_text())[:20]
for job, side in ((3135268, "right"), (3135272, "left"), (3135281, "left")):
    with open(f"diag-{job}.log") as stream:
        line = next(s for s in stream if s.startswith("Cached context templates "))
    templates = ast.literal_eval(line.split("templates ", 1)[1])
    tok.padding_side = side
    shifted = padding = total = clean_pad = labels_shifted = 0
    for row in data:
        item = request(row)
        target = tok.encode(item["target_new"])
        prompts = [c.format(item["prompt"]) + tok.decode(target[:-1])
                   for group in templates for c in group] + ["{} is a"]
        subject = item["subject"]
        batch = tok([p.format(subject) for p in prompts], padding=True)
        for i, p in enumerate(prompts[:-1]):
            mask = batch["attention_mask"][i]
            index = find_fact_lookup_idx(p, subject, tok, "subject_last", verbose=False)
            # The lookup uses the prompt alone. In the batch its position is index + offset.
            offset = mask.index(1)
            shifted += int(offset != 0)
            padding += int(mask[index] == 0)
            clean_pad += int(i == 0 and mask[index] == 0)
            labels_shifted += int(sum(mask) != len(mask) and side == "left")
            total += 1
    print(job, side, dict(rewrite_rows=total, shifted=shifted, in_padding=padding,
                          bare_prompt_in_padding=clean_pad, targets_shifted=labels_shifted))
