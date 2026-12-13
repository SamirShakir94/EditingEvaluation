"""Verify EasyEdit's public CounterFact edit file against raw ROME records."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

# EasyEdit public archive https://drive.google.com/file/d/1WRo2SqqgNtZF11Vq0sF5nL_-bHi18Wi4/view
archive, raw = map(Path, sys.argv[1:])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "11466c7b2e6b724218f4df03e6ae566879a0ecdabdaf57e7f8c78c62020b8d83"
assert hashlib.sha256(raw.read_bytes()).hexdigest() == "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
with zipfile.ZipFile(archive) as z:
    sample = json.loads(z.read("data/counterfact/counterfact-edit.json"))[:100]
records = json.loads(raw.read_bytes())
ids = [row["case_id"] for row in sample]
assert ids == json.loads(Path(__file__).with_name("easyedit_ids.json").read_text())
for row in sample:
    r = records[row["case_id"]]["requested_rewrite"]
    assert (row["prompt"], row["subject"], row["target_new"], row["ground_truth"]) == (
        r["prompt"].format(r["subject"]), r["subject"], r["target_new"]["str"], r["target_true"]["str"])
for n in (10, 20, 50, 100):
    print(n, len(set(ids[:n]).intersection(range(n))), "shared IDs")
