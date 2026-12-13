"""Tokenize the upstream sampler's 100k articles from Wikipedia 20200501.en."""
from pathlib import Path
import json
import random
import sys
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from mistral_inputs import digest

# https://huggingface.co/datasets/SamuelYang/wikipedia_20200501.en/resolve/f8ad15cc0cd358256733bf541c06f7571c894a20/wikipedia-train.arrow
sha = "2185d0194c1cf91102164bf816d7a84b5e86822e5ae293ff11009c5bde9b80ca"
assert digest(sys.argv[1]) == sha
with pa.memory_map(sys.argv[1], "r") as f:
    data = pa.ipc.open_stream(f).read_all()
    print(data.schema.names, len(data), flush=True)
    assert len(data) == 6078422
    ids = list(range(len(data)))
    random.Random(1).shuffle(ids)
    ids = ids[:100000]
    texts = data.select(["text"]).take(pa.array(ids))["text"]
    tok = AutoTokenizer.from_pretrained("mistral", local_files_only=True)
    tokens = []
    for i in range(0, len(ids), 500):
        tokens.extend(tok(texts.slice(i, 500).to_pylist(), max_length=4096,
                          truncation=True, return_attention_mask=False)["input_ids"])
        if i % 10000 == 0:
            print(i, flush=True)
    table = pa.table({"id": ids, "tokens": pa.array(tokens, type=pa.list_(pa.int32()))})
    pq.write_table(table, "wiki7.parquet", row_group_size=1000)
    meta = dict(source=sha, seed=1, examples=len(tokens), tokens=sum(map(len, tokens)),
                sha=digest("wiki7.parquet"))
    print(meta)
    Path("wiki7.json").write_text(json.dumps(meta, indent=2))
