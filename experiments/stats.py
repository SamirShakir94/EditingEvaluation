"""Get the public ROME Wikipedia second-moment caches used for GPT-2 XL MEMIT."""
import json
from pathlib import Path
import zipfile
from prepare import fetch


def cache_files():
    for layer in range(13, 18):
        name = f"transformer.h.{layer}.mlp.c_proj_float32_mom2_100000.npz"
        yield Path("stats/gpt2-xl/wikipedia_stats") / name


if __name__ == "__main__":
    checksums = {}
    for f in cache_files():
        checksums[f.name] = fetch("https://rome.baulab.info/data/" + f.as_posix(), f)
        with zipfile.ZipFile(f) as z:
            if z.testzip() is not None:
                raise ValueError(f"Damaged archive: {f}")
    Path("stats.json").write_text(json.dumps(checksums, indent=2))
