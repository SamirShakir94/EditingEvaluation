"""Download pinned model files and public benchmark inputs outside the repository."""
import hashlib
import json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MODEL = "15ea56dee5df4983c59b2538573817e1667135e2"
WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))


def fetch(url, dest, expected=None):
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        print("Fetching", dest, flush=True)
        tmp = dest.with_suffix(".part")
        with session.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in response.iter_content(2**20):
                    out.write(chunk)
        tmp.replace(dest)
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Checksum mismatch for {dest}")
    print(dest, dest.stat().st_size, digest, flush=True)
    return digest


if __name__ == "__main__":
    files = {}
    repo = "openai-community/gpt2-xl"
    meta = session.get(f"https://huggingface.co/api/models/{repo}/revision/{MODEL}?blobs=true", timeout=45)
    meta.raise_for_status()
    sha = next(x["lfs"]["sha256"] for x in meta.json()["siblings"] if x["rfilename"] == "model.safetensors")
    for name in ["config.json", "merges.txt", "vocab.json", "tokenizer.json", "model.safetensors"]:
        files[name] = fetch(f"https://huggingface.co/{repo}/resolve/{MODEL}/{name}",
                            "model/" + name, sha if name == "model.safetensors" else None)
    files["cf"] = fetch("https://rome.baulab.info/data/dsets/counterfact.json", "counterfact.json")
    files["wiki"] = fetch(f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{WIKI}/wikitext-2-raw-v1/test-00000-of-00001.parquet", "wiki.parquet")
    Path("inputs.json").write_text(json.dumps(files, indent=2))
