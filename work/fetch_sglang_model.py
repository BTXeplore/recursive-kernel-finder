from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from download_hf_weight import run


repo = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
revision = "3ecffa0ceb27851800f45519bab9c457a04405e1"
directory = Path("outputs/SGLang/model")
directory.mkdir(parents=True, exist_ok=True)
assets = ["config.json", "generation_config.json", "merges.txt", "vocab.json",
          "tokenizer.json", "tokenizer_config.json", "LICENSE"]


def fetch_small(name):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    (directory / name).write_bytes(response.content)


with ThreadPoolExecutor() as pool:
    small = list(pool.map(fetch_small, assets))
run(repo, revision, "model.safetensors", 1614553840,
    "5b29ed6f80e422c3ae7d40dc76fd8983501bbd7489cf84a72a5c5fe20bcf2813",
    directory / "model.safetensors")
