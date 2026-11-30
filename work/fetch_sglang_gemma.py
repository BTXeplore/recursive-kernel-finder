from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from download_hf_weight import run


repo = "google/gemma-4-12B-it-qat-w4a16-ct"
revision = "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee"
directory = Path("outputs/SGLang/gemma-4-12b")
directory.mkdir(parents=True, exist_ok=True)
assets = ["config.json", "generation_config.json", "chat_template.jinja", "processor_config.json",
          "recipe.yaml", "tokenizer.json", "tokenizer_config.json"]


def fetch_asset(name):
    response = requests.get(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", timeout=40)
    response.raise_for_status()
    (directory / name).write_bytes(response.content)


with ThreadPoolExecutor() as pool:
    list(pool.map(fetch_asset, assets))
run(repo, revision, "model.safetensors", 10264229896,
    "60b6e3989502969d8ae04185d72ecbbc7db63978d5af747a493d53895aa6bfa3",
    directory / "model.safetensors")
