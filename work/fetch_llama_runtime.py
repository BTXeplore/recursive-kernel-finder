import concurrent.futures
import hashlib
import re
import zipfile
from pathlib import Path

import requests
from bs4 import BeautifulSoup

tag = "b12774"
root = "https://github.com/ggml-org/llama.cpp/releases"
page = BeautifulSoup(requests.get(f"{root}/expanded_assets/{tag}", timeout=20).content, "html.parser")
runtime = Path("outputs/Gemma-4-12B/runtime")
runtime.mkdir(parents=True, exist_ok=True)


def get_zip(name):
    link = next(a for a in page.select("a[href]") if a["href"].endswith("/"+name))
    entry = link.find_parent("li").get_text(" ",strip=True)
    digest = re.search(r"sha256:\s*([0-9a-f]{64})",entry).group(1)
    folder = Path("work/llama-dist")
    folder.mkdir(exist_ok=True)
    file = folder/name
    if not file.exists():
        with requests.get("https://github.com"+link["href"],stream=True,timeout=(15,90)) as r:
            r.raise_for_status()
            with file.with_suffix(".part").open("wb") as f:
                for chunk in r.iter_content(2**20): f.write(chunk)
        file.with_suffix(".part").replace(file)
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {name}")
    print("Verified",name,file.stat().st_size,flush=True)
    return file


with concurrent.futures.ThreadPoolExecutor() as pool:
    zips = list(pool.map(get_zip,[f"llama-{tag}-bin-win-cuda-12.4-x64.zip","cudart-llama-bin-win-cuda-12.4-x64.zip"]))
for path in zips:
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            name = Path(entry.filename).name
            if entry.is_dir() or (not name.endswith(".dll") and name not in {"llama-server.exe","llama-cli.exe","llama-bench.exe","LICENSE","LICENSE.txt"}): continue
            with z.open(entry) as src, (runtime/name).open("wb") as dst:
                while chunk := src.read(2**20): dst.write(chunk)
print("Runtime ready",runtime,flush=True)
