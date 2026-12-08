"""Stable UTF-8 records. Upstream bytes are kept in a separate local archive."""
import gzip
import hashlib
import json
from pathlib import Path
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

DATA = Path(__file__).with_name("evidence")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as raw:
        tmp = Path(raw.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_rows(path, rows):
    with atomic(path) as tmp, tmp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as stream:
        for row in rows:
            stream.write(encoded(row) + b"\n")


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
