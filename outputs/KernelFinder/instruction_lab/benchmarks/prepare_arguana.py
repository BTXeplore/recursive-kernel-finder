"""Create external integer-score requests from the pinned public BEIR ArguAna archive."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_SHA256 = "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b"
SOURCE = "BEIR/ArguAna lexical overlap v1 " + ARCHIVE_SHA256
WORDS = re.compile(r"[a-z0-9]+")


def ordering(tag, value):
    return hashlib.sha256(f"rkf-arguana-v1/{tag}/{value}".encode()).digest()


def prepare(archive, split):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("expected the pinned public ArguAna zip")
    with ZipFile(archive) as z:
        def rows(name):
            with z.open(f"arguana/{name}.jsonl") as f:
                return sorted(map(json.loads, f), key=lambda row: ordering(name, row["_id"]))
        docs, queries = rows("corpus"), rows("queries")
    if (len(docs), len(queries)) != (8674, 1406):
        raise ValueError("unexpected data dimensions")
    docs = docs[:4096] if split == "calibration" else docs
    queries = queries[:6] if split == "calibration" else queries[6:22]
    tokens = [set(WORDS.findall((doc["title"] + " " + doc["text"]).lower())) for doc in docs]
    # Each signed nibble is a document feature in [0,7].
    values = [min(7,len(set(WORDS.findall(doc["title"].lower()))))
              + 16 * min(7,len(WORDS.findall(doc["text"].lower()))//32) for doc in docs]
    requests = []
    for query in queries:
        words = set(list(dict.fromkeys(WORDS.findall(query["text"].lower())))[:48])
        scores = [-63 if doc["_id"] == query["_id"] else len(words & content)
                  for doc,content in zip(docs,tokens,strict=True)]
        requests.append(dict(request_id=query["_id"],scores=scores,values=values))
    return dict(source=SOURCE,inputs=requests)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("split",choices=("calibration","holdout"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    encoded=(json.dumps(prepare(args.archive,args.split),separators=(",",":"))+"\n").encode()
    with args.output.open("xb") as dest:
        dest.write(encoded)
    print(hashlib.sha256(encoded).hexdigest(),args.output)
