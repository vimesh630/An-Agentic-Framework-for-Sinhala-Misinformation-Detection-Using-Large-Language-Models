#!/usr/bin/env python3
"""
Step 2 of the evidence store (runs on Colab with a GPU): turn every article into a BGE-M3 vector
================================================================================================
  python build_vectors.py --data <folder made by prepare_articles.py>

Work is saved after every 5,000 articles. If Colab stops, run the same command again and it continues.
Output: vectors.npy (one row per article, same order as articles.db) and vectors_info.json
"""
import argparse
import gzip
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np

import common

PART = 5000


def build(folder, batch_size=64, encode=None):
    folder = Path(folder)
    info = common.read_info(folder)
    total = info["articles"]
    parts = folder / "vector_parts"
    parts.mkdir(exist_ok=True)
    owner = parts / "fingerprint.txt"
    if owner.exists() and owner.read_text() != info["fingerprint"]:
        raise SystemExit(f"{parts} belongs to another version of the store. Delete that folder and run again.")
    owner.write_text(info["fingerprint"])
    t0, made = time.time(), 0
    with gzip.open(folder / "texts.jsonl.gz", "rt", encoding="utf-8") as f:
        for start in range(0, total, PART):
            lines = list(islice(f, PART))
            path = parts / f"{start:07d}.npy"
            if path.exists():
                continue
            encode = encode or common.load_encoder()
            v = np.asarray(encode([json.loads(x)["text"] for x in lines], batch_size=batch_size), dtype=np.float32)
            if len(v) != len(lines) or not np.isfinite(v).all():
                raise SystemExit("The model returned a damaged result. Run the command again.")
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, v.astype(np.float16))
            tmp.replace(path)                                       # a half-written file can never look finished
            made += len(lines)
            speed = made / (time.time() - t0)
            print(f"  {start + len(lines):,} of {total:,} articles, about {(total - start - len(lines)) / speed / 60:.0f} min left", flush=True)
    vectors = np.concatenate([np.load(parts / f"{s:07d}.npy") for s in range(0, total, PART)])
    if len(vectors) != total:
        raise SystemExit(f"{len(vectors):,} vectors for {total:,} articles. Delete {parts} and run again.")
    np.save(folder / "vectors.npy", vectors)
    (folder / "vectors_info.json").write_text(json.dumps({"model": common.MODEL_NAME, "max_tokens": common.MAX_TOKENS, "articles": total,
                                                          "size": int(vectors.shape[1]), "fingerprint": info["fingerprint"]}, indent=2))
    print(f"Saved {total:,} vectors ({vectors.nbytes / 1e6:.0f} MB).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evidence store, step 2: make the vectors")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=64, help="lower this if the GPU runs out of memory")
    a = ap.parse_args()
    build(a.data, a.batch)
