#!/usr/bin/env python3
"""
Step 1 of the evidence store (runs on the laptop, no GPU): choose and clean the news articles
=============================================================================================
Reads NSINA and writes a folder that the other two scripts use.

  python evidence_store/prepare_articles.py --sample 1000      small test store -> evidence_store_data/small
  python evidence_store/prepare_articles.py                    full store       -> evidence_store_data/full

An article is LEFT OUT when
  1. it is a strong pair of Dataset A, or a spare one (a spare can enter the dataset after the hand review)
  2. it is a near-copy of one of those (Jaccard of 3-word groups >= 0.90, the same limit as in Dataset A)
  3. it has no readable date (then we cannot tell whether it was published after the item being checked)
  4. it is not Sinhala, is very short, or has exactly the same text as an earlier article

Output
  articles.db         every article, sorted by date, with a keyword index (SQLite FTS5)
  texts.jsonl.gz      headline + first part of every article, for the vector step on Colab
  test_claims.jsonl   altered headlines of Dataset A articles from the same days, to test the search (never the test split)
  info.json           counts and settings, for the methodology chapter
"""
import argparse
import gzip
import hashlib
import json
import random
import shutil
import sqlite3
import sys
import time
import zlib
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "dataset_builder")]

import build_dataset_v2 as B                                       # noqa: E402  (reading NSINA)
from common import clean, tidy, words                                    # noqa: E402
from data_structuring import parse_timestamp                       # noqa: E402

NEAR_COPY = 0.90
CLOSE = 0.60                 # only counted and reported: other versions of a Dataset A story that stay in the store
MIN_CHARS = 100
LEAD_CHARS = 3000            # enough text for the 512 tokens that the model reads
SAMPLE_START = "2023-06-01"  # the small store takes articles from this day on, so several publishers cover one event


class NearCopies:
    """Finds articles that are (almost) the same text as a Dataset A article. MinHash first, then the exact score."""

    def __init__(self):
        import numpy as np
        rng = random.Random(42)
        self.np = np
        self.a = np.array([[rng.getrandbits(64) | 1] for _ in range(64)], dtype=np.uint64)
        self.b = np.array([[rng.getrandbits(64)] for _ in range(64)], dtype=np.uint64)
        self.bands, self.docs = defaultdict(list), []

    def _features(self, text):
        w = text.split()
        groups = {zlib.crc32(" ".join(w[i:i + 3]).encode()) for i in range(max(1, len(w) - 2))}
        x = self.np.fromiter(groups, dtype=self.np.uint64)          # overflow is wanted: arithmetic modulo 2**64
        sig = ((self.a * x + self.b) >> self.np.uint64(32)).min(axis=1).tolist()
        return groups, [(k, *sig[k * 4:k * 4 + 4]) for k in range(16)]

    def add(self, text):
        groups, keys = self._features(text)
        self.docs.append(groups)
        for k in keys:
            self.bands[k].append(len(self.docs) - 1)

    def score(self, text):
        """Highest similarity with any Dataset A article (0 when there is no candidate)."""
        groups, keys = self._features(text)
        found = {d for k in keys for d in self.bands.get(k, ())}
        return max((len(groups & self.docs[d]) / len(groups | self.docs[d]) for d in found), default=0.0)


def dataset_a(folder):
    """Every strong pair ever made (dataset + spares), and the split of the exported ones."""
    pairs, split = {}, {}
    made, final = folder / "made.jsonl", folder / "dataset.json"
    if made.exists():
        for r in B.read_jsonl(made):
            if r.get("clean"):
                pairs[r["pair_id"]] = r
    if final.exists():
        for r in json.loads(final.read_text(encoding="utf-8")):
            pairs[r["pair_id"]] = r
            split[r["pair_id"]] = r["split"]
    if not pairs:
        sys.exit(f"No Dataset A found in {folder}. The store must not be built without it: its articles have to be left out.")
    return pairs, split


def prepare(out, dataset_folder, sample=None, start=SAMPLE_START):
    pairs, split = dataset_a(dataset_folder)
    print(f"Dataset A: {len(pairs):,} strong pairs (with spares) will be left out of the store.")
    copies = NearCopies()
    for r in pairs.values():
        copies.add(clean(r["original"]["headline"] + " " + r["original"]["content"]))
    used = {int(p[2:]) for p in pairs}

    out.mkdir(parents=True, exist_ok=True)
    for old in ("articles.db", "texts.jsonl.gz", "vectors.npy", "vectors_info.json"):
        (out / old).unlink(missing_ok=True)                         # vectors of an older version would not match
    shutil.rmtree(out / "vector_parts", ignore_errors=True)
    db = sqlite3.connect(out / "articles.db")
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
                     "CREATE TABLE raw (nsina INTEGER, date TEXT, source TEXT, url TEXT, headline TEXT, content TEXT)")
    end = (date.fromisoformat(start) + timedelta(days=60)).isoformat()
    why, seen, close, t0 = Counter(), set(), 0, time.time()
    col = B.COL
    for i, rec in enumerate(B.iter_records(B.nsina_file())):
        if i and i % 50000 == 0:
            print(f"  read {i:,} articles, kept {why['kept']:,} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        headline, content = rec.get(col["headline"]), rec.get(col["content"])
        if not isinstance(headline, str) or not isinstance(content, str) or not headline.strip():
            why["no headline or text"] += 1
            continue
        if i in used:
            why["Dataset A article"] += 1
            continue
        headline, content = tidy(headline), tidy(content)
        if len(content) < MIN_CHARS or not B.is_sinhala_article(content):
            why["short or not Sinhala"] += 1
            continue
        day, status = parse_timestamp(rec.get(col["timestamp"]))
        if status not in ("ok", "ok_repaired"):
            why["no readable date"] += 1
            continue
        if sample and not start <= day <= end:
            why["outside the days of the small store"] += 1
            continue
        key = hashlib.md5(clean(content).encode("utf-8")).digest()
        if key in seen:
            why["same text twice"] += 1
            continue
        s = copies.score(clean(headline + " " + content))
        if s >= NEAR_COPY:
            why["near-copy of Dataset A"] += 1
            continue
        close += s >= CLOSE
        seen.add(key)
        why["kept"] += 1
        db.execute("INSERT INTO raw VALUES (?,?,?,?,?,?)", (i, day, str(rec.get(col["source"]) or ""), str(rec.get(col["url"]) or ""),
                                                            headline, content))
    if not why["kept"]:
        sys.exit("No article was kept. Check the NSINA file.")

    print("Sorting by date and making the keyword index ...", flush=True)
    db.executescript("""
        CREATE TABLE articles (row INTEGER PRIMARY KEY, id TEXT, date TEXT, source TEXT, url TEXT, headline TEXT, content TEXT);
        CREATE VIRTUAL TABLE words USING fts5(headline, content, content='', tokenize="unicode61 remove_diacritics 0 categories 'L* N* M*'");
    """)
    print_hash, n = hashlib.sha256(), 0
    first = last = None
    query = "SELECT * FROM raw ORDER BY date, nsina" + (f" LIMIT {int(sample)}" if sample else "")
    with gzip.open(out / "texts.jsonl.gz", "wt", encoding="utf-8") as f:
        for nsina, day, source, url, headline, content in db.execute(query):
            n += 1                                                  # row 1 is the oldest article
            aid = "NS%07d" % nsina
            db.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?)", (n, aid, day, source, url, headline, content))
            db.execute("INSERT INTO words(rowid, headline, content) VALUES (?,?,?)", (n, " ".join(words(headline)), " ".join(words(content))))
            f.write(json.dumps({"id": aid, "text": f"{headline}\n{content[:LEAD_CHARS]}"}, ensure_ascii=False) + "\n")
            print_hash.update(aid.encode())
            first, last = first or day, day
    db.executescript("DROP TABLE raw; CREATE INDEX by_date ON articles(date);")
    db.commit()
    db.execute("VACUUM")
    publishers = dict(db.execute("SELECT source, COUNT(*) FROM articles GROUP BY source ORDER BY 2 DESC"))
    years = dict(db.execute("SELECT substr(date,1,4), COUNT(*) FROM articles GROUP BY 1 ORDER BY 1"))
    db.close()

    tests = []
    for pid, r in pairs.items():                                    # the test split stays unseen
        day, status = parse_timestamp(r.get("timestamp"))
        if split.get(pid) in ("train", "val") and status in ("ok", "ok_repaired") and first <= day <= last:
            tests.append({"pair_id": pid, "date": day, "split": split[pid], "topic": r["topic"], "change_type": r["change_type"],
                          "false_headline": r["altered"]["headline"], "true_headline": r["original"]["headline"]})
    tests = [t for t in tests if clean(t["false_headline"]) != clean(t["true_headline"])]
    random.Random(7).shuffle(tests)
    with open(out / "test_claims.jsonl", "w", encoding="utf-8") as f:
        for t in tests[:100]:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    info = {"articles": n, "fingerprint": print_hash.hexdigest(), "first_date": first, "last_date": last, "sample": sample,
            "dataset_a_pairs_left_out": len(pairs), "near_copy_limit": NEAR_COPY,
            f"kept_articles_{CLOSE}_to_{NEAR_COPY}_similar_to_dataset_a": close, "left_out": {k: v for k, v in why.items() if k != "kept"},
            "publishers": publishers, "years": years, "made_on": time.strftime("%Y-%m-%d %H:%M")}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("common.py", "build_vectors.py", "search.py"):     # so that the folder can be uploaded to Colab as it is
        if (HERE / name).exists():
            shutil.copy(HERE / name, out / name)

    print("\nLeft out:")
    for k, v in why.most_common():
        if k != "kept":
            print(f"  {k:38s} {v:9,d}")
    print(f"\nStore: {n:,} articles, {first} to {last}, {len(publishers)} publishers. Test claims: {min(100, len(tests))}.")
    print(f"Kept, but {CLOSE:.0%} to {NEAR_COPY:.0%} the same as a Dataset A article: {close:,}.")
    print(f"Next: upload the folder {out} to Google Drive and open evidence_store/colab_vectors.ipynb on Colab.")
    return info


def main():
    ap = argparse.ArgumentParser(description="Evidence store, step 1: choose and clean the articles")
    ap.add_argument("--sample", type=int, metavar="N", help="small store with N articles from one short period")
    ap.add_argument("--start", default=SAMPLE_START, help=f"with --sample: first day (default {SAMPLE_START})")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset_v4_output", help="folder of Dataset A")
    ap.add_argument("--out", type=Path, help="output folder")
    a = ap.parse_args()
    prepare(a.out or ROOT / "evidence_store_data" / ("small" if a.sample else "full"), a.dataset, a.sample, a.start)


if __name__ == "__main__":
    main()
