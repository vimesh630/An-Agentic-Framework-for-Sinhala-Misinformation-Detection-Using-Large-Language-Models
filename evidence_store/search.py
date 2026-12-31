#!/usr/bin/env python3
"""
Step 3 of the evidence store: find old news about a claim
=========================================================
  python search.py --data <folder> "claim in Sinhala" --before 2023-06-05
  python search.py --data <folder> --test 30        search the test claims and write search_test.xlsx for a hand check

Two searches run for every claim and their lists are joined (reciprocal rank fusion):
  meaning   BGE-M3 vectors in FAISS     finds the same event in other words
  keywords  BM25 in SQLite FTS5         finds exact names and numbers
Articles published after --before are never returned.

This finds SIMILAR news. It does not decide whether the claim is true; the agents do that.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

import common

CANDIDATES = 50              # taken from each search before joining
RRF_K = 60                   # usual constant of reciprocal rank fusion
HEADLINE_WEIGHT = 3.0


class EvidenceStore:
    def __init__(self, folder, encode=None):
        import faiss
        self.faiss, self.folder, self._encode = faiss, Path(folder), encode
        info, vinfo = common.read_info(folder), json.loads((self.folder / "vectors_info.json").read_text())
        if info["fingerprint"] != vinfo["fingerprint"]:
            raise SystemExit("vectors.npy belongs to another version of articles.db. Run build_vectors.py again.")
        self.db = sqlite3.connect(self.folder / "articles.db", check_same_thread=False)
        vectors = np.load(self.folder / "vectors.npy", mmap_mode="r")
        self.index = faiss.IndexScalarQuantizer(vectors.shape[1], faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
        self.index.train(np.asarray(vectors[:1], dtype=np.float32))
        for i in range(0, len(vectors), 50000):
            self.index.add(np.asarray(vectors[i:i + 50000], dtype=np.float32))

    def encode(self, texts):
        self._encode = self._encode or common.load_encoder()
        return np.asarray(self._encode(texts), dtype=np.float32)

    def _allowed(self, before):
        """Rows are sorted by date, so the allowed articles are the first n rows."""
        if not before:
            return self.index.ntotal
        return self.db.execute("SELECT COUNT(*) FROM articles WHERE date <= ?", (before,)).fetchone()[0]

    def by_meaning(self, claim, n, k=CANDIDATES):
        params = self.faiss.SearchParameters(sel=self.faiss.IDSelectorRange(0, n))
        scores, rows = self.index.search(self.encode([claim]), min(k, n), params=params)
        return [(int(r) + 1, float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]

    def by_keywords(self, claim, n, k=CANDIDATES):
        terms = list(dict.fromkeys(common.words(claim)))
        if not terms:
            return []
        return self.db.execute(f"SELECT rowid, -bm25(words, {HEADLINE_WEIGHT}, 1.0) AS s FROM words WHERE words MATCH ? AND rowid <= ? "
                               "ORDER BY s DESC LIMIT ?", (" OR ".join(f'"{t}"' for t in terms), n, k)).fetchall()

    def search(self, claim, before=None, top=5, mode="both", skip=()):
        """Best articles for a claim. mode: both, meaning or keywords. skip: article ids that must not be returned."""
        n = self._allowed(before)
        if not n or not common.clean(claim):
            return []
        lists = {}
        if mode in ("both", "meaning"):
            lists["meaning"] = self.by_meaning(common.tidy(claim), n)
        if mode in ("both", "keywords"):
            lists["keywords"] = self.by_keywords(claim, n)
        joined = {}
        for name, hits in lists.items():
            for rank, (row, score) in enumerate(hits, 1):
                e = joined.setdefault(row, {"score": 0.0})
                e["score"] += 1 / (RRF_K + rank)
                e[name + "_rank"], e[name + "_score"] = rank, round(score, 4)
        out = []
        for row, e in sorted(joined.items(), key=lambda x: (-x[1]["score"], x[0])):
            aid, day, source, url, headline, content = self.db.execute(
                "SELECT id, date, source, url, headline, content FROM articles WHERE row = ?", (row,)).fetchone()
            if aid not in skip:
                out.append(dict(id=aid, date=day, publisher=source, url=url, headline=headline, content=content, **e))
            if len(out) == top:
                break
        return out


def show(claim, hits, before):
    print(f"\nClaim: {claim}" + (f"   (news up to {before})" if before else ""))
    for i, h in enumerate(hits, 1):
        print(f"  {i}. {h['date']} | {h['publisher']} | {h['headline']}\n     {h['url']}\n"
              f"     meaning rank {h.get('meaning_rank', '-')} (score {h.get('meaning_score', '-')}), keyword rank {h.get('keywords_rank', '-')}")
    if not hits:
        print("  nothing found")


def test(store, count):
    """Search the false headlines and write a sheet for the hand check."""
    import pandas as pd
    with open(store.folder / "test_claims.jsonl", encoding="utf-8") as f:
        claims = [json.loads(x) for x in f][:count]
    rows = []
    for t in claims:
        hits = store.search(t["false_headline"], t["date"])
        row = {"pair_id": t["pair_id"], "date": t["date"], "change_type": t["change_type"], "FALSE headline": t["false_headline"],
               "true headline": t["true_headline"], "SAME EVENT FOUND (y/n)": "", "PROVES IT FALSE (y/n)": ""}
        for i, h in enumerate(hits, 1):
            row[f"result {i}"] = f"{h['date']} | {h['publisher']} | {h['headline']}\n{h['content'][:400]}"
        rows.append(row)
    path = store.folder / "search_test.xlsx"
    if path.exists():
        raise SystemExit(f"{path} already exists and may hold your answers. Rename it first.")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame(rows).to_excel(w, index=False, sheet_name="Search test")
        from openpyxl.styles import Alignment
        ws = w.sheets["Search test"]
        for c in ws[1]:
            ws.column_dimensions[c.column_letter].width = 14 if c.column in (1, 2, 3, 6, 7) else 45
        for r in ws.iter_rows(min_row=2):
            for c in r:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "E2"
    print(f"Wrote {path} with {len(rows)} claims. Fill in the two y/n columns.")


def main():
    ap = argparse.ArgumentParser(description="Evidence store, step 3: search")
    ap.add_argument("claim", nargs="*", help="one or more claims, each in quotes")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--before", metavar="YYYY-MM-DD", help="only news published on or before this day")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--mode", choices=["both", "meaning", "keywords"], default="both")
    ap.add_argument("--test", type=int, metavar="N", help="search N test claims and write search_test.xlsx")
    a = ap.parse_args()
    if a.before:
        from datetime import date
        try:
            a.before = date.fromisoformat(a.before).isoformat()
        except ValueError:
            ap.error("--before must look like 2023-06-05")
    store = EvidenceStore(a.data)
    for claim in a.claim:
        show(claim, store.search(claim, a.before, a.top, a.mode), a.before)
    if a.test:
        test(store, a.test)
    if not a.claim and not a.test:
        print(f"{store.index.ntotal:,} articles are ready. Give a claim in quotes, or --test 30.")


if __name__ == "__main__":
    main()
