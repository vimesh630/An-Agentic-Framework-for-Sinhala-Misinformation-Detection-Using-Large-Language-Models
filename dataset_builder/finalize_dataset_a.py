#!/usr/bin/env python3
"""
Finish Dataset A: 10,000 pairs, equal in every topic x change-type cell
======================================================================
Uses build_dataset_v2.py (same folder) and READS dataset_v3_output. It never changes that folder.
Everything new goes to dataset_v4_output, so you can always go back.

Why this script exists
  * The old checker labelled 1,951 quote-attribution attempts PERSON or ORGANISATION. In many of them the changed name
    IS the speaker. The new check (v3.4) asks about the speaker directly.
  * The new check also rejects changes that are not plausible, not natural Sinhala, or only a relative time word.
  * When a cell has more pairs than it needs, pairs with a CENTRAL changed fact are taken first.
  * Near-duplicate articles (Jaccard >= 0.9) are used only once, so a story cannot be in both train and test.

Run in this order (same .env and gcloud login as before)
  1. python finalize_dataset_a.py --status                  counts only, no Gemini calls
  2. python finalize_dataset_a.py --recheck --limit 60      small test; read dataset_v4_output/recheck_sample.xlsx
  3. python finalize_dataset_a.py --recheck                 re-check every clean pair. Ctrl+C is safe; run again to continue
  4. python finalize_dataset_a.py --fill --limit 20         small test of new pairs
  5. python finalize_dataset_a.py --fill                    makes new pairs until every cell is full
  6. python finalize_dataset_a.py --export                  final files + hand_review.xlsx (240 pairs, 100 topics)
  7. Fill in hand_review.xlsx, then run --export once more: pairs with KEEP = n are replaced by spare pairs
Speed: add --rpm 30 (or more) if your Vertex AI quota allows it. The default is REQUESTS_PER_MINUTE in the builder.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import zlib
from collections import Counter, defaultdict

import build_dataset_v2 as B

OLD_DIR = B.OUTPUT_DIR
NEW_DIR = os.path.join(os.path.dirname(os.path.abspath(OLD_DIR)), "dataset_v4_output")
CHECK_VERSION = "v3.4"
B.PROMPT_VERSION = "v3.4"
NEAR_DUP = 0.90              # same limit as in the methodology chapter
SPARE = 5                    # extra good pairs per cell, to replace pairs dropped in the hand review
VALUE_CAP = 12               # a new value used more often than this (per change type) goes on the avoid list
SPEAKER_TYPES = ("PERSON", "ORGANISATION", "LOCATION")

EXTRA_RULES = """
Extra rules:
- The new value must be realistic for this exact story: same kind of person, body, place or number, and the same period. Never use a historical, fictional or absurd choice (for example a politician as a magistrate).
- Replace the COMPLETE name, not only a part of it. Keep the title correct for the new person.
- If the type is QUOTE_ATTRIBUTION: change WHO made the statement. The changed name must be the speaker or source of a statement in the article. If nobody is quoted or cited, set "possible" to false.
- If the type is DATE_TIME: do not change relative words such as ඊයේ, අද or හෙට. Change a real date, day, month, year or length of time.
- The altered sentence must be natural, grammatical Sinhala.
{avoid}"""

CHECK_PROMPT = """You are checking one item of a Sinhala misinformation dataset. A real news article was altered to make it false.
Judge the alteration INDEPENDENTLY.

Change types:
{types_block}
- OTHER: none of the above

Original headline:
{headline}

The changes, each with the original and the altered text around it:
{changes_block}

Answer in this order:
- is_speaker: true if the changed person, body or place is the SOURCE of a statement in the article: the one who says, announces, reports, warns, claims or confirms something (often followed by පැවසීය, පවසයි, කියයි, ප්‍රකාශ කළේය, සඳහන් කළේය). False if they only did something or are only mentioned.
- change_type: the ONE type that fits best. If is_speaker is true, the type is QUOTE_ATTRIBUTION, even when the change is a person's or organisation's name.
- one_fact: true if all changes alter the SAME single fact.
- central: true if the changed fact is part of the main point of the story, false if it is a minor detail.
- plausible: true if a normal Sri Lankan reader could believe the altered version. False if it is absurd, impossible or contradicts the rest of the article.
- natural: true if the altered text is grammatical, natural Sinhala.
- relative_time: true if the only change is a relative time word (yesterday, today, tomorrow, last week).
- reason: maximum 15 words in English.
"""
_b = {"type": "BOOLEAN"}
CHECK_SCHEMA = {"type": "OBJECT", "properties": {
    "is_speaker": _b, "change_type": {"type": "STRING"}, "one_fact": _b, "central": _b, "plausible": _b,
    "natural": _b, "relative_time": _b, "reason": {"type": "STRING"}},
    "required": ["is_speaker", "change_type", "one_fact", "central", "plausible", "natural", "relative_time", "reason"]}


def new(name):
    return os.path.join(NEW_DIR, name)


def append(name, row):
    with open(new(name), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def load_old():
    """Clean pairs of the first run, and every pair_id that was ever tried."""
    latest = {r["pair_id"]: r for r in B.read_jsonl(os.path.join(OLD_DIR, "progress.jsonl"))}
    if not latest:
        sys.exit(f"No progress.jsonl found in {OLD_DIR}")
    return {p: r for p, r in latest.items() if r["status"] == "ok" and r.get("clean")}, set(latest)


def load_checks():
    return {r["pair_id"]: r for r in B.read_jsonl(new("recheck.jsonl"))}


def load_topup():
    return {r["pair_id"]: r for r in B.read_jsonl(new("topup.jsonl"))}


def load_drops():
    """Pairs you marked KEEP = n in hand_review.xlsx. They are left out and a spare pair takes the place."""
    path = new("hand_review.xlsx")
    if not os.path.exists(path):
        return set()
    import pandas as pd
    df = pd.read_excel(path, sheet_name=0, dtype=str)
    return set(df.loc[df["KEEP (y/n)"].fillna("").str.strip().str.lower().str.startswith("n"), "pair_id"])


# ---------------------------------------------------------------------------------------------- the new check
def check_pair(client, r):
    lines = []
    for c in r["changes"][:6]:
        field = "headline" if c["field"] == "headline" else "content"
        lines.append(f'- [{field}] "{c["original_text"]}" -> "{c["altered_text"]}"\n'
                     f'  original: ...{B._context(r["original"][field], c["original_text"], 250)}...\n'
                     f'  altered:  ...{B._context(r["altered"][field], c["altered_text"], 250)}...')
    prompt = CHECK_PROMPT.format(types_block="\n".join(f"- {k}: {v}" for k, v in B.CHANGE_TYPES.items()),
                                 headline=r["original"]["headline"], changes_block="\n".join(lines))
    res = client.call_json(prompt, CHECK_SCHEMA, temperature=0.0)
    if "_error" in res:
        return None, res["_error"]
    missing = [k for k in CHECK_SCHEMA["required"] if k not in res]
    if missing:
        return None, f"answer has no {missing}"
    return dict(res, change_type=str(res["change_type"]).strip().upper(), check_version=CHECK_VERSION), None


def judge(chk):
    """(final change type, None) if the pair is good, else (type, reason for leaving it out)."""
    t = chk["change_type"]
    if chk["is_speaker"] and t in SPEAKER_TYPES:
        t = "QUOTE_ATTRIBUTION"
    if t not in B.CHANGE_TYPES:
        return t, "no valid change type"
    if not chk["one_fact"]:
        return t, "more than one fact"
    if not chk["plausible"]:
        return t, "not plausible"
    if not chk["natural"]:
        return t, "not natural Sinhala"
    if t == "DATE_TIME" and chk["relative_time"]:
        return t, "only a relative time word"
    return t, None


def with_check(r, chk):
    """A copy of the pair with the new type and the new check stored in qa."""
    t, bad = judge(chk)
    qa = dict(r["qa"], recheck={k: v for k, v in chk.items() if k != "pair_id"}, verify_type=chk["change_type"],
              verify_central=bool(chk["central"]), verify_one_fact=bool(chk["one_fact"]), verify_reason=chk["reason"],
              type_agreed=chk["change_type"] == t, type_matches_assignment=r["assigned_type"] == t,
              needs_review=bool(bad), review_reason=bad or "")
    if t != r["assigned_type"]:
        qa["relabelled_from"] = r["assigned_type"]
    else:
        qa.pop("relabelled_from", None)
    return dict(r, change_type=t, clean=not bad, qa=qa, changes=[dict(c, change_type=t) for c in r["changes"]])


# ---------------------------------------------------------------------------------------------- near-duplicates
class NearDup:
    """MinHash (64 values, 16 bands of 4) to find candidates, then the exact Jaccard of 3-word shingles."""

    def __init__(self):
        import numpy as np
        rng = random.Random(42)
        self.a = np.array([[rng.getrandbits(64) | 1] for _ in range(64)], dtype=np.uint64)
        self.b = np.array([[rng.getrandbits(64)] for _ in range(64)], dtype=np.uint64)
        self.np = np
        self.bands, self.docs, self.cache = defaultdict(list), {}, {}

    def _features(self, pid, text):
        if pid not in self.cache:
            w = B.ws(text).split()
            sh = frozenset(zlib.crc32(" ".join(w[i:i + 3]).encode()) for i in range(max(1, len(w) - 2)))
            x = self.np.fromiter(sh, dtype=self.np.uint64)          # overflow is wanted: arithmetic modulo 2**64
            sig = ((self.a * x + self.b) >> self.np.uint64(32)).min(axis=1).tolist()
            self.cache[pid] = sh, [(k, tuple(sig[k * 4:k * 4 + 4])) for k in range(16)]
        return self.cache[pid]

    def find(self, pid, text):
        sh, keys = self._features(pid, text)
        for other in {o for k in keys for o in self.bands[k]}:
            os_ = self.docs[other]
            if other != pid and len(sh & os_) / len(sh | os_) >= NEAR_DUP:
                return other
        return None

    def add(self, pid, text):
        sh, keys = self._features(pid, text)
        self.docs[pid] = sh
        for k in keys:
            self.bands[k].append(pid)


# ---------------------------------------------------------------------------------------------- choosing pairs
def good_pairs():
    """Every pair that passed the new check, from both runs, best first: central facts first, then a fixed order."""
    old, _ = load_old()
    checks = load_checks()
    rows = [with_check(old[p], c) for p, c in checks.items() if p in old] + \
           [r for r in load_topup().values() if r["status"] == "ok"]
    drops = load_drops()
    ok = [r for r in rows if r["clean"] and r["pair_id"] not in drops]
    return sorted(ok, key=lambda r: (not r["qa"]["verify_central"], md5(r["pair_id"]))), rows


def select(ok, quotas):
    """Fill every cell up to its quota, using each story only once. Returns chosen, spare, number of near-duplicates."""
    nd, chosen, spare, used, dups = NearDup(), [], [], Counter(), 0
    for r in ok:
        text = r["original"]["headline"] + " " + r["original"]["content"]
        if nd.find(r["pair_id"], text):
            dups += 1
            continue
        nd.add(r["pair_id"], text)
        cell = (r["topic"], r["change_type"])
        if used[cell] < quotas[cell]:
            chosen.append(r)
        else:
            spare.append(r)
        used[cell] += 1
    return chosen, spare, used, dups


def status():
    quotas = B.cell_quotas()
    old, _ = load_old()
    checks = load_checks()
    ok, rows = good_pairs()
    chosen, spare, used, dups = select(ok, quotas)
    bad = Counter(judge(c)[1] for c in checks.values() if judge(c)[1])
    print(f"Clean pairs from the first run: {len(old):,}. Re-checked: {len(checks):,}. New pairs tried: {len(load_topup()):,}.")
    if checks:
        print(f"Left out by the new check: {sum(bad.values()):,} {dict(bad)}")
    print(f"Near-duplicate stories left out: {dups:,}. Dropped in your hand review: {len(load_drops()):,}")
    B.print_grid("Good pairs ready (at most the target per cell):", {c: min(n, quotas[c]) for c, n in used.items()})
    short = {f"{t} / {k}": q - used[(t, k)] for (t, k), q in quotas.items() if used[(t, k)] < q}
    print(f"\n{len(chosen):,} of {sum(quotas.values()):,} pairs ready; {sum(short.values()):,} still needed in {len(short)} cells.")
    if short and len(checks) == len(old):
        print(json.dumps(short, indent=1))
    return chosen, spare, short


# ---------------------------------------------------------------------------------------------- step: --recheck
def recheck(client, limit):
    old, _ = load_old()
    done = load_checks()
    todo = sorted((r for p, r in old.items() if p not in done), key=lambda r: md5("v4" + r["pair_id"]))
    if limit:
        todo = todo[:limit]
    print(f"{len(done):,} already re-checked, {len(todo):,} to do now ({len(todo) / client.rpm / 60:.1f} hours at "
          f"{client.rpm:.0f} requests per minute, if the API keeps up).")
    failed_in_row, sample = 0, []
    for n, r in enumerate(todo, 1):
        chk, err = check_pair(client, r)
        if err:                                                     # not saved, so the next run tries it again
            print(f"  {r['pair_id']}: {err}")
            failed_in_row += 1
            if failed_in_row >= 10:
                sys.exit("10 requests in a row failed. Fix the problem above and run the same command again.")
            continue
        failed_in_row = 0
        append("recheck.jsonl", {"pair_id": r["pair_id"], **chk})
        sample.append((r, chk))
        if n % 100 == 0:
            print(f"  {n:,} of {len(todo):,} re-checked", flush=True)
    if limit:
        import pandas as pd
        rows = []
        for r, chk in sample:
            t, bad = judge(chk)
            c = r["changes"][0]
            f = "headline" if c["field"] == "headline" else "content"
            rows.append({"pair_id": r["pair_id"], "topic": r["topic"], "asked for": r["assigned_type"],
                         "old type": r["change_type"], "new type": t, "left out because": bad or "",
                         "central": chk["central"], "original": c["original_text"], "altered": c["altered_text"],
                         "sentence (altered)": B._context(r["altered"][f], c["altered_text"], 150),
                         "reason": chk["reason"], "MY TYPE": "", "I AGREE (y/n)": ""})
        save_excel(new("recheck_sample.xlsx"), {"Sample": pd.DataFrame(rows)})
        print("Read dataset_v4_output/recheck_sample.xlsx before you run the full re-check.")


# ---------------------------------------------------------------------------------------------- step: --fill
def avoid_list(ctype, rows):
    count = Counter(B.ws(r["changes"][0]["altered_text"]) for r in rows if r["change_type"] == ctype and r["changes"])
    return [v for v, n in count.most_common(25) if n > VALUE_CAP and not v.isdigit()]


def fill(client, limit):
    quotas = B.cell_quotas()
    old, tried = load_old()
    if len(load_checks()) < len(old):
        missing = len(old) - len(load_checks())
        if not limit:
            sys.exit(f"{missing:,} pairs are not re-checked yet. Finish --recheck first, or you will pay for pairs you do not need.")
        print(f"Note: {missing:,} pairs are not re-checked yet, so the shortage below is too high. Fine for a small test.")
    ok, rows = good_pairs()
    _, _, used, _ = select(ok, quotas)
    need = {c: q + SPARE - used[c] for c, q in quotas.items() if used[c] < q}
    if not need:
        print("Every cell is full. Run --export.")
        return
    print(f"New pairs to make (with {SPARE} spare per short cell): {sum(need.values()):,} in {len(need)} cells.")

    # B reads and writes its caches in B.OUTPUT_DIR. The read-only NSINA caches come from the old folder.
    path = B.nsina_file()
    pool = B.get_pool(path, B.get_index(path))
    topics = B.load_topics()
    B.OUTPUT_DIR = NEW_DIR                                          # from here on, B writes only to the new folder
    topics.update(B.load_topics())
    tried |= set(load_topup())
    free = [it for it in pool if "NS%07d" % int(it["idx"]) not in tried]

    def candidates(topic, ctype):
        return [it for it in free if topics.get(int(it["idx"])) == topic and B.can_try(ctype, it)]

    per_topic = Counter()
    for (t, _), n in need.items():
        per_topic[t] += n
    for topic in per_topic:                                         # label more articles where a topic is running out
        cells = {k: n for (t, k), n in need.items() if t == topic}
        enough = lambda: (all(len(candidates(topic, k)) >= 6 * n for k, n in cells.items()) and
                          sum(topics.get(int(it["idx"])) == topic for it in free) >= 6 * sum(cells.values()))
        if not enough():
            hint = SECTION_HINTS.get(topic)
            todo = [it for it in free if int(it["idx"]) not in topics and any(B.can_try(k, it) for k in cells)]
            todo.sort(key=lambda it: not (hint and hint.search(f"{it['raw_category']} {it['headline']}")))
            print(f"Labelling more articles for {topic} ...")
            B.label_items(todo, client, topics, stop=enough)
        print(f"  {topic}: " + ", ".join(f"{k} needs {n}, {len(candidates(topic, k))} candidates" for k, n in cells.items()))

    rng = random.Random(B.RANDOM_SEED)
    supply = {}
    for cell in need:                                               # the news sites take turns inside each cell
        by_src = defaultdict(list)
        for it in candidates(*cell):
            by_src[it["source"]].append(int(it["idx"]))
        for lst in by_src.values():
            rng.shuffle(lst)
        supply[cell] = []
        while any(by_src.values()):
            supply[cell] += [by_src[s].pop() for s in sorted(by_src) if by_src[s]]
        supply[cell].reverse()                                      # so that pop() takes them in this order
    queue, reserved = {c: [] for c in need}, set()
    while True:                                                     # share the articles: the cell that is worst off picks next
        open_cells = [c for c in need if supply[c] and len(queue[c]) < 12 * need[c]]
        if not open_cells:
            break
        cell = min(open_cells, key=lambda c: len(queue[c]) / need[c])
        idx = supply[cell].pop()
        if idx not in reserved:
            reserved.add(idx)
            queue[cell].append(idx)

    texts = {int(r["idx"]): r for r in B.read_jsonl(os.path.join(OLD_DIR, "articles.jsonl"))}
    missing = [{"idx": i} for q in queue.values() for i in q if i not in texts]
    texts.update(B.get_texts(path, missing))

    nd = NearDup()
    for r in ok:
        nd.add(r["pair_id"], r["original"]["headline"] + " " + r["original"]["content"])
    calls, start = 0, sum(need.values())
    while any(n > 0 and queue[c] for c, n in need.items()):
        for cell in [c for c, n in need.items() if n > 0 and queue[c]]:
            if limit and calls >= limit:
                print(f"Stopped after {calls} articles (--limit).")
                return
            topic, ctype = cell
            idx = queue[cell].pop(0)
            if idx not in texts:
                continue
            row = dict(texts[idx], article_id="NS%07d" % idx, topic=topic)
            head, body = row[B.COL["headline"]], row[B.COL["content"]]
            if nd.find(row["article_id"], f"{head} {body}"):
                continue
            avoid = avoid_list(ctype, rows)
            extra = EXTRA_RULES.format(avoid=("- These values are used too often already, choose something else: " +
                                              ", ".join(avoid).replace("{", "").replace("}", "")) if avoid else "")
            main, article = B.ALTER_PROMPT.split("\nHeadline:\n", 1)
            prompt = (main + extra + "\nHeadline:\n" + article).format(
                ctype=ctype, definition=B.CHANGE_TYPES[ctype], headline=head, content=body)
            rec = B.build_record(row, client.call_json(prompt, B.ALTER_SCHEMA, temperature=0.8), ctype, client.model)
            calls += 1
            if rec["status"] == "ok" and rec["clean"]:
                chk, err = check_pair(client, rec)
                if err:
                    print(f"  {rec['pair_id']}: check failed ({err}); skipped")
                    continue                                        # not saved, so it can be tried again
                rec = with_check(rec, chk)
            append("topup.jsonl", rec)
            rows.append(rec) if rec["status"] == "ok" else None
            if rec["status"] == "ok" and rec["clean"]:
                nd.add(rec["pair_id"], f"{head} {body}")
                got = (topic, rec["change_type"])
                if got in need:
                    need[got] -= 1
            if calls % 25 == 0:
                print(f"  {calls} articles tried, {sum(max(0, n) for n in need.values()):,} of {start:,} pairs still to make", flush=True)
    left = {f"{t} / {k}": n for (t, k), n in need.items() if n > 0}
    print("Every cell is full. Run --export." if not left else
          f"Ran out of candidates for {left}. Run --fill again: it will label more articles.")


SECTION_HINTS = {
    "SPORTS": re.compile(r"sport|ක්‍රීඩා|ක්රීඩා|ක්‍රිකට්|ක්රිකට්|cricket", re.I),
    "INTERNATIONAL": re.compile(r"world|international|foreign|විදෙස්|ලෝක", re.I),
    "ECONOMY_BUSINESS": re.compile(r"business|econom|finance|ව්‍යාපාර|ව්යාපාර|ආර්ථික", re.I),
    "POLITICS": re.compile(r"politic|දේශපාලන", re.I),
    "CRIME_LAW": re.compile(r"crime|court|law|අපරාධ|අධිකරණ|පොලි", re.I),
}


# ---------------------------------------------------------------------------------------------- step: --export
def save_excel(path, sheets):
    import pandas as pd
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df = df.apply(lambda col: col.map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v)[:32000] if isinstance(v, str) else v))
            df.to_excel(xw, sheet_name=name, index=False)
        B._style_workbook(xw.book)


def shortcut_test():
    """Bag-of-words classifier on the final split. Near 50% is ideal: words alone should not reveal the label."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return "not run (pip install scikit-learn, then run --export again)"
    import pandas as pd
    df = pd.read_csv(new("dataset_flat.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    text = df["headline"] + " \n " + df["content"]
    tr, te = df["split"] == "train", df["split"] == "test"
    vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(C=100, max_iter=300, solver="liblinear").fit(vec.fit_transform(text[tr]), df["label_id"][tr])
    return f"{(clf.predict(vec.transform(text[te])) == df['label_id'][te]).mean():.1%} accuracy on the test split"


def export(allow_partial):
    import pandas as pd
    chosen, spare, short = status()
    if short and not allow_partial:
        sys.exit("\nNot exported: some cells are not full. Run --fill, or add --partial to export anyway.")
    if not chosen:
        sys.exit("Nothing to export yet.")
    B.OUTPUT_DIR = NEW_DIR
    records = {r["pair_id"]: r for r in chosen}
    B.load_progress = lambda: records                               # B.export_all then exports exactly these pairs
    B.export_all()

    rng = random.Random(B.RANDOM_SEED)
    cells = defaultdict(list)
    for r in sorted(chosen, key=lambda r: r["pair_id"]):
        cells[(r["topic"], r["change_type"])].append(r)
    pick = [r for c in cells.values() for r in rng.sample(c, min(5, len(c)))]
    rng.shuffle(pick)
    review = pd.DataFrame([{
        "no": n, "pair_id": r["pair_id"], "topic": r["topic"], "change_type": r["change_type"],
        "checker_central": r["qa"]["verify_central"],
        "changes": "\n".join(f"[{c['field']}] {c['original_text']} -> {c['altered_text']}" for c in r["changes"]),
        "headline": r["original"]["headline"], "altered_headline": r["altered"]["headline"],
        "content": r["original"]["content"], "altered_content": r["altered"]["content"],
        "TOPIC OK (y/n)": "", "TYPE OK (y/n)": "", "CENTRAL (y/n)": "", "PLAUSIBLE (y/n)": "",
        "KEEP (y/n)": "", "NOTES": ""} for n, r in enumerate(pick, 1)])
    seen = {r["pair_id"] for r in pick}
    rest = [r for r in sorted(chosen, key=lambda r: r["pair_id"]) if r["pair_id"] not in seen]
    topic = pd.DataFrame([{"no": n, "pair_id": r["pair_id"], "headline": r["original"]["headline"],
                           "content": r["original"]["content"], "gemini_topic": r["topic"], "MY TOPIC": ""}
                          for n, r in enumerate(rng.sample(rest, min(100, len(rest))), 1)])
    path = new("hand_review.xlsx")
    if os.path.exists(path):
        print("hand_review.xlsx already exists and was NOT overwritten (your answers may be in it).")
    else:
        save_excel(path, {"Pairs (240)": review, "Topics (100)": topic})
        print(f"Wrote hand_review.xlsx: {len(review)} pairs and {len(topic)} topic checks.")
    central = sum(bool(r["qa"]["verify_central"]) for r in chosen)
    print(f"Central changed fact: {central:,} of {len(chosen):,} pairs ({central / len(chosen):.0%}). Spare good pairs: {len(spare):,}.")
    print("Shortcut test:", shortcut_test())


def main():
    ap = argparse.ArgumentParser(description="Finish Dataset A (see the notes at the top of this file)")
    step = ap.add_mutually_exclusive_group(required=True)
    for name in ("status", "recheck", "fill", "export"):
        step.add_argument("--" + name, action="store_true")
    ap.add_argument("--limit", type=int, help="small test run")
    ap.add_argument("--rpm", type=int, help="Gemini requests per minute")
    ap.add_argument("--partial", action="store_true", help="with --export: export even if some cells are not full")
    a = ap.parse_args()
    os.makedirs(NEW_DIR, exist_ok=True)
    if a.rpm:
        B.REQUESTS_PER_MINUTE = a.rpm
    if a.status:
        status()
    elif a.export:
        export(a.partial)
    else:
        client = B.GeminiClient(B.MODEL_NAME)
        try:
            (recheck if a.recheck else fill)(client, a.limit)
        except KeyboardInterrupt:
            print("\nStopped. Finished work is saved; run the same command to continue.")
        except (B.FatalApiError, B.NetworkDownError) as e:
            sys.exit(f"\nStopped: {e}\nFinished work is saved; run the same command to continue.")


if __name__ == "__main__":
    main()
