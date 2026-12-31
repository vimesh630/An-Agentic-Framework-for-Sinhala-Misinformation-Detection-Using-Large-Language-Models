#!/usr/bin/env python3
"""
Finish Dataset A with STRONG pairs only: 10,000 pairs, equal in every topic x change-type cell
=============================================================================================
Uses build_dataset_v2.py (same folder) and READS dataset_v3_output. It never changes that folder.
Everything new goes to dataset_v4_output.

A pair is STRONG when all of these are true:
  1. the changed fact is the main point, and the headline or the first lines show it
  2. the altered article agrees with itself from start to end (checked by a reader who sees ONLY the altered article)
  3. the new statement is really false, not the same news in other words
  4. it is realistic, natural Sinhala, and only one fact is false

Run in this order (same .env and gcloud login as before)
  1. python dataset_builder/finalize_dataset_a.py --test 24 --model gemini-3.1-flash-lite     the model used until now
     python dataset_builder/finalize_dataset_a.py --test 24 --model gemini-3.8-flash          a stronger model, SAME 24 articles
        Read the test_*.xlsx files in dataset_v4_output, fill in STRONG (y/n), and choose the better model.
        Add --types DATE_TIME,QUOTE_ATTRIBUTION to see whether the hardest change types can be filled at all.
        If a model is "not found", add --location global, or copy its exact name from the Vertex AI Model Garden.
  2. python dataset_builder/finalize_dataset_a.py --fill --six --model <chosen> --budget 5     make new pairs, stop at about 5 dollars
        Repeat with a larger budget until every cell is full. Leave out --six for the original eight change types.
        Add --flexible for equal topics with change types only as equal as the news allows (none above 25% of a topic).
        The choice is remembered in flexible.txt; delete that small file to go back to equal cells.
  3. (optional) python dataset_builder/finalize_dataset_a.py --judge --model <chosen>          also use strong pairs from the old dataset
  4. python dataset_builder/finalize_dataset_a.py --export                      final files + hand_review.xlsx (240 pairs, 100 topics)
  5. Fill in hand_review.xlsx, then run --export again: pairs with KEEP = n are replaced by spare pairs
  --status shows the counts at any time without calling Gemini. Ctrl+C is safe; run the same command to continue.
Saving money: --flex (half price, slower), --think low (less hidden thinking), --check-model gemini-3.1-flash-lite.
Speed: --rpm = requests per minute, --workers = requests at the same time (default 6). Lower both if you see 429 errors.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import build_dataset_v2 as B

OLD_DIR = B.OUTPUT_DIR
NEW_DIR = os.path.join(os.path.dirname(os.path.abspath(OLD_DIR)), "dataset_v4_output")
B.PROMPT_VERSION = "v4.3"
NEAR_DUP = 0.90              # same limit as in the methodology chapter
SPARE = 5                    # extra good pairs per cell, to replace pairs dropped in the hand review
VALUE_CAP = 12               # a new value used more often than this (per change type) goes on the avoid list
PRICES = {                   # US dollars per million tokens (input, output) at the global endpoint, from Google's price page
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.8-flash": (0.75, 3.75) if time.strftime("%Y-%m-%d") < "2027-01-01" else (1.50, 7.50),
}
MIN_SIMILARITY = 0.70        # lower than before (0.85): sentences that depend on the changed fact must change too
TYPES_OFFERED = 5            # change types the model may choose from for one article
MAX_EDITS = 8                # an alteration that needs more rewritten sentences than this is refused
LEAD_CHARS = 200             # "first lines" of the article
SIX = False                  # True = six change types: no DATE_TIME, and "who said it" belongs to PERSON or ORGANISATION
SPEAKER_TYPES = ("PERSON", "ORGANISATION", "LOCATION")

MAKE_PROMPT = """You help to build a research dataset for detecting misinformation in Sinhala news.
Turn the real article below into a FALSE article that a careful reader would believe, and that reports the MAIN point of the story wrongly.

You may use ONE of these change types. Pick the one that fits the MAIN point of this story best:
{types_block}

Work in this order:
1. Read the whole article. Decide what its main claim is: what a reader would remember.
2. Choose ONE fact inside that main claim, of one of the types above. If no listed type fits the main claim, set "possible" to false. Do not settle for a side detail.
3. Choose a new value that is WRONG but realistic for this exact story, place and year: the same kind of person, body, place, number or result. A person must hold a role in which they could really do or say this. Never an absurd or famous-for-something-else choice.
4. Find EVERY sentence that states the fact or depends on it: other mentions, titles, pronouns, related places, totals, reasons, consequences, quotes. Rewrite each of them as little as possible, so that the finished article agrees with itself from start to end.
   Examples: if the speaker changes, his title, party and every later mention must change too. If a rate goes down instead of up, the reason given for it must fit. If the country changes, the city must change too. If a man survives, nobody may investigate his death.
5. The headline or the first sentence must show the wrong fact.
6. If this needs more than {max_edits} rewritten sentences, or some sentence would still disagree, choose another fact, or set "possible" to false. A refused article is better than a weak one.

Do not:
- say the same news in other words ("today, the 30th" -> "December 30"). The new statement must be impossible if the original is true.
- change relative words such as ඊයේ, අද or හෙට, or move the event to a time after the article was written.
- simply add "not" to a sentence when the rest of the article still describes the event.
- add notes, warnings, or new facts. Keep the style, the length and all other sentences the same.
{avoid}
Return:
- possible: true or false
- change_type: the type you used
- main_claim and false_claim: one short English sentence each
- edits: one entry for every changed sentence, with field ("headline" or "content"), original_sentence (copied EXACTLY from the article) and altered_sentence (natural, grammatical Sinhala)

Headline:
{headline}

Content:
{content}
"""
_b, _s = {"type": "BOOLEAN"}, {"type": "STRING"}


def _schema(**props):
    return {"type": "OBJECT", "properties": props, "required": list(props)}


MAKE_SCHEMA = _schema(possible=_b, change_type=_s, main_claim=_s, false_claim=_s, edits={"type": "ARRAY", "items": _schema(
    field=_s, original_sentence=_s, altered_sentence=_s)})

READ_PROMPT = """Read this Sinhala news article as a careful editor.
Do NOT use your own knowledge about whether the news is true. It does not matter here. Judge only whether the article agrees with ITSELF.

Headline:
{headline}

Content:
{content}

Answer:
- conflict: true if two parts of the article (the headline counts too) cannot both be true, for example the headline says someone survived but the text speaks of the dead man, a statement is given to one person but the text then names another as the speaker, a city is placed in the wrong country, or a reason fits the opposite of what is reported. A small gap or an unusual event is not a conflict.
- conflict_quote: the two parts that disagree, copied from the article (empty if none)
- absurd: true if no reader would believe it, for example a sportsman or politician in a role that makes no sense
- reason: maximum 15 words in English
"""
READ_SCHEMA = _schema(conflict=_b, conflict_quote=_s, absurd=_b, reason=_s)

COMPARE_PROMPT = """You are checking one pair of a Sinhala misinformation dataset: a real article and a version that was altered on purpose.
The altered version is SUPPOSED to be factually wrong. Being wrong is not a fault.

Change types:
{types_block}
- OTHER: none of the above

ORIGINAL headline: {headline}
ORIGINAL content: {content}

ALTERED headline: {altered_headline}
ALTERED content: {altered_content}

Changed parts (original -> altered):
{changes_block}
{conflict_note}
Answer in this order:
- is_speaker: true if the changed person, body or place is the SOURCE of a statement: the one who says, announces, reports, warns or claims something
- change_type: the ONE type that fits best.{speaker_rule}
- one_fact: true if one fact is false and all other edits only follow from it
- really_false: true if the altered main statement cannot be true when the original is true. False if it says the same thing in other words, or both could be true.
- main_point: true if the wrong fact is what a reader would remember from the story. False if it is a detail.
- natural: true if the CHANGED parts are grammatical, natural Sinhala. Ignore typing errors that are already in the original.
- new_conflict: true if the altered version contradicts itself in a way that the original does not
- reason: maximum 15 words in English
"""
COMPARE_SCHEMA = _schema(is_speaker=_b, change_type=_s, one_fact=_b, really_false=_b, main_point=_b,
                         natural=_b, new_conflict=_b, reason=_s)


# ---------------------------------------------------------------------------------------------- small helpers
def new(name):
    return os.path.join(NEW_DIR, name)


FLEXIBLE = False             # True = every topic gets the same number; change types are as equal as the news allows
TYPE_CAP = 0.25              # in flexible mode, no change type may fill more than this part of a topic


def topic_targets():
    """Pairs per topic: always equal (the first topics take the remainder)."""
    out = Counter()
    for (t, _), n in B.cell_quotas().items():
        out[t] += n
    return out


def type_cap():
    return round(TYPE_CAP * B.N_PAIRS / len(B.TOPICS))


def level_quotas(counts):
    """Flexible mode: in every topic, raise all change types to the same level, as far as the pairs allow."""
    quotas = {}
    for topic, total in topic_targets().items():
        have = {k: min(counts[(topic, k)], type_cap()) for k in B.CHANGE_TYPES}
        q, left = {k: 0 for k in have}, total
        while left > 0 and any(q[k] < have[k] for k in have):
            grow = [k for k in have if q[k] < have[k]]
            step = max(1, min(left // len(grow), min(have[k] - q[k] for k in grow)))
            for k in grow:
                if left > 0:
                    q[k] += step
                    left -= step
        quotas.update({(topic, k): n for k, n in q.items()})
    return quotas


def price(model):
    return PRICES.get(model, max(PRICES.values()))                  # an unknown model is counted at the highest price


def use_six_types():
    """Six change types instead of eight. The quotas of all cells follow from B.CHANGE_TYPES."""
    global SIX
    SIX = True
    for k in ("DATE_TIME", "QUOTE_ATTRIBUTION"):
        B.CHANGE_TYPES.pop(k, None)
    B.CHANGE_TYPES["PERSON"] = ("the identity of the person at the centre of the story: who did it, who it happened to, or who made "
                                "the statement (not a nationality or a group)")
    B.CHANGE_TYPES["ORGANISATION"] = ("the organisation, party, company, ministry or institution at the centre of the story: which one did it, "
                                      "or which one announced it (a country is LOCATION)")


_write_lock = threading.Lock()


def append(name, row):
    with _write_lock, open(new(name), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def types_text(types=None):
    return "\n".join(f"- {k}: {B.CHANGE_TYPES[k]}" for k in (types or B.CHANGE_TYPES))


class Client(B.GeminiClient):
    """The builder's client, made safe for several requests at the same time. It also counts tokens and money."""

    def __init__(self, model, check_model=None, flex=False, think=None):
        super().__init__(model)
        self.check_model, self.flex, self.think = check_model or model, flex, think
        self._lock, self._next = threading.Lock(), 0.0
        self.tokens, self.dollars = Counter(), 0.0
        if flex:                                                    # half price, slower; only on the global endpoint
            from google import genai
            self.client = genai.Client(vertexai=True, project=B.GCP_PROJECT, location="global", http_options=self.types.HttpOptions(
                api_version="v1", timeout=600000, headers={"X-Vertex-AI-LLM-Request-Type": "shared",
                                                           "X-Vertex-AI-LLM-Shared-Request-Type": "flex"}))
            B.MAX_RETRIES = 6
        try:
            thinking = self.types.ThinkingConfig(thinking_level=think) if think else None
        except Exception:
            sys.exit("Your google-genai package is too old for --think. Run: pip install --upgrade google-genai")
        real = self.client.models.generate_content

        def counted(**kw):
            if think and kw["model"] == model:
                kw["config"].thinking_config = thinking
            resp = real(**kw)
            u = getattr(resp, "usage_metadata", None)
            n_in = getattr(u, "prompt_token_count", 0) or 0
            think_n = getattr(u, "thoughts_token_count", 0) or 0
            n_out = (getattr(u, "candidates_token_count", 0) or 0) + think_n
            half = "FLEX" in str(getattr(u, "traffic_type", "")).upper()
            p_in, p_out = price(kw["model"])
            with self._lock:
                self.tokens.update({"requests": 1, "input": n_in, "output": n_out, "of which thinking": think_n,
                                    "requests at half price": int(half)})
                self.dollars += (n_in * p_in + n_out * p_out) / 1e6 * (0.5 if half else 1)
            return resp
        self.client.models.generate_content = counted

    def _throttle(self):
        with self._lock:
            start = max(time.time(), self._next)
            self._next = start + 60.0 / self.rpm
        time.sleep(max(0.0, start - time.time()))

    def cost(self):
        return self.dollars

    def usage(self):
        t = self.tokens
        text = (f"About ${self.dollars:.2f}. {t['requests']:,} requests ({t['requests at half price']:,} at half price), {t['input']:,} input "
                f"and {t['output']:,} output tokens, of which {t['of which thinking']:,} thinking.")
        if self.flex and t["requests"] and not t["requests at half price"]:
            text += "\nWARNING: Google did not confirm the half price (Flex). Check your billing page before a long run."
        return text


def in_parallel(work, items, workers):
    """Run work(item) in several threads and give back (item, result) as they finish. Stops cleanly on an error."""
    pool = ThreadPoolExecutor(workers)
    jobs = {pool.submit(work, it): it for it in items}
    try:
        for j in as_completed(jobs):
            yield jobs[j], j.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def load_old():
    """Clean pairs of the first run."""
    latest = {r["pair_id"]: r for r in B.read_jsonl(os.path.join(OLD_DIR, "progress.jsonl"))}
    if not latest:
        sys.exit(f"No progress.jsonl found in {OLD_DIR}")
    return {p: r for p, r in latest.items() if r["status"] == "ok" and r.get("clean")}


def load_judged():
    return {r["pair_id"]: r for r in B.read_jsonl(new("judged.jsonl"))}


def load_made():
    return {r["pair_id"]: r for r in B.read_jsonl(new("made.jsonl"))}


def load_drops():
    """Pairs you marked KEEP = n in hand_review.xlsx. They are left out and a spare pair takes the place."""
    path = new("hand_review.xlsx")
    if not os.path.exists(path):
        return set()
    import pandas as pd
    df = pd.read_excel(path, sheet_name=0, dtype=str)
    return set(df.loc[df["KEEP (y/n)"].fillna("").str.strip().str.lower().str.startswith("n"), "pair_id"])


# ---------------------------------------------------------------------------------------------- judging a pair
def shows_early(original, altered):
    """The headline or the first lines are different."""
    return (B.ws(original["headline"]) != B.ws(altered["headline"]) or
            B.ws(original["content"])[:LEAD_CHARS] != B.ws(altered["content"])[:LEAD_CHARS])


def judge(client, r):
    """Two separate requests. Returns (answers, None) or (None, error)."""
    a, o = r["altered"], r["original"]
    read = client.call_json(READ_PROMPT.format(headline=a["headline"], content=a["content"]), READ_SCHEMA, temperature=0.0,
                            model=client.check_model)
    if "_error" in read or not all(k in read for k in READ_SCHEMA["required"]):
        return None, read.get("_error", "incomplete answer")
    out = {"read": read}
    if read["absurd"]:
        return out, None                                            # already weak: the second request is not needed
    note = ("\nAn editor who saw only the altered version reported this conflict: " + str(read["conflict_quote"])[:400] +
            "\nCheck whether the changes caused it, or whether it is already in the original.\n") if read["conflict"] else ""
    changes = "\n".join(f'- [{c["field"]}] "{c["original_text"]}" -> "{c["altered_text"]}"' for c in r["changes"][:12])
    comp = client.call_json(COMPARE_PROMPT.format(
        types_block=types_text(), headline=o["headline"], content=o["content"], altered_headline=a["headline"],
        altered_content=a["content"], changes_block=changes, conflict_note=note,
        speaker_rule="" if SIX else " If is_speaker is true, use QUOTE_ATTRIBUTION, even when a name of a person or organisation was changed."),
        COMPARE_SCHEMA, temperature=0.0, model=client.check_model)
    if "_error" in comp or not all(k in comp for k in COMPARE_SCHEMA["required"]):
        return None, comp.get("_error", "incomplete answer")
    comp["change_type"] = str(comp["change_type"]).strip().upper()
    out["compare"] = comp
    return out, None


def verdict(ans):
    """(final change type, None) for a strong pair, else (type or None, why it is weak)."""
    read, comp = ans["read"], ans.get("compare")
    if read["absurd"]:
        return None, "not believable"
    t = comp["change_type"]
    if not SIX and comp["is_speaker"] and t in SPEAKER_TYPES:
        t = "QUOTE_ATTRIBUTION"
    for ok, why in ((not comp["new_conflict"], "contradicts itself"), (comp["natural"], "not natural Sinhala"),
                    (t in B.CHANGE_TYPES, "no valid change type"), (comp["really_false"], "not really false"),
                    (comp["main_point"], "only a detail"), (comp["one_fact"], "more than one fact")):
        if not ok:
            return t, why
    return t, None


def with_verdict(r, ans):
    """A copy of the pair with the final type and the answers of both checks in qa."""
    t, weak = verdict(ans)
    t = t or r["change_type"]
    comp = ans.get("compare") or {}
    qa = dict(r["qa"], judge=ans, verify_type=comp.get("change_type"), verify_central=bool(comp.get("main_point")),
              verify_one_fact=bool(comp.get("one_fact")), verify_reason=comp.get("reason") or ans["read"]["reason"],
              type_agreed=comp.get("change_type") == t, type_matches_assignment=r["assigned_type"] == t,
              needs_review=bool(weak), review_reason=weak or "")
    qa.pop("relabelled_from", None)
    if t != r["assigned_type"]:
        qa["relabelled_from"] = r["assigned_type"]
    return dict(r, change_type=t, clean=not weak, qa=qa, changes=[dict(c, change_type=t) for c in r["changes"]])


# ---------------------------------------------------------------------------------------------- making a pair
def put_back(original, altered):
    """The original text with only the word changes of `altered` (keeps the original spacing).
    Same idea as B.reconstruct, but a deleted part never glues the words around it together."""
    ot, at, matcher = B._compare(original, altered)
    out, pos = [], 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        new_part = altered[at[j1][1]:at[j2 - 1][2]] if j2 > j1 else ""
        if i2 > i1:
            start, end = ot[i1][1], ot[i2 - 1][2]
            if not new_part and (start == 0 or original[start - 1].isspace()):
                while end < len(original) and original[end] in " \t":
                    end += 1
        else:
            start = end = ot[i1 - 1][2] if i1 > 0 else 0
            glued = j1 > 0 and at[j1][1] == at[j1 - 1][2]           # for example a comma straight after a word
            new_part = (new_part if glued else " " + new_part) if i1 > 0 else new_part + " "
        out += [original[pos:start], new_part]
        pos = end
    return "".join(out) + original[pos:]


def _key(token):
    return B.ZERO_WIDTH.sub("", B.unicodedata.normalize("NFC", token))


def apply_edits(text, edits):
    """Put the rewritten sentences into the ORIGINAL text. Returns (new text, None) or (None, problem).
    Sentences are matched word by word, so spaces and invisible joiners copied differently by the model do not matter."""
    tokens = B._tokens(text)
    keys = [_key(t[0]) for t in tokens]
    spans = []
    for e in edits:
        want = [_key(t[0]) for t in B._tokens(str(e.get("original_sentence", "")))]
        if not want or not str(e.get("altered_sentence", "")).strip():
            return None, "an empty sentence in the edits"
        n = len(want)
        hits = [i for i in range(len(keys) - n + 1) if keys[i] == want[0] and keys[i:i + n] == want]
        if not hits:
            return None, "a sentence in the edits is not in the article"
        for i in hits:
            start, end = tokens[i][1], tokens[i + n - 1][2]
            span = (start, end, put_back(text[start:end], str(e["altered_sentence"]).strip()))
            if span not in spans:                                   # the same sentence can be listed twice
                spans.append(span)
    spans.sort()
    out, pos = [], 0
    for start, end, value in spans:
        if start < pos:
            return None, "two edits overlap"
        out += [text[pos:start], value]
        pos = end
    return "".join(out) + text[pos:], None


def make_pair(client, row, types, avoid):
    """One new pair, or a failed record with the reason. Not judged yet."""
    pid, head, body = row["article_id"], row[B.COL["headline"]], row[B.COL["content"]]
    base = {"pair_id": pid, "topic": row["topic"], "raw_category": row[B.COL["category"]], "source": row[B.COL["source"]],
            "timestamp": str(row[B.COL["timestamp"]]), "url": row[B.COL["url"]], "assigned_type": None}

    def failed(reason):
        return {**base, "status": "failed", "reason": reason}
    res = client.call_json(MAKE_PROMPT.format(
        types_block=types_text(types), max_edits=MAX_EDITS, headline=head, content=body,
        avoid=("- use these new values, they are used too often already: " + ", ".join(avoid)) if avoid else ""),
        MAKE_SCHEMA, temperature=0.7)
    if "_error" in res:
        return failed("request failed: " + res["_error"])
    ctype = str(res.get("change_type", "")).strip().upper()
    edits = [e for e in res.get("edits") or [] if isinstance(e, dict)]
    if not res.get("possible") or not edits:
        return failed("no strong change possible (Gemini)")
    if ctype not in types:
        return failed(f"used a type that was not offered ({ctype})")
    if len(edits) > MAX_EDITS + 1:
        return failed("too many edits")
    is_head = lambda e: str(e.get("field", "")).strip().lower() == "headline"
    alt_h, err = apply_edits(head, [e for e in edits if is_head(e)])
    if not err:
        alt_c, err = apply_edits(body, [e for e in edits if not is_head(e)])
    if err:
        return failed(err)
    base["assigned_type"] = ctype
    changes = []
    for field, before, after in (("headline", head, alt_h), ("content", body, alt_c)):
        for o, a in B.diff_regions(before, after)[0]:
            changes.append({"change_id": f"{pid}_c{len(changes) + 1}", "field": field, "change_type": ctype, "original_text": o,
                            "altered_text": a, "explanation": str(res.get("false_claim", ""))[:300], "verified": True})
    ratio = B.diff_regions(body, alt_c)[1]
    original, altered = {"headline": head, "content": body}, {"headline": alt_h, "content": alt_c}
    if not changes:
        return failed("nothing changed")
    if not shows_early(original, altered):
        return failed("the change is not in the headline or the first lines")
    if ratio < MIN_SIMILARITY:
        return failed(f"content similarity {ratio:.2f} is low")
    return {**base, "status": "ok", "change_type": ctype, "clean": True, "original": original, "altered": altered, "changes": changes,
            "types": len(B.CHANGE_TYPES), "main_claim": res.get("main_claim", ""), "false_claim": res.get("false_claim", ""),
            "qa": {"n_changes": len(changes), "n_facts": 1, "all_changes_verified": True, "unlogged_diff_regions": 0,
                   "content_similarity": round(ratio, 4), "headline_changed": alt_h != head, "assigned_type": ctype,
                   "format_drift_fixed": False},
            "generation": {"model": client.model, "check_model": client.check_model, "thinking": client.think or "default", "prompt_version": B.PROMPT_VERSION,
                           "generated_at": B.datetime.now(B.timezone.utc).isoformat(timespec="seconds")}}


def make_and_judge(client, row, types, avoid):
    """Returns a finished record, or None when a request failed (the article can then be tried again later)."""
    rec = make_pair(client, row, types, avoid)
    if rec["status"] != "ok":
        return None if rec["reason"].startswith("request failed") else rec
    ans, err = judge(client, rec)
    return None if err else with_verdict(rec, ans)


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
    """All strong pairs, old and new, in a fixed order. A new version of an article wins over the old one."""
    old, made = load_old(), load_made()
    rows = {p: with_verdict(old[p], a["answers"]) for p, a in load_judged().items() if p in old}
    for p, r in made.items():
        if r["status"] == "ok" and (r["clean"] or p not in rows or not rows[p]["clean"]):
            rows[p] = r
    drops = load_drops()
    ok = [r for r in rows.values() if r["clean"] and r["pair_id"] not in drops]
    return sorted(ok, key=lambda r: md5(r["pair_id"])), list(rows.values())


def select(ok, quotas):
    """Fill every cell up to its quota, using each story only once. Returns chosen, spare, counts, near-duplicates."""
    nd, chosen, spare, used, dups = NearDup(), [], [], Counter(), 0
    for r in ok:
        text = r["original"]["headline"] + " " + r["original"]["content"]
        if nd.find(r["pair_id"], text):
            dups += 1
            continue
        nd.add(r["pair_id"], text)
        cell = (r["topic"], r["change_type"])
        (chosen if used[cell] < quotas[cell] else spare).append(r)
        used[cell] += 1
    return chosen, spare, used, dups


def worth_judging(r):
    """Cheap filter for old pairs: the old checker called the fact central, and the change shows early."""
    return bool(r["qa"].get("verify_central")) and shows_early(r["original"], r["altered"])


def status():
    old, judged, made = load_old(), load_judged(), load_made()
    todo = sum(worth_judging(r) for p, r in old.items() if p not in judged)
    ok, rows = good_pairs()
    chosen, spare, used, dups, short = choose(ok)
    weak = Counter(verdict(a["answers"])[1] for a in judged.values())
    print(f"Old pairs: {len(old):,}. Judged: {len(judged):,} ({weak.pop(None, 0):,} strong). Still worth judging: {todo:,}.")
    if weak:
        print("  weak old pairs:", dict(weak.most_common()))
    if made:
        why = Counter("strong" if r.get("clean") else r.get("reason") or r["qa"]["review_reason"] for r in made.values())
        print(f"New pairs tried: {len(made):,}", dict(why.most_common(8)))
    print(f"Near-duplicate stories left out: {dups:,}. Dropped in your hand review: {len(load_drops()):,}")
    B.print_grid("Strong pairs that would go into the dataset now:", Counter((r["topic"], r["change_type"]) for r in chosen))
    print(f"\n{len(chosen):,} of {B.N_PAIRS:,} pairs ready; {sum(short.values()):,} still needed in {len(short)} "
          f"{'topics' if FLEXIBLE else 'cells'}.")
    return chosen, spare, short


def choose(ok):
    """The pairs of the final dataset. Returns chosen, spare, counts, near-duplicates, missing pairs."""
    if not FLEXIBLE:
        quotas = B.cell_quotas()
        chosen, spare, used, dups = select(ok, quotas)
        short = {f"{t} / {k}": q - used[(t, k)] for (t, k), q in quotas.items() if used[(t, k)] < q}
        return chosen, spare, used, dups, short
    every, _, used, dups = select(ok, defaultdict(lambda: 10 ** 9))
    quotas, taken, chosen, spare = level_quotas(used), Counter(), [], []
    for r in every:
        cell = (r["topic"], r["change_type"])
        (chosen if taken[cell] < quotas[cell] else spare).append(r)
        taken[cell] += 1
    got = Counter(r["topic"] for r in chosen)
    short = {t: n - got[t] for t, n in topic_targets().items() if got[t] < n}
    return chosen, spare, used, dups, short


# ---------------------------------------------------------------------------------------------- step: --judge
def judge_old(client, workers):
    judged = load_judged()
    todo = sorted((r for p, r in load_old().items() if p not in judged and worth_judging(r)), key=lambda r: md5(r["pair_id"]))
    print(f"{len(judged):,} old pairs judged already, {len(todo):,} to do. Pairs that change only a detail are skipped.")
    strong = failed = done = 0
    for r, (ans, err) in in_parallel(lambda r: judge(client, r), todo, workers):
        if err:                                                     # not saved, so the next run tries it again
            failed += 1
            print(f"  {r['pair_id']}: {err}")
            if failed >= 20 and failed > done:
                sys.exit("Most requests are failing. Fix the problem above and run the same command again.")
            continue
        append("judged.jsonl", {"pair_id": r["pair_id"], "model": client.model, "answers": ans})
        done += 1
        strong += verdict(ans)[1] is None
        if done % 100 == 0:
            print(f"  {done:,} of {len(todo):,} judged, {strong:,} strong", flush=True)
    print(f"Done: {done:,} judged, {strong:,} strong, {failed:,} failed requests" + (" (run --judge again for those)." if failed else "."))


# ---------------------------------------------------------------------------------------------- step: --fill
def avoid_list(rows):
    count = Counter(B.ws(r["changes"][0]["altered_text"]) for r in rows if r["clean"] and r["changes"])
    return [v for v, n in count.most_common(20) if n > VALUE_CAP and len(v) > 3 and not re.search(r"\d", v)]


def stock(topics):
    """Articles whose full text is already on disk: {idx: row}. These cost nothing to read."""
    rows = {}
    for folder in (OLD_DIR, NEW_DIR):
        for r in B.read_jsonl(os.path.join(folder, "articles.jsonl")):
            if int(r["idx"]) in topics:
                rows[int(r["idx"])] = r
    return rows


def all_topics():
    out = {}
    for folder in (OLD_DIR, NEW_DIR):
        out.update({int(r["idx"]): r["topic"] for r in B.read_jsonl(os.path.join(folder, "topics.jsonl"))})
    return out


def fetch_more(client, topic, wanted, topics, have):
    """Take `wanted` more articles of this topic from NSINA, labelling topics first if there are not enough."""
    path = B.nsina_file()
    pool = [it for it in B.get_pool(path, B.get_index(path)) if int(it["idx"]) not in have]
    mine = lambda: [int(it["idx"]) for it in pool if topics.get(int(it["idx"])) == topic]
    B.OUTPUT_DIR = NEW_DIR                                          # labels and texts are written to the new folder only
    try:
        if len(mine()) < wanted:
            hint = SECTION_HINTS.get(topic)
            todo = [it for it in pool if int(it["idx"]) not in topics]
            todo.sort(key=lambda it: not (hint and hint.search(f"{it['raw_category']} {it['headline']}")))
            print(f"  labelling more articles to find {topic} ...", flush=True)
            B.label_items(todo, client, topics, stop=lambda: len(mine()) >= wanted)
        B.get_texts(path, [{"idx": i} for i in mine()[:wanted]])
    finally:
        B.OUTPUT_DIR = OLD_DIR


def fill(client, workers, limit, budget):
    quotas = B.cell_quotas()
    if not load_judged():
        print("No old pairs are used: every pair will be new, from one model and one prompt.")
    ok, rows = good_pairs()
    if FLEXIBLE:                                                    # rem = pairs a topic still needs; need = room per change type
        used = choose(ok)[2]
        cap = type_cap()
        rem = {t: n + SPARE * len(B.CHANGE_TYPES) - sum(min(used[(t, k)], cap) for k in B.CHANGE_TYPES) for t, n in topic_targets().items()}
        need = {(t, k): cap - used[(t, k)] if rem[t] > 0 else 0 for t in rem for k in B.CHANGE_TYPES}
    else:
        _, _, used, _ = select(ok, quotas)
        need = {c: q + SPARE - used[c] for c, q in quotas.items() if used[c] < q}
        rem = None

    def still():
        """Pairs still to make, per topic."""
        out = Counter()
        for (t, _), n in need.items():
            if n > 0:
                out[t] += n
        return Counter({t: min(n, rem[t]) for t, n in out.items() if rem[t] > 0}) if FLEXIBLE else out
    if not still():
        print("Everything is full. Run --export.")
        return
    total = sum(still().values())
    print(f"Strong pairs to make (with a few spare): {total:,}. " + ("Topics equal, change types as equal as possible." if FLEXIBLE else
                                                                    f"{len(need)} cells are short."))
    topics = all_topics()
    articles = stock(topics)
    blocked = {int(r["pair_id"][2:]) for r in ok} | {int(p[2:]) for p in load_made()}
    nd = NearDup()
    for r in ok:
        nd.add(r["pair_id"], r["original"]["headline"] + " " + r["original"]["content"])

    def queue_for(topic):
        ids = [i for i in articles if topics[i] == topic and i not in blocked]
        random.Random(B.RANDOM_SEED).shuffle(ids)
        return ids
    queues = {t: queue_for(t) for t in {c[0] for c in need}}
    print("Articles ready to try: " + ", ".join(f"{t} {len(q):,}" for t, q in sorted(queues.items())))
    tried = made = errors = 0
    next_note = 50
    refills = Counter()
    while any(n > 0 for n in need.values()):
        if client.cost() >= budget:
            print(f"Stopped: this run reached the budget of ${budget:.2f}. Run the same command to continue.")
            break
        batch, avoid = [], avoid_list(rows)
        waiting_types = Counter()                                   # articles in this batch already aimed at a cell
        for _ in range(workers * 4):
            left = Counter({t: n for t, n in still().items() if queues[t]})
            if not left or (limit and tried + len(batch) >= limit):
                break
            topic = max(left, key=lambda t: left[t] / (1 + waiting_types[t]))
            idx = queues[topic].pop()
            blocked.add(idx)
            row = dict(articles[idx], article_id="NS%07d" % idx, topic=topic)
            text = f"{row[B.COL['headline']]} {row[B.COL['content']]}"
            if nd.find(row["article_id"], text):
                continue
            elig = B.eligibility(row[B.COL["content"]])
            cells = sorted((k for (t, k), n in need.items() if t == topic and n > 0 and B.can_try(k, elig)),
                           key=lambda k: -need[(topic, k)] / (1 + waiting_types[(topic, k)]))[:TYPES_OFFERED]     # the neediest types
            if cells:
                waiting_types[topic] += 1
                waiting_types.update((topic, k) for k in cells)
                batch.append((row, cells))
        if not batch:
            if limit and tried >= limit:
                break
            for topic in {t for (t, _), n in need.items() if n > 0 and not queues[t]}:
                refills[topic] += 1
                want = 4 * still()[topic]
                if refills[topic] <= 5:
                    fetch_more(client, topic, max(100, min(want, 3000)), topics, set(articles))
            articles = stock(topics)
            queues = {t: queue_for(t) for t in queues}
            if not any(queues[t] for (t, _), n in need.items() if n > 0):
                break
            continue
        for (row, _), rec in in_parallel(lambda x: make_and_judge(client, x[0], x[1], avoid), batch, workers):
            tried += 1
            if rec is None:
                errors += 1
                if errors >= 30 and errors > tried / 2:
                    sys.exit("Most requests are failing (see above). Fix it and run the same command again.")
                continue
            append("made.jsonl", rec)
            if rec["status"] == "ok":
                rows.append(rec)
                cell = (rec["topic"], rec["change_type"])
                text = f"{row[B.COL['headline']]} {row[B.COL['content']]}"
                if rec["clean"] and not nd.find(rec["pair_id"], text):
                    nd.add(rec["pair_id"], text)
                    made += 1
                    if need.get(cell, 0) > 0:
                        need[cell] -= 1
                        if FLEXIBLE:
                            rem[cell[0]] -= 1
                            if rem[cell[0]] <= 0:                   # this topic is complete
                                need.update({c: 0 for c in need if c[0] == cell[0]})
        if tried >= next_note:
            next_note = tried + 50
            print(f"  {tried:,} articles tried, {made:,} strong pairs made, {sum(still().values()):,} of {total:,} still to make, about ${client.cost():.2f}", flush=True)
    short = dict(still()) if FLEXIBLE else {f"{t} / {k}": n for (t, k), n in need.items() if n > 0}
    if not short:
        print("Everything is full. Run --export.")
    elif client.cost() >= budget:
        print(f"{tried:,} articles tried, {made:,} strong pairs made. Still short: {sum(short.values()):,}.")
    elif limit:
        print(f"Stopped after {tried} articles (--limit): {made} strong pairs.")
    else:
        print(f"No more articles for: {short}. Send this message to whoever maintains the script.")


SECTION_HINTS = {
    "SPORTS": re.compile(r"sport|ක්‍රීඩා|ක්රීඩා|ක්‍රිකට්|ක්රිකට්|cricket", re.I),
    "INTERNATIONAL": re.compile(r"world|international|foreign|විදෙස්|ලෝක", re.I),
    "ECONOMY_BUSINESS": re.compile(r"business|econom|finance|ව්‍යාපාර|ව්යාපාර|ආර්ථික", re.I),
    "POLITICS": re.compile(r"politic|දේශපාලන", re.I),
    "CRIME_LAW": re.compile(r"crime|court|law|අපරාධ|අධිකරණ|පොලි", re.I),
}


# ---------------------------------------------------------------------------------------------- step: --test
def test(client, n, workers, only):
    """n articles, the same ones for every model, spread over topics and change types. Nothing here enters the dataset."""
    import pandas as pd
    topics = all_topics()
    articles = stock(topics)
    rng = random.Random(7)
    by_topic = defaultdict(list)
    for i in sorted(articles):
        by_topic[topics[i]].append(i)
    types, jobs = list(B.CHANGE_TYPES), []
    for j in range(n):
        topic = list(B.TOPICS)[j % len(B.TOPICS)]
        idx = by_topic[topic].pop(rng.randrange(len(by_topic[topic])))
        row = dict(articles[idx], article_id="NS%07d" % idx, topic=topic)
        elig = B.eligibility(row[B.COL["content"]])
        offer = only or [k for k in types[j % len(types):] + types[:j % len(types)] if B.can_try(k, elig)][:TYPES_OFFERED]
        jobs.append((row, offer))
    results = []
    for (row, offer), rec in in_parallel(lambda x: make_and_judge(client, x[0], x[1], []), jobs, workers):
        ok = rec is not None and rec["status"] == "ok"
        weak = "request failed" if rec is None else rec.get("reason") or rec["qa"]["review_reason"]
        results.append({
            "article": row["article_id"], "topic": row["topic"], "result": weak or "STRONG",
            "type": rec["change_type"] if ok else "", "main claim": rec["main_claim"] if ok else "",
            "false claim": rec["false_claim"] if ok else "",
            "original headline": row[B.COL["headline"]], "altered headline": rec["altered"]["headline"] if ok else "",
            "changes": "\n".join(f"{c['original_text']} -> {c['altered_text']}" for c in rec["changes"]) if ok else "",
            "original content": row[B.COL["content"]], "altered content": rec["altered"]["content"] if ok else "",
            "checker": (rec["qa"]["judge"]["read"]["conflict_quote"] or rec["qa"]["verify_reason"]) if ok else "",
            "STRONG (y/n)": "", "WHY NOT": ""})
        print(f"  {len(results)}/{n} {row['article_id']}: {weak or 'STRONG'}", flush=True)
    results.sort(key=lambda r: (r["result"] != "STRONG", r["article"]))
    name = "_".join((["six"] if SIX else []) + ([f"think-{client.think}"] if client.think else []) +
                    (["check-" + client.check_model] if client.check_model != client.model else []) + [re.sub(r"[^A-Za-z0-9.-]+", "_", client.model)] + (only or []))
    path = new(f"test_{B.PROMPT_VERSION}_{name}.xlsx")
    use = pd.DataFrame({"measure": list(client.tokens), "value": list(client.tokens.values())})
    use.loc[len(use)] = ["dollars", round(client.dollars, 4)]
    save_excel(path, {"Test": pd.DataFrame(results), "Usage": use})
    good = sum(r["result"] == "STRONG" for r in results)
    print(f"\n{good} of {n} articles gave a pair that passed every check. Read {path} and fill in STRONG (y/n).")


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
    if FLEXIBLE:                                                    # the check inside export_all uses the real cell sizes
        final = Counter((r["topic"], r["change_type"]) for r in chosen)
        B.cell_quotas = lambda: {(t, k): final[(t, k)] for t in B.TOPICS for k in B.CHANGE_TYPES}
    B.export_all()

    rng = random.Random(B.RANDOM_SEED)
    cells = defaultdict(list)
    for r in sorted(chosen, key=lambda r: r["pair_id"]):
        cells[(r["topic"], r["change_type"])].append(r)
    pick = [r for c in cells.values() for r in rng.sample(c, min(-(-240 // len(cells)), len(c)))]
    rng.shuffle(pick)
    pick = pick[:240]
    review = pd.DataFrame([{
        "no": n, "pair_id": r["pair_id"], "topic": r["topic"], "change_type": r["change_type"],
        "false_claim": r.get("false_claim", ""),
        "changes": "\n".join(f"[{c['field']}] {c['original_text']} -> {c['altered_text']}" for c in r["changes"]),
        "headline": r["original"]["headline"], "altered_headline": r["altered"]["headline"],
        "content": r["original"]["content"], "altered_content": r["altered"]["content"],
        "TOPIC OK (y/n)": "", "TYPE OK (y/n)": "", "MAIN POINT (y/n)": "", "BELIEVABLE (y/n)": "",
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
    print(f"Spare strong pairs: {len(spare):,}. Old pairs kept: {sum(r['generation']['prompt_version'] != B.PROMPT_VERSION for r in chosen):,}.")
    print("Shortcut test:", shortcut_test())


def main():
    ap = argparse.ArgumentParser(description="Finish Dataset A (see the notes at the top of this file)")
    step = ap.add_mutually_exclusive_group(required=True)
    step.add_argument("--test", type=int, metavar="N", help="try N articles with one model")
    for name in ("status", "judge", "fill", "export"):
        step.add_argument("--" + name, action="store_true")
    ap.add_argument("--model", default=B.MODEL_NAME, help="Gemini model for writing and checking")
    ap.add_argument("--types", help="with --test: offer only these change types, for example DATE_TIME,QUOTE_ATTRIBUTION")
    ap.add_argument("--six", action="store_true", help="use six change types (no DATE_TIME; quotes count as PERSON or ORGANISATION)")
    ap.add_argument("--pairs", type=int, help="size of the final dataset, for example 5000 (default 10000)")
    ap.add_argument("--flexible", action="store_true", help="equal topics; change types as equal as the news allows")
    ap.add_argument("--budget", type=float, default=20.0, help="with --fill: stop this run at about this many US dollars (default 20)")
    ap.add_argument("--flex", action="store_true", help="half price, slower answers (Google Flex PayGo)")
    ap.add_argument("--think", choices=["minimal", "low", "medium", "high"], help="how much the writing model may think; less is cheaper")
    ap.add_argument("--check-model", help="a cheaper model for the two checks, for example gemini-3.1-flash-lite")
    ap.add_argument("--location", help="Vertex AI location, for example global")
    ap.add_argument("--limit", type=int, help="with --fill: stop after this many articles")
    ap.add_argument("--rpm", type=int, default=30, help="requests per minute (default 30)")
    ap.add_argument("--workers", type=int, default=6, help="requests at the same time (default 6)")
    ap.add_argument("--partial", action="store_true", help="with --export: export even if some cells are not full")
    a = ap.parse_args()
    os.makedirs(NEW_DIR, exist_ok=True)
    marker = new("six_types.txt")                                   # remembers the choice for --fill, --status and --export
    if a.six and a.fill:
        if any(r.get("types") == 8 for r in load_made().values()):
            sys.exit("This folder already has pairs made with eight types. Rename made.jsonl first, or run without --six.")
        open(marker, "w").close()
    if a.six or (os.path.exists(marker) and not a.test):
        use_six_types()
    size_file = new("target_pairs.txt")                             # remembers --pairs for --fill, --status and --export
    if a.pairs and a.fill:
        with open(size_file, "w") as f:
            f.write(str(a.pairs))
    if a.pairs:
        B.N_PAIRS = a.pairs
    elif os.path.exists(size_file):
        B.N_PAIRS = int(open(size_file).read())
    flexible = new("flexible.txt")
    if a.flexible and a.fill:
        open(flexible, "w").close()
    global FLEXIBLE
    FLEXIBLE = a.flexible or os.path.exists(flexible)
    if a.status:
        status()
        return
    if a.export:
        export(a.partial)
        return
    B.REQUESTS_PER_MINUTE = a.rpm
    B.GCP_LOCATION = a.location or B.GCP_LOCATION
    client = Client(a.model, a.check_model, a.flex, a.think)
    try:
        if a.test:
            only = [t.strip().upper() for t in (a.types or "").split(",") if t.strip()]
            if set(only) - set(B.CHANGE_TYPES):
                sys.exit(f"Unknown change type. Use: {', '.join(B.CHANGE_TYPES)}")
            test(client, a.test, a.workers, only)
        elif a.judge:
            judge_old(client, a.workers)
        else:
            fill(client, a.workers, a.limit, a.budget)
    except KeyboardInterrupt:
        print("\nStopped. Finished work is saved; run the same command to continue.")
    except (B.FatalApiError, B.NetworkDownError) as e:
        sys.exit(f"\nStopped: {e}\nFinished work is saved; run the same command to continue.")
    finally:
        print(client.usage())


if __name__ == "__main__":
    main()
