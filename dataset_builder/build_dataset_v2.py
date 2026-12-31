#!/usr/bin/env python3
"""
Sinhala misinformation dataset builder, v3: balanced by TOPIC and by CHANGE TYPE
=================================================================================
What is new compared with v2
  * 10,000 pairs by default (10,000 CREDIBLE + 10,000 FALSE articles).
  * Every article gets a clean TOPIC. NSINA's own "category" is the website's section name (for example
    Lankadeepa files most stories under "latest_news"), so Gemini labels the topic from the section name,
    the headline and the first lines. This is a cheap call: 40 articles per request.
  * Equal numbers per topic AND per change type. The script plans a grid (6 topics x 8 change types by default)
    and fills every cell to the same size, for example 1,250 pairs per change type.
  * Each FALSE article changes exactly ONE fact of an ASSIGNED type (every occurrence of that fact, for example in
    the headline and the content). If the article has no suitable fact, Gemini says so and the slot goes to
    another article. If Gemini changes a different type, the pair is counted in that type's cell instead.
  * Only clean pairs count towards the grid (changes verified, nothing unlogged, one fact, one type).
    Other pairs are kept in a separate review sheet.
  * The train/val/test split is stratified by topic x change type (80/10/10 inside every cell).
  * Optional: reuse suitable v2 pairs (--import-v2 path/to/progress.jsonl), which saves Gemini calls.
  * The work is done cell by cell in rotation, so if you stop early the dataset is still balanced.

HOW TO RUN (same setup as v2: .env with GOOGLE_CLOUD_PROJECT; gcloud auth application-default login)
  1. python dataset_builder/build_dataset_v2.py --plan
        Reads NSINA, labels topics (cheap calls) and prints the grid with any shortfall. Alters nothing.
  2. python dataset_builder/build_dataset_v2.py --plan --import-v2 dataset_output/progress.jsonl      (optional: reuse v2 pairs)
  3. python dataset_builder/build_dataset_v2.py --limit 20       test run: 20 articles, then check dataset_v3_output/dataset.xlsx
  4. python dataset_builder/build_dataset_v2.py                  full run. Safe to stop with Ctrl+C and start again.
  5. python dataset_builder/build_dataset_v2.py --export-only    rebuild the Excel/JSON/CSV files without calling Gemini
The v2 output folder is not touched. v3 writes to dataset_v3_output (or OUTPUT_DIR_V3 in .env).
data_structuring.py works on the v3 output too:  python dataset_builder/data_structuring.py dataset_v3_output
"""
import argparse
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import traceback
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Use one thread for the maths libraries. On Windows, OpenBLAS otherwise reserves memory for every CPU thread
# when pandas/numpy load, and can crash with "OpenBLAS error: Memory allocation still failed".
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # stops Sinhala/Unicode printing errors in the Windows terminal
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent          # the main project folder (.env and outputs live there)


def load_env_file():
    """Read KEY=VALUE lines from a .env file (in the main project folder, or in the folder you run from)."""
    for folder in (BASE_DIR, Path.cwd()):
        f = folder / ".env"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    value = value.strip().strip('"').strip("'")
                    if value:
                        os.environ.setdefault(key.strip(), value)


load_env_file()

# =============================================================================
# CONFIG - edit this part
# =============================================================================
OUTPUT_DIR = os.environ.get("OUTPUT_DIR_V3") or str(BASE_DIR / "dataset_v3_output")
NSINA_JSON_PATH = os.environ.get("NSINA_JSON_PATH") or None   # path to NSINA.json; None = download from Hugging Face
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR") or None
HF_REPO, HF_FILE = "sinhala-nlp/NSINA", "NSINA.json"

USE_VERTEX_AI = True              # True = Vertex AI (Google Cloud credits). False = AI Studio API key (GEMINI_API_KEY).
GCP_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT")
GCP_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_NAME = "gemini-3.1-flash-lite"   # the same model string as in v2
TOPIC_MODEL_NAME = MODEL_NAME          # model used to label topics (a cheaper model is fine)

N_PAIRS = 10000                   # 10,000 CREDIBLE + 10,000 FALSE = 20,000 rows

# Clean topics (ask your supervisor if he wants a different set). Every topic gets the same number of pairs.
TOPICS = {
    "POLITICS": "government, parliament, ministers, political parties, elections, public policy",
    "CRIME_LAW": "police, arrests, crime, accidents, courts, investigations, security forces",
    "ECONOMY_BUSINESS": "economy, prices, markets, companies, trade, jobs, taxes, banking",
    "INTERNATIONAL": "stories mainly about other countries or international organisations",
    "SPORTS": "sport events, teams, players and results",
    "SOCIETY": "health, education, weather, disasters, transport, religion, culture, local community and other news",
}

# Change types. Every type gets the same number of pairs. The definitions are written so that they do not overlap.
CHANGE_TYPES = {
    "PERSON": "the name or identity of a specific person who did something or is described (if the person is the SOURCE of a statement, use QUOTE_ATTRIBUTION; not a nationality or a group)",
    "QUOTE_ATTRIBUTION": "who made a statement, announcement or quote: the speaker or source is changed (a person OR an organisation), the statement itself is kept",
    "ORGANISATION": "the name of an organisation, party, company, ministry or institution that did something or is described (if it is the SOURCE of a statement, use QUOTE_ATTRIBUTION; a country is LOCATION)",
    "LOCATION": "a place, village, city, district, country or venue, or a nationality that stands for a country (for example Chinese -> Russian); a country name is always LOCATION",
    "DATE_TIME": "the date, day, month, year or time when the MAIN event happened or will happen, or how long it lasted (not a relative word such as yesterday/tomorrow on its own; not a count or an ordinal such as '30th death')",
    "NUMBER_STATISTIC": "a count, amount, price, rate, percentage, ordinal or other statistic, in digits or in words (for example number of victims, exchange rate, '30th death')",
    "EVENT_OUTCOME": "the result of an event (won/lost, approved/rejected, arrested/released, passed/failed)",
    "CLAIM_REVERSAL": "the direction or truth of the main claim (increase/decrease, will/will not, true/false)",
}
MAX_FACTS = 1                     # facts changed per FALSE article (all occurrences of that fact are changed)

MIN_CHARS, MAX_CHARS = 300, 6000  # articles outside this range are skipped (report this in your methodology)
MIN_SINHALA_SHARE = 0.50          # skip articles that are not mostly Sinhala script
RANDOM_SEED = 42
POOL_SIZE = 80000                 # random candidate articles whose headline is read; topics are labelled from these
RESERVE_FACTOR = 0.60             # extra candidates per topic, ready for slots where Gemini says "not possible"
TOPIC_BATCH = 40                  # articles per topic-labelling request
MAX_TOPIC_CALLS = 3000            # safety cap on topic-labelling requests per run
SPLITS = (0.80, 0.10, 0.10)       # train / val / test inside every topic x change-type cell

REQUESTS_PER_MINUTE = 12          # raise this if your Vertex AI quota allows (fewer hours); lower it if you see 429s
MAX_RETRIES = 4
MIN_SIMILARITY = 0.85
EXCEL_CELL_LIMIT = 32000
PROMPT_VERSION = "v3.3"            # v3.1 central fact; v3.2 sharper types + type check; v3.3 no type overlap, central only recorded
VERIFY_CHANGES = True             # second Gemini call that checks the change type and whether the fact is central
REQUIRE_CENTRAL = False           # True = pairs the checker calls "minor" go to the Review sheet. False = only recorded
RELABEL_TO_CHECKER = True         # generator only repeats the assigned type; if the checker names another valid type,
                                  # the pair takes the checker's type (recorded in qa.relabelled_from). False = reject it
REWORDED_TYPES = ("EVENT_OUTCOME", "CLAIM_REVERSAL")   # one fact, but each occurrence may need different wording

COL = dict(source="Source", timestamp="Timestamp", headline="Headline", content="News Content",
           url="URL", category="Category")

ALTER_PROMPT = """You are helping build a research dataset for misinformation detection in Sinhala.

Below is a real Sinhala news article (headline and content). Create a FALSE version of it by changing exactly ONE fact of this type:
{ctype}: {definition}

Rules:
1. Change only that one fact. Do not change the writing style, tone, length or structure.
2. Everything else in the headline and content must stay IDENTICAL to the original, character for character, including punctuation and line breaks.
3. The change must be plausible and realistic, not absurd, and it must matter to the story.
   Choose the fact that is CENTRAL to the story: preferably part of the main claim in the headline or the first sentence.
   Do NOT choose a minor detail such as a time of day, a background date, a side remark, a secondary person or a number that does not affect the main point.
   A reader who knows the real story should see that the altered article reports it wrongly.
4. If the same fact appears more than once (for example in the headline and in the content), change every occurrence in the same way so the article stays consistent. If the fact appears in the headline, the headline MUST be changed too. Keep the correct Sinhala grammatical endings for each occurrence. Log each occurrence as a separate entry with field "headline" or "content".
5. Do not add notes, warnings or disclaimers to the article.
6. In "changes", log EVERY edit: field ("headline" or "content"), change_type (always "{ctype}"), original_text (copied exactly from the original), altered_text (copied exactly from your altered version) and a short explanation in English (maximum 15 words).
7. original_text and altered_text must be short spans (only the changed words), not whole sentences.
8. If the article has no CENTRAL fact of type {ctype} (only minor details of that type), set "possible" to false, return the original headline and content unchanged and leave "changes" empty.

Headline:
{headline}

Content:
{content}
"""

ALTER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "possible": {"type": "BOOLEAN"},
        "altered_headline": {"type": "STRING"},
        "altered_content": {"type": "STRING"},
        "changes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "field": {"type": "STRING"},
                    "change_type": {"type": "STRING"},
                    "original_text": {"type": "STRING"},
                    "altered_text": {"type": "STRING"},
                    "explanation": {"type": "STRING"},
                },
                "required": ["field", "change_type", "original_text", "altered_text", "explanation"],
            },
        },
    },
    "required": ["possible", "altered_headline", "altered_content", "changes"],
}

VERIFY_PROMPT = """You are checking one item of a Sinhala misinformation dataset. A real news article was altered to make it false.
Judge the alteration INDEPENDENTLY; do not assume the label you might expect.

Change types (choose exactly one, or OTHER if none fits):
{types_block}
- OTHER: none of the above

Original headline:
{headline}

The changes (original -> altered), each with the surrounding original text:
{changes_block}

Answer:
- change_type: the ONE type that best describes what was changed (all listed changes belong to the same fact).
- central: true if the changed fact is part of the main point of the story (what a reader would remember), false if it is a minor detail.
- one_fact: true if all listed changes alter the SAME single fact (different wordings of one change count as one fact), false if two or more different facts were changed.
- reason: maximum 15 words in English.
"""

VERIFY_SCHEMA = {
    "type": "OBJECT",
    "properties": {"change_type": {"type": "STRING"}, "central": {"type": "BOOLEAN"}, "one_fact": {"type": "BOOLEAN"},
                   "reason": {"type": "STRING"}},
    "required": ["change_type", "central", "one_fact", "reason"],
}

TOPIC_PROMPT = """Classify each Sinhala news item into exactly ONE topic.

Topics:
{topics_block}

Each item has an id, the news website's own section name (often generic, for example "latest_news"), the headline and the first lines of the story. Choose the topic the story is mainly about. Return one label for every id.

Items:
{items}
"""

TOPIC_SCHEMA = {
    "type": "OBJECT",
    "properties": {"labels": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "topic": {"type": "STRING"}}, "required": ["id", "topic"]}}},
    "required": ["labels"],
}


# =============================================================================
# Text helpers (unchanged from v2)
# =============================================================================
def get_secret(name):
    return os.environ.get(name)


def ensure_env_template():
    env_file = BASE_DIR / ".env"
    has_gemini = GCP_PROJECT if USE_VERTEX_AI else os.environ.get("GEMINI_API_KEY")
    if env_file.exists() or (has_gemini and (os.environ.get("HF_TOKEN") or NSINA_JSON_PATH)):
        return
    env_file.write_text("GOOGLE_CLOUD_PROJECT=\nGOOGLE_CLOUD_LOCATION=us-central1\nHF_TOKEN=\n"
                        "# optional:\n# NSINA_JSON_PATH=C:/data/NSINA.json\n# OUTPUT_DIR_V3=D:/misinfo_dataset_v3\n"
                        "# GEMINI_API_KEY=   (only if you set USE_VERTEX_AI = False)\n", encoding="utf-8")
    print(f"Created {env_file}\nOpen it, add your GOOGLE_CLOUD_PROJECT (and HF_TOKEN), save, and run again.\n"
          f"Also log in to Google Cloud once:  gcloud auth application-default login")
    sys.exit(0)


ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
SINHALA_CHARS = re.compile("[\u0D80-\u0DFF]")
FOREIGN_LETTERS = re.compile("[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0B80-\u0BFF]")


def ws(text):
    t = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text or ""))
    return re.sub(r"\s+", " ", t).strip()


def is_sinhala_article(content):
    head = (content or "")[:600]
    s, f = len(SINHALA_CHARS.findall(head)), len(FOREIGN_LETTERS.findall(head))
    return s > 0 and s / (s + f) >= MIN_SINHALA_SHARE


def _tokens(text):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif unicodedata.category(c)[0] in "PS":
            out.append((c, i, i + 1))
            i += 1
        else:
            j = i + 1
            while j < n and not text[j].isspace() and unicodedata.category(text[j])[0] not in "PS":
                j += 1
            out.append((text[i:j], i, j))
            i = j
    return out


def _compare(original, altered):
    ot, at = _tokens(original), _tokens(altered)
    key = lambda token: ZERO_WIDTH.sub("", unicodedata.normalize("NFC", token))
    matcher = difflib.SequenceMatcher(a=[key(t[0]) for t in ot], b=[key(t[0]) for t in at], autojunk=False)
    return ot, at, matcher


def diff_regions(original, altered):
    ot, at, matcher = _compare(original, altered)
    regions = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            regions.append((original[ot[i1][1]:ot[i2 - 1][2]] if i2 > i1 else "",
                            altered[at[j1][1]:at[j2 - 1][2]] if j2 > j1 else ""))
    return regions, matcher.ratio()


def reconstruct(original, altered):
    """The ORIGINAL text with only the real word changes from `altered` applied (keeps the original formatting)."""
    ot, at, matcher = _compare(original, altered)
    out, pos = [], 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        new = altered[at[j1][1]:at[j2 - 1][2]] if j2 > j1 else ""
        if i2 > i1:
            start, end = ot[i1][1], ot[i2 - 1][2]
            if not new:
                while end < len(original) and original[end] in " \t":
                    end += 1
        else:
            start = end = ot[i1 - 1][2] if i1 > 0 else 0
            new = (" " + new) if i1 > 0 else (new + " ")
        out.append(original[pos:start])
        out.append(new)
        pos = end
    out.append(original[pos:])
    return "".join(out)


def count_unlogged(regions, changes):
    unlogged = 0
    for o, a in regions:
        o, a = ws(o), ws(a)
        covered = False
        for c in changes:
            co, ca = ws(c["original_text"]), ws(c["altered_text"])
            if (o and co and (o in co or co in o)) or (a and ca and (a in ca or ca in a)):
                covered = True
                break
        if not covered:
            unlogged += 1
    return unlogged


# =============================================================================
# Which change types an article can support (cheap first guess; Gemini makes the final call)
# =============================================================================
def _norm_word(word):
    w = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", word)).lower().strip(".,")
    return w.replace("\u0DD6", "\u0DD4").replace("\u0DCA", "")


DATE_WORDS = [_norm_word(w) for w in (
    "january february march april may june july august september october november december "
    "ජනවාරි පෙබරවාරි මාර්තු අප්‍රේල් මැයි ජූනි ජූලි අගෝස්තු සැප්තැම්බර් ඔක්තෝබර් නොවැම්බර් දෙසැම්බර් "
    "ඉරිදා සඳුදා අඟහරුවාදා බදාදා බ්‍රහස්පතින්දා සිකුරාදා සෙනසුරාදා ඊයේ පෙරේදා හෙට අනිද්දා").split()]
SPEECH_WORDS = [ZERO_WIDTH.sub("", w) for w in (
    "පැවසීය", "පැවසුවේය", "පැවසුවා", "පවසයි", "ප්‍රකාශ කළේය", "ප්‍රකාශ කළා", "ප්‍රකාශ කර සිටියේය",
    "සඳහන් කළේය", "සඳහන් කළා", "කියා සිටියේය", "කියා සිටී", "කීවේය", "අවධාරණය කළේය", "පෙන්වා දුන්නේය")]
QUOTE_CHARS = re.compile("[\"“”‘’]")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
WORD_SPLIT = re.compile(r"[\s,.;:!?()\"'“”‘’\-–—/]+")


def eligibility(content):
    t = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", content or ""))
    words = {_norm_word(w) for w in WORD_SPLIT.split(t) if w}
    has_date = bool(YEAR_RE.search(t)) or any(any(w.startswith(d) for d in DATE_WORDS) for w in words)
    return {"has_number": bool(re.search(r"\d", t)),
            "has_date": has_date,
            "has_quote": bool(QUOTE_CHARS.search(t)) or any(s in t for s in SPEECH_WORDS)}


def can_try(ctype, elig):
    """False only when the article almost certainly lacks this kind of fact."""
    if ctype == "DATE_TIME":
        return elig["has_date"]
    if ctype == "QUOTE_ATTRIBUTION":
        return elig["has_quote"]
    return True       # numbers can be words ("two people"); names, places and claims are in nearly every story


# =============================================================================
# The grid: equal pairs per topic and per change type
# =============================================================================
def cell_quotas():
    """Split N_PAIRS over the topic x type grid so that every topic and every type gets (almost) the same number."""
    topics, types = list(TOPICS), list(CHANGE_TYPES)
    base = N_PAIRS // (len(topics) * len(types))
    q = {(t, k): base for t in topics for k in types}
    tt, kt = Counter({t: base * len(types) for t in topics}), Counter({k: base * len(topics) for k in types})
    for _ in range(N_PAIRS - base * len(topics) * len(types)):
        t, k = min(q, key=lambda c: (tt[c[0]] + kt[c[1]], kt[c[1]], tt[c[0]], topics.index(c[0]), types.index(c[1])))
        q[(t, k)] += 1
        tt[t] += 1
        kt[k] += 1
    return q


def rotation_order():
    """All grid cells in an order where every step changes both the topic and the change type (diagonals).
    Working through the cells in this order keeps the dataset balanced even if the run stops early."""
    topics, types = list(TOPICS), list(CHANGE_TYPES)
    return [(topics[t], types[(t + d) % len(types)]) for d in range(len(types)) for t in range(len(topics))]


def split_by_cell(records):
    """80/10/10 inside every topic x type cell, deterministic. CREDIBLE and FALSE versions share a split."""
    out, by_cell = {}, defaultdict(list)
    for r in records:
        by_cell[(r["topic"], r["change_type"])].append(r["pair_id"])
    for ids in by_cell.values():
        ids.sort(key=lambda p: hashlib.md5(p.encode()).hexdigest())
        n = len(ids)
        n_train, n_val = round(n * SPLITS[0]), round(n * SPLITS[1])
        for i, pid in enumerate(ids):
            out[pid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out


# =============================================================================
# Reading NSINA (streams the big file; unchanged logic from v2)
# =============================================================================
def nsina_file():
    path = NSINA_JSON_PATH
    if not path:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit("Missing package. Run:  pip install -r requirements.txt")
        print("Downloading NSINA from Hugging Face (large file, first time only) ...")
        path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, repo_type="dataset",
                               token=get_secret("HF_TOKEN"), cache_dir=HF_CACHE_DIR)
    print(f"NSINA file: {path} ({os.path.getsize(path) / 1e9:.2f} GB)")
    return path


def _record_prefix(path, ijson):
    with open(path, "rb") as f:
        events = ijson.parse(f)
        for prefix, event, _ in events:
            if event == "start_array":
                nxt = next(events, None)
                if nxt and nxt[1] == "start_map":
                    return prefix + ".item" if prefix else "item"
                return None
    return None


def iter_records(path):
    try:
        import ijson
    except ImportError:
        ijson = None
        print("WARNING: ijson is not installed (pip install ijson). Loading the whole file into memory instead.")
    if ijson:
        prefix = _record_prefix(path, ijson)
        if prefix:
            with open(path, "rb") as f:
                yield from ijson.items(f, prefix)
            return
        print("WARNING: unexpected NSINA layout, loading the whole file into memory instead.")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        key = next((k for k in ("data", "train", "records") if k in raw), None)
        raw = raw[key] if key else raw
    yield from (raw if isinstance(raw, list) else pd.DataFrame(raw).to_dict("records"))


def out_path(name):
    return os.path.join(OUTPUT_DIR, name)


def read_jsonl(path):
    """Read a .jsonl file. A damaged line (for example after the window was closed mid-write) is skipped, not fatal."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"WARNING: skipped a damaged line {n} in {path}")
    return rows


def get_index(path):
    """Pass 1 (once): one small row per usable article. Saved to index.csv.gz; later runs reuse it."""
    p = out_path("index.csv.gz")
    if os.path.exists(p):
        return pd.read_csv(p, dtype={"category": str, "source": str})
    rows, total = [], 0
    for i, rec in enumerate(iter_records(path)):
        total = i + 1
        if i == 0:
            missing = [c for c in COL.values() if c not in rec]
            if missing:
                raise ValueError(f"These columns are missing from NSINA: {missing}. Columns found: {list(rec)}")
        content, headline = rec.get(COL["content"]), rec.get(COL["headline"])
        if isinstance(content, str) and isinstance(headline, str) and headline.strip():
            e = eligibility(content)
            rows.append((i, str(rec.get(COL["category"]) or "UNKNOWN"), str(rec.get(COL["source"]) or "UNKNOWN"),
                         len(content), hashlib.md5(content.encode("utf-8")).hexdigest(), is_sinhala_article(content),
                         e["has_number"], e["has_date"], e["has_quote"]))
        if total % 100000 == 0:
            print(f"  scanned {total:,} articles ...")
    print(f"Scanned {total:,} NSINA articles, {len(rows):,} have both a headline and content.")
    df = pd.DataFrame(rows, columns=["idx", "category", "source", "clen", "chash", "sinhala",
                                     "has_number", "has_date", "has_quote"])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(p, index=False, compression="gzip")
    return df


def get_pool(path, index):
    """Pass 2 (once): headline and first lines of POOL_SIZE random usable articles, for topic labelling."""
    p = out_path("pool.jsonl")
    if os.path.exists(p):
        return read_jsonl(p)
    n0 = len(index)
    ok = index[index["sinhala"] & index["clen"].between(MIN_CHARS, MAX_CHARS)].drop_duplicates(subset="chash")
    print(f"Usable articles: {len(ok):,} of {n0:,} (length {MIN_CHARS}-{MAX_CHARS} chars, Sinhala script, no duplicates).")
    pool = ok.sample(n=min(POOL_SIZE, len(ok)), random_state=RANDOM_SEED)
    meta = {int(r.idx): r for r in pool.itertuples()}
    rows = {}
    for i, rec in enumerate(iter_records(path)):
        if i in meta:
            m = meta[i]
            rows[i] = {"idx": i, "source": m.source, "raw_category": m.category,
                       "headline": rec.get(COL["headline"]), "lead": (rec.get(COL["content"]) or "")[:300],
                       "has_number": bool(m.has_number), "has_date": bool(m.has_date), "has_quote": bool(m.has_quote)}
            if len(rows) == len(meta):
                break
    ordered = [rows[int(i)] for i in pool["idx"] if int(i) in rows]      # keep the random order
    with open(p, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(ordered):,} candidate articles to {p}")
    return ordered


# =============================================================================
# Gemini
# =============================================================================
class FatalApiError(Exception):
    """An error that retrying cannot fix: no credit, bad key or credentials, wrong model name."""


class NetworkDownError(Exception):
    """The internet was down for longer than NETWORK_WAIT_MAX seconds."""


NETWORK_HINTS = ("getaddrinfo", "connecterror", "connecttimeout", "readtimeout", "remoteprotocolerror",
                 "server disconnected", "connection reset", "connection aborted", "connection refused",
                 "winerror 10060", "winerror 10054", "winerror 10053", "temporary failure in name resolution",
                 "name or service not known", "max retries exceeded", "timed out")
NETWORK_WAIT_MAX = 2 * 60 * 60     # keep waiting for the internet for up to 2 hours, then stop safely


def is_network_error(message):
    msg = message.lower()
    return any(h in msg for h in NETWORK_HINTS)


FATAL_HINTS = ("prepayment credits", "credits are depleted", "default credentials", "api key not valid",
               "api_key_invalid", "permission_denied", "unauthenticated")


def is_fatal_api_error(message):
    msg = message.lower()
    return any(h in msg for h in FATAL_HINTS) or ("not found" in msg and "model" in msg)


class GeminiClient:
    def __init__(self, model):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            sys.exit("Missing package. Run:  pip install -r requirements.txt")
        self.types = types
        if USE_VERTEX_AI:
            if not GCP_PROJECT:
                raise RuntimeError("GOOGLE_CLOUD_PROJECT is missing. Put your Google Cloud project id in .env.")
            self.client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)
        else:
            key = get_secret("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is missing. Put it in .env, or set USE_VERTEX_AI = True.")
            self.client = genai.Client(api_key=key)
        self.model = model
        self.use_schema = True
        self._last_call = 0.0
        self.rpm = float(REQUESTS_PER_MINUTE)
        self._ok_streak = 0

    def _throttle(self):
        wait = 60.0 / self.rpm - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def call_json(self, prompt, schema, temperature, model=None):
        """One JSON request with retries. Returns the parsed JSON, or {"_error": ...}."""
        last_error = "unknown error"
        attempt, net_wait, net_down_since = 0, 30, None
        use_schema = self.use_schema                                # schema is dropped only for THIS request, if ever
        while attempt < MAX_RETRIES:
            self._throttle()
            try:
                cfg = dict(response_mime_type="application/json", temperature=temperature)
                if use_schema:
                    cfg["response_schema"] = schema
                resp = self.client.models.generate_content(
                    model=model or self.model, contents=prompt, config=self.types.GenerateContentConfig(**cfg))
                cand = resp.candidates[0] if resp.candidates else None
                reason = getattr(getattr(cand, "finish_reason", None), "name", str(getattr(cand, "finish_reason", None)))
                self._ok_streak += 1
                if self._ok_streak >= 20 and self.rpm < REQUESTS_PER_MINUTE:
                    self.rpm = min(REQUESTS_PER_MINUTE, self.rpm + 1)
                    self._ok_streak = 0
                if net_down_since:
                    print(f"    internet is back after {time.time() - net_down_since:.0f}s; continuing", flush=True)
                if cand is None or reason != "STOP":
                    return {"_error": f"blocked or incomplete (finish_reason={reason})"}
                data = json.loads(resp.text)
                if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                    data = data[0]                                  # Gemini sometimes wraps the object in a list
                if not isinstance(data, dict):
                    return {"_error": f"unexpected JSON shape ({type(data).__name__})"}
                return data
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                msg = last_error.lower()
                if is_fatal_api_error(last_error):
                    raise FatalApiError(last_error[:300])
                if is_network_error(last_error):
                    # no internet: wait and try the SAME request again; this does not use up a retry, so no
                    # article is marked as failed just because the connection dropped
                    net_down_since = net_down_since or time.time()
                    down = time.time() - net_down_since
                    if down > NETWORK_WAIT_MAX:
                        raise NetworkDownError(f"no internet for {down / 60:.0f} minutes ({last_error[:150]})")
                    print(f"    network problem ({type(e).__name__}); waiting {net_wait}s, "
                          f"down for {down / 60:.1f} min so far", flush=True)
                    time.sleep(net_wait)
                    net_wait = min(net_wait * 2, 300)
                    continue
                attempt += 1
                if use_schema and "schema" in msg:
                    print(f"    schema rejected for one request, retrying it without schema: {last_error[:150]}", flush=True)
                    use_schema = False
                    continue
                if "429" in msg or "quota" in msg or "rate" in msg or "503" in msg or "overloaded" in msg:
                    self._ok_streak = 0
                    self.rpm = max(2.0, self.rpm * 0.7)
                    wait = min(60 * attempt, 240)
                    print(f"    rate-limited; waiting {wait}s (retry {attempt}/{MAX_RETRIES}), now {self.rpm:.1f}/min", flush=True)
                    time.sleep(wait)
                else:
                    time.sleep(2 ** (attempt - 1))
        return {"_error": f"retries exhausted ({last_error[:200]})"}

    def alter(self, headline, content, ctype):
        prompt = ALTER_PROMPT.format(ctype=ctype, definition=CHANGE_TYPES[ctype], headline=headline, content=content)
        return self.call_json(prompt, ALTER_SCHEMA, temperature=0.8)

    def verify(self, record):
        """Independent check of one clean pair: which change type is it really, and is the changed fact central?"""
        types_block = "\n".join(f"- {k}: {v}" for k, v in CHANGE_TYPES.items())
        lines = []
        for c in record["changes"][:6]:
            src = record["original"]["headline" if c["field"] == "headline" else "content"]
            lines.append(f'- [{c["field"]}] "{c["original_text"]}" -> "{c["altered_text"]}"\n'
                         f'  context: ...{_context(src, c["original_text"])}...')
        prompt = VERIFY_PROMPT.format(types_block=types_block, headline=record["original"]["headline"],
                                      changes_block="\n".join(lines))
        return self.call_json(prompt, VERIFY_SCHEMA, temperature=0.0)

    def classify(self, items):
        """items: list of dicts with idx, raw_category, headline, lead. Returns {idx: topic} for valid answers."""
        topics_block = "\n".join(f"- {k}: {v}" for k, v in TOPICS.items())
        lines = [json.dumps({"id": n, "section": it["raw_category"], "headline": it["headline"],
                             "first_lines": (it.get("lead") or "")[:120]}, ensure_ascii=False)
                 for n, it in enumerate(items)]
        res = self.call_json(TOPIC_PROMPT.format(topics_block=topics_block, items="\n".join(lines)),
                             TOPIC_SCHEMA, temperature=0.0, model=TOPIC_MODEL_NAME)
        if isinstance(res, dict) and res.get("_error"):
            print(f"    topic labelling request failed: {res['_error']}", flush=True)
        out = {}
        for lab in (res.get("labels") or []) if isinstance(res, dict) else []:
            try:
                n, topic = int(lab["id"]), str(lab["topic"]).strip().upper()
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= n < len(items) and topic in TOPICS:
                out[int(items[n]["idx"])] = topic
        return out


# =============================================================================
# Topic labels (cached in topics.jsonl; labelling stops as soon as every topic has enough candidates)
# =============================================================================
def load_topics():
    return {int(r["idx"]): r["topic"] for r in read_jsonl(out_path("topics.jsonl"))}


def save_topics(new):
    with open(out_path("topics.jsonl"), "a", encoding="utf-8") as f:
        for idx, topic in new.items():
            f.write(json.dumps({"idx": idx, "topic": topic}) + "\n")


def label_items(items, client, topics, stop=None, report=None):
    """Label the unlabelled items in batches. `stop()` is checked after every batch; `report()` prints progress."""
    todo = [it for it in items if int(it["idx"]) not in topics]
    calls, empty_in_row = 0, 0
    for start in range(0, len(todo), TOPIC_BATCH):
        if stop and stop():
            break
        if calls >= MAX_TOPIC_CALLS:
            print(f"Reached MAX_TOPIC_CALLS ({MAX_TOPIC_CALLS}). Run again to label more.")
            break
        new = client.classify(todo[start:start + TOPIC_BATCH])
        calls += 1
        if not new:
            empty_in_row += 1
            if empty_in_row >= 5:
                raise RuntimeError("5 topic-labelling requests in a row gave no labels (see the messages above). "
                                   "Check the model name, your Vertex AI quota and 'gcloud auth application-default login'.")
            continue
        empty_in_row = 0
        topics.update(new)
        save_topics(new)
        if calls % 25 == 0:
            print(f"  topic labelling: {calls} requests, {len(topics):,} articles labelled", flush=True)
            if report:
                report()
    return calls


# =============================================================================
# Progress, counting and the plan
# =============================================================================
def load_progress():
    """Latest record per pair_id."""
    return {r["pair_id"]: r for r in read_jsonl(out_path("progress.jsonl"))}


def append_progress(record):
    with open(out_path("progress.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_counts(progress):
    c = Counter()
    for r in progress.values():
        if r["status"] == "ok" and r.get("clean"):
            c[(r["topic"], r["change_type"])] += 1
    return c


def remaining_need(quotas, progress):
    done = clean_counts(progress)
    return {cell: max(0, q - done[cell]) for cell, q in quotas.items()}


def make_plan(pool, topics, quotas, progress, cap=None):
    """Assign articles to grid cells. Within each topic the sources take turns, so no single site dominates.
    cap (test runs only): at most this many articles per cell, so every change type gets some candidates."""
    need = remaining_need(quotas, progress)
    if cap:
        need = {cell: min(n, cap) for cell, n in need.items()}
    used = {int(pid[2:]) for pid in progress}                       # pair_id = "NS" + NSINA position
    by_topic = defaultdict(list)
    for it in pool:
        idx = int(it["idx"])
        if idx in topics and idx not in used:
            by_topic[topics[idx]].append(it)
    plan, shortfall = [], {}
    rng = random.Random(RANDOM_SEED)
    for topic in TOPICS:
        by_src = defaultdict(list)
        for it in by_topic[topic]:
            by_src[it["source"]].append(it)
        for lst in by_src.values():
            rng.shuffle(lst)
        order, srcs = [], sorted(by_src, key=lambda s: -len(by_src[s]))
        while any(by_src[s] for s in srcs):                         # round-robin over sources
            for s in srcs:
                if by_src[s]:
                    order.append(by_src[s].pop())
        taken = set()
        types = sorted(CHANGE_TYPES, key=lambda k: sum(can_try(k, it) for it in order))   # hardest type first
        for ctype in types:
            want = need[(topic, ctype)]
            got = 0
            for it in order:
                if got >= want:
                    break
                if it["idx"] not in taken and can_try(ctype, it):
                    plan.append({"idx": int(it["idx"]), "topic": topic, "type": ctype, "role": "main"})
                    taken.add(it["idx"])
                    got += 1
            if got < want:
                shortfall[(topic, ctype)] = want - got
        n_reserve = math.ceil(sum(need[(topic, k)] for k in CHANGE_TYPES) * RESERVE_FACTOR)
        for it in order:
            if n_reserve <= 0:
                break
            if it["idx"] not in taken:
                plan.append({"idx": int(it["idx"]), "topic": topic, "type": None, "role": "reserve"})
                taken.add(it["idx"])
                n_reserve -= 1
    return plan, shortfall


def print_grid(title, counts):
    df = pd.DataFrame([[counts.get((t, k), 0) for k in CHANGE_TYPES] for t in TOPICS],
                      index=list(TOPICS), columns=[k[:10] for k in CHANGE_TYPES])
    df["TOTAL"] = df.sum(axis=1)
    df.loc["TOTAL"] = df.sum(axis=0)
    print(f"\n{title}\n{df.to_string()}")


# =============================================================================
# Building one record (v2 checks + assigned type + one fact)
# =============================================================================
def build_record(row, result, assigned, model_name):
    pid = row["article_id"]
    base = {"pair_id": pid, "topic": row["topic"], "raw_category": row[COL["category"]], "source": row[COL["source"]],
            "timestamp": str(row[COL["timestamp"]]), "url": row[COL["url"]], "assigned_type": assigned}
    if "_error" in result:
        return {**base, "status": "failed", "reason": result["_error"]}
    if result.get("possible") is False:
        return {**base, "status": "failed", "reason": f"no suitable {assigned} fact (Gemini)"}

    orig_h, orig_c = row[COL["headline"]], row[COL["content"]]
    raw_h = result.get("altered_headline") or orig_h
    raw_c = result.get("altered_content") or ""
    if not raw_c.strip():
        return {**base, "status": "failed", "reason": "empty altered_content"}
    alt_h, alt_c = reconstruct(orig_h, raw_h), reconstruct(orig_c, raw_c)
    if alt_c == orig_c and alt_h == orig_h:
        return {**base, "status": "failed", "reason": "model returned the article unchanged"}
    format_drift = (alt_c != raw_c) or (alt_h != raw_h)

    changes = []
    for i, ch in enumerate(result.get("changes") or [], 1):
        field = str(ch.get("field", "content")).strip().lower()
        field = field if field in ("headline", "content") else "content"
        ctype = str(ch.get("change_type", "")).strip().upper()
        ctype = ctype if ctype in CHANGE_TYPES else "OTHER"
        o, a = str(ch.get("original_text", "")).strip(), str(ch.get("altered_text", "")).strip()
        src = orig_h if field == "headline" else orig_c
        dst = alt_h if field == "headline" else alt_c
        verified = bool(o) and bool(a) and ws(o) != ws(a) and ws(o) in ws(src) and ws(a) in ws(dst)
        changes.append({"change_id": f"{pid}_c{i}", "field": field, "change_type": ctype,
                        "original_text": o, "altered_text": a,
                        "explanation": str(ch.get("explanation", "")).strip(), "verified": verified})
    return finish_record(base, orig_h, orig_c, alt_h, alt_c, changes, assigned,
                         {"model": model_name, "prompt_version": PROMPT_VERSION,
                          "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                         {"headline": raw_h, "content": raw_c} if format_drift else None)


def _context(text, span, width=150):
    """About `width` characters of original text on each side of the changed span."""
    t, sp = ws(text), ws(span)
    i = t.find(sp)
    if i < 0:
        return t[:2 * width]
    return t[max(0, i - width): i + len(sp) + width]


def apply_verification(record, result):
    """Store the checker's answer. If the checker names another valid type, the pair takes that type
    (RELABEL_TO_CHECKER). More than one fact (or minor, if REQUIRE_CENTRAL) -> Review sheet with the reason."""
    qa = record["qa"]
    if "_error" in result:
        qa.update(verify_type=None, verify_central=None, verify_one_fact=None, verify_reason=result["_error"][:200],
                  type_agreed=False)
        reason = "type check could not run"
    else:
        vtype = str(result.get("change_type", "")).strip().upper()
        central = bool(result.get("central"))
        one_fact = result.get("one_fact") is not False
        qa.update(verify_type=vtype, verify_central=central, verify_one_fact=one_fact,
                  verify_reason=str(result.get("reason", ""))[:200], type_agreed=vtype == record["change_type"])
        reason = None
        if not one_fact:
            reason = "type check: more than one fact changed"
        elif vtype != record["change_type"]:
            if RELABEL_TO_CHECKER and vtype in CHANGE_TYPES:
                qa["relabelled_from"] = record["change_type"]
                record["change_type"] = vtype
                qa["type_matches_assignment"] = False
                for c in record["changes"]:
                    c["change_type"] = vtype
            else:
                reason = f"type check: checker says {vtype}, generator says {record['change_type']}"
        if not reason and REQUIRE_CENTRAL and not central:
            reason = "type check: changed fact is a minor detail"
    if reason:
        record["clean"] = False
        qa["needs_review"] = True
        qa["review_reason"] = "; ".join(x for x in (qa.get("review_reason"), reason) if x)
    return record


def _fact_norm(text):
    t = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text or "")).lower()
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’.,;:!?()]", " ", t)).strip()


def _same_fact(a, b):
    """True when two new values are forms of the same value, e.g. 'නේමාර්' / 'නේමාර්ට' (case ending),
    'නේමාර්' / 'ලියොනල් නේමාර්' (short / long form). Numbers must match exactly ('06' and '07' are two facts)."""
    a, b = _fact_norm(a), _fact_norm(b)
    if a == b:
        return True
    da, db = re.findall(r"\d+", a), re.findall(r"\d+", b)
    if da or db:
        if da != db:
            return False
        a, b = re.sub(r"\d+", " ", a).strip(), re.sub(r"\d+", " ", b).strip()
        if not a or not b or a == b:
            return True
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 2 and short in long_:
        return True
    common = 0                                                      # shared stem with a different ending
    for x, y in zip(short, long_):
        if x != y:
            break
        common += 1
    return len(short) >= 4 and common >= 0.8 * len(short)


def count_facts(values):
    """Number of different facts among the new values (values that are forms of each other are grouped)."""
    groups = []
    for v in values:
        for g in groups:
            if any(_same_fact(v, w) for w in g):
                g.append(v)
                break
        else:
            groups.append([v])
    return len(groups)


def finish_record(base, orig_h, orig_c, alt_h, alt_c, changes, assigned, generation, llm_raw):
    regions_c, ratio_c = diff_regions(orig_c, alt_c)
    regions_h, _ = diff_regions(orig_h, alt_h)
    unlogged = (count_unlogged(regions_c, [c for c in changes if c["field"] == "content"]) +
                count_unlogged(regions_h, [c for c in changes if c["field"] == "headline"]))
    types = {c["change_type"] for c in changes}
    change_type = types.pop() if len(types) == 1 else ("MIXED" if types else "NONE")
    n_facts = count_facts([c["altered_text"] for c in changes])    # forms of one new value count as one fact
    all_verified = bool(changes) and all(c["verified"] for c in changes)
    reasons = []
    if not changes:
        reasons.append("no changes logged")
    if changes and not all_verified:
        reasons.append("a logged change does not match the text")
    if unlogged:
        reasons.append(f"{unlogged} edit(s) not in the log")
    if ratio_c < MIN_SIMILARITY:
        reasons.append(f"content similarity {ratio_c:.2f} is low")
    if change_type not in CHANGE_TYPES:
        reasons.append(f"change type is {change_type}")
    if n_facts > MAX_FACTS and not (change_type in REWORDED_TYPES and VERIFY_CHANGES):
        reasons.append(f"{n_facts} different new values (more than {MAX_FACTS} fact changed?)")
    record = {**base, "status": "ok", "change_type": change_type, "clean": not reasons,
              "original": {"headline": orig_h, "content": orig_c},
              "altered": {"headline": alt_h, "content": alt_c},
              "changes": changes,
              "qa": {"n_changes": len(changes), "n_facts": n_facts, "all_changes_verified": all_verified,
                     "unlogged_diff_regions": unlogged, "content_similarity": round(ratio_c, 4),
                     "headline_changed": alt_h != orig_h,
                     "assigned_type": assigned, "type_matches_assignment": change_type == assigned,
                     "format_drift_fixed": bool(llm_raw), "needs_review": bool(reasons),
                     "review_reason": "; ".join(reasons)},
              "generation": generation}
    if llm_raw:
        record["llm_raw"] = llm_raw
    return record


# =============================================================================
# Reusing v2 pairs
# =============================================================================
def import_v2(path, client, quotas, topics):
    """Take clean, single-type, single-fact v2 pairs, label their topic and add them where the grid needs them."""
    v2 = {}
    for r in read_jsonl(path):
        v2[r["pair_id"]] = r                                        # latest record per pair (v2 appends repairs)
    progress = load_progress()
    already = sum(1 for pid in v2 if pid in progress)
    cands = []
    for r in v2.values():
        if r.get("status") != "ok" or r["pair_id"] in progress or r["qa"].get("needs_review"):
            continue
        types = {c["change_type"] for c in r["changes"]}
        if len(types) != 1 or next(iter(types)) not in CHANGE_TYPES:
            continue
        if len({ws(c["altered_text"]) for c in r["changes"]}) > MAX_FACTS or not is_sinhala_article(r["original"]["content"]):
            continue
        cands.append(r)
    print(f"v2 file: {len(v2):,} pairs. {already:,} are already imported from an earlier run; "
          f"{len(cands):,} new pairs are clean, single-type and single-fact.")
    items = [{"idx": int(r["pair_id"][2:]), "raw_category": r["category"], "headline": r["original"]["headline"],
              "lead": r["original"]["content"][:300]} for r in cands]
    label_items(items, client, topics)
    need = remaining_need(quotas, progress)
    added = 0
    for r in sorted(cands, key=lambda r: hashlib.md5(r["pair_id"].encode()).hexdigest()):
        topic = topics.get(int(r["pair_id"][2:]))
        ctype = next(iter({c["change_type"] for c in r["changes"]}))
        if not topic or need.get((topic, ctype), 0) <= 0:
            continue
        base = {"pair_id": r["pair_id"], "topic": topic, "raw_category": r["category"], "source": r["source"],
                "timestamp": r["timestamp"], "url": r["url"], "assigned_type": ctype}
        gen = dict(r.get("generation", {}), reused_from="v2")
        rec = finish_record(base, r["original"]["headline"], r["original"]["content"], r["altered"]["headline"],
                            r["altered"]["content"], r["changes"], ctype, gen, r.get("llm_raw"))
        if rec["clean"]:
            append_progress(rec)
            need[(topic, ctype)] -= 1
            added += 1
    print(f"Reused {added:,} v2 pairs.")


# =============================================================================
# Full texts and generation
# =============================================================================
def get_texts(path, plan):
    """Pass 3: full text of the planned articles (only the ones not fetched before)."""
    p = out_path("articles.jsonl")
    have = {int(r["idx"]): r for r in read_jsonl(p)}
    wanted = {e["idx"] for e in plan} - set(have)
    if wanted:
        print(f"Reading the full text of {len(wanted):,} planned articles from NSINA ...")
        with open(p, "a", encoding="utf-8") as f:
            for i, rec in enumerate(iter_records(path)):
                if i in wanted:
                    row = {col: rec.get(col) for col in COL.values()}
                    row["idx"] = i
                    have[i] = row
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    wanted.discard(i)
                    if not wanted:
                        break
    return have


def generate(plan, texts, client, quotas, limit=None):
    progress = load_progress()
    attempted = {int(pid[2:]) for pid in progress}
    queues = defaultdict(list)                                      # main candidates per cell
    reserves = defaultdict(list)                                    # reserve candidates per topic
    for e in plan:
        if e["idx"] in attempted or e["idx"] not in texts:
            continue
        (queues[(e["topic"], e["type"])] if e["role"] == "main" else reserves[e["topic"]]).append(e["idx"])
    elig = {}

    def next_article(topic, ctype):
        if queues[(topic, ctype)]:
            return queues[(topic, ctype)].pop(0)
        for i, idx in enumerate(reserves[topic]):
            if idx not in elig:
                elig[idx] = eligibility(texts[idx][COL["content"]])
            if can_try(ctype, elig[idx]):
                return reserves[topic].pop(i)
        return None

    need = remaining_need(quotas, progress)
    print(f"Still needed: {sum(need.values()):,} clean pairs. Planned candidates: "
          f"{sum(map(len, queues.values())):,} main + {sum(map(len, reserves.values())):,} reserve.")
    calls, exhausted = 0, set()
    while any(n > 0 for c, n in need.items() if c not in exhausted):
        for cell in [c for c in rotation_order() if need.get(c, 0) > 0 and c not in exhausted]:   # cells take turns
            if limit and calls >= limit:
                print(f"Stopped after {calls} articles (--limit).")
                return
            topic, ctype = cell
            idx = next_article(topic, ctype)
            if idx is None:
                exhausted.add(cell)
                continue
            row = dict(texts[idx], article_id="NS%07d" % idx, topic=topic)
            record = build_record(row, client.alter(row[COL["headline"]], row[COL["content"]], ctype), ctype, client.model)
            calls += 1
            if VERIFY_CHANGES and record["status"] == "ok" and record["clean"]:
                record = apply_verification(record, client.verify(record))
            append_progress(record)
            if record["status"] == "ok" and record["clean"]:
                got = (topic, record["change_type"])               # a different type still counts if that cell needs it
                if need.get(got, 0) > 0:
                    need[got] -= 1
            if calls % 25 == 0:
                print(f"  {calls} articles processed, {sum(need.values()):,} clean pairs still needed", flush=True)
    if exhausted:
        short = {c: need[c] for c in exhausted if need[c] > 0}
        if short:
            print(f"\nRan out of candidates for {len(short)} cell(s): {short}\n"
                  f"Label more articles (run WITHOUT --skip-labelling, or raise POOL_SIZE), delete plan.json and run again "
                  f"(finished work is kept).")


# =============================================================================
# Export
# =============================================================================
def export_all():
    progress = load_progress()
    quotas = cell_quotas()
    ok = [r for r in progress.values() if r["status"] == "ok"]
    clean = sorted((r for r in ok if r["clean"]), key=lambda r: hashlib.md5(r["pair_id"].encode()).hexdigest())
    core, used = [], Counter()
    for r in clean:                                                 # never more than the quota per cell
        cell = (r["topic"], r["change_type"])
        if used[cell] < quotas.get(cell, 0):
            core.append(r)
            used[cell] += 1
    core_ids = {r["pair_id"] for r in core}
    extra = [r for r in ok if r["pair_id"] not in core_ids]
    failed = [r for r in progress.values() if r["status"] != "ok"]
    if not core:
        print("Nothing to export yet.")
        return
    split = split_by_cell(core)
    core.sort(key=lambda r: r["pair_id"])

    flat = []
    for r in core:
        for label, version in (("CREDIBLE", "original"), ("FALSE", "altered")):
            d = r[version]
            flat.append({"row_id": f"{r['pair_id']}_{label[0]}", "pair_id": r["pair_id"], "label": label,
                         "label_id": 0 if label == "CREDIBLE" else 1, "split": split[r["pair_id"]],
                         "topic": r["topic"], "change_type": r["change_type"] if label == "FALSE" else "",
                         "origin": "v2 (reused)" if r["generation"].get("reused_from") else "v3 (new)",
                         "raw_category": r["raw_category"], "source": r["source"], "timestamp": r["timestamp"],
                         "url": r["url"], "headline": d["headline"], "content": d["content"]})
    flat_df = pd.DataFrame(flat)
    change_rows = [{"change_id": c["change_id"], "pair_id": r["pair_id"], "topic": r["topic"],
                    "field": c["field"], "change_type": c["change_type"], "original_text": c["original_text"],
                    "altered_text": c["altered_text"], "explanation": c["explanation"], "verified": c["verified"]}
                   for r in core for c in r["changes"]]
    changes_df = pd.DataFrame(change_rows)
    review_df = pd.DataFrame([{"pair_id": r["pair_id"], "topic": r["topic"], "assigned_type": r["assigned_type"],
                               "change_type": r["change_type"], "in_dataset": r["pair_id"] in core_ids,
                               "review_reason": r["qa"]["review_reason"] or ("cell already full" if r["clean"] else ""),
                               "reviewed": "", "decision (keep / fix / drop)": "", "notes": ""}
                              for r in sorted(extra, key=lambda r: r["pair_id"])])
    grid = pd.DataFrame([[used.get((t, k), 0) for k in CHANGE_TYPES] for t in TOPICS],
                        index=list(TOPICS), columns=list(CHANGE_TYPES))
    grid["TOTAL"] = grid.sum(axis=1)
    grid.loc["TOTAL"] = grid.sum(axis=0)
    target = pd.DataFrame([[quotas[(t, k)] for k in CHANGE_TYPES] for t in TOPICS], index=list(TOPICS),
                          columns=list(CHANGE_TYPES))
    src = flat_df[flat_df.label == "FALSE"].groupby(["topic", "source"]).size().unstack(fill_value=0)
    splits = flat_df[flat_df.label == "FALSE"].groupby(["split", "topic"]).size().unstack(fill_value=0)
    assigned_ok = sum(r["change_type"] == r["assigned_type"] for r in core)
    totals = pd.DataFrame({"measure": ["pairs in the balanced dataset", "target pairs", "CREDIBLE rows", "FALSE rows",
                                       "pairs where Gemini used the assigned type",
                                       "pairs where the headline was also changed",
                                       "pairs whose type the checker confirmed",
                                       "pairs relabelled to the checker's type",
                                       "pairs whose changed fact the checker called central",
                                       "attempts rejected by the type/central check", "pairs reused from v2",
                                       "extra or flagged pairs (Review sheet)", "failed attempts"],
                           "value": [len(core), sum(quotas.values()), len(core), len(core), assigned_ok,
                                     sum(r["original"]["headline"] != r["altered"]["headline"] for r in core),
                                     sum(bool(r["qa"].get("type_agreed")) for r in core),
                                     sum(bool(r["qa"].get("relabelled_from")) for r in core),
                                     sum(bool(r["qa"].get("verify_central")) for r in core),
                                     sum("type check" in (r["qa"].get("review_reason") or "") for r in ok),
                                     sum(bool(r["generation"].get("reused_from")) for r in core),
                                     len(extra), len(failed)]})
    fail_df = pd.DataFrame([{"pair_id": r["pair_id"], "topic": r.get("topic"), "assigned_type": r.get("assigned_type"),
                             "reason": r.get("reason")} for r in failed])

    pairs_json = [{"pair_id": r["pair_id"], "split": split[r["pair_id"]], "topic": r["topic"],
                   "change_type": r["change_type"], "category": r["raw_category"], "source": r["source"],
                   "timestamp": r["timestamp"], "url": r["url"],
                   "original": {"label": "CREDIBLE", **r["original"]}, "altered": {"label": "FALSE", **r["altered"]},
                   "changes": r["changes"], "qa": r["qa"], "generation": r["generation"]} for r in core]
    with open(out_path("dataset.json"), "w", encoding="utf-8") as f:
        json.dump(pairs_json, f, ensure_ascii=False, indent=2)
    flat_df.to_csv(out_path("dataset_flat.csv"), index=False, encoding="utf-8-sig")
    changes_df.to_csv(out_path("changes.csv"), index=False, encoding="utf-8-sig")

    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    def excel_safe(df):
        df = df.copy()
        for col in df.columns:
            df[col] = df[col].map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v)
        return df

    xlsx = out_path("dataset.xlsx")
    tmp = xlsx + ".tmp.xlsx"
    excel_flat = flat_df.copy()
    excel_flat["text_cut_for_excel"] = excel_flat["content"].str.len() > EXCEL_CELL_LIMIT
    excel_flat["content"] = excel_flat["content"].str.slice(0, EXCEL_CELL_LIMIT)
    with pd.ExcelWriter(tmp, engine="openpyxl") as xw:
        excel_safe(excel_flat).to_excel(xw, sheet_name="Dataset", index=False)
        excel_safe(changes_df).to_excel(xw, sheet_name="Changes", index=False)
        if len(review_df):
            review_df.to_excel(xw, sheet_name="Review", index=False)
        row = 0
        for title, block, idx in (("Totals", totals, False), ("Pairs per topic x change type", grid, True),
                                  ("Target per cell", target, True), ("Sources per topic (pairs)", src, True),
                                  ("Split per topic (pairs)", splits, True)):
            pd.DataFrame({title: []}).to_excel(xw, sheet_name="Summary", startrow=row, index=False)
            block.to_excel(xw, sheet_name="Summary", startrow=row + 1, index=idx)
            row += len(block) + 4
        if len(fail_df):
            excel_safe(fail_df).to_excel(xw, sheet_name="Failed", index=False)
        _style_workbook(xw.book)
    try:
        os.replace(tmp, xlsx)
    except PermissionError:
        alt = out_path(f"dataset_{datetime.now():%Y%m%d_%H%M%S}.xlsx")
        os.replace(tmp, alt)
        print(f"dataset.xlsx is open in another program, so the workbook was saved as {os.path.basename(alt)}")
    print_grid("Balanced dataset (pairs per topic x change type):", used)
    print(f"\nExported {len(core):,} of {sum(quotas.values()):,} target pairs ({len(flat_df):,} rows); "
          f"{len(extra):,} extra/flagged pairs in the Review sheet; {len(failed):,} failed attempts.")
    print("Files in", os.path.abspath(OUTPUT_DIR), ": dataset.xlsx, dataset.json, dataset_flat.csv, changes.csv")


def _style_workbook(book):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    wide = {"content": 70, "headline": 45, "original_text": 30, "altered_text": 30, "explanation": 45,
            "url": 35, "review_reason": 40, "notes": 30}
    for sheet in book.worksheets:
        if sheet.title == "Summary":
            sheet.column_dimensions["A"].width = 38
            continue
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="E8EDF7")
            sheet.column_dimensions[get_column_letter(cell.column)].width = wide.get(str(cell.value), 16)


# =============================================================================
def start_fresh():
    """Move the old output folder to a backup folder, so the run starts from zero.
    index.csv.gz and pool.jsonl are copied back: they are plain NSINA reads with a fixed seed (no Gemini output),
    so a new run would rebuild exactly the same files, only slower."""
    if not os.path.isdir(OUTPUT_DIR) or not os.listdir(OUTPUT_DIR):
        print("Fresh start: no old output found.")
        return
    backup = f"{OUTPUT_DIR}_backup_{datetime.now():%Y%m%d_%H%M%S}"
    os.rename(OUTPUT_DIR, backup)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in ("index.csv.gz", "pool.jsonl"):
        if os.path.exists(os.path.join(backup, name)):
            shutil.copy2(os.path.join(backup, name), out_path(name))
    print(f"Fresh start: old output moved to {backup}\n"
          f"Starting from zero (no topic labels, no pairs, no plan).")


def main(plan_only=False, limit=None, export_only=False, import_path=None, skip_labelling=False, fresh=False):
    if export_only:
        export_all()
        return
    if fresh:
        start_fresh()
    ensure_env_template()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    client = GeminiClient(MODEL_NAME)
    quotas = cell_quotas()
    topics = load_topics()
    try:
        if import_path:
            import_v2(import_path, client, quotas, topics)
        plan_file = out_path("plan.json")
        plan = None
        if plan_only or limit or not os.path.exists(plan_file):
            path = nsina_file()
            pool = get_pool(path, get_index(path))
            need_topic = Counter()
            for (t, k), n in remaining_need(quotas, load_progress()).items():
                need_topic[t] += n
            want = {t: math.ceil(n * (1 + RESERVE_FACTOR)) for t, n in need_topic.items()}
            if limit:                                               # test run: a few labelled articles per topic is enough
                want = {t: min(want[t], 40) for t in want}

            def enough():
                have = Counter(topics[int(it["idx"])] for it in pool if int(it["idx"]) in topics)
                return all(have[t] >= want[t] for t in TOPICS)

            def report():
                have_now = Counter(topics[int(it["idx"])] for it in pool if int(it["idx"]) in topics)
                print("    per topic (labelled / wanted): " + ", ".join(
                    f"{t[:7]} {have_now[t]:,}/{want[t]:,}" for t in TOPICS), flush=True)

            if skip_labelling and not enough():
                print("Skipping more topic labelling (--skip-labelling): planning with the labels collected so far.")
            elif not enough():
                print("Labelling topics (cheap requests, 40 articles each) ...")
                report()
                label_items(pool, client, topics, stop=enough, report=report)
            have = Counter(topics[int(it["idx"])] for it in pool if int(it["idx"]) in topics)
            print("\nCandidates per topic (labelled / wanted incl. reserve):")
            for t in TOPICS:
                print(f"  {t:18s} {have[t]:7,d} / {want[t]:,}" + ("" if have[t] >= want[t] else "   <-- SHORT"))
            plan, shortfall = make_plan(pool, topics, quotas, load_progress(), cap=3 if limit else None)
            if limit:
                print("Test run (--limit): only a few articles per topic were labelled, so the shortfall check is skipped.\n"
                      "plan.json is NOT saved; the full run will label enough topics and plan properly.")
                shortfall = None
            else:
                with open(plan_file, "w", encoding="utf-8") as f:
                    json.dump(plan, f)
            print_grid("Target pairs per topic x change type:", quotas)
            print_grid("Already done (clean pairs):", clean_counts(load_progress()))
            if shortfall is None:
                pass
            elif shortfall:
                print(f"\nNot enough suitable candidates for {len(shortfall)} cell(s): {shortfall}\n"
                      f"Run again WITHOUT --skip-labelling to label more articles (or raise POOL_SIZE), "
                      f"delete plan.json, and continue. Finished work is kept.")
            else:
                print("\nEvery cell has enough planned candidates.")
            if plan_only:
                return
        if plan is None:
            with open(plan_file, encoding="utf-8") as f:
                plan = json.load(f)
        texts = get_texts(NSINA_JSON_PATH or nsina_file(), plan)
        generate(plan, texts, client, quotas, limit=limit)
    except FatalApiError as e:
        print(f"\nSTOPPED: {e}\nThis cannot be fixed by retrying (check credit, credentials, project and MODEL_NAME). "
              f"Everything finished so far is saved; fix it and run again.")
    except NetworkDownError as e:
        print(f"\nSTOPPED: {e}\nEverything finished so far is saved. Fix the connection and run the same command again.")
    except KeyboardInterrupt:
        print("\nStopped. Everything finished so far is saved; run again to continue.")
    except Exception:
        traceback.print_exc()
        print("\nSTOPPED because of the error above. Everything finished so far is saved.")
    export_all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="read NSINA, label topics and print the grid; alters nothing")
    ap.add_argument("--limit", type=int, default=None, help="process only N articles (use 20 to test)")
    ap.add_argument("--export-only", action="store_true", help="rebuild the output files from saved progress")
    ap.add_argument("--import-v2", default=None, help="path to the v2 progress.jsonl, to reuse suitable pairs")
    ap.add_argument("--skip-labelling", action="store_true",
                    help="do not label more topics; plan and generate with the labels collected so far")
    ap.add_argument("--fresh", action="store_true",
                    help="move the old output folder to a backup and start the whole dataset from zero")
    args, _ = ap.parse_known_args()
    main(plan_only=args.plan, limit=args.limit, export_only=args.export_only, import_path=args.import_v2,
         skip_labelling=args.skip_labelling, fresh=args.fresh)