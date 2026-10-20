#!/usr/bin/env python3
"""
Sinhala misinformation dataset builder, v2 (local version, with a change log)
===============================================================================
For every sampled NSINA article this script:
  1. keeps the real article as the CREDIBLE version,
  2. asks Gemini for a FALSE version (1-2 facts changed) AND a list of exactly what it changed,
  3. checks the change list against the real text (so the log cannot drift from the article),
  4. exports the dataset and the change log to Excel and JSON.

HOW TO RUN (VS Code, on your own computer)
------------------------------------------
1. Put this file and requirements.txt in a folder and open the folder in VS Code.
2. Terminal -> New Terminal, then:
       python -m venv .venv
       .venv\\Scripts\\activate            (Windows)      or:   source .venv/bin/activate   (Mac/Linux)
       pip install -r requirements.txt
   In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" -> choose the .venv one.
3. Install the Google Cloud CLI and log in once:  gcloud auth application-default login
   Run once:  python build_dataset_v2.py
   It creates a file called .env next to the script. Add your GOOGLE_CLOUD_PROJECT (and HF_TOKEN).
   Gemini runs through Vertex AI (your Google Cloud credits); no API key is needed.
   Never paste keys into this file or into chat. If you use git, add .env to .gitignore.
4. Test on 10 articles first, then open dataset_output/dataset.xlsx and check it:
       python build_dataset_v2.py --limit 10
5. Full run (safe to stop with Ctrl+C and start again: it resumes where it stopped):
       python build_dataset_v2.py
6. Rebuild the Excel/JSON from saved progress without calling Gemini:
       python build_dataset_v2.py --export-only
7. Fix results made by an older version of this script (no Gemini calls, no cost), then rebuild the files:
       python build_dataset_v2.py --repair
The first run reads the whole NSINA file once (this takes a while) and saves the chosen articles to
dataset_output/sample.jsonl. Later runs reuse that file and never touch NSINA again.
"""
import argparse
import difflib
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # stops Sinhala/Unicode printing errors in the Windows terminal
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent


def load_env_file():
    """Read KEY=VALUE lines from a .env file (next to this script, or in the folder you run from)."""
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
OUTPUT_DIR = os.environ.get("OUTPUT_DIR") or str(BASE_DIR / "dataset_output")
NSINA_JSON_PATH = os.environ.get("NSINA_JSON_PATH") or None   # path to a NSINA.json you already downloaded; None = download from Hugging Face
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR") or None         # where Hugging Face stores the big download (default: your user folder). Needs several GB free.
HF_REPO, HF_FILE = "sinhala-nlp/NSINA", "NSINA.json"

USE_VERTEX_AI = True              # True = Vertex AI (Google Cloud credits). False = AI Studio API key (GEMINI_API_KEY).
GCP_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT")           # your Google Cloud project id (put it in .env)
GCP_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_NAME = "gemini-3.1-flash-lite"   # <-- set this to the exact Gemini 3.1 model string you tested
N_PAIRS = 1100                    # source articles -> 1,100 CREDIBLE + 1,100 FALSE = 2,200 rows
TARGETS = {}                      # e.g. {"Local News": 400, "International": 300}; empty = proportional to category size
MIN_CHARS, MAX_CHARS = 300, 6000  # articles outside this range are skipped (report this in your methodology)
MIN_SINHALA_SHARE = 0.50          # skip articles that are not mostly Sinhala script (Tamil articles, garbled text). Report this too.
RANDOM_SEED = 42

N_MIN_CHANGES, N_MAX_CHANGES = 1, 2
SUGGEST_TYPES = True              # ask for a varied mix of change types across the dataset
REQUESTS_PER_MINUTE = 12          # lower this if you see 429 errors
MAX_RETRIES = 4
MIN_SIMILARITY = 0.85             # backstop only (short articles score lower); the unlogged-edit check is the main test
EXCEL_CELL_LIMIT = 32000          # Excel cannot hold more than 32,767 characters in one cell
PROMPT_VERSION = "v2"

# Column names used by NSINA
COL = dict(source="Source", timestamp="Timestamp", headline="Headline", content="News Content",
           url="URL", category="Category")

# The categories used for the change log. Ask your supervisor if he wants a different set.
CHANGE_TYPES = {
    "PERSON": "name or identity of a person (who said or did something)",
    "ORGANISATION": "name of an organisation, party, company or institution",
    "LOCATION": "place, city, district, country or venue",
    "DATE_TIME": "date, day, month, year, time or duration",
    "NUMBER_STATISTIC": "count, amount, price, percentage or other statistic",
    "EVENT_OUTCOME": "result of an event (won/lost, approved/rejected, arrested/released)",
    "QUOTE_ATTRIBUTION": "who a statement or quote is attributed to",
    "CLAIM_REVERSAL": "reverses or distorts the main claim of a sentence",
    "OTHER": "any other factual change",
}

PROMPT = """You are helping build a research dataset for misinformation detection in Sinhala.

Below is a real Sinhala news article (headline and content). Create a FALSE version of it by changing {n_min} to {n_max} key facts.

Change types you can use:
{types_block}
{wanted_line}
Rules:
1. Change only facts. Do not change the writing style, tone, length or structure.
2. Everything else in the headline and content must stay IDENTICAL to the original, character for character, including punctuation and line breaks.
3. Each change must be plausible and realistic, not absurd. Change facts that matter to the story, not trivial details.
4. If a changed fact also appears in the headline, change it in the headline too so that the headline and content agree. Log the headline change separately with field "headline".
5. Do not add notes, warnings or disclaimers to the article.
6. In "changes", log EVERY edit you made. For each one give: field ("headline" or "content"), change_type, original_text (copied exactly from the original), altered_text (copied exactly from your altered version) and a short explanation in English (maximum 15 words).
7. original_text and altered_text must be short spans (only the changed words, for example a name, number, date or place), not whole sentences.

Headline:
{headline}

Content:
{content}
"""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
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
    "required": ["altered_headline", "altered_content", "changes"],
}


# =============================================================================
# Helpers
# =============================================================================
def get_secret(name):
    return os.environ.get(name)


def ensure_env_template():
    """First run: create a .env file to fill in, then stop so the user can add the keys."""
    env_file = BASE_DIR / ".env"
    has_gemini = GCP_PROJECT if USE_VERTEX_AI else os.environ.get("GEMINI_API_KEY")
    if env_file.exists() or (has_gemini and (os.environ.get("HF_TOKEN") or NSINA_JSON_PATH)):
        return
    env_file.write_text("GOOGLE_CLOUD_PROJECT=\nGOOGLE_CLOUD_LOCATION=us-central1\nHF_TOKEN=\n"
                        "# optional:\n# NSINA_JSON_PATH=C:/data/NSINA.json\n# OUTPUT_DIR=D:/misinfo_dataset\n"
                        "# GEMINI_API_KEY=   (only if you set USE_VERTEX_AI = False)\n", encoding="utf-8")
    print(f"Created {env_file}\nOpen it, add your GOOGLE_CLOUD_PROJECT (and HF_TOKEN), save, and run again.\n"
          f"Also log in to Google Cloud once:  gcloud auth application-default login")
    sys.exit(0)


ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
SINHALA_CHARS = re.compile("[\u0D80-\u0DFF]")
FOREIGN_LETTERS = re.compile("[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0B80-\u0BFF]")   # Latin, Greek, Cyrillic, Tamil


def ws(text):
    """Normalise Unicode, drop zero-width characters and collapse whitespace. For comparisons only."""
    t = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text or ""))
    return re.sub(r"\s+", " ", t).strip()


def is_sinhala_article(content):
    """True if the start of the article is mostly Sinhala script (rejects Tamil articles and garbled text)."""
    head = (content or "")[:600]
    s, f = len(SINHALA_CHARS.findall(head)), len(FOREIGN_LETTERS.findall(head))
    return s > 0 and s / (s + f) >= MIN_SINHALA_SHARE


def _tokens(text):
    """Words and single punctuation marks with their positions. Whitespace is ignored on purpose."""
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
    """Word-level diff that ignores whitespace and zero-width characters.
    Returns (list of (orig_span, alt_span), similarity 0-1)."""
    ot, at, matcher = _compare(original, altered)
    regions = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            regions.append((original[ot[i1][1]:ot[i2 - 1][2]] if i2 > i1 else "",
                            altered[at[j1][1]:at[j2 - 1][2]] if j2 > j1 else ""))
    return regions, matcher.ratio()


def reconstruct(original, altered):
    """The ORIGINAL text with only the real word changes from `altered` applied.
    Gemini often collapses newlines, drops spaces after full stops or swaps non-breaking spaces. If we kept its
    text, a classifier could learn those formatting habits instead of misinformation. Everything outside the
    changed words is therefore copied from the original, character for character."""
    ot, at, matcher = _compare(original, altered)
    out, pos = [], 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        new = altered[at[j1][1]:at[j2 - 1][2]] if j2 > j1 else ""
        if i2 > i1:                                        # replace or delete the original words
            start, end = ot[i1][1], ot[i2 - 1][2]
            if not new:                                    # deletion: also drop the spaces after it
                while end < len(original) and original[end] in " \t":
                    end += 1
        else:                                              # pure insertion after the previous original word
            start = end = ot[i1 - 1][2] if i1 > 0 else 0
            new = (" " + new) if i1 > 0 else (new + " ")
        out.append(original[pos:start])
        out.append(new)
        pos = end
    out.append(original[pos:])
    return "".join(out)


def count_unlogged(regions, changes):
    """How many differences between the two texts are NOT explained by the logged changes."""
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


def split_for(pair_id):
    """Deterministic 80/10/10 split. The CREDIBLE and FALSE version of a story always share a split."""
    bucket = int(hashlib.md5(pair_id.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


# =============================================================================
# Step 1: choose the articles (streams the huge NSINA file; never loads it all into memory)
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
    """Look at only the first few tokens of the file to find where the list of records is."""
    with open(path, "rb") as f:
        events = ijson.parse(f)
        for prefix, event, _ in events:
            if event == "start_array":
                nxt = next(events, None)
                if nxt and nxt[1] == "start_map":          # an array of objects = our records
                    return prefix + ".item" if prefix else "item"
                return None                                   # an array of plain values = a column, not records
    return None


def iter_records(path):
    """Yield NSINA records one by one. Streams with ijson so the big file never sits in RAM.
    Falls back to json.load (needs a lot of RAM) only if the file layout is not a list of records."""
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


def build_index(path):
    """Pass 1: a small table (position, category, length, content hash) for every usable article."""
    rows, total = [], 0
    for i, rec in enumerate(iter_records(path)):
        total = i + 1
        if i == 0:
            missing = [c for c in COL.values() if c not in rec]
            if missing:
                raise ValueError(f"These columns are missing from NSINA: {missing}. Columns found: {list(rec)}")
        content, headline = rec.get(COL["content"]), rec.get(COL["headline"])
        if isinstance(content, str) and isinstance(headline, str) and headline.strip():
            rows.append((i, rec.get(COL["category"]) or "UNKNOWN", len(content),
                         hashlib.md5(content.encode("utf-8")).digest(), is_sinhala_article(content)))
        if total % 100000 == 0:
            print(f"  scanned {total:,} articles ...")
    print(f"Scanned {total:,} NSINA articles, {len(rows):,} have both a headline and content.")
    return pd.DataFrame(rows, columns=["idx", "category", "clen", "chash", "sinhala"])


def choose_articles(index):
    n0 = len(index)
    not_sinhala = int((~index["sinhala"]).sum())
    pool = index[index["sinhala"] & index["clen"].between(MIN_CHARS, MAX_CHARS)].drop_duplicates(subset="chash")
    print(f"Kept {len(pool):,} of {n0:,} articles after the length filter ({MIN_CHARS}-{MAX_CHARS} chars), "
          f"the Sinhala-script filter ({not_sinhala:,} removed) and de-duplication.")
    counts = pool["category"].value_counts()
    print("\nCategory sizes available:\n" + counts.to_string() + "\n")

    if TARGETS:
        unknown = [c for c in TARGETS if c not in counts.index]
        if unknown:
            raise ValueError(f"TARGETS has categories that do not exist: {unknown}. Use names from the list above.")
        plan = dict(TARGETS)
    else:  # proportional allocation, largest-remainder rounding
        exact = counts / counts.sum() * N_PAIRS
        plan = exact.astype(int).to_dict()
        short = N_PAIRS - sum(plan.values())
        for cat in (exact - exact.astype(int)).sort_values(ascending=False).index[:short]:
            plan[cat] += 1

    parts = []
    for cat, n in plan.items():
        cat_pool = pool[pool["category"] == cat]
        parts.append(cat_pool.sample(n=min(n, len(cat_pool)), random_state=RANDOM_SEED))
    chosen = pd.concat(parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    print("Sampling plan:", {k: min(v, int(counts[k])) for k, v in plan.items()}, f"-> {len(chosen):,} articles")
    return chosen


def fetch_articles(path, chosen):
    """Pass 2: read the full text of only the chosen articles."""
    wanted = set(int(i) for i in chosen["idx"])
    found = {}
    for i, rec in enumerate(iter_records(path)):
        if i in wanted:
            found[i] = rec
            if len(found) == len(wanted):
                break
    rows = []
    for i in chosen["idx"]:
        rec = found[int(i)]
        row = {col: rec.get(col) for col in COL.values()}
        row["article_id"] = "NS%07d" % int(i)          # stable id = position of the article in the NSINA file
        rows.append(row)
    return pd.DataFrame(rows)


def sample_path():
    return os.path.join(OUTPUT_DIR, "sample.jsonl")


def get_sample(resample=False):
    """Return the chosen articles. The first run reads NSINA and saves them; later runs reuse the saved file."""
    p = sample_path()
    if os.path.exists(p) and not resample:
        with open(p, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        keep = [r for r in records if is_sinhala_article(r[COL["content"]])]
        if len(keep) < len(records):
            print(f"Dropped {len(records) - len(keep)} saved articles that are not Sinhala script or are garbled.")
        print(f"Using the saved sample ({len(keep):,} articles) from {p}. Use --resample to draw a new one.")
        return pd.DataFrame(keep)
    if resample and os.path.exists(progress_path()):
        print("WARNING: progress.jsonl belongs to the OLD sample. Move or delete it if you change N_PAIRS/TARGETS.")
    path = nsina_file()
    sample = fetch_articles(path, choose_articles(build_index(path)))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for rec in sample.to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(f"Saved the sample to {p}")
    return sample


# =============================================================================
# Step 2: ask the LLM for the altered article and its change list
# =============================================================================
class FatalApiError(Exception):
    """An error that retrying cannot fix: no credit, bad key or credentials, wrong model name."""


FATAL_HINTS = ("prepayment credits", "credits are depleted", "default credentials", "api key not valid",
               "api_key_invalid", "permission_denied", "unauthenticated")


def is_fatal_api_error(message):
    msg = message.lower()
    return any(h in msg for h in FATAL_HINTS) or ("not found" in msg and "model" in msg)


class GeminiAlterer:
    def __init__(self, model, api_key=None, project=None, location=None):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            sys.exit("Missing package. Run:  pip install -r requirements.txt")
        self.types = types
        if USE_VERTEX_AI:
            project_id = project or GCP_PROJECT
            if not project_id:
                raise RuntimeError("GOOGLE_CLOUD_PROJECT is missing. Put your Google Cloud project id in .env.")
            # Login once on this computer first:  gcloud auth application-default login
            self.client = genai.Client(vertexai=True, project=project_id, location=location or GCP_LOCATION)
        else:
            key = api_key or get_secret("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is missing. Put it in .env, or set USE_VERTEX_AI = True.")
            self.client = genai.Client(api_key=key)
        self.model = model
        self.use_schema = True
        self._last_call = 0.0
        self.rpm = float(REQUESTS_PER_MINUTE)   # slows down after 429s, speeds back up after a run of successes
        self._ok_streak = 0

    def _throttle(self):
        wait = 60.0 / self.rpm - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def alter(self, headline, content, wanted_types):
        prompt = build_prompt(headline, content, wanted_types)
        last_error = "unknown error"
        for attempt in range(MAX_RETRIES):
            self._throttle()
            try:
                cfg = dict(response_mime_type="application/json", temperature=0.8)
                if self.use_schema:
                    cfg["response_schema"] = RESPONSE_SCHEMA
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=self.types.GenerateContentConfig(**cfg))
                cand = resp.candidates[0] if resp.candidates else None
                reason = getattr(getattr(cand, "finish_reason", None), "name", str(getattr(cand, "finish_reason", None)))
                self._ok_streak += 1
                if self._ok_streak >= 20 and self.rpm < REQUESTS_PER_MINUTE:
                    self.rpm = min(REQUESTS_PER_MINUTE, self.rpm + 1)
                    self._ok_streak = 0
                    print(f"    speeding back up to {self.rpm:.1f} requests/min", flush=True)
                if cand is None or reason != "STOP":
                    return {"_error": f"blocked or incomplete (finish_reason={reason})"}
                return json.loads(resp.text)
            except Exception as e:  # network, quota, bad JSON ...
                last_error = f"{type(e).__name__}: {e}"
                msg = last_error.lower()
                if is_fatal_api_error(last_error):
                    raise FatalApiError(last_error[:300])
                if self.use_schema and ("schema" in msg or "invalid_argument" in msg or "400" in msg):
                    self.use_schema = False          # fall back to prompt-only JSON
                    continue
                if "429" in msg or "quota" in msg or "rate" in msg or "503" in msg or "overloaded" in msg:
                    self._ok_streak = 0
                    self.rpm = max(2.0, self.rpm * 0.7)
                    wait = min(60 * (attempt + 1), 240)
                    print(f"    rate-limited (429); waiting {wait}s, retry {attempt + 1}/{MAX_RETRIES}, "
                          f"now {self.rpm:.1f} requests/min", flush=True)
                    time.sleep(wait)
                else:
                    time.sleep(2 ** attempt)
        return {"_error": f"retries exhausted ({last_error[:200]})"}


def build_prompt(headline, content, wanted_types):
    types_block = "\n".join(f"- {k}: {v}" for k, v in CHANGE_TYPES.items())
    wanted_line = ""
    if wanted_types:
        wanted_line = (f"\nFor this article, prefer these change types if the article contains matching facts: "
                       f"{', '.join(wanted_types)}. If it does not, choose other types that fit.\n")
    return PROMPT.format(n_min=N_MIN_CHANGES, n_max=N_MAX_CHANGES, types_block=types_block,
                         wanted_line=wanted_line, headline=headline, content=content)


# =============================================================================
# Step 3: check the LLM output and build the record
# =============================================================================
def build_record(row, result, wanted_types, model_name):
    """Returns an 'ok' record, or a 'failed' record with a reason."""
    pid = row["article_id"]
    base = {"pair_id": pid, "category": row[COL["category"]], "source": row[COL["source"]],
            "timestamp": str(row[COL["timestamp"]]), "url": row[COL["url"]]}
    if "_error" in result:
        return {**base, "status": "failed", "reason": result["_error"]}

    orig_h, orig_c = row[COL["headline"]], row[COL["content"]]
    raw_h = result.get("altered_headline") or orig_h
    raw_c = result.get("altered_content") or ""
    if not raw_c.strip():
        return {**base, "status": "failed", "reason": "empty altered_content"}
    alt_h, alt_c = reconstruct(orig_h, raw_h), reconstruct(orig_c, raw_c)   # keep the original formatting
    if alt_c == orig_c and alt_h == orig_h:
        return {**base, "status": "failed", "reason": "model returned the article unchanged (apart from formatting)"}
    format_drift = (alt_c != raw_c) or (alt_h != raw_h)

    changes = []
    for i, ch in enumerate(result.get("changes") or [], 1):
        field = str(ch.get("field", "content")).strip().lower()
        field = field if field in ("headline", "content") else "content"
        ctype = str(ch.get("change_type", "OTHER")).strip().upper()
        ctype = ctype if ctype in CHANGE_TYPES else "OTHER"
        o, a = str(ch.get("original_text", "")).strip(), str(ch.get("altered_text", "")).strip()
        src = orig_h if field == "headline" else orig_c
        dst = alt_h if field == "headline" else alt_c
        verified = bool(o) and bool(a) and ws(o) != ws(a) and ws(o) in ws(src) and ws(a) in ws(dst)
        changes.append({"change_id": f"{pid}_c{i}", "field": field, "change_type": ctype,
                        "original_text": o, "altered_text": a,
                        "explanation": str(ch.get("explanation", "")).strip(), "verified": verified})

    regions_c, ratio_c = diff_regions(orig_c, alt_c)
    regions_h, _ = diff_regions(orig_h, alt_h)
    unlogged = (count_unlogged(regions_c, [c for c in changes if c["field"] == "content"]) +
                count_unlogged(regions_h, [c for c in changes if c["field"] == "headline"]))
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

    return {**base, "status": "ok",
            "original": {"headline": orig_h, "content": orig_c},
            "altered": {"headline": alt_h, "content": alt_c},
            "changes": changes,
            **({"llm_raw": {"headline": raw_h, "content": raw_c}} if format_drift else {}),
            "qa": {"n_changes": len(changes), "all_changes_verified": all_verified,
                   "unlogged_diff_regions": unlogged, "content_similarity": round(ratio_c, 4),
                   "requested_types": wanted_types, "format_drift_fixed": format_drift,
                   "needs_review": bool(reasons), "review_reason": "; ".join(reasons)},
            "generation": {"model": model_name, "prompt_version": PROMPT_VERSION,
                           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}}


# =============================================================================
# Step 4: run with progress saving (resumable)
# =============================================================================
def progress_path():
    return os.path.join(OUTPUT_DIR, "progress.jsonl")


def load_progress():
    """Latest record per pair_id (a later record replaces an earlier failed one)."""
    records = {}
    if os.path.exists(progress_path()):
        with open(progress_path(), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    records[r["pair_id"]] = r
    return records


def process_all(sample, alterer, model_name, limit=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = sample.to_dict("records")
    if limit:
        rows = rows[:limit]
    done_ok = {pid for pid, r in load_progress().items() if r["status"] == "ok"}
    todo = [r for r in rows if r["article_id"] not in done_ok]
    print(f"{len(rows):,} selected, {len(rows) - len(todo):,} already done, {len(todo):,} to do "
          f"(about {len(todo) * 60 / REQUESTS_PER_MINUTE / 60:.0f} min at {REQUESTS_PER_MINUTE} requests/min).")
    with open(progress_path(), "a", encoding="utf-8") as out:
        for n, row in enumerate(todo, 1):
            rng = random.Random(f"{RANDOM_SEED}-{row['article_id']}")
            wanted = rng.sample([t for t in CHANGE_TYPES if t != "OTHER"], k=rng.choice([1, 2])) if SUGGEST_TYPES else []
            try:
                result = alterer.alter(row[COL["headline"]], row[COL["content"]], wanted)
            except FatalApiError as e:
                print(f"\nSTOPPED: {e}\nThis cannot be fixed by retrying (check your credit, API key, project and MODEL_NAME). "
                      f"Everything finished so far is saved; fix it and run again.")
                return
            record = build_record(row, result, wanted, model_name)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if n % 25 == 0 or n == len(todo) or len(todo) <= 50:
                print(f"  {n}/{len(todo)} processed")


# =============================================================================
# Step 5: export Excel + JSON
# =============================================================================
def export_all(records=None):
    records = records if records is not None else load_progress()
    ok = sorted((r for r in records.values() if r["status"] == "ok"), key=lambda r: r["pair_id"])
    failed = [r for r in records.values() if r["status"] != "ok"]
    if not ok:
        print("Nothing to export yet.")
        return

    # --- flat dataset: one row per article (CREDIBLE and FALSE), ready for training
    flat = []
    for r in ok:
        for label, version in (("CREDIBLE", "original"), ("FALSE", "altered")):
            d = r[version]
            flat.append({"row_id": f"{r['pair_id']}_{label[0]}", "pair_id": r["pair_id"], "label": label,
                         "label_id": 0 if label == "CREDIBLE" else 1,   # 0 = credible, 1 = false (numeric, for training code)
                         "split": split_for(r["pair_id"]), "category": r["category"], "source": r["source"],
                         "timestamp": r["timestamp"], "url": r["url"], "headline": d["headline"],
                         "content": d["content"],
                         "n_changes": r["qa"]["n_changes"] if label == "FALSE" else 0,
                         "change_types": ", ".join(sorted({c["change_type"] for c in r["changes"]})) if label == "FALSE" else "",
                         "needs_review": r["qa"]["needs_review"] if label == "FALSE" else False,
                         "review_reason": r["qa"]["review_reason"] if label == "FALSE" else ""})
    flat_df = pd.DataFrame(flat)

    # --- change log: one row per changed fact
    change_rows = []
    for r in ok:
        for c in r["changes"]:
            change_rows.append({"change_id": c["change_id"], "pair_id": r["pair_id"], "category": r["category"],
                                "field": c["field"], "change_type": c["change_type"],
                                "original_text": c["original_text"], "altered_text": c["altered_text"],
                                "explanation": c["explanation"], "verified": c["verified"],
                                "pair_needs_review": r["qa"]["needs_review"]})
    changes_df = pd.DataFrame(change_rows)

    # --- review sheet (blank columns for manual checking)
    review_df = pd.DataFrame([{"pair_id": r["pair_id"], "needs_review": r["qa"]["needs_review"],
                               "review_reason": r["qa"]["review_reason"], "n_changes": r["qa"]["n_changes"],
                               "content_similarity": r["qa"]["content_similarity"],
                               "reviewed": "", "decision (keep / fix / drop)": "", "notes": ""} for r in ok])

    # --- summary
    summary_blocks = []
    totals = pd.DataFrame({"measure": ["article pairs exported", "CREDIBLE rows", "FALSE rows", "changed facts logged",
                                       "changed facts verified against text", "pairs flagged for review",
                                       "pairs where Gemini changed formatting (fixed automatically)",
                                       "articles that failed (no output)"],
                           "value": [len(ok), len(ok), len(ok), len(changes_df),
                                     int(changes_df["verified"].sum()) if len(changes_df) else 0,
                                     sum(r["qa"]["needs_review"] for r in ok),
                                     sum(bool(r["qa"].get("format_drift_fixed")) for r in ok), len(failed)]})
    by_type = (changes_df.groupby("change_type").agg(count=("change_id", "count"), verified=("verified", "sum"))
               .reset_index().sort_values("count", ascending=False)) if len(changes_df) else pd.DataFrame()
    by_cat = flat_df[flat_df.label == "FALSE"].groupby("category").size().reset_index(name="pairs")
    by_split = flat_df[flat_df.label == "FALSE"].groupby("split").size().reset_index(name="pairs")

    failed_df = pd.DataFrame([{k: r.get(k, "") for k in ("pair_id", "category", "url", "reason")} for r in failed])

    # --- JSON (nested, one entry per pair, with its change list)
    pairs_json = [{"pair_id": r["pair_id"], "split": split_for(r["pair_id"]), "category": r["category"],
                   "source": r["source"], "timestamp": r["timestamp"], "url": r["url"],
                   "original": {"label": "CREDIBLE", **r["original"]},
                   "altered": {"label": "FALSE", **r["altered"]},
                   "changes": r["changes"], "qa": r["qa"], "generation": r["generation"]} for r in ok]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(pairs_json, f, ensure_ascii=False, indent=2)
    flat_df.to_csv(os.path.join(OUTPUT_DIR, "dataset_flat.csv"), index=False, encoding="utf-8-sig")
    changes_df.to_csv(os.path.join(OUTPUT_DIR, "changes.csv"), index=False, encoding="utf-8-sig")

    # --- Excel
    xlsx = os.path.join(OUTPUT_DIR, "dataset.xlsx")
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE   # control characters Excel cannot store

    def excel_safe(df):
        """Remove control characters (e.g. vertical tabs in some articles) for Excel only. JSON/CSV keep them."""
        df = df.copy()
        for col in df.columns:   # check every column: text columns are 'object' in pandas 2 but 'str' in pandas 3
            df[col] = df[col].map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v)
        return df

    excel_flat = flat_df.copy()
    excel_flat["text_cut_for_excel"] = excel_flat["content"].str.len() > EXCEL_CELL_LIMIT
    excel_flat["content"] = excel_flat["content"].str.slice(0, EXCEL_CELL_LIMIT)
    tmp_xlsx = xlsx + ".tmp.xlsx"   # write to a temp file first, so a file open in Excel cannot crash the export
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as xw:
        excel_safe(excel_flat).to_excel(xw, sheet_name="Dataset", index=False)
        excel_safe(changes_df).to_excel(xw, sheet_name="Changes", index=False)
        review_df.to_excel(xw, sheet_name="Review", index=False)
        row = 0
        for title, block in (("Totals", totals), ("Changed facts by type", by_type),
                             ("FALSE articles by category", by_cat), ("FALSE articles by split", by_split)):
            if len(block):
                pd.DataFrame({title: []}).to_excel(xw, sheet_name="Summary", startrow=row, index=False)
                block.to_excel(xw, sheet_name="Summary", startrow=row + 1, index=False)
                row += len(block) + 4
        if len(failed_df):
            excel_safe(failed_df).to_excel(xw, sheet_name="Failed", index=False)
        _style_workbook(xw.book)
    try:
        os.replace(tmp_xlsx, xlsx)
    except PermissionError:
        alt = os.path.join(OUTPUT_DIR, f"dataset_{datetime.now():%Y%m%d_%H%M%S}.xlsx")
        os.replace(tmp_xlsx, alt)
        print(f"\ndataset.xlsx is open in another program (close Excel), so the new workbook was saved as {os.path.basename(alt)}")
    print(f"\nExported {len(ok):,} pairs ({len(flat_df):,} rows), {len(changes_df):,} logged changes, "
          f"{sum(r['qa']['needs_review'] for r in ok):,} flagged for review, {len(failed):,} failed.")
    print("Files in", os.path.abspath(OUTPUT_DIR), ": dataset.xlsx, dataset.json, dataset_flat.csv, changes.csv")


def _style_workbook(book):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    wide = {"content": 70, "headline": 45, "original_text": 30, "altered_text": 30, "explanation": 45,
            "url": 35, "review_reason": 40, "notes": 30, "change_types": 28}
    for ws_ in book.worksheets:
        if ws_.title == "Summary":
            ws_.column_dimensions["A"].width = 38
            continue
        ws_.freeze_panes = "A2"
        ws_.auto_filter.ref = ws_.dimensions
        for cell in ws_[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="E8EDF7")
            ws_.column_dimensions[get_column_letter(cell.column)].width = wide.get(str(cell.value), 16)


# =============================================================================
def repair_progress():
    """Re-check every saved result with the current rules. No Gemini calls. Appends corrected records."""
    records = load_progress()
    todo = [r for r in records.values() if r["status"] == "ok" and "format_drift_fixed" not in r["qa"]]
    print(f"{len(todo):,} saved results were made by an older version and will be repaired.")
    stats = {"repaired": 0, "format_fixed": 0, "excluded": 0, "flagged_before": 0, "flagged_after": 0, "failed": 0}
    with open(progress_path(), "a", encoding="utf-8") as out:
        for r in todo:
            base = {k: r[k] for k in ("pair_id", "category", "source", "timestamp", "url")}
            stats["flagged_before"] += bool(r["qa"]["needs_review"])
            if not is_sinhala_article(r["original"]["content"]):
                out.write(json.dumps({**base, "status": "failed",
                                      "reason": "excluded: source article is not Sinhala script or is garbled"},
                                     ensure_ascii=False) + "\n")
                stats["excluded"] += 1
                continue
            row = {COL["headline"]: r["original"]["headline"], COL["content"]: r["original"]["content"],
                   COL["category"]: r["category"], COL["source"]: r["source"], COL["timestamp"]: r["timestamp"],
                   COL["url"]: r["url"], "article_id": r["pair_id"]}
            result = {"altered_headline": r["altered"]["headline"], "altered_content": r["altered"]["content"],
                      "changes": r["changes"]}
            new = build_record(row, result, r["qa"].get("requested_types", []), r["generation"]["model"])
            if new["status"] != "ok":
                stats["failed"] += 1
                continue
            new["generation"]["generated_at"] = r["generation"]["generated_at"]
            new["generation"]["repaired_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            out.write(json.dumps(new, ensure_ascii=False) + "\n")
            stats["repaired"] += 1
            stats["format_fixed"] += new["qa"]["format_drift_fixed"]
            stats["flagged_after"] += new["qa"]["needs_review"]
    print(f"Repaired {stats['repaired']:,} pairs ({stats['format_fixed']:,} had formatting changes fixed), "
          f"excluded {stats['excluded']:,} non-Sinhala/garbled sources, {stats['failed']:,} could not be repaired (kept as before). "
          f"Flagged for review: {stats['flagged_before']:,} before -> {stats['flagged_after']:,} after.")


def main(limit=None, export_only=False, resample=False, repair=False):
    if repair:
        repair_progress()
        export_all()
        return
    if not export_only:
        ensure_env_template()
        sample = get_sample(resample)
        alterer = GeminiAlterer(MODEL_NAME)
        try:
            process_all(sample, alterer, MODEL_NAME, limit=limit)
        except KeyboardInterrupt:
            print("\nStopped. Everything finished so far is saved; run again to continue.")
    export_all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process the first N sampled articles (use 10 to test)")
    ap.add_argument("--export-only", action="store_true", help="rebuild Excel/JSON from saved progress")
    ap.add_argument("--resample", action="store_true", help="draw a new sample from NSINA (ignores the saved sample.jsonl)")
    ap.add_argument("--repair", action="store_true", help="re-check results made by an older version (no Gemini calls), then rebuild the files")
    args, _ = ap.parse_known_args()
    main(limit=args.limit, export_only=args.export_only, resample=args.resample, repair=args.repair)