#!/usr/bin/env python3
"""
Standardise article dates in the finished dataset (a separate step; build_dataset_v2.py is not changed).

NSINA stores dates in many formats: "2021 නොවැම්බර් මස 23", "Monday, 20 March 2023 - 20:33",
"September 26, 2012", "අගෝස්තු 19, 2022 11:48", Tamil month names, and a few garbled ones.
This script turns every one of them into YYYY-MM-DD.

Reads (from the dataset folder, output of build_dataset_v2.py):
    dataset.json, dataset_flat.csv, dataset.xlsx (optional)
Writes new files next to them (the originals are not touched):
    dataset_with_dates.json       each pair gets "date" and "date_status"
    dataset_flat_with_dates.csv   two new columns: date, date_status
    dataset_with_dates.xlsx       same as dataset.xlsx, with date columns added to the Dataset sheet
    date_report.csv               raw timestamp next to the parsed date, one row per article (for checking)

Usage:
    python dataset_builder/data_structuring.py                      # uses ./dataset_output (or OUTPUT_DIR from the environment)
    python dataset_builder/data_structuring.py path/to/folder

date_status values:
    ok          parsed normally
    ok_repaired the text was garbled (wrong character encoding); repaired, then parsed
    no_date     no date in the timestamp
    unreadable  a date-like text, but no valid day/month/year could be found
    future      parsed, but later than today (probably wrong)
"""
import json
import os
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SINHALA = re.compile("[\u0D80-\u0DFF]")
CYRILLIC = re.compile("[\u0400-\u04FF]")
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

ENGLISH_MONTHS = ["january", "february", "march", "april", "may", "june", "july",
                  "august", "september", "october", "november", "december"]
SINHALA_MONTHS = ["ජනවාරි", "පෙබරවාරි", "මාර්තු", "අප්රේල්", "මැයි", "ජූනි", "ජූලි",
                  "අගෝස්තු", "සැප්තැම්බර්", "ඔක්තෝබර්", "නොවැම්බර්", "දෙසැම්බර්"]
TAMIL_MONTHS = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை",
                "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]


def _norm(word):
    """For month matching only: lower-case, drop zero-width characters and the Sinhala virama (්),
    and treat the two Sinhala 'u' signs as the same (ජූලි / ජුලි). Scraped text varies in all of these."""
    w = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", word)).lower().strip(".,")
    return w.replace("\u0DD6", "\u0DD4").replace("\u0DCA", "")


MONTHS = {}
for i, m in enumerate(ENGLISH_MONTHS, 1):
    MONTHS[m] = i
    MONTHS[m[:3]] = i
MONTHS["sept"] = 9
for i, m in enumerate(SINHALA_MONTHS, 1):
    MONTHS[_norm(m)] = i
for i, m in enumerate(TAMIL_MONTHS, 1):
    MONTHS[_norm(m)] = i


def repair_encoding(text):
    """Some timestamps are Sinhala that was decoded with the wrong code page (looks Cyrillic). Undo that."""
    if not CYRILLIC.search(text) or SINHALA.search(text):
        return text, False
    for codec in ("ptcp154", "mac_cyrillic", "cp1251", "koi8_u"):
        try:
            fixed = text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if SINHALA.search(fixed):
            return fixed, True
    return text, False


def parse_timestamp(raw, today=None):
    """Return (YYYY-MM-DD or None, status)."""
    today = today or date.today()
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or not str(raw).strip() or str(raw).strip() == "None":
        return None, "no_date"
    text, repaired = repair_encoding(str(raw))
    text = re.sub(r"\b\d{1,2}[:.]\d{2}(\s*[ap]\.?\s?m\.?)?", " ", text, flags=re.IGNORECASE)   # remove times
    tokens = [t for t in re.split(r"[\s,\-/]+", text) if t]

    year = next((int(t) for t in tokens if re.fullmatch(r"(19|20)\d{2}", t)), None)
    month = next((MONTHS[_norm(t)] for t in tokens if _norm(t) in MONTHS), None)
    day = next((int(t) for t in tokens if re.fullmatch(r"\d{1,2}", t) and 1 <= int(t) <= 31), None)
    if year is None and month is None and day is None:
        return None, "no_date"
    if None in (year, month, day):
        return None, "unreadable"
    try:
        d = date(year, month, day)
    except ValueError:
        return None, "unreadable"
    if d > today:
        return d.isoformat(), "future"
    return d.isoformat(), "ok_repaired" if repaired else "ok"


def dataset_folder():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    return Path(os.environ.get("OUTPUT_DIR") or Path.cwd() / "dataset_output")


def add_to_excel(src, dst, dates):
    """Copy dataset.xlsx and insert 'date' and 'date_status' after 'timestamp' in the Dataset sheet."""
    from copy import copy
    from openpyxl import load_workbook
    wb = load_workbook(src)
    if "Dataset" not in wb.sheetnames:
        return False
    ws = wb["Dataset"]
    header = [c.value for c in ws[1]]
    if "timestamp" not in header or "pair_id" not in header:
        return False
    col = header.index("timestamp") + 2              # 1-based column just after 'timestamp'
    pid_col = header.index("pair_id") + 1
    ws.insert_cols(col, 2)
    for offset, name in enumerate(("date", "date_status")):
        cell = ws.cell(row=1, column=col + offset, value=name)
        ref = ws.cell(row=1, column=col - 1)
        cell.font, cell.fill = copy(ref.font), copy(ref.fill)
        ws.column_dimensions[cell.column_letter].width = 13
    for r in range(2, ws.max_row + 1):
        d, status = dates.get(str(ws.cell(row=r, column=pid_col).value), (None, "no_date"))
        ws.cell(row=r, column=col, value=d)
        ws.cell(row=r, column=col + 1, value=status)
    ws.auto_filter.ref = ws.dimensions
    wb.save(dst)
    return True


def main():
    folder = dataset_folder()
    json_path, csv_path, xlsx_path = folder / "dataset.json", folder / "dataset_flat.csv", folder / "dataset.xlsx"
    if not json_path.exists():
        sys.exit(f"Cannot find {json_path}. Run build_dataset_v2.py first, or pass the dataset folder as an argument.")

    pairs = json.loads(json_path.read_text(encoding="utf-8"))
    dates, report = {}, []
    for p in pairs:
        d, status = parse_timestamp(p.get("timestamp"))
        p["date"], p["date_status"] = d, status
        dates[p["pair_id"]] = (d, status)
        report.append({"pair_id": p["pair_id"], "source": p.get("source"), "timestamp_raw": p.get("timestamp"),
                       "date": d, "date_status": status})

    (folder / "dataset_with_dates.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    report_df = pd.DataFrame(report)
    report_df.to_csv(folder / "date_report.csv", index=False, encoding="utf-8-sig")

    if csv_path.exists():
        flat = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        flat.insert(flat.columns.get_loc("timestamp") + 1, "date", flat["pair_id"].map(lambda x: dates.get(x, (None,))[0]))
        flat.insert(flat.columns.get_loc("date") + 1, "date_status", flat["pair_id"].map(lambda x: dates.get(x, (None, "no_date"))[1]))
        flat.to_csv(folder / "dataset_flat_with_dates.csv", index=False, encoding="utf-8-sig")
    excel_done = xlsx_path.exists() and add_to_excel(xlsx_path, folder / "dataset_with_dates.xlsx", dates)

    counts = report_df["date_status"].value_counts()
    print(f"{len(pairs):,} articles")
    for status, n in counts.items():
        print(f"  {status:12s} {n:5,d}  ({n / len(pairs):.1%})")
    years = report_df["date"].dropna().str[:4].value_counts().sort_index()
    print("Articles per year:", ", ".join(f"{y}: {n}" for y, n in years.items()))
    problems = report_df[~report_df["date_status"].isin(["ok", "ok_repaired"])]
    if len(problems):
        print("\nNot parsed (check these in date_report.csv):")
        print(problems[["pair_id", "timestamp_raw", "date_status"]].head(20).to_string(index=False))
    written = ["dataset_with_dates.json", "date_report.csv"] + (["dataset_flat_with_dates.csv"] if csv_path.exists() else []) \
        + (["dataset_with_dates.xlsx"] if excel_done else [])
    print(f"\nWrote to {folder}: " + ", ".join(written))


if __name__ == "__main__":
    main()