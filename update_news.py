"""Refresh data/news_archive.json and data/filings_archive.json (run hourly by
.github/workflows/update_news.yml).

Keeps 60 days of port/transport news and 180 days of company filings so the app has
history even after Streamlit Cloud puts it to sleep or feeds roll old items off.
If ANTHROPIC_API_KEY is set, new filings also get a Claude summary that reads the PDF.
Run locally:  python update_news.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analysis as A
import filings as FL
import news_feed as NF

ROOT = os.path.dirname(os.path.abspath(NF.__file__))
PATH = os.path.join(ROOT, "data", "news_archive.json")
FILINGS_PATH = os.path.join(ROOT, "data", "filings_archive.json")
AI_PER_RUN = int(os.getenv("AI_SUMMARIES_PER_RUN", "25"))   # caps the Claude cost of one hourly run

if __name__ == "__main__":
    symbols = sorted(set(A.UNIVERSE) | {s for g in A.GROUPS.values() for s in g})
    fresh, status = NF.collect(symbols, os.getenv("FIREANT_TOKEN"), days=7)
    old = NF.load_archive(PATH)
    merged = NF.merge(fresh, old, keep_days=60)
    NF.save_archive(PATH, merged)
    errors = {k: v for k, v in status.items() if not v.startswith("ok")}
    print(f"news: fresh={len(fresh)} archive {len(old)} -> {len(merged)}; problems: {errors or 'none'}")

    known = FL.load_archive(FILINGS_PATH)
    items, fst = FL.collect(symbols, known, days=180)
    keep = {f.key: f for f in items}
    for k, f in known.items():                       # keep archived items that rolled off the list
        keep.setdefault(k, f)
    ai_done = 0
    if os.getenv("ANTHROPIC_API_KEY"):
        todo = [f for f in sorted(keep.values(), key=lambda f: f.published, reverse=True)
                if f.kind == "filing" and f.summary_by != "claude"][:AI_PER_RUN]
        for f in todo:
            s = FL.ai_summary(f)
            if s:
                f.summary, f.summary_by = s, "claude"
                ai_done += 1
    FL.save_archive(FILINGS_PATH, list(keep.values()))
    ferr = {k: v for k, v in fst.items() if not v.startswith("ok")}
    print(f"filings: archive {len(known)} -> {len(keep)}; claude summaries {ai_done}; problems: {ferr or 'none'}")
