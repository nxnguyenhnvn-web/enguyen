"""Refresh data/news_archive.json (run hourly by .github/workflows/update_news.yml).

Keeps 60 days of port/transport news so the app has history even after
Streamlit Cloud puts it to sleep or RSS feeds roll old items off.
Run locally:  python update_news.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analysis as A
import news_feed as NF

ROOT = os.path.dirname(os.path.abspath(NF.__file__))
PATH = os.path.join(ROOT, "data", "news_archive.json")

if __name__ == "__main__":
    symbols = sorted(set(A.UNIVERSE) | {s for g in A.GROUPS.values() for s in g})
    fresh, status = NF.collect(symbols, os.getenv("FIREANT_TOKEN"), days=7)
    old = NF.load_archive(PATH)
    merged = NF.merge(fresh, old, keep_days=60)
    NF.save_archive(PATH, merged)
    errors = {k: v for k, v in status.items() if not v.startswith("ok")}
    print(f"fresh={len(fresh)} archive {len(old)} -> {len(merged)}; problems: {errors or 'none'}")
