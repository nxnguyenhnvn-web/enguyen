"""Port & shipping projects: curated list (data/projects.json) + related news and tenders.

The project list is hand-kept (edit data/projects.json to add or correct a project).
News, company filings and tenders are matched automatically from the feeds the News tab
already collects, so each project page keeps up to date by itself.
"""
from __future__ import annotations

import json
import os
import re

PROJECTS_FILE = os.path.join(os.path.dirname(__file__), "data", "projects.json")

STATUS = {   # key: (label, colour, order)
    "operating": ("Operating", "#00c076", 3),
    "construction": ("Under construction", "#f26f21", 0),
    "approved": ("Approved", "#1f6feb", 1),
    "proposed": ("Proposed / planned", "#9aa0ab", 2),
}

# Tender / procurement wording. The national e-procurement portal blocks automated search,
# so tenders are picked from the press, exchange filings and company websites instead.
TENDER_RX = re.compile(
    r"mời thầu|gói thầu|đấu thầu|lựa chọn nhà thầu|lựa chọn nhà đầu tư|trúng thầu|mời quan tâm|"
    r"chào giá|chào hàng cạnh tranh|sơ tuyển|hồ sơ mời|kết quả lựa chọn|mời hợp tác đầu tư|"
    r"mời chào hợp tác", re.I)
AWARD_RX = re.compile(r"trúng thầu|kết quả lựa chọn|phê duyệt (?:kết quả|gói thầu)|duyệt \d+ gói thầu|"
                      r"được chọn|chấp thuận nhà đầu tư", re.I)
# Only port / shipping / logistics tenders (the press feed also covers roads, rail and aviation).
SECTOR_RX = re.compile(r"cảng|bến|luồng|hàng hải|nạo vét|đê chắn sóng|tàu biển|logistics|\bkho\b|"
                       r"container|ICD|cầu cảng|cẩu|xếp dỡ|vận tải biển", re.I)
OTHER_RX = re.compile(r"đường sắt|metro|cao tốc|sân bay|hàng không|nhà ở xã hội", re.I)


def load() -> list[dict]:
    with open(PROJECTS_FILE, encoding="utf-8") as f:
        projects = json.load(f)["projects"]
    for p in projects:
        p["timeline"] = sorted(p.get("timeline", []), key=lambda e: e["date"])
    return projects


def _text(x: dict) -> str:
    return f"{x.get('title', '')} {x.get('summary', '')} {x.get('body', '')}".lower()


def related(project: dict, news: list[dict], filings: list[dict]) -> list[dict]:
    """News articles and company announcements that mention the project, newest first."""
    kws = [k.lower() for k in project.get("keywords", [])]
    out, seen = [], set()
    for kind, rows in (("news", news), ("filing", filings)):
        for r in rows:
            if r["link"] in seen or not any(k in _text(r) for k in kws):
                continue
            seen.add(r["link"])
            out.append({"kind": kind, "title": r["title"], "link": r["link"], "published": r["published"],
                        "source": r.get("source") or r.get("symbol", ""), "summary": r.get("summary", "")})
    out.sort(key=lambda r: r["published"], reverse=True)
    return out


def tenders(news: list[dict], filings: list[dict], projects: list[dict]) -> list[dict]:
    """Tender notices, awards and investor selections in the sector, newest first."""
    out, seen = [], set()
    rows = [("news", n) for n in news if not n.get("rumor")] + [("filing", f) for f in filings]
    for kind, r in rows:
        title = r["title"]
        text = f"{title} {r.get('summary', '')}"
        if (r["link"] in seen or not TENDER_RX.search(title) or not SECTOR_RX.search(text)
                or OTHER_RX.search(title)):
            continue
        seen.add(r["link"])
        low = text.lower()
        proj = next((p for p in projects if any(k.lower() in low for k in p.get("keywords", []))), None)
        out.append({"title": title, "link": r["link"], "published": r["published"], "kind": kind,
                    "source": r.get("source") or r.get("symbol", ""), "symbol": r.get("symbol", ""),
                    "stage": "Award / approval" if AWARD_RX.search(title) else "Open call / notice",
                    "project": proj["id"] if proj else None, "project_name": proj["name"] if proj else ""})
    out.sort(key=lambda r: r["published"], reverse=True)
    return out
