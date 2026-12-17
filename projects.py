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


# ------------------------------------------------------------------ AI progress estimate (optional)
AI_MODEL = "claude-opus-5-5"


def _jpeg_b64(img, max_px: int = 1000) -> str:
    import base64
    from io import BytesIO
    from PIL import Image
    im = Image.fromarray(img)
    im.thumbnail((max_px, max_px))
    buf = BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def ai_progress(p: dict, source: str, before: str, after: str, img_before, img_after, api_key: str) -> dict:
    """Ask Claude for a rough % of physical works done, from a before / after pair of site images.
    Returns {"percent", "confidence", "stage", "evidence"} or {"error": ...}."""
    try:
        import anthropic
    except ImportError:
        return {"error": "The anthropic package is not installed."}
    timeline = "; ".join(f"{e['date']}: {e['event']}{' (target)' if e.get('planned') else ''}"
                         for e in p.get("timeline", []))
    prompt = (
        f"You are monitoring construction progress of a Vietnamese port project from satellite images.\n"
        f"Project: {p['name']} ({p.get('name_vi', '')}), {p.get('region', '')}.\n"
        f"Status: {p.get('status')}. Owner: {p.get('owner')}. Investment: {p.get('capex')}. "
        f"Scale: {p.get('capacity')}.\nSummary: {p.get('summary')}\nTimeline: {timeline}\n\n"
        f"Image 1 is from {before}, image 2 from {after}; source: {source}. Both frames are about "
        f"{2 * p.get('half_km', 3.0):.0f} km wide, centred on the approximate site, north up. The frame may "
        "also show neighbouring existing ports - judge only this project's works.\n\n"
        "Estimate what share of this project's physical works (land reclamation, breakwaters, quay walls, "
        "yards, buildings, cranes) is visibly complete in image 2. If works have not started, say 0. "
        "Be honest about uncertainty: 10 m images cannot show detail.\n"
        'Reply with JSON only: {"percent": <integer 0-100>, "confidence": "low"|"medium"|"high", '
        '"stage": "<short phrase>", "evidence": ["<what you see that supports it>", ...]}')
    content = [{"type": "text", "text": f"Image 1 ({before}):"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(img_before)}},
               {"type": "text", "text": f"Image 2 ({after}):"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(img_after)}},
               {"type": "text", "text": prompt}]
    try:
        client = anthropic.Anthropic(api_key=api_key, timeout=180.0)
        resp = client.beta.messages.create(
            model=AI_MODEL, max_tokens=4000, output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": content}])
    except anthropic.APIError as e:
        return {"error": f"Claude API error: {type(e).__name__}"}
    except Exception as e:
        return {"error": f"Could not reach Claude ({type(e).__name__})."}
    if resp.stop_reason == "refusal":
        return {"error": "Claude declined this request."}
    text = " ".join(b.text for b in resp.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else None
        out["percent"] = max(0, min(100, int(out["percent"])))
        return out
    except Exception:
        return {"error": "Could not read Claude's answer."}