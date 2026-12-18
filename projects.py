"""Port & shipping projects: curated list (data/projects.json) + related news and tenders.

The project list is hand-kept (edit data/projects.json to add or correct a project).
News, company filings and tenders are matched automatically from the feeds the News tab
already collects, so each project page keeps up to date by itself.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime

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

# ------------------------------------------------------------------ auto-detected updates (no AI)
STAGE_RANK = {"proposed": 0, "approved": 1, "construction": 2, "operating": 3}
EVENT_RX = [   # (stage, pattern) – checked in this order, the strongest stage wins
    ("operating", re.compile(r"khánh thành|đưa vào (?:khai thác|vận hành|hoạt động)|đón (?:chuyến )?tàu đầu tiên|"
                             r"chuyến tàu đầu tiên|chính thức (?:khai thác|vận hành)", re.I)),
    ("construction", re.compile(r"khởi công|động thổ|lễ khởi động", re.I)),
    ("approved", re.compile(r"chấp thuận (?:chủ trương|nhà đầu tư)|phê duyệt chủ trương|quyết định chủ trương|"
                            r"trao quyết định|lựa chọn nhà đầu tư|giao (?:đất|khu nước|mặt nước)|"
                            r"cấp giấy chứng nhận đăng ký đầu tư|phê duyệt (?:dự án|quy hoạch)", re.I)),
    ("proposed", re.compile(r"đề xuất (?:đầu tư|xây|làm|dự án)|xin chủ trương|nghiên cứu đầu tư|muốn (?:đầu tư|làm)", re.I)),
]
FUTURE_RX = re.compile(r"dự kiến|sẽ |sắp|kế hoạch|phấn đấu|mục tiêu|chuẩn bị|lùi|chậm|"
                       r"(?:khởi công|hoàn thành|khai thác|vận hành|khánh thành)\s+(?:vào\s+|từ\s+|trong\s+)?"
                       r"(?:năm|quý|tháng|cuối|đầu|giữa)", re.I)
NOT_PORT_RX = re.compile(r"HKQT|nhà ga|khu công nghiệp|\bKCN\b|bệnh viện|lớn nhất|tuyến đường|kết nối", re.I)
PLACES = ["Hải Phòng", "Quảng Ninh", "Đà Nẵng", "Bà Rịa", "Vũng Tàu", "TP.HCM", "TPHCM", "Cần Giờ", "Long An",
          "Tây Ninh", "Đồng Nai", "Thanh Hóa", "Nghệ An", "Hà Tĩnh", "Quảng Trị", "Huế", "Quảng Ngãi", "Bình Định",
          "Khánh Hòa", "Ninh Thuận", "Cà Mau", "Cần Thơ", "Kiên Giang", "An Giang", "Đồng Tháp", "Bình Thuận",
          "Lâm Đồng", "Gia Lai", "Quảng Nam", "Quảng Bình", "Thái Bình", "Nam Định", "Ninh Bình", "Hưng Yên",
          "Vĩnh Long", "Trà Vinh", "Sóc Trăng", "Bạc Liêu", "Bình Dương", "Phú Yên", "Đắk Lắk"]
VAGUE = {"cảng", "bến", "bến cảng", "khu bến", "cảng biển", "cảng mới", "bến mới", "bến cảng mới", "cảng quốc tế",
         "cảng container", "bến cảng container", "bến container", "cảng tổng hợp", "cảng cạn", "icd",
         "trung tâm logistics", "cảng nước sâu", "siêu cảng", "cảng biển mới", "khu bến cảng"}
PORT_RX = re.compile(r"cảng|bến|khu bến|đê chắn sóng|luồng hàng hải|cảng cạn|ICD|trung tâm logistics|kho bãi", re.I)
NAME_RX = re.compile(r"((?:siêu |)(?:cảng|bến cảng|khu bến|bến|cảng cạn|ICD|trung tâm logistics)"
                     r"(?:\s+(?:số\s+)?[\w\-–,]+){0,6})", re.I)
MONEY_RX = re.compile(r"(\d[\d\.,]*\s*(?:nghìn tỷ|tỷ|tỉ)\s*(?:đồng|USD)?|\d[\d\.,]*\s*triệu USD)", re.I)


def _stage_of(title: str) -> str | None:
    for stage, rx in EVENT_RX:
        if rx.search(title):
            return stage
    return None


def _name_key(title: str) -> str:
    """Rough project name from a headline, used to group headlines about the same new project."""
    m = NAME_RX.search(title)
    if not m:
        return ""
    words = [w for w in re.split(r"\s+", m.group(1).strip(" ,–-")) if w]
    stop = {"tại", "ở", "với", "vốn", "có", "của", "hơn", "gần", "được", "và", "cho", "đón", "trị", "giá"}
    out = []
    for w in words:
        if w.lower() in stop or re.match(r"^\d", w) and out and out[-1].lower() not in ("số", "bến"):
            break
        if w.endswith(","):
            out.append(w.rstrip(","))
            break
        out.append(w)
    return " ".join(out).strip(" ,").lower()


REPEAT_DAYS = 10
STAGE_EVENT_RX = {   # English wording of the timeline events in projects.json, per stage
    "construction": re.compile(r"groundbreak|construction start|infrastructure .*starts", re.I),
    "approved": re.compile(r"(?<!not )approved|approval", re.I),
    "operating": re.compile(r"inaugurat|operating|first vessel|opens", re.I),
}
REGION_ALIAS = {"tp.hcm": ("ho chi minh", "cai mep"), "tphcm": ("ho chi minh", "cai mep"),
                "can gio": ("ho chi minh",), "ba ria": ("ba ria", "cai mep"), "vung tau": ("vung tau", "cai mep")}


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if not unicodedata.combining(c))


def _days_apart(a: str, b: str) -> int:
    return abs((datetime.fromisoformat(a[:10]) - datetime.fromisoformat(b[:10])).days)


def _listed_event(place: str, stage: str, day: str, projects: list[dict]) -> bool:
    """True if a listed project in that province has the same kind of event within REPEAT_DAYS:
    a headline that names no port is then taken as news about that project."""
    rx = STAGE_EVENT_RX.get(stage)
    names = REGION_ALIAS.get(_plain(place), (_plain(place),))
    return bool(rx) and any(
        any(n in _plain(p.get("region", "")) for n in names)
        and any(not e.get("planned") and rx.search(e["event"]) and _days_apart(e["date"], day) <= REPEAT_DAYS
                for e in p.get("timeline", []))
        for p in projects)


def suggestions(news: list[dict], filings: list[dict], projects: list[dict]) -> list[dict]:
    """Headlines that look like a new project or a change the project list does not show yet.
    Each: kind ("New project?", "Status change?", "New milestone?"), stage, planned, title, link,
    published, source, project id / name (or a guessed name), money, n (headlines grouped)."""
    rows = [n for n in news if not n.get("rumor")] + filings
    out: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["published"], reverse=True):
        title = r["title"]
        if not PORT_RX.search(title) or OTHER_RX.search(title):
            continue
        stage = _stage_of(title)
        if not stage:
            continue
        planned = bool(FUTURE_RX.search(title))
        low = f"{title} {r.get('summary', '')}".lower()
        proj = next((p for p in projects if any(k.lower() in low for k in p.get("keywords", []))), None)
        money = MONEY_RX.search(title)
        base = {"stage": stage, "planned": planned, "title": title, "link": r["link"], "published": r["published"],
                "source": r.get("source") or r.get("symbol", ""), "money": money.group(1) if money else "", "n": 1}
        if proj:
            cur = STAGE_RANK[proj["status"]]
            day = r["published"][:10]
            near = any(abs((datetime.fromisoformat(e["date"]) - datetime.fromisoformat(day)).days) <= 10
                       for e in proj.get("timeline", []))
            if not planned and STAGE_RANK[stage] > cur:
                kind = "Status change?"
            elif not near and STAGE_RANK[stage] >= cur:
                kind = "New milestone?"
            else:
                continue                                    # already reflected in the project card
            key = f"{proj['id']}|{kind}|{stage}|{planned}"
            item = {**base, "kind": kind, "project": proj["id"], "name": proj["name"],
                    "current": proj["status"]}
        else:
            if planned or NOT_PORT_RX.search(title):
                continue
            m_stage = next(rx for s, rx in EVENT_RX if s == stage).search(title)
            m_name = NAME_RX.search(title, m_stage.start())     # the port must be what the verb is about
            if not m_name or m_name.start() - m_stage.end() > 45:
                m_name = NAME_RX.search(title)
                if not m_name or m_name.start() > 15 or m_name.start() > m_stage.start():
                    continue
            name = _name_key(title[m_name.start():])
            place = next((pl for pl in PLACES if pl.lower() in title.lower()), "")
            words = [w for w in name.split() if not re.match(r"^\d", w)]
            while words and " ".join(words) not in VAGUE and len(words) > 1 and words[-1] in ("mới", "lớn", "xanh", "hiện", "đại"):
                words.pop()
            core = " ".join(words)
            if not core or core in VAGUE or len(words) < 2:
                if not place:
                    continue                                    # "bến cảng mới" with no place: not useful
                if _listed_event(place, stage, r["published"], projects):
                    continue                                    # unnamed port, but a listed project's event
                vague = True
                label, key = f"Port works in {place}", f"new|{place.lower()}|{stage}"
            else:
                at = title.lower().find(core)
                orig = title[at:at + len(core)] if at >= 0 else core
                label = orig[:1].upper() + orig[1:] + (f" ({place})" if place and place.lower() not in core else "")
                vague = False
                key = "new|" + re.sub(r"^(?:khu )?bến (?=cảng )", "", core)      # "bến cảng X" = "cảng X"
            item = {**base, "kind": "New project?", "project": None, "name": label, "current": None,
                    "place": place, "vague": vague}
        if key in out:                                      # newest headline kept, others counted
            out[key]["n"] += 1
            if not out[key]["money"] and item["money"]:
                out[key]["money"] = item["money"]
        else:
            out[key] = item
    for key in [k for k, s in out.items() if s.get("vague")]:   # unnamed headlines join a named one
        s = out[key]
        named = next((o for o in out.values() if o.get("vague") is False and o["place"] == s["place"]
                      and o["stage"] == s["stage"]
                      and _days_apart(o["published"], s["published"]) <= REPEAT_DAYS), None)
        if named:
            named["n"] += s["n"]
            named["money"] = named["money"] or s["money"]
            del out[key]
    order = {"Status change?": 0, "New project?": 1, "New milestone?": 2}
    return sorted(out.values(), key=lambda s: (order[s["kind"]], s["published"]), reverse=False)