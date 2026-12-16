"""
news_feed.py - self-updating news collector for the VN port & transport sector.

Sources
  * Local press RSS: VnExpress, CafeF, Vietstock, VnEconomy, Thanh Nien,
    Tuoi Tre, Bao Giao Thong, VietnamPlus
  * Google News (vi-VN) searches per sector and per ticker
  * Rumour / community: FireAnt posts (needs your FireAnt token),
    F319 forum (optional, best effort)

No Streamlit dependency here, so the same code runs in the app and in the
GitHub Action that keeps a rolling archive (scripts/update_news.py).
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import feedparser
import requests

VN_TZ = timezone(timedelta(hours=7))
UA = {"User-Agent": "Mozilla/5.0 (news-reader; VN transport dashboard)"}
TIMEOUT = 12

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
PRESS_FEEDS = {
    "VnExpress": "https://vnexpress.net/rss/kinh-doanh.rss",
    "CafeF – Chứng khoán": "https://cafef.vn/thi-truong-chung-khoan.rss",
    "CafeF – Doanh nghiệp": "https://cafef.vn/doanh-nghiep.rss",
    "Vietstock – Cổ phiếu": "https://vietstock.vn/830/chung-khoan/co-phieu.rss",
    "Vietstock – Doanh nghiệp": "https://vietstock.vn/737/doanh-nghiep/hoat-dong-kinh-doanh.rss",
    "VnEconomy": "https://vneconomy.vn/chung-khoan.rss",
    "Thanh Niên": "https://thanhnien.vn/rss/kinh-te.rss",
    "Tuổi Trẻ": "https://tuoitre.vn/rss/kinh-doanh.rss",
    "Báo Giao thông": "https://baogiaothong.vn/rss/home.rss",
    "VietnamPlus": "https://www.vietnamplus.vn/rss/kinhte-311.rss",
}

# Forum feeds: everything from here is treated as rumour / unverified.
FORUM_FEEDS = {
    "F319": "https://f319.com/forums/thi-truong-chung-khoan.3/index.rss",
}

GNEWS_SECTOR_QUERIES = [
    "cảng biển",
    "sản lượng container",
    "giá cước vận tải biển",
    "logistics Việt Nam",
    "cảng Cái Mép OR Lạch Huyện",
    "cổ phiếu cảng biển",
    "cổ phiếu vận tải biển",
    "tin đồn cổ phiếu cảng biển",
    "giải trình biến động giá cổ phiếu cảng OR vận tải",
    "đính chính OR bác bỏ thông tin cảng biển OR hàng hải OR logistics",
    "thâu tóm OR M&A cảng biển OR logistics",
    "hàng không Việt Nam hàng hóa",
]

# Ticker -> names used in the press (case-insensitive regex). Extend freely.
TICKERS: dict[str, list[str]] = {
    # Ports
    "GMD": ["Gemadept"], "VSC": ["Viconship", "Container Việt Nam"],
    "PHP": ["Cảng Hải Phòng"], "SGP": [r"(?<!tân )cảng sài gòn"], "CDN": ["Cảng Đà Nẵng"],
    "DVP": ["Cảng Đình Vũ"], "QNP": ["Cảng Quy Nhơn"], "CQN": ["Cảng Quảng Ninh"],
    "DXP": ["Cảng Đoạn Xá"], "CCR": ["Cảng Cam Ranh"], "PDN": ["Cảng Đồng Nai"],
    "SGN": ["SAGS", "Phục vụ Mặt đất Sài Gòn"], "TCL": ["Tân Cảng Logistics", "Tancang Logistics"],
    "CLL": ["Cảng Cát Lái"], "VGR": ["Cảng Xanh Vip", "Green Port"], "PSP": ["Cảng Dịch vụ Dầu khí Đình Vũ"],
    # Shipping
    "HAH": ["Vận tải và Xếp dỡ Hải An", "Hải An Transport"], "VOS": ["Vosco", "Vận tải biển Việt Nam"], "VTO": ["Vitaco"],
    "PVT": ["PVTrans", "Vận tải Dầu khí"], "VIP": ["Vipco"], "PVP": ["PV Trans Pacific", "Vận tải Dầu khí Thái Bình Dương"],
    "MVN": ["Vimc", "Tổng công ty Hàng hải Việt Nam", "Vinalines"], "GSP": ["Gas Shipping"],
    "VNA": ["Vinaship"], "TJC": ["Dịch vụ Vận tải và Thương mại"], "SKG": ["Superdong"],
    # Logistics
    "TMS": ["Transimex"], "STG": ["Sotrans", "Kho vận Miền Nam"], "ULG": ["Ulogistics"],
    "ALC": ["Aulac", "Âu Lạc"], "PJT": ["Petrolimex Tanker", "Vận tải Xăng dầu Đường thủy"],
    "GIC": ["Đầu tư Dịch vụ và Phát triển Xanh"], "VSG": ["Container Phía Nam"],
    "VTP": ["Viettel Post"], "VNL": ["Vinalink"], "SFI": ["Safi"],
    # Aviation
    "ACV": ["Cảng hàng không Việt Nam", "Airports Corporation"], "HVN": ["Vietnam Airlines"],
    "VJC": ["Vietjet"], "SCS": ["Saigon Cargo", "Dịch vụ Hàng hóa Sài Gòn"],
    "NCT": ["Noibai Cargo", "Dịch vụ Hàng hóa Nội Bài"], "SAS": ["Sasco"], "AST": ["Taseco Air"],
}
# Tickers that are also common words: only count them next to a sector word.
AMBIGUOUS = {"VIP", "SAS", "AST", "ACV", "SKG", "GIC", "ALC", "VNA", "TMS", "PSP", "CLL", "STG"}

SECTORS: dict[str, list[str]] = {
    "Hàng không": [r"hàng không", r"sân bay", r"cảng hàng không", r"Long Thành", r"Vietnam Airlines",
                   r"Vietjet", r"Bamboo Airways", r"máy bay", r"hàng hóa hàng không"],
    "Cảng biển": [r"cảng biển", r"\bcảng\b", r"bến cảng", r"container", r"\bTEU\b", r"nước sâu",
                  r"Cái Mép", r"Lạch Huyện", r"Liên Chiểu", r"Cần Giờ", r"phí hạ tầng cảng", r"hàng hóa qua cảng"],
    "Vận tải biển": [r"vận tải biển", r"hàng hải", r"giá cước", r"cước vận tải", r"đội tàu", r"tàu container",
                     r"tàu dầu", r"tàu hàng", r"Biển Đỏ", r"\bSCFI\b", r"Drewry", r"Baltic", r"đóng tàu"],
    "Logistics": [r"logistics", r"kho bãi", r"kho vận", r"giao nhận", r"chuyển phát", r"\bICD\b",
                  r"chuỗi cung ứng", r"forwarder"],
    "Đường bộ & sắt": [r"cao tốc", r"đường sắt", r"\bmetro\b", r"vận tải đường bộ", r"\bBOT\b",
                       r"đường thủy nội địa", r"xe tải"],
}
# Sectors that only count when the keyword is in the TITLE (their words are common in passing).
TITLE_ONLY = {"Hàng không", "Đường bộ & sắt"}
# Traffic-safety / daily-life stories: not investor news, dropped unless a ticker is named.
NOISE_WORDS = [r"tai nạn", r"xe tập lái", r"\bCSGT\b", r"vi phạm", r"giấy phép lái", r"tàu cao tốc",
               r"nồng độ cồn", r"bằng lái", r"phạt nguội", r"ùn ứ giao thông", r"hành khách bức xúc",
               r"điểm đến", r"du lịch", r"tử vong", r"đánh nhau"]
RUMOR_WORDS = [r"tin đồn", r"\bđồn\b", r"nghe nói", r"rò rỉ", r"nguồn tin", r"chưa xác nhận",
               r"\bđồn đoán\b", r"thông tin hành lang", r"room ngoại", r"thâu tóm", r"M&A",
               r"đính chính", r"bác bỏ", r"lên tiếng về thông tin", r"giải trình biến động",
               r"nghi vấn", r"lùm xùm", r"thông tin trên mạng", r"tung tin", r"bị đồn"]
POS_WORDS = [r"\btăng\b", r"\blãi\b", r"kỷ lục", r"\bvượt\b", r"mở rộng", r"khởi công", r"ký kết",
             r"cổ tức", r"tăng trưởng", r"hồi phục", r"bứt phá", r"khả quan", r"đột biến"]
NEG_WORDS = [r"\bgiảm\b", r"\blỗ\b", r"sụt", r"lao dốc", r"đình trệ", r"xử phạt", r"\bphạt\b",
             r"ùn tắc", r"thua lỗ", r"khó khăn", r"cảnh báo", r"bán tháo", r"tạm dừng"]

_rx = lambda words: re.compile("|".join(words), re.IGNORECASE)
SECTOR_RX = {k: _rx(v) for k, v in SECTORS.items()}
RUMOR_RX, POS_RX, NEG_RX, NOISE_RX = _rx(RUMOR_WORDS), _rx(POS_WORDS), _rx(NEG_WORDS), _rx(NOISE_WORDS)


@dataclass
class Article:
    title: str
    link: str
    source: str
    published: str                    # ISO-8601, Vietnam time
    summary: str = ""
    kind: str = "press"               # press | gnews | rumor
    sectors: list[str] = field(default_factory=list)
    tickers: list[str] = field(default_factory=list)
    sentiment: int = 0                # -1 / 0 / +1 (keyword based, rough)
    rumor: bool = False

    @property
    def key(self) -> str:
        t = unicodedata.normalize("NFC", self.title).lower()
        return re.sub(r"[^\w]+", "", t)[:90]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def _parse_date(raw: str) -> datetime | None:
    raw = (raw or "").replace(" ", " ").strip()
    if not raw:
        return None
    fixed = re.sub(r"([+-]\d{2})$", r"\g<1>00", raw)            # "+07"    -> "+0700" (Báo Giao thông)
    fixed = re.sub(r"([+-]\d{2}):(\d{2})$", r"\1\2", fixed)       # "+07:00" -> "+0700"
    try:
        d = parsedate_to_datetime(fixed)
        return d if d.tzinfo else d.replace(tzinfo=VN_TZ)
    except Exception:
        pass
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:                                                       # no zone given: Vietnamese sites use VN time
            return datetime.strptime(fixed, fmt).replace(tzinfo=VN_TZ)  # e.g. Tuổi Trẻ "12/16/2026 3:30:00 PM"
        except ValueError:
            continue
    return None


def _to_iso(entry) -> str:
    now = datetime.now(VN_TZ)
    d = _parse_date(entry.get("published") or entry.get("updated") or "")
    if d is None:
        st = entry.get("published_parsed") or entry.get("updated_parsed")
        d = datetime(*st[:6], tzinfo=timezone.utc) if st else now
    return min(d.astimezone(VN_TZ), now).isoformat()               # never in the future


def _get(url: str, **kw) -> requests.Response:
    hdr = {**UA, **kw.pop("headers", {})}
    for attempt in range(3):                       # retry rate limits / transient 5xx
        r = requests.get(url, headers=hdr, timeout=TIMEOUT, **kw)
        if r.status_code not in (429, 500, 502, 503) or attempt == 2:
            break
        time.sleep(1.5 * (attempt + 1))
    r.raise_for_status()
    return r


def _parse_feed(url: str, source: str, kind: str) -> list[Article]:
    feed = feedparser.parse(_get(url).content)
    out = []
    for e in feed.entries:
        title, src = _clean(e.get("title", "")), source
        if kind == "gnews":                          # "Title - Publisher"
            src = (e.get("source") or {}).get("title") or source
            title = re.sub(r"\s+-\s+[^-]+$", "", title)
        out.append(Article(title=title, link=e.get("link", ""), source=src, published=_to_iso(e),
                           summary="" if kind == "gnews" else _clean(e.get("summary", ""))[:400], kind=kind))
    return out


def classify(a: Article, extra_tickers: dict[str, list[str]] | None = None) -> Article:
    text = f"{a.title}. {a.summary}"
    a.sectors = [s for s, rx in SECTOR_RX.items() if rx.search(a.title if s in TITLE_ONLY else text)]
    # "cảng hàng không" is aviation, not seaport
    if "Cảng biển" in a.sectors and "Hàng không" in a.sectors and not re.search(
            r"cảng biển|container|bến cảng|\bTEU\b", text, re.I):
        a.sectors.remove("Cảng biển")
    tick = {**TICKERS, **(extra_tickers or {})}
    found = set(a.tickers)
    for t, names in tick.items():
        if re.search(rf"(?<![A-Z0-9]){t}(?![A-Z0-9])", text):
            if t not in AMBIGUOUS or a.sectors or re.search(rf"(mã|cổ phiếu|cp)\s*{t}", text, re.I):
                found.add(t)
        elif any(re.search(n, text, re.I) for n in names):
            found.add(t)
    a.tickers = sorted(found)
    a.rumor = a.rumor or a.kind == "rumor" or bool(RUMOR_RX.search(text))
    p, n = len(POS_RX.findall(text)), len(NEG_RX.findall(text))
    a.sentiment = (p > n) - (n > p)
    return a


def is_relevant(a: Article) -> bool:
    if re.search(r"[Ѐ-ӿ一-鿿぀-ヿ]", a.title):   # Cyrillic / CJK pages
        return False
    if a.tickers:
        return True
    return bool(a.sectors) and not NOISE_RX.search(a.title)


# --------------------------------------------------------------------------
# Collectors
# --------------------------------------------------------------------------
def _gnews_url(q: str, days: int = 7) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(q + f' when:{days}d')}&hl=vi&gl=VN&ceid=VN:vi"


def fetch_fireant(symbols: list[str], token: str, limit: int = 20) -> list[Article]:
    """FireAnt community posts (type=0) + news (type=1). Needs a Bearer token."""
    out: list[Article] = []
    hdr = {"Authorization": f"Bearer {token}"}
    for sym in symbols:
        for typ in (0, 1):
            try:
                posts = _get(f"https://restv2.fireant.vn/posts?symbol={sym}&type={typ}&offset=0&limit={limit}",
                             headers=hdr).json()
            except Exception:
                continue
            for p in posts or []:
                body = _clean(p.get("originalContent") or p.get("content") or "")
                title = _clean(p.get("title") or "") or body[:140]
                if not title:
                    continue
                user = (p.get("user") or {}).get("name", "")
                date = p.get("date") or ""
                try:
                    pub = datetime.fromisoformat(date.replace("Z", "+00:00"))
                    pub = (pub if pub.tzinfo else pub.replace(tzinfo=VN_TZ)).astimezone(VN_TZ).isoformat()
                except Exception:
                    pub = datetime.now(VN_TZ).isoformat()
                tagged = [s.get("symbol") for s in (p.get("taggedSymbols") or []) if s.get("symbol")]
                out.append(Article(
                    title=title, summary=body[:400], published=pub,
                    link=p.get("link") or f"https://fireant.vn/ma-chung-khoan/{sym}",
                    source=f"FireAnt · {user}" if typ == 0 and user else "FireAnt",
                    kind="rumor" if typ == 0 else "press", rumor=typ == 0,
                    tickers=sorted(set(tagged) | {sym})))
    return out


def collect(symbols: list[str] | None = None, fireant_token: str | None = None,
            days: int = 7, include_forums: bool = True,
            extra_tickers: dict[str, list[str]] | None = None) -> tuple[list[Article], dict[str, str]]:
    """Fetch every source in parallel. Returns (relevant articles newest first, per-source status)."""
    symbols = [s.upper() for s in (symbols or [])]
    jobs: dict[str, tuple] = {}
    for name, url in PRESS_FEEDS.items():
        jobs[name] = (_parse_feed, url, name, "press")
    if include_forums:
        for name, url in FORUM_FEEDS.items():
            jobs[name] = (_parse_feed, url, name, "rumor")
    for q in GNEWS_SECTOR_QUERIES:
        jobs[f"Google News: {q}"] = (_parse_feed, _gnews_url(q, days), "Google News", "gnews")
    names = {**TICKERS, **(extra_tickers or {})}
    for chunk in [symbols[i:i + 4] for i in range(0, len(symbols), 4)]:
        terms = []
        for s in chunk:
            terms.append(f'"{s}"')
            terms += [f'"{n}"' for n in names.get(s, [])[:1]]
        jobs[f"Google News: {', '.join(chunk)}"] = (_parse_feed, _gnews_url(" OR ".join(terms), days),
                                                     "Google News", "gnews")

    status: dict[str, str] = {}
    raw: list[Article] = []
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fn, *args): name for name, (fn, *args) in jobs.items()}
        if fireant_token and symbols:
            futs[ex.submit(fetch_fireant, symbols, fireant_token)] = "FireAnt"
        for f in cf.as_completed(futs):
            name = futs[f]
            try:
                items = f.result()
                raw += items
                status[name] = f"ok ({len(items)})"
            except Exception as e:
                status[name] = f"error: {type(e).__name__}"
    if not fireant_token:
        status["FireAnt"] = "skipped (no token)"

    cutoff = datetime.now(VN_TZ) - timedelta(days=days)
    seen: dict[str, Article] = {}
    for a in raw:
        classify(a, extra_tickers)
        if not is_relevant(a) or datetime.fromisoformat(a.published) < cutoff:
            continue
        old = seen.get(a.key)
        if old is None or (old.kind == "gnews" and a.kind != "gnews"):   # prefer direct press link
            seen[a.key] = a
    arts = sorted(seen.values(), key=lambda a: a.published, reverse=True)
    return arts, status


# --------------------------------------------------------------------------
# Archive (used by the GitHub Action so history survives app restarts)
# --------------------------------------------------------------------------
def load_archive(path: str | Path) -> list[Article]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        return [Article(**d) for d in json.loads(p.read_text(encoding="utf-8"))]
    except Exception:
        return []


def merge(*lists: list[Article], keep_days: int = 60) -> list[Article]:
    cutoff = datetime.now(VN_TZ) - timedelta(days=keep_days)
    seen: dict[str, Article] = {}
    for lst in lists:
        for a in lst:
            if datetime.fromisoformat(a.published) >= cutoff and a.key not in seen:
                seen[a.key] = a
    return sorted(seen.values(), key=lambda a: a.published, reverse=True)


def save_archive(path: str | Path, arts: list[Article]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(a) for a in arts], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    t0 = time.time()
    arts, st = collect(["GMD", "HAH", "VSC", "PHP", "SCS"], os.getenv("FIREANT_TOKEN"))
    for k, v in sorted(st.items()):
        print(f"{k:45s} {v}")
    print(f"\n{len(arts)} relevant articles in {time.time() - t0:.1f}s\n")
    for a in arts[:25]:
        print(a.published[:16], f"[{a.kind}]", ",".join(a.sectors), ",".join(a.tickers), "|", a.title[:90], "-", a.source)
