"""
filings.py - company announcements (công bố thông tin) for each ticker, with a 1-2 sentence summary.

Source: CafeF's per-ticker "Tin tức - sự kiện" list, which carries the official HOSE/HNX/UPCoM
filings (board resolutions, AGM papers, financial statements, dividends, insider trades...)
plus CafeF articles about the company.

Summaries
  * rule-based (always): what was announced + what it usually means for shareholders
  * Claude (optional): when ANTHROPIC_API_KEY is set, the GitHub Action reads the attached
    PDF and writes a better 1-2 sentence summary; it is stored in data/filings_archive.json
    so each filing is summarised only once.

No Streamlit dependency: the app and update_news.py both use it.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import requests

import company_sites as CS
from news_feed import TICKERS, VN_TZ

UA = {"User-Agent": "Mozilla/5.0 (news-reader; VN transport dashboard)"}
BASE = "https://cafef.vn"
LIST_URL = (BASE + "/du-lieu/Ajax/Events_RelatedNews_New.aspx?symbol={sym}&floorID=0&configID=0"
            "&PageIndex=1&PageSize={n}&Type=2")
TIMEOUT = 12
AI_MODEL = "claude-opus-5-5"


@dataclass
class Filing:
    symbol: str
    title: str
    link: str
    published: str          # ISO date-time, Vietnam time
    kind: str               # filing | article
    category: str = ""      # e.g. Board resolution, Dividend, Insider trade...
    body: str = ""          # first lines of the announcement / article lead
    pdf: str = ""
    summary: str = ""
    summary_by: str = ""    # rule | claude

    @property
    def key(self) -> str:
        return self.link


# --------------------------------------------------------------------------
# Categories: (name, title regex, what it usually means)
# --------------------------------------------------------------------------
CATEGORIES = [
    ("Penalty", r"xử phạt|vi phạm hành chính|truy thu",
     "Bị cơ quan nhà nước xử phạt; thường số tiền nhỏ nhưng nên xem nguyên nhân và có lặp lại không."),
    ("Admin / legal", r"hợp đồng (kiểm toán|soát xét)|lựa chọn.*kiểm toán|đơn vị kiểm toán|báo cáo quản trị|quản trị công ty|tiến độ sử dụng vốn|"
     r"đăng ký (doanh nghiệp|kinh doanh)|giấy chứng nhận|báo cáo thường niên|báo cáo phát triển bền vững",
     "Thủ tục định kỳ hoặc hành chính, thường ít ảnh hưởng đến giá."),
    ("Financial results", r"báo cáo tài chính|BCTC|kết quả kinh doanh|KQKD|giải trình.*lợi nhuận|chênh lệch.*lợi nhuận",
     "Kết quả kinh doanh định kỳ: nên so với cùng kỳ năm trước và kế hoạch năm."),
    ("Dividend", r"cổ tức|chi trả|trả cổ tức|tạm ứng",
     "Liên quan trực tiếp quyền lợi cổ đông; chú ý ngày đăng ký cuối cùng và tỷ lệ chi trả."),
    ("Management change", r"bổ nhiệm|miễn nhiệm|từ nhiệm|nhân sự|bầu bổ sung|đơn từ chức",
     "Thay đổi nhân sự quản lý; đáng chú ý nếu là vị trí chủ chốt."),
    ("Insider / major holder trade", r"đã mua|đã bán|đăng ký mua|đăng ký bán|giao dịch cổ phiếu|CĐL|NNB|người nội bộ|cổ đông lớn|"
     r"không còn là cổ đông lớn|trở thành cổ đông lớn",
     "Giao dịch của cổ đông lớn hoặc người nội bộ cho thấy quan điểm của họ về giá cổ phiếu."),
    ("Shareholder meeting", r"ĐHĐCĐ|đại hội đồng cổ đông|lấy ý kiến cổ đông|họp đại hội|tài liệu họp",
     "Sự kiện cổ đông: tài liệu họp thường nêu kế hoạch lợi nhuận, cổ tức và các tờ trình quan trọng."),
    ("Debt / financing", r"khoản vay|vay vốn|hợp vốn|trái phiếu|bảo lãnh|tín dụng|hạn mức",
     "Tăng nghĩa vụ nợ: theo dõi tỷ lệ nợ/vốn chủ và mục đích sử dụng vốn."),
    ("Investment / expansion", r"đầu tư|đóng mới|mua tàu|mở rộng|dự án|góp vốn|thành lập công ty|khởi công|bến",
     "Kế hoạch mở rộng năng lực: cần vốn lớn, tác động đến lợi nhuận thường sau 1–2 năm."),
    ("New shares / listing", r"niêm yết bổ sung|phát hành|tăng vốn điều lệ|cổ phiếu thưởng|ESOP|chào bán|lưu ký bổ sung|"
     r"đăng ký giao dịch|chấp thuận niêm yết",
     "Số cổ phiếu lưu hành tăng, có thể pha loãng EPS; xem giá phát hành và mục đích."),
    ("Related-party deal", r"bên liên quan|người có liên quan|giao dịch với",
     "Giao dịch với bên liên quan: nên xem điều khoản để đánh giá lợi ích của cổ đông thiểu số."),
    ("Board resolution", r"nghị quyết|quyết định HĐQT|HĐQT",
     "Quyết định của HĐQT; xem file đính kèm để biết chi tiết."),
    ("Exchange notice", r"giải trình|cảnh báo|kiểm soát|tạm ngừng|hủy niêm yết|biến động giá",
     "Thông báo theo yêu cầu của sở giao dịch; có thể ảnh hưởng thanh khoản hoặc tâm lý."),
    ("Admin / legal", r"giấy chứng nhận|đăng ký doanh nghiệp|điều lệ|quy chế|kiểm toán|thay đổi địa chỉ|con dấu",
     "Thủ tục hành chính, thường ít ảnh hưởng đến giá."),
]
_CAT_RX = [(n, re.compile(rx, re.I), why) for n, rx, why in CATEGORIES]
ABBR = {r"\bCĐL\b": "cổ đông lớn", r"\bNNB\b": "người nội bộ", r"\bNLQ\b": "người có liên quan",
        r"\bcp\b": "cổ phiếu", r"\bBCTC\b": "báo cáo tài chính", r"\bCTCP\b": "Công ty Cổ phần",
        r"\bKQKD\b": "kết quả kinh doanh"}
BUY_RX = re.compile(r"đã mua|đăng ký mua|mua vào|nâng sở hữu|trở thành cổ đông lớn", re.I)
SELL_RX = re.compile(r"đã bán|đăng ký bán|bán ra|giảm sở hữu|không còn là cổ đông lớn", re.I)


def categorize(title: str) -> tuple[str, str]:
    for name, rx, why in _CAT_RX:
        if rx.search(title):
            return name, why
    return "Announcement", "Công bố thông tin bắt buộc theo quy định."


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------
def _get(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment or ""))).strip()


def list_filings(sym: str, n: int = 15) -> list[Filing]:
    page = _get(LIST_URL.format(sym=sym, n=n))
    out = []
    for date, href, title in re.findall(
            r'<span class="timeTitle">([^<]+)</span>.*?href="([^"]+)"\s+title="([^"]*)"', page, re.S):
        try:
            pub = datetime.strptime(date.strip(), "%d/%m/%Y %H:%M").replace(tzinfo=VN_TZ)
        except ValueError:
            continue
        link = BASE + href.split("?")[0] if href.startswith("/") else href.split("?")[0]
        title = _text(title)
        kind = "filing" if "/du-lieu/" in link else "article"
        cat = categorize(title)[0] if kind == "filing" else "Press"
        out.append(Filing(symbol=sym, title=title, link=link, published=pub.isoformat(), kind=kind, category=cat))
    return out


def fetch_detail(f: Filing) -> Filing:
    """Fill body (announcement lead or article description) and the PDF link."""
    page = _get(f.link)
    if f.kind == "filing":
        i = page.find('id="newscontent"')
        seg = page[i:i + 6000] if i >= 0 else ""
        seg = re.split(r"Các tập tin đính kèm|C&aacute;c tập tin|id='originSource'", seg)[0]
        f.body = _text(seg.split(">", 1)[-1])[:600]
        m = re.search(r'href="(https?://[^"]+\.pdf[^"]*)"', page, re.I)
        f.pdf = m.group(1) if m else ""
    else:
        m = re.search(r'<meta name="description" content="([^"]*)"', page)
        f.body = _text(m.group(1)) if m else ""
    return f


# --------------------------------------------------------------------------
# Rule-based summary (Vietnamese, 1-2 sentences)
# --------------------------------------------------------------------------
def _expand(s: str) -> str:
    for rx, full in ABBR.items():
        s = re.sub(rx, full, s)
    return s


def _sentences(s: str, k: int = 2, limit: int = 320) -> str:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9])", s.strip())
    out = " ".join(parts[:k]).strip()
    return out if len(out) <= limit else out[:limit].rsplit(" ", 1)[0] + "…"


def rule_summary(f: Filing) -> str:
    if f.kind in ("article", "website"):
        body = re.sub(r"\s*\[(…|\.\.\.)\]\s*$", "…", (f.body or "").strip())
        same = body.strip(" .").lower() == f.title.strip(" .").lower()
        useless = (re.match(r"(Bấm|Click|Nhấn) vào đây", body, re.I)
                   or (f.kind == "website" and not re.search(r"[^\x00-\x7F]", body)))   # bare file names
        if not body or same or useless:
            return _expand(f.title.rstrip(" .")) + "." if f.kind == "website" and useless else ""
        return _sentences(body)
    rest = re.sub(rf"^{f.symbol}\s*:\s*", "", f.title).strip(" .")
    rest = _expand(rest)
    m = re.match(r"((?:Tổng )?Công ty[^:]*?|Ngân hàng[^:]*?|Sở Giao dịch[^:]*?)\s+"
                 r"(thông báo|công bố|báo cáo|giải trình)", f.body or "")
    date = re.search(r"ngày (\d{1,2}/\d{1,2}/\d{4})", f.body or "")
    if m:
        who = m.group(1).strip()
    else:
        names = [n for n in TICKERS.get(f.symbol, []) if not re.search(r"[\\()?<\[]", n)]
        who = f"{names[0]} ({f.symbol})" if names else f.symbol
    verb = m.group(2) if m else "công bố"
    ex = re.match(r"(HNX|HOSE|HSX|VSDC|VSD|UBCKNN)\s*:\s*", rest)     # notice issued by the exchange itself
    if ex:
        who, verb, rest = {"HSX": "HOSE"}.get(ex.group(1), ex.group(1)), "thông báo", rest[ex.end():]
    w0 = rest.split(" ", 1)[0] if rest else ""
    first = rest if sum(c.isupper() for c in w0) > 1 or not rest else rest[0].lower() + rest[1:]
    if first.lower().startswith(verb):                                  # "giải trình giải trình ..."
        first = first[len(verb):].lstrip()
    s1 = f"{who} {verb} {first}" + (f" (ngày {date.group(1)})" if date and date.group(1) not in rest else "") + "."
    cat, s2 = categorize(f.title)
    if cat == "Insider / major holder trade":
        if BUY_RX.search(f.title):
            s2 = "Người nội bộ hoặc cổ đông lớn mua vào thường được xem là tín hiệu tích cực về giá trị cổ phiếu."
        elif SELL_RX.search(f.title):
            s2 = "Bán ra của người nội bộ hoặc cổ đông lớn có thể tạo áp lực cung ngắn hạn lên cổ phiếu."
    return f"{s1} {s2}"


# --------------------------------------------------------------------------
# Claude summary (optional; used by the GitHub Action)
# --------------------------------------------------------------------------
PROMPT = (
    "Bạn là chuyên viên phân tích cổ phiếu Việt Nam. Dưới đây là một công bố thông tin của doanh nghiệp "
    "mã {sym} ({cat}).\nTiêu đề: {title}\nNội dung trang: {body}\n\n"
    "Viết tóm tắt bằng tiếng Việt, tối đa 2 câu, tổng dưới 60 từ: câu 1 nêu doanh nghiệp công bố gì kèm con số "
    "quan trọng nhất (số tiền, số cổ phiếu, tỷ lệ, ngày); câu 2 nêu ý nghĩa với cổ đông. Không suy đoán ngoài "
    "tài liệu, không dùng markdown. Chỉ trả về đoạn tóm tắt."
)


def ai_summary(f: Filing, client=None) -> str | None:
    """1-2 sentence Claude summary that reads the attached PDF. None if unavailable or declined."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = client or anthropic.Anthropic()
    content = []
    if f.pdf:
        content.append({"type": "document", "source": {"type": "url", "url": f.pdf}})
    content.append({"type": "text", "text": PROMPT.format(sym=f.symbol, cat=f.category, title=f.title,
                                                          body=f.body or "(không có)")})
    try:
        resp = client.beta.messages.create(
            model=AI_MODEL, max_tokens=2000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": content}])
    except anthropic.BadRequestError:
        if not f.pdf:                                   # e.g. PDF could not be fetched -> retry text only
            return None
        f2 = Filing(**{**asdict(f), "pdf": ""})
        return ai_summary(f2, client)
    except anthropic.APIError:
        return None
    except Exception as e:                              # never let a summary break the hourly update
        print(f"claude summary skipped for {f.link}: {type(e).__name__}: {e}")
        return None
    if resp.stop_reason == "refusal":
        return None
    text = " ".join(b.text for b in resp.content if b.type == "text").strip()
    return _sentences(text, 2, 400) or None


# --------------------------------------------------------------------------
# Collect + archive
# --------------------------------------------------------------------------
def collect(symbols: list[str], known: dict[str, Filing] | None = None, days: int = 60,
            per_symbol: int = 15, workers: int = 12, websites: bool = True) -> tuple[list[Filing], dict[str, str]]:
    """Latest filings for every symbol; details fetched only for items not already known."""
    known = known or {}
    status: dict[str, str] = {}
    items: list[Filing] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(list_filings, s, per_symbol): s for s in symbols}
        for fu in cf.as_completed(futs):
            s = futs[fu]
            try:
                got = fu.result()
                items += got
                status[s] = f"ok ({len(got)})"
            except Exception as e:
                status[s] = f"error: {type(e).__name__}"
    cutoff = datetime.now(VN_TZ) - timedelta(days=days)
    items = [f for f in items if datetime.fromisoformat(f.published) >= cutoff]
    fresh, out = [], []
    for f in items:
        if f.key in known:
            out.append(known[f.key])
        else:
            fresh.append(f)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for f, fu in [(f, ex.submit(fetch_detail, f)) for f in fresh]:
            try:
                fu.result()
            except Exception:
                pass
            f.summary, f.summary_by = rule_summary(f), "rule"
            out.append(f)
    if websites:
        out += collect_websites([s for s in symbols if s in CS.SITES], set(known), cutoff, status, workers)
    return sorted(out, key=lambda f: f.published, reverse=True), status


def collect_websites(symbols: list[str], known_links: set[str], cutoff: datetime,
                     status: dict[str, str], workers: int = 12) -> list[Filing]:
    """New posts from the companies' own websites (see company_sites.SITES)."""
    out: list[Filing] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(CS.collect_symbol, s, known_links): s for s in symbols}
        for fu in cf.as_completed(futs):
            s = futs[fu]
            try:
                got, st = fu.result()
            except Exception as e:
                status[f"{s} website"] = f"error: {type(e).__name__}"
                continue
            status[f"{s} website"] = st
            for g in got:
                if datetime.fromisoformat(g["published"]) < cutoff:
                    continue
                cat = categorize(g["title"])[0]
                f = Filing(symbol=s, title=g["title"], link=g["link"], published=g["published"], kind="website",
                           category="Company news" if cat == "Announcement" else cat, body=g["lead"])
                f.summary, f.summary_by = rule_summary(f), "rule"
                out.append(f)
    return out


def load_archive(path: str | Path) -> dict[str, Filing]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return {d["link"]: Filing(**d) for d in json.loads(p.read_text(encoding="utf-8"))}
    except Exception:
        return {}


def save_archive(path: str | Path, items: list[Filing], keep_days: int = 180) -> None:
    cutoff = datetime.now(VN_TZ) - timedelta(days=keep_days)
    items = [f for f in items if datetime.fromisoformat(f.published) >= cutoff]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(f) for f in items], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    res, st = collect(sys.argv[1:] or ["HAH", "GMD", "VSC"])
    print(st)
    for f in res[:20]:
        print(f.published[:10], f.symbol, f"[{f.category}]", f.title[:80])
        print("   ->", f.summary)
