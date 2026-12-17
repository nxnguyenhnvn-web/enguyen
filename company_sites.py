"""
company_sites.py - news the companies publish on their OWN websites (news pages, IR pages, RSS).

Each company gets a list of sources: an RSS feed ("feed:" prefix) or a news/IR listing page.
For listing pages we pick the article links, then open each new article once to read its
title, publish date and lead paragraph (used as the 1-2 sentence summary).
Items whose date cannot be read are skipped, so old posts never show up as "today".

Add or fix a company by editing SITES below. No Streamlit dependency.
"""
from __future__ import annotations

import html
import re
import warnings
from datetime import datetime
from urllib.parse import urljoin, urlparse

import feedparser
import requests

from news_feed import VN_TZ, _parse_date

warnings.filterwarnings("ignore", message="Unverified HTTPS request")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120 Safari/537.36"}
TIMEOUT = 15

SITES: dict[str, list[str]] = {
    "CDN": ["feed:https://danangport.com/feed/"],
    "GMD": ["feed:https://www.gemadept.com.vn/feed/"],
    "SGP": ["feed:https://saigonport.vn/feed/"],
    "STG": ["feed:https://sotrans.com.vn/feed/"],
    "VIP": ["feed:https://vipco.com.vn/feed/"],
    "VSC": ["feed:https://viconship.com/feed"],
    "HAH": ["https://haiants.vn/tin-tuc-tong-hop-l126.html", "https://haiants.vn/quan-he-co-dong.html"],
    "DVP": ["https://dinhvuport.com.vn/vn/blog", "https://dinhvuport.com.vn/vn/quan-he-co-dong/cong-bo-thong-tin"],
    "DXP": ["https://doanxaport.com.vn/quan-he-co-dong"],
    "CCR": ["https://camranhport.vn/vn/tin-hoat-dong.html", "https://camranhport.vn/vn/thong-bao.html"],
    "SCS": ["https://scsc.vn/info_news.aspx?IDCAT=6"],
    "VOS": ["https://vosco.vn/vi/a/tin-tuc-108", "https://vosco.vn/vi/a/tin-tuc-co-dong-129"],
    "MVN": ["https://vimc.co/chuyen-muc/tin-tuc-su-kien/", "https://vimc.co/chuyen-muc/quan-he-co-dong/tin-tuc-cho-nha-dau-tu/"],
    "PSP": ["https://ptscdinhvu.com.vn/TinTuc_List_2024.aspx"],
    "TCL": ["https://tancanglogistics.com/tin-tuc/pages/tin-hoat-dong-kinh-doanh.aspx",
            "https://tancanglogistics.com/tin-tuc/pages/thong-bao.aspx"],
    "GSP": ["https://gsp.com.vn/tin-tuc/tin-hoat-dong-gas-shipping", "https://gsp.com.vn/tin-tuc/thong-bao"],
    "PVT": ["https://www.pvtrans.com/blog/11", "https://www.pvtrans.com/ir/ir-news"],
}
# Pages that look like articles but are menus, company-info pages or price lists.
JUNK_RX = re.compile(r"^(Lưu trữ|Tin hoạt động|Tin tức|Thông báo \(|Chi nhánh|Niêm yết giá|Giới thiệu|Liên hệ|"
                     r"Tuyển dụng|Sơ đồ|Lịch sử|Tầm nhìn|Điều lệ|Quy chế|Thông điệp|Sứ mệnh|Những mốc)|MANPOWER SUPPLY", re.I)
SITE_NAME = {s: urlparse(u.removeprefix("feed:")).netloc.removeprefix("www.") for s, us in SITES.items() for u in us[:1]}


def _get(url: str) -> requests.Response:
    r = requests.get(url, headers=UA, timeout=TIMEOUT, verify=False)   # several VN corporate sites have broken certs
    r.raise_for_status()
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding or "utf-8"
    return r


def _text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _meta(page: str, *names: str) -> str:
    for n in names:
        m = (re.search(rf'<meta[^>]+(?:property|name|itemprop)=["\']{n}["\'][^>]*content=["\']([^"\']*)', page, re.I)
             or re.search(rf'<meta[^>]+content=["\']([^"\']*)["\'][^>]*(?:property|name|itemprop)=["\']{n}["\']', page, re.I))
        if m and m.group(1).strip():
            return html.unescape(m.group(1).strip())
    return ""


DATE_RX = [
    (re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})"), lambda m: (int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]))),
    (re.compile(r"(\d{1,2})[/.-](\d{1,2})[/.-](20\d{2})(?:\D{1,12}(\d{1,2})[:h](\d{2}))?"),
     lambda m: (int(m[3]), int(m[2]), int(m[1]), int(m[4] or 0), int(m[5] or 0))),
    (re.compile(r"(\d{1,2})[:h](\d{2})\D{1,6}(\d{1,2})[/.-](\d{1,2})[/.-](20\d{2})"),
     lambda m: (int(m[5]), int(m[4]), int(m[3]), int(m[1]), int(m[2]))),
]


def find_date(page: str) -> datetime | None:
    raw = _meta(page, "article:published_time", "og:published_time", "datePublished", "pubdate", "date")
    if raw:
        try:
            d = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return (d if d.tzinfo else d.replace(tzinfo=VN_TZ)).astimezone(VN_TZ)
        except ValueError:
            pass
    m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', page) or re.search(r'<time[^>]+datetime="([^"]+)"', page)
    if m:
        try:
            d = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
            return (d if d.tzinfo else d.replace(tzinfo=VN_TZ)).astimezone(VN_TZ)
        except ValueError:
            pass
    # first date in the main text (after the <h1> if there is one)
    i = max(page.find("<h1"), 0)
    body = _text(page[i:i + 20000])[:3000]
    now = datetime.now(VN_TZ)
    for rx, parts in DATE_RX:
        for m in rx.finditer(body):
            try:
                y, mo, d, h, mi = parts(m)
                dt = datetime(y, mo, d, min(h, 23), min(mi, 59), tzinfo=VN_TZ)
            except ValueError:
                continue
            if 2015 <= y and dt <= now:
                return dt
    return None


def _lead(page: str) -> str:
    desc = _meta(page, "og:description", "description")
    if len(desc) >= 60:
        return desc
    i = max(page.find("<h1"), 0)
    for p in re.findall(r"<p[^>]*>(.*?)</p>", page[i:], re.S)[:15]:
        t = _text(p)
        if len(t) >= 80:
            return t
    return desc


def _title(page: str) -> str:
    t = _meta(page, "og:title")
    if not t:
        m = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S) or re.search(r"<title>(.*?)</title>", page, re.S)
        t = _text(m.group(1)) if m else ""
    return re.split(r"\s+[|–-]\s+(?=[^|–-]*$)", t)[0].strip() if len(t) > 40 else t


def list_links(url: str, limit: int = 12) -> list[tuple[str, str]]:
    """Article links on a listing page: same site, long anchor text, path deeper than the listing."""
    page = _get(url).text
    host = urlparse(url).netloc
    out: dict[str, str] = {}
    counts: dict[str, int] = {}
    anchors = re.findall(r'<a[^>]+href=["\']([^"\'#]+)["\'][^>]*>(.*?)</a>', page, re.S)
    for h, _ in anchors:
        counts[urljoin(url, h)] = counts.get(urljoin(url, h), 0) + 1
    for h, x in anchors:
        link = urljoin(url, h).split("#")[0]
        text = _text(x)
        p = urlparse(link)
        if p.netloc != host or link.rstrip("/") == url.rstrip("/") or re.search(r"\.(pdf|jpg|png|docx?|xlsx?)$", p.path, re.I):
            continue
        slug = p.path.rstrip("/").rsplit("/", 1)[-1] + ("?" + p.query if p.query else "")
        if len(text) < 25 or len(slug) < 12 or counts.get(link, 0) > 3:
            continue                                     # menus / category links
        if link not in out or len(text) > len(out[link]):
            out[link] = text
        if len(out) >= limit:
            break
    return list(out.items())


def fetch_feed(url: str, limit: int = 12) -> list[dict]:
    feed = feedparser.parse(_get(url).content)
    out = []
    for e in feed.entries[:limit]:
        raw = e.get("published") or e.get("updated") or ""
        d = _parse_date(raw)
        if d is None:
            try:
                d = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                d = d if d.tzinfo else d.replace(tzinfo=VN_TZ)
            except ValueError:
                d = None
        if d is None:
            continue
        lead = _text(e.get("summary", ""))
        lead = re.sub(r"\s*(The post|Bài viết) .*? (appeared first on|xuất hiện đầu tiên trên) .*$", "", lead)
        out.append({"title": _text(e.get("title", "")), "link": e.get("link", ""),
                     "published": min(d.astimezone(VN_TZ), datetime.now(VN_TZ)).isoformat(), "lead": lead[:600]})
    return out


def fetch_article(link: str, fallback_title: str = "") -> dict | None:
    page = _get(link).text
    d = find_date(page)
    if d is None:
        return None
    title = _title(page)
    if len(title) < 15:
        title = fallback_title
    return {"title": title or fallback_title, "link": link, "published": d.isoformat(), "lead": _lead(page)[:600]}


def collect_symbol(sym: str, known_links: set[str], limit: int = 12) -> tuple[list[dict], str]:
    """New posts from one company's own website (articles already known are skipped)."""
    items, errors = [], []
    for src in SITES.get(sym, []):
        try:
            if src.startswith("feed:"):
                items += [i for i in fetch_feed(src[5:], limit) if i["link"] not in known_links]
            else:
                for link, text in list_links(src, limit):
                    if link in known_links:
                        continue
                    try:
                        a = fetch_article(link, text)
                    except Exception:
                        a = None
                    if a:
                        items.append(a)
        except Exception as e:
            errors.append(f"{urlparse(src.removeprefix('feed:')).netloc}: {type(e).__name__}")
    seen, uniq = set(), []
    has_vi = any(re.search(r"[^\x00-\x7F]", i["title"] or "") for i in items)
    for i in items:
        if has_vi and not re.search(r"[^\x00-\x7F]", i["title"] or ""):
            continue                                     # bilingual sites: keep the Vietnamese copy
        if i["link"] in seen or JUNK_RX.search(i["title"] or "") or len(i["title"] or "") < 15:
            continue
        seen.add(i["link"])
        uniq.append(i)
    return uniq, ("ok" if not errors else "; ".join(errors)) + f" ({len(uniq)} new)"


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for s in sys.argv[1:] or list(SITES):
        got, st = collect_symbol(s, set(), 6)
        print(f"== {s} {st}")
        for g in sorted(got, key=lambda g: g["published"], reverse=True)[:4]:
            print("  ", g["published"][:10], g["title"][:80], "|", g["lead"][:100])
