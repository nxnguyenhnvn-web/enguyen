"""News tab: port & transport sector news + rumours, refreshed automatically.

Used from app.py:   import news_tab as NT ... with tab_news: NT.render(symbols)
"""
from __future__ import annotations

import html
import os
from collections import Counter
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
import company_sites as CS
import filings as FL
import news_feed as NF

ARCHIVE = os.path.join(os.path.dirname(__file__), "data", "news_archive.json")
FILINGS_ARCHIVE = os.path.join(os.path.dirname(__file__), "data", "filings_archive.json")
REFRESH_MIN = 15
UP, DOWN, REF = "#00c076", "#ff3b4e", "#6b7280"
# news_feed keeps Vietnamese sector keys (stored in the archive); show them in English.
SECTOR_EN = {"Hàng không": "Aviation", "Cảng biển": "Ports", "Vận tải biển": "Shipping",
             "Logistics": "Logistics", "Đường bộ & sắt": "Road & rail"}

CSS = """<style>
.nw-item {padding:10px 0; border-bottom:1px solid #1f2430;}
.nw-item a {color:#e8eaed; font-weight:500; text-decoration:none; font-size:.92rem; line-height:1.4;}
.nw-item a:hover {color:#f26f21;}
.nw-meta {color:#6b7280; font-size:.74rem; margin-top:4px;}
.nw-sum {color:#8b919c; font-size:.8rem; margin-top:3px; line-height:1.45;}
.nw-tick {color:#f26f21; font-weight:600; margin-right:6px;}
.nw-rumor {color:#d05cf2; font-weight:600; margin-right:6px;}
.nw-cat {display:inline-block; border:1px solid #2b313b; color:#9aa0ab; font-size:.68rem; padding:0 5px; margin-right:6px; text-transform:uppercase; letter-spacing:.03em;}
.nw-ai {color:#1f6feb; font-weight:600;}
.nw-dot {display:inline-block; width:6px; height:6px; border-radius:50%; margin-right:8px; vertical-align:middle;}
</style>"""


def _token() -> str | None:
    try:
        return st.secrets.get("FIREANT_TOKEN") or os.getenv("FIREANT_TOKEN")
    except Exception:
        return os.getenv("FIREANT_TOKEN")


@st.cache_data(ttl=REFRESH_MIN * 60, show_spinner=False)
def _load(symbols: tuple[str, ...], days: int):
    arts, status = NF.collect(list(symbols), _token(), days=days)
    arts = NF.merge(arts, NF.load_archive(ARCHIVE))       # archive = history kept by the GitHub Action
    return [a.__dict__ for a in arts], status, datetime.now(NF.VN_TZ)


@st.cache_data(ttl=30 * 60, show_spinner=False)
def _load_filings(symbols: tuple[str, ...], days: int = 60):
    known = FL.load_archive(FILINGS_ARCHIVE)          # archive = summaries kept by the GitHub Action
    try:
        items, status = FL.collect(list(symbols), known, days=days)
    except Exception as e:
        items, status = [], {"all": f"error: {type(e).__name__}"}
    have = {f.key for f in items}
    cutoff = datetime.now(NF.VN_TZ) - timedelta(days=days)
    items += [f for k, f in known.items() if k not in have and f.symbol in symbols
              and datetime.fromisoformat(f.published) >= cutoff]
    items.sort(key=lambda f: f.published, reverse=True)
    return [f.__dict__ for f in items], status


def _filing_card(f: dict, now: datetime, show_symbol: bool = True) -> str:
    tick = f"<span class='nw-tick'>{f['symbol']}</span>" if show_symbol else ""
    cat = f"<span class='nw-cat'>{html.escape(f['category'])}</span>" if f["category"] else ""
    when = datetime.fromisoformat(f["published"])
    src = {"filing": "Exchange filing", "article": "CafeF article"}.get(
        f["kind"], f"Company website · {CS.SITE_NAME.get(f['symbol'], '')}")
    meta = " · ".join([src,
                       when.strftime("%d %b %Y") if (now - when).days >= 1 else _ago(f["published"], now)]
                      + (["<span class='nw-ai'>AI summary</span>"] if f.get("summary_by") == "claude" else [])
                      + ([f"<a href='{html.escape(f['pdf'], quote=True)}' target='_blank' "
                          f"style='font-size:.74rem;color:#6b7280'>PDF</a>"] if f.get("pdf") else []))
    summ = f"<div class='nw-sum'>{html.escape(f['summary'])}</div>" if f.get("summary") else ""
    return (f"<div class='nw-item'>{tick}{cat}"
            f"<a href='{html.escape(f['link'], quote=True)}' target='_blank'>{html.escape(f['title'])}</a>"
            f"{summ}<div class='nw-meta'>{meta}</div></div>")


def render_filings(items: list[dict], now: datetime, limit: int = 60, show_symbol: bool = True, key: str = "fl"):
    cats = sorted({f["category"] for f in items if f["category"]})
    c = st.columns([3, 2])
    pick = c[0].multiselect("Type", cats, placeholder="All types", key=f"{key}_cat")
    kinds = {"All sources": None, "Exchange filings": "filing", "Company websites": "website", "Press": "article"}
    kind = kinds[c[1].selectbox("Source", list(kinds), key=f"{key}_src")]
    rows = [f for f in items if (not pick or f["category"] in pick) and (not kind or f["kind"] == kind)]
    if not rows:
        st.caption("No company announcements match these filters.")
        return
    st.markdown("".join(_filing_card(f, now, show_symbol) for f in rows[:limit]), unsafe_allow_html=True)
    if len(rows) > limit:
        st.caption(f"Showing {limit} of {len(rows)}.")


def render_stock(sym: str, limit: int = 10):
    """Latest announcements of one company, for the Stock detail page."""
    st.markdown(CSS, unsafe_allow_html=True)
    with st.spinner("Loading company announcements…"):
        items, _ = _load_filings((sym,), 180)
    render_filings(items, datetime.now(NF.VN_TZ), limit, show_symbol=False, key=f"fl_{sym}")

def _ago(iso: str, now: datetime) -> str:
    m = int((now - datetime.fromisoformat(iso)).total_seconds() // 60)
    return "just now" if m < 1 else f"{m} min ago" if m < 60 else f"{m // 60} h ago" if m < 1440 \
        else datetime.fromisoformat(iso).strftime("%d %b, %H:%M")


def _card(a: dict, now: datetime) -> str:
    dot = {1: UP, -1: DOWN}.get(a["sentiment"], REF)
    lead = "".join(f"<span class='nw-tick'>{t}</span>" for t in a["tickers"][:6])
    if a["rumor"]:
        lead = "<span class='nw-rumor'>Unverified</span>" + lead
    parts = [SECTOR_EN.get(s, s) for s in a["sectors"][:2]] + [html.escape(a["source"]), _ago(a["published"], now)]
    meta = lead + " · ".join(parts)
    summ = html.escape(a["summary"][:220]) if a["summary"] and a["summary"][:60] not in a["title"] else ""
    return (f"<div class='nw-item'><span class='nw-dot' style='background:{dot}'></span>"
            f"<a href='{html.escape(a['link'], quote=True)}' target='_blank'>{html.escape(a['title'])}</a>"
            f"{f'<div class=nw-sum>{summ}</div>' if summ else ''}"
            f"<div class='nw-meta'>{meta}</div></div>")


def _list(items: list[dict], now: datetime, limit: int):
    if not items:
        st.caption("No articles match these filters.")
        return
    st.markdown("".join(_card(a, now) for a in items[:limit]), unsafe_allow_html=True)
    if len(items) > limit:
        st.caption(f"Showing {limit} of {len(items)} — narrow the filters to see more.")


def render(symbols: list[str]):
    st.markdown(CSS, unsafe_allow_html=True)

    # Fragment: filters and auto-refresh rerun only this tab, not the stock scoring above.
    @st.fragment(run_every=f"{REFRESH_MIN}m")
    def _body():
        sectors = st.pills("Sector", list(NF.SECTORS), selection_mode="multi", default=list(NF.SECTORS),
                           format_func=lambda s: SECTOR_EN.get(s, s), key="nw_sec") or list(NF.SECTORS)
        c = st.columns([3, 1, 1])
        query = c[0].text_input("Search", "", placeholder="Headline or ticker", key="nw_q")
        days = c[1].selectbox("Period", [1, 3, 7, 14, 30], index=2,
                              format_func=lambda d: "Last 24 h" if d == 1 else f"Last {d} days", key="nw_days")
        c[2].markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        only_group = c[2].toggle("This group only", False, key="nw_grp")
        with st.spinner("Fetching news…"):
            raw, status, fetched = _load(tuple(sorted(symbols)), 30)
        now = datetime.now(NF.VN_TZ)
        cutoff = now - timedelta(days=days)
        q = query.strip().lower()
        items = [a for a in raw if datetime.fromisoformat(a["published"]) >= cutoff
                 and (not a["sectors"] or set(a["sectors"]) & set(sectors))
                 and (not only_group or set(a["tickers"]) & set(symbols))
                 and (not q or q in a["title"].lower() or q.upper() in a["tickers"])]

        news = [a for a in items if not a["rumor"]]
        rumors = [a for a in items if a["rumor"]]
        last24 = [a for a in items if datetime.fromisoformat(a["published"]) >= now - timedelta(days=1)]
        mentions = Counter(t for a in items for t in a["tickers"])
        pos, neg = sum(a["sentiment"] > 0 for a in items), sum(a["sentiment"] < 0 for a in items)
        m = st.columns(4)
        m[0].metric("Last 24 h", len(last24))
        m[1].metric("Articles", len(news))
        m[2].metric("Rumours", len(rumors))
        m[3].metric("Positive / negative", f"{pos} / {neg}")
        fa = status.get("FireAnt", "")
        st.caption(f"Updated {fetched:%H:%M, %d %b} (Vietnam time) · refreshes every {REFRESH_MIN} min"
                   + ("" if fa.startswith("ok") else " · FireAnt off (no token)"))

        left, right = st.columns([3, 2], gap="large")
        with left:
            every = tuple(sorted(set(A.UNIVERSE) | {s for g in A.GROUPS.values() for s in g} | set(symbols)))
            fil, _fs = _load_filings(every, 60)
            fil = [f for f in fil if datetime.fromisoformat(f["published"]) >= cutoff
                   and (not only_group or f["symbol"] in symbols)
                   and (not q or q in f["title"].lower() or q.upper() == f["symbol"])]
            t1, t3, t2 = st.tabs([f"News  {len(news)}", f"Company filings  {len(fil)}", f"Rumours  {len(rumors)}"])
            with t1:
                _list(news, now, 60)
            with t2:
                st.caption("Forum and FireAnt posts, and articles using rumour wording. Unverified — for reference only.")
                _list(rumors, now, 60)
            with t3:
                st.caption("Official HOSE / HNX filings (via CafeF), news the companies post on their own websites, "
                           "and press articles about them, each with a 1–2 sentence summary.")
                render_filings(fil, now, 60)
        with right:
            st.markdown("##### Most mentioned")
            top = mentions.most_common(12)
            if top:
                sent = {t: sum(a["sentiment"] for a in items if t in a["tickers"]) for t, _ in top}
                fig = go.Figure(go.Bar(
                    x=[n for _, n in top][::-1], y=[t for t, _ in top][::-1], orientation="h",
                    marker_color=[UP if sent[t] > 0 else DOWN if sent[t] < 0 else REF for t, _ in top][::-1],
                    text=[str(n) for _, n in top][::-1], textposition="outside", cliponaxis=False))
                fig.update_layout(height=26 * len(top) + 40, margin=dict(t=0, b=0, l=0, r=30),
                                  xaxis=dict(visible=False), yaxis=dict(tickfont=dict(color="#9aa0ab")),
                                  plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", bargap=.35)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                st.caption("Bar colour = tone of the coverage (keyword-based, rough).")
            st.markdown("##### By sector")
            by_sector = Counter(SECTOR_EN.get(s, s) for a in items for s in a["sectors"])
            if by_sector:
                st.dataframe(pd.DataFrame(by_sector.most_common(), columns=["Sector", "Articles"]),
                             hide_index=True, use_container_width=True)
            with st.expander("Sources"):
                st.dataframe(pd.DataFrame(sorted(status.items()), columns=["Source", "Status"]),
                             hide_index=True, use_container_width=True)
                if st.button("Refresh now"):
                    _load.clear()
                    st.rerun(scope="fragment")

    _body()
