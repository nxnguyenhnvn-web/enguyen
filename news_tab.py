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

import news_feed as NF

ARCHIVE = os.path.join(os.path.dirname(__file__), "data", "news_archive.json")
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
            t1, t2 = st.tabs([f"News  {len(news)}", f"Rumours  {len(rumors)}"])
            with t1:
                _list(news, now, 60)
            with t2:
                st.caption("Forum and FireAnt posts, and articles using rumour wording. Unverified — for reference only.")
                _list(rumors, now, 60)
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
