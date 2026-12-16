"""📰 News tab: port & transport sector news + rumours, refreshed automatically.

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
UP, DOWN, REF, RUMOR = "#00c076", "#ff3b4e", "#f0b90b", "#d05cf2"
KIND_LABEL = {"press": "Báo chí", "gnews": "Google News", "rumor": "Tin đồn / cộng đồng"}

CSS = """<style>
.nw-card {background:#1b1f2a; border:1px solid #262b38; border-radius:6px; padding:8px 12px; margin-bottom:6px;}
.nw-card.rumor {border-left:3px solid #d05cf2;}
.nw-card a {color:#e8eaed; font-weight:600; text-decoration:none; font-size:.92rem;}
.nw-card a:hover {color:#f26f21;}
.nw-meta {color:#787b86; font-size:.75rem; margin-top:3px;}
.nw-sum {color:#9aa0ab; font-size:.8rem; margin-top:3px;}
.nw-tag {display:inline-block; background:#262b38; color:#9aa0ab; border-radius:4px; padding:0 6px; margin-right:4px; font-size:.72rem;}
.nw-tick {display:inline-block; background:#f26f21; color:#11141c; border-radius:4px; padding:0 6px; margin-right:4px; font-size:.72rem; font-weight:700;}
.nw-rumor {display:inline-block; background:#d05cf2; color:white; border-radius:4px; padding:0 6px; margin-right:4px; font-size:.72rem; font-weight:700;}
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
    return "vừa xong" if m < 1 else f"{m} phút trước" if m < 60 else f"{m // 60} giờ trước" if m < 1440 \
        else datetime.fromisoformat(iso).strftime("%d/%m %H:%M")


def _card(a: dict, now: datetime) -> str:
    dot = {1: UP, -1: DOWN}.get(a["sentiment"], REF)
    tags = "".join(f"<span class='nw-tick'>{t}</span>" for t in a["tickers"][:6])
    tags += "".join(f"<span class='nw-tag'>{s}</span>" for s in a["sectors"])
    if a["rumor"]:
        tags = "<span class='nw-rumor'>TIN ĐỒN · chưa xác thực</span>" + tags
    summ = html.escape(a["summary"][:220]) if a["summary"] and a["summary"][:60] not in a["title"] else ""
    return (f"<div class='nw-card{' rumor' if a['rumor'] else ''}'>"
            f"<span style='color:{dot}'>●</span> <a href='{html.escape(a['link'], quote=True)}' target='_blank'>"
            f"{html.escape(a['title'])}</a>"
            f"{f'<div class=nw-sum>{summ}</div>' if summ else ''}"
            f"<div class='nw-meta'>{tags} {html.escape(a['source'])} · {_ago(a['published'], now)}</div></div>")


def _list(items: list[dict], now: datetime, limit: int):
    if not items:
        st.info("Không có tin phù hợp với bộ lọc.")
        return
    st.markdown("".join(_card(a, now) for a in items[:limit]), unsafe_allow_html=True)
    if len(items) > limit:
        st.caption(f"Hiển thị {limit}/{len(items)} tin — thu hẹp bộ lọc để xem thêm.")


def render(symbols: list[str]):
    st.markdown(CSS, unsafe_allow_html=True)

    # Fragment: filters and auto-refresh rerun only this tab, not the stock scoring above.
    @st.fragment(run_every=f"{REFRESH_MIN}m")
    def _body():
        sectors = st.pills("Ngành", list(NF.SECTORS), selection_mode="multi",
                           default=list(NF.SECTORS), key="nw_sec") or list(NF.SECTORS)
        c = st.columns([3, 1, 1])
        query = c[0].text_input("Tìm kiếm (tiêu đề / mã)", "", key="nw_q")
        days = c[1].selectbox("Khoảng thời gian", [1, 3, 7, 14, 30], index=2,
                              format_func=lambda d: f"{d} ngày", key="nw_days")
        only_group = c[2].toggle("Chỉ mã trong nhóm", False, key="nw_grp")
        with st.spinner("Đang cập nhật tin tức…"):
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
        m = st.columns(4)
        m[0].metric("Tin 24h", len(last24))
        m[1].metric(f"Tin {days} ngày", len(news))
        m[2].metric("Tin đồn / cộng đồng", len(rumors))
        pos, neg = sum(a["sentiment"] > 0 for a in items), sum(a["sentiment"] < 0 for a in items)
        m[3].metric("Tích cực / Tiêu cực", f"{pos} / {neg}")
        st.caption(f"Cập nhật lúc {fetched:%H:%M %d/%m} · tự làm mới mỗi {REFRESH_MIN} phút · "
                   f"FireAnt: {status.get('FireAnt', '–')}")

        left, right = st.columns([3, 2])
        with left:
            t1, t2 = st.tabs([f"📰 Tin tức ({len(news)})", f"🗣️ Tin đồn & cộng đồng ({len(rumors)})"])
            with t1:
                _list(news, now, 60)
            with t2:
                st.caption("Bài đăng diễn đàn / FireAnt và tin có từ khoá 'tin đồn', 'rò rỉ', 'nguồn tin'… "
                           "Chưa được kiểm chứng — chỉ để tham khảo.")
                _list(rumors, now, 60)
        with right:
            st.markdown("##### Mã được nhắc nhiều nhất")
            top = mentions.most_common(15)
            if top:
                sent = {t: sum(a["sentiment"] for a in items if t in a["tickers"]) for t, _ in top}
                fig = go.Figure(go.Bar(
                    x=[n for _, n in top][::-1], y=[t for t, _ in top][::-1], orientation="h",
                    marker_color=[UP if sent[t] > 0 else DOWN if sent[t] < 0 else REF for t, _ in top][::-1],
                    text=[("★ " if t in symbols else "") + str(n) for t, n in top][::-1], textposition="outside",
                    cliponaxis=False))
                fig.update_layout(height=30 * len(top) + 60, margin=dict(t=10, b=10, l=10, r=40),
                                  xaxis_title="Số tin", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Màu = cảm xúc tin (từ khoá, ước lượng thô) · ★ = mã trong nhóm đang xem")
            st.markdown("##### Tin theo ngành")
            by_sector = Counter(s for a in items for s in a["sectors"])
            if by_sector:
                st.dataframe(pd.DataFrame(by_sector.most_common(), columns=["Ngành", "Số tin"]),
                             hide_index=True, use_container_width=True)
            with st.expander("Trạng thái nguồn tin"):
                st.dataframe(pd.DataFrame(sorted(status.items()), columns=["Nguồn", "Trạng thái"]),
                             hide_index=True, use_container_width=True)
                if st.button("🔄 Làm mới ngay"):
                    _load.clear()
                    st.rerun(scope="fragment")

    _body()
