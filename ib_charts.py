"""Chart cards in the style of the IBKR Desktop app, for every chart that is not a stock price chart.

A card = title, optional drop-down, legend with a coloured bar and the latest value, plot with the scale on the right and
a coloured tag on each line's last value, and range buttons underneath.

  card(title, views, key, ...)       time series; views = {"drop-down option": {"series": {name: pd.Series}, "fmt": ...}}
  figure_card(title, fig, key, ...)  any other Plotly figure
  butterfly(...)                     two-sided horizontal bars
"""
from __future__ import annotations

import html
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, GREEN, RED, YELLOW, GREY = "#2f8fe0", "#4ccb6b", "#f0454f", "#f2d45c", "#8a919c"
COLORS = [BLUE, GREEN, RED, YELLOW]
CARD, LINE, TEXT, MUTED = "#15171e", "#2a2e38", "#f2f4f7", "#9aa0ab"
FONT = '"Hanken Grotesk", "Proxima Nova", Arial, sans-serif'

CSS = f"""<style>
[class*="st-key-ibc-"] {{background: {CARD}; border: 1px solid {LINE}; border-radius: 6px !important; padding: 12px 14px 10px;
   gap: .35rem; height: 100%;}}
[class*="st-key-ibc-"] [data-testid="stPlotlyChart"] {{border: none;}}
[class*="st-key-ibc-"] [data-baseweb="select"] > div {{background: #23262f; border-color: {LINE}; min-height: 28px; font-size: .8rem;}}
.ibc-t {{color: {TEXT}; font-weight: 700; font-size: 1.08rem; line-height: 30px; white-space: nowrap; overflow: hidden;
   text-overflow: ellipsis;}}
.ibc-l {{display: flex; flex-wrap: wrap; gap: 4px 16px; min-height: 34px;}}
.ibc-l div {{border-left: 3px solid; padding-left: 6px; line-height: 1.25; color: {MUTED}; font-size: .78rem;}}
.ibc-l b {{display: block; color: {TEXT}; font-size: .95rem; font-variant-numeric: tabular-nums;}}
.ibc-d {{color: {TEXT}; font-weight: 600; font-size: .78rem; margin-top: 3px;}}
[class*="st-key-ibc-"] [data-testid="stMarkdownContainer"] {{margin-bottom: 0 !important;}}
[class*="st-key-ibc-"] [data-testid="stHorizontalBlock"] {{min-height: 46px;}}
[class*="st-key-ibr-"] {{align-items: center;}}
[class*="st-key-ibr-"] button {{background: #0d0f14 !important; border: none !important; color: {MUTED} !important;
   border-radius: 4px !important; min-height: 26px; padding: 2px 10px;}}
[class*="st-key-ibr-"] button[kind$="Active"], [class*="st-key-ibr-"] button[aria-checked="true"]
   {{background: #23262f !important; color: {TEXT} !important;}}
[class*="st-key-ibr-"] button p {{font-weight: 700; font-size: .8rem;}}
</style>"""


def css():
    """Call once near the top of the app."""
    st.markdown(CSS, unsafe_allow_html=True)


def pct(v, sign=False):
    return f"{v:+.1%}" if sign else f"{v:.1%}"


def signed(v):
    return f"{v:+.1%}"


def ratio(v):
    return f"{v:.2f}"


def whole(v):
    return f"{v:,.0f}"


def short(v):
    a = abs(v)
    return f"{v / 1e6:.2f}M" if a >= 1e6 else f"{v / 1e3:.0f}k" if a >= 1e4 else f"{v / 1e3:.1f}k" if a >= 1e3 else f"{v:,.0f}"


def legend(items: list[tuple[str, str, str]], date: str = ""):
    """items = (name, colour, value)"""
    st.markdown('<div class="ibc-l">' + "".join(
        f'<div style="border-color:{c}">{html.escape(n)}' + (f"<b>{html.escape(v)}</b>" if v else "") + "</div>"
        for n, c, v in items) + "</div>" + (f'<div class="ibc-d">{html.escape(date)}</div>' if date else ""), unsafe_allow_html=True)


def style(fig: go.Figure, height: int, right: int = 56, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=4, r=right, t=6, b=22), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=MUTED, size=11), showlegend=False,
                      hoverlabel=dict(bgcolor="#23262f", bordercolor=LINE, font=dict(family=FONT, color=TEXT, size=12)), title=None)
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(color=MUTED), automargin=True)
    fig.update_yaxes(gridcolor="#20232c", zeroline=False, tickfont=dict(color=MUTED), automargin=True)
    fig.update_layout(**kw)
    return fig


def _spread(tags: list[list], gap: float):
    """Move the value tags apart so that none covers another; order is kept."""
    tags.sort(key=lambda t: t[0])
    for _ in range(30):
        moved = False
        for a, b in zip(tags, tags[1:]):
            d = gap - (b[0] - a[0])
            if d > gap * .01:
                a[0] -= d / 2
                b[0] += d / 2
                moved = True
        if not moved:
            break
    return tags


def _nice(lo: float, hi: float) -> list[float]:
    """3-5 round scale values inside lo..hi."""
    raw = (hi - lo) / 4
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def _plot(df: pd.DataFrame, colors: dict, fmt, bars: bool, height: int, labels: list[str], ticks: list[str]) -> go.Figure:
    fig = go.Figure()
    for n in df:
        tip = [fmt(v) if pd.notna(v) else "–" for v in df[n]]
        common = dict(x=labels, y=df[n], name=n, customdata=tip, hovertemplate="%{customdata}")
        if bars:
            fig.add_bar(**common, marker=dict(color=colors[n], line_width=0))
        else:
            fig.add_scatter(**common, mode="lines", line=dict(color=colors[n], width=2), connectgaps=False)
    lo, hi = df.min().min(), df.max().max()
    if bars:
        lo, hi = min(lo, 0), max(hi, 0)
    pad = (hi - lo or abs(hi) or 1) * .1
    lo, hi = (lo if bars and lo == 0 else lo - pad), (hi if bars and hi == 0 else hi + pad)
    style(fig, height, hovermode="x unified", bargap=.25, bargroupgap=.05)
    n = len(labels)
    k = min(3, max(n - 1, 1))
    at = sorted({round(i * (n - 1) / k) for i in range(k + 1)})
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, tickmode="array",
                     tickvals=[labels[i] for i in at], ticktext=[ticks[i] for i in at], tickangle=0,
                     showspikes=not bars, spikemode="across", spikesnap="cursor", spikethickness=1, spikecolor="#4a5060", spikedash="solid")
    vals = _nice(lo, hi)
    fig.update_yaxes(side="right", range=[lo, hi], tickvals=vals, ticktext=[fmt(v) for v in vals])
    if lo < 0 < hi:
        fig.add_hline(y=0, line=dict(color="#4a5060", width=1))
    tags = [[df[c].dropna().iloc[-1], colors[c], fmt(df[c].dropna().iloc[-1])] for c in df if df[c].notna().any()]
    for y, c, t in _spread(tags, (hi - lo) * 18 / (height - 30)):
        fig.add_annotation(x=1, xref="paper", xanchor="left", y=y, yref="y", text=f"<b>{t}</b>", showarrow=False, bgcolor=c,
                           borderpad=2, font=dict(color="#111318" if c in (YELLOW, GREEN) else "#fff", size=11, family=FONT))
    return fig


def _months_back(idx: pd.DatetimeIndex, months: int | None):
    return idx >= idx.min() if months is None else idx > idx.max() - pd.DateOffset(months=months)


@st.fragment
def card(title: str, views: dict[str, dict], key: str, *, ranges: dict[str, int | None] | None = None, default: str | None = None,
         height: int = 200, at=None, date=None, tick="%b %y", day="%d %b %Y"):
    """One time-series card. Each view: series {name: pd.Series}, fmt, optional bars=True and colors=[...].
    ranges: button -> months. at: index label whose values the legend shows (default: each line's last). date, tick, day: a
    strftime pattern or a function that turns a date into text."""
    show = lambda f: f if callable(f) else (lambda x: x.strftime(f) if isinstance(x, pd.Timestamp) else str(x))
    with st.container(key=f"ibc-{key}"):
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.markdown(f'<div class="ibc-t">{html.escape(title)}</div>', unsafe_allow_html=True)
        name = next(iter(views))
        if len(views) > 1:
            name = b.selectbox(title, list(views), key=f"ibs-{key}", label_visibility="collapsed")
        v = views[name]
        df = pd.DataFrame({k: pd.to_numeric(s, errors="coerce") for k, s in v["series"].items()})
        df = df.loc[df.notna().any(axis=1)] if at is None else df
        df = df.loc[:, df.notna().any()]
        if len(df) < 2 or df.empty:
            st.caption("No figures.")
            return
        colors = dict(zip(v["series"], v.get("colors", COLORS)))
        fmt, box = v.get("fmt", ratio), st.container()
        if ranges:
            with st.container(key=f"ibr-{key}"):
                r = st.segmented_control("Range", list(ranges), default=default or list(ranges)[-1], key=f"ibg-{key}",
                                         label_visibility="collapsed") or default or list(ranges)[-1]
            df = df[_months_back(df.index, ranges[r])]
        with box:
            row = df.loc[at] if at is not None else df.apply(lambda s: s.dropna().iloc[-1] if s.notna().any() else None)
            legend([(n, colors[n], fmt(row[n]) if pd.notna(row[n]) else "–") for n in df],
                   str(at) if at is not None else show(date or day)(df.index[-1]))
            st.plotly_chart(_plot(df, colors, fmt, v.get("bars", False), height, [show(day)(x) for x in df.index],
                                  [show(tick)(x) for x in df.index]),
                            use_container_width=True, theme=None, key=f"ibp-{key}", config={"displayModeBar": False})


def figure_card(title: str, fig: go.Figure, key: str, *, items: list[tuple[str, str, str]] | None = None, date: str = ""):
    with st.container(key=f"ibc-{key}"):
        st.markdown(f'<div class="ibc-t">{html.escape(title)}</div>', unsafe_allow_html=True)
        if items:
            legend(items, date)
        st.plotly_chart(fig, use_container_width=True, theme=None, key=f"ibp-{key}", config={"displayModeBar": False})


def hbars(names: list[str], values: list[float], fmt=whole, color=BLUE, height: int | None = None) -> go.Figure:
    """Horizontal bars, first item on top; names on the left, values at the bar ends."""
    txt = [fmt(v) for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker=dict(color=color, line_width=0), text=txt, textposition="outside",
                           cliponaxis=False, textfont=dict(color=TEXT), customdata=txt, hovertemplate="%{y}: %{customdata}<extra></extra>"))
    style(fig, height or 22 * len(names) + 30, right=48, bargap=.45)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=TEXT))
    return fig


def butterfly(names: list[str], left: list[float], right: list[float], ln: str, rn: str, fmt=short, height: int = 260) -> go.Figure:
    """left | right, names on the right-hand side, first item on top."""
    fig = go.Figure()
    for vals, n, c, sign in ((left, ln, GREEN, -1), (right, rn, BLUE, 1)):
        fig.add_bar(y=names, x=[sign * v for v in vals], orientation="h", name=n, marker=dict(color=c, line_width=0),
                    customdata=[fmt(v) if pd.notna(v) else "–" for v in vals], hovertemplate="%{customdata}")
    top = max([v for v in [*left, *right] if pd.notna(v)] or [1]) * 1.05
    style(fig, height, right=8, barmode="overlay", bargap=.5, hovermode="y unified")
    t = _nice(0, top)[-1]
    fig.update_xaxes(range=[-top, top], tickvals=[-t, 0, t], ticktext=[fmt(t), "0", fmt(t)], tickangle=0)
    fig.update_yaxes(side="right", autorange="reversed", showgrid=False, tickfont=dict(color=TEXT, size=11))
    fig.add_vline(x=0, line=dict(color="#4a5060", width=1))
    return fig
