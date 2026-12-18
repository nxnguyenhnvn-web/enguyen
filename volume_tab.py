"""Container volume tab: monthly TEU of each container terminal.

Used from app.py:   import volume_tab as VT ... with tab_vol: VT.render()
Data (the app picks changes up by itself):
  data/container_volume.csv   month, cluster, port, company, teu      one row per terminal and month; no row = not reported
  data/container_region.csv   month, region, teu, teu_year_ago        national totals by region
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DIR = Path(__file__).parent / "data"
PORTS, REGIONS = DIR / "container_volume.csv", DIR / "container_region.csv"
UNLISTED = {"SNP": "Saigon Newport", "FLDC": "FLDC", "ITC": "ITC", "Hateco": "Hateco", "Vietrans": "Vietrans"}
# Small Sài Gòn river terminals start here, so totals that include them start here too.
FULL_FROM = "2023-01"
LATE = {"VICT", "Bến Nghé", "Sài Gòn", "Lotus"}
BLUE, GREY = "#338ced", "#4a5060"


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def _prev_year(m: str) -> str:
    return f"{int(m[:4]) - 1}{m[4:]}"


def _label(m: str) -> str:
    return pd.Timestamp(m + "-01").strftime("%b %Y")


def _growth(new, old):
    return (new / old - 1) * 100 if pd.notna(new) and pd.notna(old) and old else None


def _ytd(s: pd.Series, last: str):
    """Sum January..last, or None when any of those months is missing."""
    v = s.reindex([f"{last[:4]}-{i:02d}" for i in range(1, int(last[5:]) + 1)])
    return None if v.isna().any() else v.sum()


def port_table(d: pd.DataFrame) -> pd.DataFrame:
    last = d.month.max()
    months = [p.strftime("%Y-%m") for p in pd.period_range(end=last, periods=24, freq="M")]
    rows = []
    for port, g in d.groupby("port"):
        s = g.set_index("month").teu
        owner = g.sort_values("month").company.iloc[-1]
        now, ytd = s.get(last), _ytd(s, last)
        rows.append({"Terminal": port, "Cluster": g.cluster.iloc[0],
                     "Stock": "" if owner in UNLISTED else owner, "Operator": UNLISTED.get(owner, owner),
                     "Month": now, "MoM": _growth(now, s.get(months[-2])), "YoY": _growth(now, s.get(_prev_year(last))),
                     "YTD": ytd, "YTD YoY": _growth(ytd, _ytd(s, _prev_year(last))),
                     "Trend": [float(x) for x in s.reindex(months).fillna(0)]})
    return pd.DataFrame(rows).sort_values("Month", ascending=False, na_position="last")


def _bars(s: pd.Series):
    old = s.reindex([_prev_year(m) for m in s.index])
    yoy = [_growth(a, b) for a, b in zip(s.values, old.values)]
    tip = [f"<b>{_label(m)}</b><br>{v:,.0f} TEU" + (f"<br>{g:+.1f}% on a year earlier" if g is not None else "")
           for m, v, g in zip(s.index, s.values, yoy)]
    year = s.index[-1][:4]
    fig = go.Figure(go.Bar(x=[m + "-01" for m in s.index], y=s.values, customdata=tip,
                           hovertemplate="%{customdata}<extra></extra>",
                           marker=dict(color=[BLUE if m[:4] == year else GREY for m in s.index], cornerradius=3)))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=8, b=0), bargap=.22, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#9aa0ab", size=11), hoverlabel=dict(bgcolor="#1b1f2a", font_color="#e8eaed"),
                      xaxis=dict(showgrid=False, tickformat="%Y", dtick="M12", type="date"),
                      yaxis=dict(gridcolor="#1f2430", zeroline=False, tickformat="~s", rangemode="tozero"))
    return fig


def render():
    d = _load(str(PORTS), PORTS.stat().st_mtime)
    reg = _load(str(REGIONS), REGIONS.stat().st_mtime)
    last = d.month.max()

    rm = reg.month.max()
    r = reg[reg.month == rm]
    st.markdown(f"##### Container volume · all Vietnam, {_label(rm)}")
    tot, old = r.teu.sum(), r.teu_year_ago.sum()
    c = st.columns(len(r) + 1)
    c[0].metric("Total, TEU", f"{tot / 1e6:,.2f}M", f"{_growth(tot, old):+.1f}% YoY")
    for i, x in enumerate(r.sort_values("teu", ascending=False).itertuples(), 1):
        c[i].metric(x.region, f"{x.teu / 1e3:,.0f}k", f"{_growth(x.teu, x.teu_year_ago):+.1f}% YoY")

    st.markdown("---")
    st.markdown(f"##### By terminal · to {_label(last)}")
    a, b = st.columns([1, 2])
    kind = a.segmented_control("View by", ["Terminal", "Stock", "Cluster"], default="Terminal", key="vt_kind") or "Terminal"
    recent = d[d.month == last].groupby({"Terminal": "port", "Stock": "company", "Cluster": "cluster"}[kind]).teu.sum()
    opts = [o for o in recent.sort_values(ascending=False).index if kind != "Stock" or o not in UNLISTED]
    if kind == "Terminal":
        opts += sorted(set(d.port) - set(opts))
    pick = b.selectbox(kind, opts, key=f"vt_pick_{kind}")
    g = d[d[{"Terminal": "port", "Stock": "company", "Cluster": "cluster"}[kind]] == pick]
    if kind != "Terminal" and set(g.port) & LATE:
        g = g[g.month >= FULL_FROM]
    s = g.groupby("month").teu.sum().sort_index()
    st.plotly_chart(_bars(s), use_container_width=True, key=f"vt_chart_{kind}_{pick}", config={"displayModeBar": False})
    note = "Blue = current year. Gaps are months with no figure."
    if kind != "Terminal":
        note += " Adds up, at 100%: " + ", ".join(sorted(g[g.month >= _prev_year(last)].port.unique())) + "."
    if pick in ("GMD", "VSC", "Nam Hải Đình Vũ"):
        note += " Nam Hải Đình Vũ moved from GMD to VSC in mid-2023."
    st.caption(note)

    t = port_table(d)
    f = st.pills("Cluster", sorted(t.Cluster.unique()), selection_mode="multi", key="vt_cluster")
    if f:
        t = t[t.Cluster.isin(f)]
    pct = st.column_config.NumberColumn(format="%+.1f%%")
    teu = st.column_config.NumberColumn(format="localized")
    name, ytd = f"{_label(last)}, TEU", f"Jan–{_label(last)}, TEU"
    st.dataframe(t.rename(columns={"Month": name, "YTD": ytd}), hide_index=True, use_container_width=True,
                 height=38 + 35 * len(t), column_config={
                     name: teu, ytd: teu, "MoM": pct, "YoY": pct, "YTD YoY": pct,
                     "Trend": st.column_config.BarChartColumn("24 months", y_min=0)})
    st.caption("These terminals handle about 95% of the national total; Quy Nhơn, VIMC Đình Vũ, Quảng Ninh and others are "
               "not included. Single months can be estimates and some 2025 months are too low, so read the year-to-date "
               "growth first. Blank = a month is missing in either year, or the terminal is new.")
