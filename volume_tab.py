"""Container volume tab: monthly TEU of each container terminal.

Used from app.py:   import volume_tab as VT ... with tab_vol: VT.render()
Data (the app picks changes up by itself):
  data/container_volume.csv   month, cluster, port, company, teu      one row per terminal and month; no row = not reported
  data/container_region.csv   month, region, teu, teu_year_ago        national totals by region
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import ib_charts as IB

DIR = Path(__file__).parent / "data"
PORTS, REGIONS = DIR / "container_volume.csv", DIR / "container_region.csv"
UNLISTED = {"SNP": "Saigon Newport", "FLDC": "FLDC", "ITC": "ITC", "Hateco": "Hateco", "Vietrans": "Vietrans"}
# Small Sài Gòn river terminals start here, so totals that include them start here too.
FULL_FROM = "2023-01"
LATE = {"VICT", "Bến Nghé", "Sài Gòn", "Lotus"}
# National total given before the split by region is out. Hidden once container_region.csv has that month.
EARLY = ("2026-11", "2.68M TEU", "January–November 27.06M, +9.8% YoY")


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def _prev_year(m: str) -> str:
    return f"{int(m[:4]) - 1}{m[4:]}"


def _label(m: str) -> str:
    return pd.Timestamp(m + "-01").strftime("%b %Y")


def _growth(new, old):
    return (new / old - 1) * 100 if pd.notna(new) and pd.notna(old) and old else None


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLUSTERS = ["Hải Phòng river", "Lạch Huyện", "Đà Nẵng", "HCMC, Đồng Nai, Bình Dương", "Cái Mép – Thị Vải"]
CSS = """<style>
.vt-wrap {overflow-x: auto; border: 1px solid #23272e; margin-bottom: 6px;}
.vt {width: 100%; border-collapse: collapse; font-size: .92rem; font-variant-numeric: tabular-nums; margin: 0;}
.vt th, .vt td {border: none; border-bottom: 1px solid #1a1e24; padding: 6px 10px; text-align: right; white-space: nowrap; color: #d6d9de;}
.vt thead th {background: #15181d; color: #9aa0ab; font-weight: 600; border-bottom: 1px solid #343a44;}
.vt th:first-child, .vt td:first-child {text-align: left; position: sticky; left: 0; background: #08090b; z-index: 1;}
.vt thead th:first-child {background: #15181d;}
.vt .key {color: #fff; font-weight: 600;}
.vt tr.sub td, .vt tr.sub td:first-child {background: #12161c; color: #fff; font-weight: 700; border-top: 1px solid #343a44;}
.vt tr.tot td, .vt tr.tot td:first-child {background: #1a2433; color: #fff; font-weight: 700;}
.vt tr.row td:first-child {padding-left: 22px;}
.vt tbody tr.row:hover td {background: #141a24;}
.vt td.up {color: #00c076 !important;} .vt td.dn {color: #ff3b4e !important;} .vt td.na {color: #5b6270;}
.vt .tk {color: #7b8494; font-weight: 400; margin-left: 6px; font-size: .82em;}
@media (max-width: 700px) {
  .vt th, .vt td {padding: 6px 7px;}
  .vt th:first-child, .vt td:first-child {white-space: normal; min-width: 92px; max-width: 92px;}
  .vt tr.row td:first-child {padding-left: 10px;}
  .vt .tk {display: none;}
}
</style>"""


def _months(year: str, upto: int = 12) -> list[str]:
    return [f"{year}-{i:02d}" for i in range(1, upto + 1)]


def _full(p: pd.DataFrame, ms: list[str]) -> pd.Series:
    """Sum over the months; empty for a terminal with a missing month."""
    return p.reindex(columns=ms).sum(axis=1, min_count=len(ms))


def _pack(p: pd.DataFrame, cols: dict[str, pd.Series], growth: dict[str, tuple[str, str]], info: pd.DataFrame,
          key: str, late: bool) -> list[dict]:
    """Rows of the table: each cluster with its subtotal, then its terminals, then the total of everything shown.
    late: the year before has no figures for the small Sài Gòn river terminals, so sums that hold them get no growth."""
    t = pd.DataFrame(cols).reindex(p.index)
    t = t[t[key].notna() | t.notna().any(axis=1)]
    out = []

    def line(kind, name, part):
        row = part.iloc[0] if kind == "row" else part.sum(min_count=1)
        rec = {"kind": kind, "name": name, "stock": info.stock.get(name, "") if kind == "row" else "", **row.to_dict()}
        for g, (new, old) in growth.items():
            rec[g] = _growth(row[new], row[old])
            if kind != "row" and late and set(part.index) & LATE:
                rec[g] = None
        out.append(rec)

    for c in CLUSTERS:
        part = t[info.cluster.reindex(t.index) == c]
        if len(part):
            line("sub", c, part)
            for port in part.sort_values(key, ascending=False, na_position="last").index:
                line("row", port, part.loc[[port]])
    if t.index.size and info.cluster.reindex(t.index).nunique() > 1:
        line("tot", "All terminals shown", t)
    return out


def build(d: pd.DataFrame, year: str, month: int | None) -> tuple[list[dict], list[tuple[str, str, str]]]:
    """(rows, columns) for one month, or for the whole year when month is None. Column = (field, heading, kind)."""
    p = d.pivot(index="port", columns="month", values="teu")
    prev, late = str(int(year) - 1), f"{int(year) - 1}-01" < FULL_FROM
    in_year = d[(d.month.str[:4] == year) if month is None else (d.month <= f"{year}-{month:02d}")].sort_values("month")
    info = in_year.groupby("port").agg(cluster=("cluster", "last"), stock=("company", "last"))
    info["stock"] = info.stock.map(lambda x: UNLISTED.get(x, x))
    if month is None:
        ms = [m for m in _months(year) if m in p.columns]
        p = p[p.reindex(columns=ms).notna().any(axis=1)]
        cols = {m: p[m] for m in ms}
        cols["total"] = p[ms].sum(axis=1, min_count=1)
        # growth of a terminal only when no month is missing in either year
        a, b = _full(p, ms), _full(p, [_prev_year(m) for m in ms])
        ok = a.notna() & b.notna()
        cols["_a"], cols["_b"] = a.where(ok), b.where(ok)
        old = p.reindex(columns=[_prev_year(m) for m in ms]).sum(axis=1, min_count=1)
        rows = _pack(p, {**cols, "_old": old}, {"yoy": ("_a", "_b"), "yoy_sum": ("total", "_old")}, info, "total", late)
        for x in rows:
            if x["kind"] != "row":
                x["yoy"] = x["yoy_sum"]
        name = f"Jan–{MONTHS[len(ms) - 1]}" if len(ms) < 12 else "Full year"
        return rows, [(m, MONTHS[int(m[5:]) - 1], "n") for m in ms] + [("total", name, "key"), ("yoy", f"vs {prev}", "g")]
    now = f"{year}-{month:02d}"
    before = (pd.Period(now) - 1).strftime("%Y-%m")
    ms = _months(year, month)
    col = lambda m: p.reindex(columns=[m])[m]
    a, b = _full(p, ms), _full(p, [_prev_year(m) for m in ms])
    ok = a.notna() & b.notna()
    p = p[p.reindex(columns=ms).notna().any(axis=1)]
    cols = {"now": col(now), "before": col(before), "old": col(_prev_year(now)), "ytd": p.reindex(columns=ms).sum(axis=1, min_count=1),
            "_a": a.where(ok), "_b": b.where(ok), "_old": p.reindex(columns=[_prev_year(m) for m in ms]).sum(axis=1, min_count=1)}
    rows = _pack(p, cols, {"mom": ("now", "before"), "yoy": ("now", "old"), "ytdg": ("_a", "_b"), "ytds": ("ytd", "_old")},
                 info, "now", late)
    total = sum(x["now"] for x in rows if x["kind"] == "row" and pd.notna(x["now"]))
    for x in rows:
        x["share"] = x["now"] / total * 100 if pd.notna(x["now"]) and total else None
        if x["kind"] != "row":
            x["ytdg"] = x["ytds"]
        elif before < FULL_FROM and x["name"] in LATE:
            x["mom"] = None
    if before < FULL_FROM <= now:
        for x in rows:
            if x["kind"] == "tot" or x["name"] == CLUSTERS[3]:
                x["mom"] = None
    return rows, [("now", f"{MONTHS[month - 1]} {year}", "key"), ("share", "Share", "s"), ("before", _label(before), "n"),
                  ("mom", "MoM", "g"), ("old", _label(_prev_year(now)), "n"), ("yoy", "YoY", "g"),
                  ("ytd", f"Jan–{MONTHS[month - 1]} {year}" if month > 1 else f"Jan {year}", "n"), ("ytdg", f"vs {prev}", "g")]


def _cell(v, kind: str) -> str:
    if v is None or pd.isna(v):
        return '<td class="na">–</td>'
    if kind == "g":
        return f'<td class="{"up" if v >= 0 else "dn"}">{v:+.1f}%</td>'
    if kind == "s":
        return f"<td>{v:.1f}%</td>"
    return f'<td class="{"key" if kind == "key" else ""}">{v:,.0f}</td>'


def _html(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    head = "".join(f"<th>{h}</th>" for _, h, _ in cols)
    body = "".join(
        f'<tr class="{r["kind"]}"><td>{r["name"]}' + (f'<span class="tk">{r["stock"]}</span>' if r["stock"] else "") + "</td>"
        + "".join(_cell(r[f], k) for f, _, k in cols) + "</tr>" for r in rows)
    return f'<div class="vt-wrap"><table class="vt"><thead><tr><th>Terminal, TEU</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _table(d: pd.DataFrame):
    last = d.month.max()
    years = sorted(d.month.str[:4].unique(), reverse=True)
    a, b = st.columns([1, 5])
    year = a.selectbox("Year", years, key="vt_year")
    have = sorted(d[d.month.str[:4] == year].month.str[5:].astype(int).unique())
    period = b.pills("Period", ["Full year"] + [MONTHS[i - 1] for i in have], default="Full year", key=f"vt_period_{year}") or "Full year"
    area = st.pills("Cluster", CLUSTERS, selection_mode="multi", key="vt_cluster")
    part = d[d.cluster.isin(area)] if area else d
    month = None if period == "Full year" else MONTHS.index(period) + 1
    rows, cols = build(part, year, month)
    if not rows:
        st.info("No figures for this choice.")
        return
    st.markdown(_html(rows, cols), unsafe_allow_html=True)
    csv = pd.DataFrame([{"Terminal": r["name"], "Operator": r["stock"], **{h: r[f] for f, h, _ in cols}} for r in rows])
    st.download_button("Download table", csv.to_csv(index=False).encode("utf-8-sig"),
                       f"container_{year}{'' if month is None else f'_{month:02d}'}.csv", "text/csv", key="vt_csv")
    note = ("– = no figure, or no fair comparison because a month is missing. These terminals handle about 95% of the national "
            "total; Quy Nhơn, VIMC Đình Vũ, Quảng Ninh and others are not included.")
    if year in ("2025", "2026"):
        note += " Some 2025 months are too low, so growth against 2025 can look too high."
    if year < FULL_FROM[:4]:
        note += " VICT, Bến Nghé, Sài Gòn and Lotus start in 2023."
    st.caption(note)


def _history(d: pd.DataFrame, s: pd.Series, pick: str):
    """Four cards for the chosen terminal, stock or cluster."""
    last = d.month.max()
    s = s.reindex([p.strftime("%Y-%m") for p in pd.period_range(s.index.min(), s.index.max(), freq="M")])
    t = s.copy()
    t.index = pd.to_datetime(t.index + "-01")
    years = sorted({m[:4] for m in s.index}, reverse=True)[:4]
    by_year = {y: pd.Series([s.get(m) for m in _months(y)], index=MONTHS, dtype=float) for y in years}
    quarter = t.rolling(3).sum()
    rng = dict(ranges={"1Y": 12, "2Y": 24, "3Y": 36, "All": None}, day="%b %Y")
    a, b = st.columns(2)
    with a:
        IB.card("Monthly Volume, TEU", {"Monthly": {"series": {pick: t}, "fmt": IB.short, "bars": True, "updown": True}}, "vm", default="3Y", **rng)
    with b:
        IB.card("Year by Year, TEU", {"Monthly": {"series": by_year, "fmt": IB.short}}, "vy", at=MONTHS[int(s.index.max()[5:]) - 1],
                height=234)
    a, b = st.columns(2)
    with a:
        IB.card("Growth on a Year Earlier", {"YoY": {"series": {
            "Month": t / t.shift(12) - 1, "Last 3 months": quarter / quarter.shift(12) - 1}, "fmt": IB.signed}}, "vg", default="2Y",
            height=250, **rng)
    with b:
        ms = _months(last[:4], int(last[5:]))
        p = d.pivot(index="port", columns="month", values="teu")
        new, old = (p.reindex(columns=c).sum(axis=1) for c in (ms, [_prev_year(m) for m in ms]))
        top = new.sort_values(ascending=False).head(14).index
        y, span = last[:4], f"Jan–{MONTHS[len(ms) - 1]}"
        IB.figure_card("Largest Terminals, TEU", IB.butterfly(
            list(top), list(old[top]), list(new[top]), str(int(y) - 1), y, height=314), "vb",
            items=[(f"{span} {int(y) - 1}", IB.ORANGE, IB.short(old.sum())), (f"{span} {y}", IB.BLUE, IB.short(new.sum()))])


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

    if EARLY[0] > rm:
        st.caption(f"{_label(EARLY[0])}: {EARLY[1]} in total ({EARLY[2]}). The split by region is not published yet.")

    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("##### Volume by terminal")
    if last < max(rm, EARLY[0]):
        st.caption(f"Terminal figures run to {_label(last)}. Later months are only published as totals, shown above.")
    _table(d)

    st.markdown("##### History")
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
    _history(d, s, pick)
    note = "Green bar = above the month before, red = below. Gaps are months with no figure."
    if kind != "Terminal":
        note += " Adds up, at 100%: " + ", ".join(sorted(g[g.month >= _prev_year(last)].port.unique())) + "."
    if pick in ("GMD", "VSC", "Nam Hải Đình Vũ"):
        note += " Nam Hải Đình Vũ moved from GMD to VSC in mid-2023."
    st.caption(note)
