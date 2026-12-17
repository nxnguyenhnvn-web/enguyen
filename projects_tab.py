"""Projects tab: current and future port projects, timeline, Sentinel-2 progress images, tenders.

Used from app.py:   import projects_tab as PT ... with tab_proj: PT.render(symbols)
"""
from __future__ import annotations

import html
from datetime import datetime, timedelta

import plotly.graph_objects as go
import streamlit as st

import analysis as A
import news_feed as NF
import news_tab as NT
import projects as P

# Free Sentinel-2 cloudless mosaic (EOX) as the overview base map.
BASEMAP = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg"
BASEMAP_ATTR = ("Sentinel-2 cloudless 2024 – s2maps.eu by EOX IT Services GmbH "
                "(contains modified Copernicus Sentinel data 2024)")
CSS = """<style>
.pj-badge {display:inline-block; font-size:.7rem; font-weight:600; padding:1px 7px; border-radius:2px;
           text-transform:uppercase; letter-spacing:.04em; color:#0e1117;}
.pj-k {color:#6b7280; font-size:.74rem; text-transform:uppercase; letter-spacing:.04em; margin-top:8px;}
.pj-v {color:#e8eaed; font-size:.88rem;}
.pj-tl {border-left:2px solid #2b313b; margin:6px 0 0 4px; padding-left:12px;}
.pj-ev {position:relative; padding:3px 0; font-size:.84rem; color:#c9ccd1;}
.pj-ev:before {content:''; position:absolute; left:-18px; top:9px; width:10px; height:10px; border-radius:50%;
               background:var(--c); border:2px solid var(--c);}
.pj-ev.plan:before {background:#0e1117;}
.pj-ev .d {color:#6b7280; font-size:.74rem; margin-right:8px; font-variant-numeric:tabular-nums;}
</style>"""


def _every(symbols: list[str]) -> tuple[str, ...]:
    return tuple(sorted(set(A.UNIVERSE) | {s for g in A.GROUPS.values() for s in g} | set(symbols)))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _scenes(lat: float, lon: float, half_km: float) -> tuple[list[dict], str]:
    try:
        import satellite as S
        return S.scenes(lat, lon, half_km, days=400), ""
    except Exception as e:                                     # network / rasterio missing
        return [], f"{type(e).__name__}: {e}"[:200]


@st.cache_data(ttl=14 * 86400, max_entries=150, show_spinner=False)
def _image(href: str, lat: float, lon: float, half_km: float):
    import satellite as S
    return S.image(href, lat, lon, half_km)


def _badge(status: str) -> str:
    label, colour, _ = P.STATUS[status]
    return f"<span class='pj-badge' style='background:{colour}'>{label}</span>"


def _short(p: dict) -> str:
    return p.get("short") or p["name"]


def _target(e: dict) -> str:
    return " (target)" if e.get("planned") and "target" not in e["event"].lower() else ""


def _fmt_date(e: dict) -> str:
    d = datetime.fromisoformat(e["date"])
    return ("~ " + d.strftime("%b %Y")) if e.get("approx") else d.strftime("%d %b %Y")


def _overview_map(projects: list[dict], selected: str | None):
    fig = go.Figure()
    for status, (label, colour, _) in sorted(P.STATUS.items(), key=lambda s: s[1][2]):
        ps = [p for p in projects if p["status"] == status]
        if not ps:
            continue
        fig.add_trace(go.Scattermap(
            lat=[p["lat"] for p in ps], lon=[p["lon"] for p in ps], mode="markers", name=label,
            customdata=[p["id"] for p in ps],
            marker=dict(size=[19 if p["id"] == selected else 13 for p in ps], color=colour, opacity=.95),
            text=[f"<b>{html.escape(p['name'])}</b><br>{label} · {html.escape(p['region'])}<br>"
                  f"{html.escape(p.get('capex') or '')}" for p in ps],
            hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(
        map=dict(style="white-bg", center=dict(lat=15.6, lon=107.0), zoom=4.75,
                 layers=[dict(below="traces", sourcetype="raster", source=[BASEMAP],
                              sourceattribution="Sentinel-2 cloudless 2024 by EOX")]),
        height=560, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(14,17,23,.75)", font=dict(color="#e8eaed", size=11)))
    return fig


def _gantt(projects: list[dict], now: datetime):
    ps = sorted(projects, key=lambda p: (P.STATUS[p["status"]][2], p["timeline"][0]["date"] if p["timeline"] else ""))
    fig = go.Figure()
    for p in ps:
        colour = P.STATUS[p["status"]][1]
        dates = [e["date"] for e in p["timeline"]] + [d for d in (p.get("start"), p.get("finish")) if d]
        if len(dates) >= 2:
            fig.add_trace(go.Scatter(x=[min(dates), max(dates)], y=[_short(p)] * 2, mode="lines",
                                     line=dict(color=colour, width=6), opacity=.35, hoverinfo="skip", showlegend=False))
        for planned in (False, True):
            ev = [e for e in p["timeline"] if bool(e.get("planned")) == planned]
            if ev:
                fig.add_trace(go.Scatter(
                    x=[e["date"] for e in ev], y=[_short(p)] * len(ev), mode="markers", showlegend=False,
                    marker=dict(size=10, color="#0e1117" if planned else colour, line=dict(color=colour, width=2)),
                    text=[f"{_fmt_date(e)}: {html.escape(e['event'])}{_target(e)}" for e in ev],
                    hovertemplate="%{text}<extra></extra>"))
    fig.add_vline(x=now.strftime("%Y-%m-%d"), line=dict(color="#6b7280", dash="dot", width=1))
    fig.update_layout(height=30 * len(ps) + 60, margin=dict(l=0, r=10, t=10, b=0),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(gridcolor="#1f2430", tickfont=dict(color="#9aa0ab")),
                      yaxis=dict(autorange="reversed", tickfont=dict(color="#c9ccd1", size=11)))
    return fig


def _satellite(p: dict):
    lat, lon, km = p["lat"], p["lon"], p.get("half_km", 3.0)
    with st.spinner("Finding clear Sentinel-2 images of the site…"):
        scenes, err = _scenes(lat, lon, km)
    if not scenes:
        st.info("No cloud-free Sentinel-2 image of this site in the last 13 months could be loaded"
                + (f" ({err})." if err else "."))
        return
    dates = [s["date"] for s in scenes]                        # newest first
    c = st.columns(2)
    latest = c[0].selectbox("Image date", dates, index=0, key=f"pj_d1_{p['id']}",
                            format_func=lambda d: datetime.fromisoformat(d).strftime("%d %b %Y"))
    older = [d for d in dates if d < latest]
    if older:
        target = (datetime.fromisoformat(latest) - timedelta(days=365)).strftime("%Y-%m-%d")
        default = min(range(len(older)), key=lambda i: abs((datetime.fromisoformat(older[i])
                                                             - datetime.fromisoformat(target)).days))
        before = c[1].selectbox("Compare with", older, index=default, key=f"pj_d0_{p['id']}",
                                format_func=lambda d: datetime.fromisoformat(d).strftime("%d %b %Y"))
    else:
        before = None
    by_date = {s["date"]: s for s in scenes}
    cols = st.columns(2 if before else 1)
    for col, d in zip(cols, [latest] + ([before] if before else [])):
        try:
            with st.spinner("Loading image…"):
                img = _image(by_date[d]["visual"], lat, lon, km)
            col.image(img, use_container_width=True,
                      caption=f"{datetime.fromisoformat(d):%d %b %Y} · {2 * km:.0f} × {2 * km:.0f} km · "
                              f"cloud over site {by_date[d]['site_cloud']:.0%}")
        except Exception as e:
            col.warning(f"Image could not be loaded ({type(e).__name__}).")
    st.caption(f"Sentinel-2 L2A true colour, 10 m pixels; a new pass every ~5 days, cloudy passes skipped. "
               f"{len(scenes)} clear images in the last 13 months. Contains modified Copernicus Sentinel data "
               f"{datetime.fromisoformat(latest).year}. Site location is approximate.")


def _info(p: dict):
    colour = P.STATUS[p["status"]][1]
    st.markdown(f"<div style='font-size:1.15rem;font-weight:600;color:#e8eaed;margin:4px 0'>"
                f"{html.escape(p['name'])}</div>{_badge(p['status'])} <span style='color:#9aa0ab;font-size:.82rem;"
                f"margin-left:6px'>{html.escape(p['name_vi'])} · {html.escape(p['region'])}</span>",
                unsafe_allow_html=True)
    rows = [("Owner / investor", p.get("owner")), ("Investment", p.get("capex")), ("Scale", p.get("capacity")),
            ("Listed companies", ", ".join(p.get("tickers") or []) or "—"),
            ("Affects", ", ".join(t for t in p.get("watch", []) if t not in p.get("tickers", [])) or "—")]
    st.markdown("".join(f"<div class='pj-k'>{k}</div><div class='pj-v'>{html.escape(v or '—')}</div>"
                        for k, v in rows), unsafe_allow_html=True)
    st.markdown(f"<div class='pj-k'>Summary</div><div class='pj-v' style='color:#c9ccd1'>"
                f"{html.escape(p.get('summary', ''))}</div>", unsafe_allow_html=True)
    ev = "".join(
        f"<div class='pj-ev{' plan' if e.get('planned') else ''}' style='--c:{colour}'>"
        f"<span class='d'>{_fmt_date(e)}</span>"
        + (f"<a href='{html.escape(e['source'], quote=True)}' target='_blank' style='color:#c9ccd1'>"
           f"{html.escape(e['event'])}</a>" if e.get("source") else html.escape(e["event"]))
        + f" <span style='color:#6b7280'>{_target(e)}</span></div>"
        for e in p["timeline"])
    st.markdown(f"<div class='pj-k'>Timeline</div><div class='pj-tl'>{ev}</div>", unsafe_allow_html=True)
    if p.get("sources"):
        st.markdown("<div class='pj-k'>Sources</div>" + " · ".join(
            f"<a href='{html.escape(u, quote=True)}' target='_blank' style='font-size:.78rem;color:#6b7280'>"
            f"{html.escape(u.split('/')[2].replace('www.', ''))}</a>" for u in p["sources"]),
            unsafe_allow_html=True)


def _related(p: dict, news: list[dict], filings: list[dict], tenders: list[dict]):
    rel = P.related(p, news, filings)
    tnd = [t for t in tenders if t["project"] == p["id"]]
    c = st.columns(2, gap="large")
    with c[0]:
        st.markdown(f"##### Latest news & announcements  <span style='color:#6b7280'>{len(rel)}</span>",
                    unsafe_allow_html=True)
        if rel:
            st.markdown("".join(
                f"<div class='nw-item'><a href='{html.escape(r['link'], quote=True)}' target='_blank'>"
                f"{html.escape(r['title'])}</a><div class='nw-meta'>"
                f"{'Company announcement · ' + html.escape(r['source']) if r['kind'] == 'filing' else html.escape(r['source'])}"
                f" · {datetime.fromisoformat(r['published']):%d %b %Y}</div></div>" for r in rel[:12]),
                unsafe_allow_html=True)
        else:
            st.caption("No news about this project in the last 30 days.")
    with c[1]:
        st.markdown(f"##### Tenders for this project  <span style='color:#6b7280'>{len(tnd)}</span>",
                    unsafe_allow_html=True)
        if tnd:
            st.markdown("".join(_tender_card(t) for t in tnd[:10]), unsafe_allow_html=True)
        else:
            st.caption("No tender or investor-selection notice found for this project yet.")

def _tender_card(t: dict) -> str:
    stage_col = "#00c076" if t["stage"].startswith("Award") else "#f26f21"
    src = (f"Company · {t['symbol']}" if t["kind"] == "filing" else html.escape(t["source"]))
    proj = f" · <span style='color:#9aa0ab'>{html.escape(t['project_name'])}</span>" if t["project_name"] else ""
    return (f"<div class='nw-item'><span class='nw-cat' style='border-color:{stage_col};color:{stage_col}'>"
            f"{t['stage']}</span><a href='{html.escape(t['link'], quote=True)}' target='_blank'>"
            f"{html.escape(t['title'])}</a><div class='nw-meta'>{src} · "
            f"{datetime.fromisoformat(t['published']):%d %b %Y}{proj}</div></div>")


def render(symbols: list[str]):
    st.markdown(NT.CSS + CSS, unsafe_allow_html=True)
    projects = P.load()
    now = datetime.now(NF.VN_TZ)
    every = _every(symbols)
    with st.spinner("Loading news and announcements…"):
        news, _, _ = NT._load(every, 30)
        filings, _ = NT._load_filings(every, 60)
    tenders = P.tenders(news, filings, projects)

    counts = {s: sum(p["status"] == s for p in projects) for s in P.STATUS}
    m = st.columns(5)
    for i, s in enumerate(sorted(P.STATUS, key=lambda s: P.STATUS[s][2])):
        m[i].metric(P.STATUS[s][0], counts[s])
    m[4].metric("Recent tenders", len(tenders))

    c = st.columns([3, 2])
    show = c[0].pills("Show", list(P.STATUS), selection_mode="multi", default=list(P.STATUS),
                      format_func=lambda s: P.STATUS[s][0], key="pj_status") or list(P.STATUS)
    mine = c[1].toggle("Only projects of stocks in this group", False, key="pj_mine")
    shown = [p for p in projects if p["status"] in show
             and (not mine or set(p.get("tickers", []) + p.get("watch", [])) & set(symbols))]
    if not shown:
        st.caption("No project matches these filters.")
        return

    ids = [p["id"] for p in shown]
    if st.session_state.get("pj_sel") not in ids:
        st.session_state["pj_sel"] = ids[0]
    names = {p["id"]: p["name"] for p in shown}

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.plotly_chart(_overview_map(shown, st.session_state["pj_sel"]), use_container_width=True,
                        key="pj_map", config={"displayModeBar": False, "scrollZoom": True})
        st.caption("Hover a marker for the project; pick one in the list on the right (the bigger marker). "
                   "Scroll to zoom. Base map: " + BASEMAP_ATTR + ".")
    with right:
        st.selectbox("Project", ids, key="pj_sel", format_func=lambda i: names[i])
        p = next(p for p in shown if p["id"] == st.session_state["pj_sel"])
        _info(p)

    st.markdown(f"##### Site from space · {html.escape(_short(p))}")
    _satellite(p)
    _related(p, news, filings, tenders)

    st.markdown("---")
    st.markdown("##### All projects – timeline")
    st.plotly_chart(_gantt(shown, now), use_container_width=True, config={"displayModeBar": False})
    st.caption("● done · ○ target date · dotted line = today. Hover a dot for the milestone.")

    st.markdown("---")
    st.markdown(f"##### Sector tenders & investor selections  <span style='color:#6b7280'>{len(tenders)}</span>",
                unsafe_allow_html=True)
    st.caption("Tender notices, price-quote requests, awards and investor selections for ports, channels, "
               "dredging, warehouses and logistics, picked from the press, exchange filings and the companies' "
               "own websites (the national e-procurement portal does not allow automated search).")
    if tenders:
        st.markdown("".join(_tender_card(t) for t in tenders[:40]), unsafe_allow_html=True)
    else:
        st.caption("None in the last 60 days.")
    st.caption("Project figures come from press reports and company announcements; check the official decision "
               "before relying on them. The list is kept in data/projects.json.")


def render_stock(sym: str):
    """Projects of one listed company, for the Stock detail page (nothing shown if none)."""
    ps = [p for p in P.load() if sym in p.get("tickers", []) or sym in p.get("watch", [])]
    if not ps:
        return
    st.markdown(NT.CSS + CSS, unsafe_allow_html=True)
    st.markdown("### Projects")
    rows = []
    for p in sorted(ps, key=lambda p: sym not in p.get("tickers", [])):
        nxt = next((e for e in p["timeline"] if e.get("planned")), None)
        role = "Own project" if sym in p.get("tickers", []) else "Competitor / affects"
        rows.append(f"<div class='nw-item'>{_badge(p['status'])} <span class='nw-tick' style='margin-left:6px'>"
                    f"{role}</span><span style='color:#e8eaed'>{html.escape(p['name'])}</span>"
                    f"<div class='nw-meta'>{html.escape(p.get('capex') or '')}"
                    + (f" · next: {html.escape(nxt['event'])} ({_fmt_date(nxt)})" if nxt else "")
                    + "</div></div>")
    st.markdown("".join(rows), unsafe_allow_html=True)
    st.caption("Details, timeline and satellite images in the Projects tab.")
