"""Port plan tab: Vietnam's seaport master plan on a map and in tables.

Used from app.py:   import port_plan_tab as PP ... with tab_plan: PP.render(symbols)
Data: data/port_plan.json (edit it there; the app picks the change up by itself).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import news_tab as NT
import projects as P
import projects_tab as PT

DATA = Path(__file__).parent / "data" / "port_plan.json"
STATUS = {                      # label, colour, order
    "operating": ("Operating", "#00c076", 0),
    "construction": ("Being built / expanded", "#f26f21", 1),
    "planned": ("Planned", "#1f6feb", 2),
    "relocate": ("To move or change use", "#f6465d", 3),
}
CERTAINTY = {"Under way": "#f6465d", "Dated in the plan": "#f26f21", "In force": "#f26f21",
             "In the plan, no date": "#d9a400", "Under study": "#9aa0ab"}
ALL = "All Vietnam"
FAR = {"Côn Đảo", "Trường Sa special zone", "Hoàng Sa special zone"}


@st.cache_data(show_spinner=False)
def _load(mtime: float) -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _esc(x) -> str:
    return html.escape(str(x or ""), quote=True)


def _rng(v, nd=1) -> str:
    if not v:
        return "—"
    a, b = (f"{x:,.{nd}f}" for x in v)
    return a if a == b else f"{a}–{b}"


def _map(zones: list[dict], moves: list[dict], names: dict, focus: list[dict] | None):
    fig = go.Figure()
    for m in moves:                                             # line from the old site to the new one
        if m.get("to_ll"):
            fig.add_trace(go.Scattermap(lat=[m["lat"], m["to_ll"][0]], lon=[m["lon"], m["to_ll"][1]], mode="lines",
                                        line=dict(color="#f6465d", width=2), opacity=.8, hoverinfo="skip",
                                        showlegend=False))
    for s, (label, colour, _) in STATUS.items():
        zs = [z for z in zones if z["status"] == s]
        lat, lon = [z["lat"] for z in zs], [z["lon"] for z in zs]
        text = [f"<b>{_esc(z['name'])}</b> · {_esc(names[z['port']])}<br>{label}"
                f"{'' if z['checked'] else ' (to confirm)'}<br>{_esc(z['role'])}<br>Ships: {_esc(z['ship'])}" for z in zs]
        if s == "relocate":                                     # single sites that move inside a zone that stays
            spots = {(z["lat"], z["lon"]) for z in zs}
            for m in moves:
                if m["kind"] != "Frozen" and (m["lat"], m["lon"]) not in spots:
                    lat.append(m["lat"]); lon.append(m["lon"])
                    text.append(f"<b>{_esc(m['name'])}</b><br>{m['kind']} · {m['certainty']}<br>{_esc(m['when'])}")
        if lat:
            fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="markers", name=label, text=text,
                                        marker=dict(size=13 if s != "planned" else 11, color=colour, opacity=.92),
                                        hovertemplate="%{text}<extra></extra>"))
    center, zoom = dict(lat=15.6, lon=107.0), 4.75
    focus = [z for z in focus or [] if z["name"] not in FAR] or focus   # frame the coast, not far islands
    if focus:
        la, lo = [z["lat"] for z in focus], [z["lon"] for z in focus]
        center = dict(lat=(min(la) + max(la)) / 2, lon=(min(lo) + max(lo)) / 2)
        span = max(max(la) - min(la), max(lo) - min(lo))
        zoom = 10.6 if span < .15 else 9.6 if span < .4 else 8.6 if span < .9 else 7.6 if span < 1.8 else 6
    fig.update_layout(
        map=dict(style="white-bg", center=center, zoom=zoom,
                 layers=[dict(below="traces", sourcetype="raster", source=[PT.BASEMAP],
                              sourceattribution="Sentinel-2 cloudless 2024 by EOX")]),
        height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(14,17,23,.75)", font=dict(color="#e8eaed", size=11)))
    return fig


def _move_card(m: dict, names: dict) -> str:
    c = CERTAINTY[m["certainty"]]
    ticks = " ".join(f"<span class='nw-tick'>{_esc(t)}</span>" for t in m["tickers"])
    src = " · ".join(f"<a href='{_esc(u)}' target='_blank' style='color:#6b7280;font-size:.74rem'>"
                     f"{_esc(u.split('/')[2].replace('www.', ''))}</a>" for u in m.get("sources", []))
    quote = f"<div class='nw-meta'>Plan text: “{_esc(m['quote'])}”</div>" if m.get("quote") else ""
    return (f"<div class='nw-item'><span class='pj-badge' style='background:{c}22;color:{c};border:1px solid {c}55'>"
            f"{m['certainty']}</span> {ticks}"
            f"<div style='color:#e8eaed;font-weight:600;margin-top:3px'>{_esc(m['name'])}</div>"
            f"<div class='nw-meta'>{_esc(names[m['port']])} · {_esc(m['kind'])} → {_esc(m['to'])}</div>"
            f"<div style='color:#c9ccd1;font-size:.84rem'>{_esc(m['when'])}. {_esc(m['detail'])}</div>{quote}"
            + (f"<div>{src}</div>" if src else "") + "</div>")


def render(symbols: list[str]):
    st.markdown(NT.CSS + PT.CSS, unsafe_allow_html=True)
    d = _load(DATA.stat().st_mtime)
    ports, zones, moves = d["ports"], d["zones"], d["moves"]
    names = {p["id"]: p["name"] for p in ports}

    st.markdown("##### Vietnam seaport master plan · 2021–2030, vision to 2050")
    st.caption(f"Plan in force: [Decision 1061/QĐ-BXD, 29 Jun 2026]({d['decision']}) and its "
               f"[appendix]({d['appendix']}). A 100-year planning horizon is only a proposal in the draft Maritime and "
               "Inland Waterways Code before the National Assembly; no 100-year port list exists yet.")

    m = st.columns(5)
    m[0].metric("Seaports", len(ports), help="2 special, 15 class I, 6 class II. It was 36 before the provinces merged.")
    for i, (s, (label, _, _)) in enumerate(STATUS.items(), 1):
        m[i].metric(label, sum(z["status"] == s for z in zones), help="Terminal zones" + (" where most or all of the zone changes. The list also has single terminals "
                                                            "inside zones that stay." if s == "relocate" else ""))

    c = st.columns([3, 2])
    show = c[0].pills("Show", list(STATUS), selection_mode="multi", default=list(STATUS),
                      format_func=lambda s: STATUS[s][0], key="pp_status") or list(STATUS)
    port = c[1].selectbox("Seaport", [ALL] + [p["id"] for p in ports], key="pp_port",
                          format_func=lambda i: names.get(i, i))
    here = [z for z in zones if port in (ALL, z["port"])]
    shown = [z for z in here if z["status"] in show]
    mv = [x for x in moves if port in (ALL, x["port"])]

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.plotly_chart(_map(shown, mv if "relocate" in show else [], names, None if port == ALL else here),
                        use_container_width=True, key=f"pp_map_{port}",
                        config={"displayModeBar": False, "scrollZoom": True})
        st.caption("Hover a marker for its role and ship size; red lines run from a port that moves to where its cargo "
                   "goes. Positions are approximate. Base map: " + PT.BASEMAP_ATTR + ".")
    with right:
        st.markdown(f"##### Must move, change use or stop growing  <span style='color:#6b7280'>{len(mv)}</span>",
                    unsafe_allow_html=True)
        with st.container(height=580, border=False):
            if mv:
                st.markdown("".join(_move_card(x, names) for x in mv), unsafe_allow_html=True)
            else:
                st.caption("The plan does not ask any terminal of this seaport to move or change use.")

    st.markdown("---")
    st.markdown(f"##### Terminal zones  <span style='color:#6b7280'>{len(shown)}</span>", unsafe_allow_html=True)
    pj = {p["id"]: PT._short(p) for p in P.load()}
    if shown:
        st.dataframe(pd.DataFrame([{
            "Seaport": names[z["port"]], "Zone": z["name"],
            "Status": STATUS[z["status"]][0] + ("" if z["checked"] else " *"),
            "Role": z["role"], "Largest ship in the plan": z["ship"], "Stocks": ", ".join(z["tickers"]),
            "In Projects tab": ", ".join(pj.get(i, i) for i in z["projects"])} for z in shown]),
            hide_index=True, row_height=26, use_container_width=True, height=min(460, 38 + 26 * len(shown)))
    else:
        st.caption("No zone matches these filters.")
    st.caption("Zones, roles, ship sizes and relocation rules are from the decision. It does not say which zones are "
               "already running, so that status is our own reading: * = not yet checked against a recent source. "
               "Stocks = listed companies with a terminal or project there; the list may be incomplete.")

    st.markdown("##### Cargo each seaport must handle by 2030")
    st.dataframe(pd.DataFrame([{
        "Seaport": p["name"], "Covers": p["covers"],
        "Class": p["cls"] + (" → special (potential)" if p["potential_special"] else ""),
        "Cargo, Mt": _rng(p["cargo"]), "Containers, M TEU": _rng(p["teu"], 2),
        "Share of cargo": sum(p["cargo"]) / sum(sum(q["cargo"]) for q in ports) * 100}
        for p in sorted(ports, key=lambda p: -sum(p["cargo"])) if port in (ALL, p["id"])]),
        hide_index=True, row_height=26, use_container_width=True,
        column_config={"Share of cargo": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=35)})
    st.caption("National target for 2030: 1,396–1,656 Mt, of which 48.6–57.4 million TEU of containers (international "
               "transshipment not included). Investment need to 2030: about VND 581,000 bn. Priority zones: Lạch Huyện, "
               "Nam Đồ Sơn, Cái Mép – Thị Vải, Cần Giờ, Liên Chiểu, Phù Mỹ, Bãi Gốc.")
