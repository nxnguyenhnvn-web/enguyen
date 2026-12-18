"""VN Transport & Seaport stock tracker – FA / TA / Macro / Kronos forecast scoring.

Run:  streamlit run app.py
"""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
import chart as C
import data as D
import features as FE
import forecast as F
import ib_charts as IB
import news_tab as NT
import port_plan_tab as PP
import projects_tab as PT
import strategy_tab as SB
import thesis as TH
import volume_tab as VT

st.set_page_config(page_title="enguyen · VN Transport & Ports", page_icon=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bull.png"), layout="wide")
# FireAnt / HOSE board convention: green up, red down, yellow reference, purple ceiling, cyan floor
UP, DOWN, NEUTRAL, REF, CEIL, FLOOR = "#00c076", "#ff3b4e", "#787b86", "#f0b90b", "#d05cf2", "#1fc8e6"
BAND = {"hose": .07, "hnx": .10, "upcom": .15}  # daily price limits

st.markdown("""
<style>
/* Trading-terminal look: black workspace, boxed panels with title bars, dense tabular numbers */
html, body, [data-testid="stAppViewContainer"] {font-size: 13px;}
[data-testid="stAppViewContainer"] {background: #000;}
.block-container {padding: 2.6rem .9rem 1rem; max-width: 100%;}
header[data-testid="stHeader"] {background: #0d0f12; border-bottom: 1px solid #23272e; height: 2.2rem;}
section[data-testid="stSidebar"] {background: #0d0f12; border-right: 1px solid #23272e;}
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div {padding-top: .6rem;}
h1, h2, h3, h4, h5 {color: #c9ccd1; font-weight: 700 !important; letter-spacing: 0;}
h2, h3, h5 {font-size: .9rem !important; line-height: 1.3 !important; background: #15181d; border: 1px solid #23272e;
        padding: 4px 8px !important; margin: .5rem 0 .3rem !important;}
[data-testid="stTabPanel"] :is(.stMarkdown, [data-testid="stCaptionContainer"]) [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"]:has(h2, h3, h5) {margin-bottom: 0 !important;}
[data-testid="stTabPanel"] [data-testid="stMarkdownContainer"] > p:last-child {margin-bottom: 0;}
p, li, label {font-size: .92rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #7b8494 !important; opacity: 1;}

/* quote strip (top) */
.qstrip {display: flex; flex-wrap: wrap; background: #0d0f12; border: 1px solid #23272e; margin-bottom: 8px;
         font-variant-numeric: tabular-nums;}
.q {padding: 4px 12px; border-right: 1px solid #23272e; display: flex; align-items: baseline; gap: 7px; white-space: nowrap;}
.ql {color: #7b8494; font-size: .72rem; letter-spacing: .05em; font-weight: 600;}
.qv {color: #e6e8eb; font-weight: 600; font-size: .95rem;}
.qc {font-size: .8rem; font-weight: 600;}
.qt {margin-left: auto; border-right: none; color: #7b8494; font-size: .75rem;}

/* metrics as small quote boxes */
div[data-testid="stMetric"] {background: #0d0f12; border: 1px solid #23272e; border-radius: 0; padding: 4px 8px;}
div[data-testid="stMetricLabel"] p {color: #7b8494; font-size: .78rem;}
div[data-testid="stMetricValue"] {font-size: 1.1rem; line-height: 1.35; color: #e6e8eb; font-weight: 700; font-variant-numeric: tabular-nums;}
div[data-testid="stMetricDelta"] {font-size: .8rem; font-weight: 600;}

/* tabs as window tabs */
[role="tablist"] {gap: 0 !important; background: #0d0f12; border: 1px solid #23272e !important; border-bottom: none !important;}
[role="tablist"]::after, [role="tablist"] > span {display: none !important;}
[role="tab"] {background: transparent; padding: 5px 13px !important; margin: 0 !important; border-right: 1px solid #23272e; height: auto;}
[role="tab"] p {color: #8a919c; font-size: .86rem !important; font-weight: 600;}
[role="tab"]:hover {background: #15181d;}
[role="tab"][aria-selected="true"] {background: #1a1e24 !important; box-shadow: inset 0 2px 0 #d81222;}
[role="tab"][aria-selected="true"] p {color: #fff !important;}
[role="tab"] > div:last-child:not([data-testid]) {display: none;}
[role="tabpanel"] {border: 1px solid #23272e; background: #08090b; padding: 8px !important; margin-top: 0 !important;}

/* panels */
div[data-testid="stExpander"] details {border: 1px solid #23272e; border-radius: 0; background: #0d0f12;}
div[data-testid="stExpander"] summary {background: #0d0f12; border-radius: 0; padding: 3px 8px; min-height: 0;}
div[data-testid="stExpander"] summary p {font-size: .86rem; font-weight: 700; color: #d6d9de;}
[data-testid="stExpanderDetails"] {padding: 8px;}
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {border: 1px solid #23272e;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stAlert"], [data-testid="stAlertContainer"] {border-radius: 0 !important;}
[data-testid="stAlertContainer"] {padding: 6px 10px;}
[data-testid="stTabPanel"] [data-testid="stVerticalBlock"] {gap: .55rem;}

/* order-ticket controls: short, square, light outline */
[data-testid="stWidgetLabel"] {min-height: 0; margin-bottom: 2px;}
[data-testid="stWidgetLabel"] p {color: #d6d9de; font-size: .8rem; font-weight: 600;}
:is(.stSelectbox, .stMultiSelect, .stTextInput, .stNumberInput, .stDateInput) :is([role="group"], [data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"])
   {background: #15181d; border: 1px solid #33373f; border-radius: 0; min-height: 26px;}
:is(.stSelectbox, .stTextInput, .stNumberInput, .stDateInput) :is([role="group"], [data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"]) {height: 26px;}
:is(.stSelectbox, .stMultiSelect, .stTextInput, .stNumberInput, .stDateInput) :is([role="group"], [data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"]):focus-within
   {border-color: #1f6feb; box-shadow: none;}
:is(.stSelectbox, .stMultiSelect, .stTextInput, .stNumberInput, .stDateInput) input {font-size: .86rem; font-weight: 500; color: #d6d9de; padding-top: 2px; padding-bottom: 2px;}
.stMultiSelect [role="group"] [role="group"] {border: none; background: transparent; min-height: 0;}
.stMultiSelect [data-tag] {background: #1f6feb; border-radius: 0; height: 18px; font-size: .78rem; font-weight: 600; color: #fff;}
.stNumberInput [data-testid="stNumberInputContainer"] button {background: transparent; border-left: 1px solid #33373f; border-radius: 0; height: 24px; min-height: 0;}
.stNumberInput [data-testid="stNumberInputContainer"] button:hover {background: #1f6feb;}
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stLinkButton) :is(button, a) {background: #0d0f12; border: 1px solid #33373f; border-radius: 0; color: #d6d9de;
        padding: 1px 12px; min-height: 26px;}
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stLinkButton) :is(button, a) p {font-size: .84rem; font-weight: 600;}
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stLinkButton) :is(button, a):hover {border-color: #1f6feb; color: #fff;}
:is(.stButton, .stFormSubmitButton) button[kind^="primary"] {background: #1f6feb; border-color: #1f6feb;}
.stButtonGroup [role="radio"], .stButtonGroup button[data-variant] {background: #000; border: 1px solid #33373f; border-radius: 0 !important; min-height: 24px; height: 24px; padding: 0 11px;}
.stButtonGroup [role="radio"] p, .stButtonGroup button[data-variant] p {font-size: .8rem; font-weight: 600; color: #d6d9de;}
.stButtonGroup button:is([aria-checked="true"], [aria-pressed="true"], [data-selected="true"]) {background: #0f1d33; border-color: #1f6feb;}
.stButtonGroup button:is([aria-checked="true"], [aria-pressed="true"], [data-selected="true"]) p {color: #4b8ef5;}
[class*="st-key-detail_sym"], [class*="st-key-fc_sym"] {max-width: 240px;}

/* strategy settings as one window */
.st-key-sb_order {background: #07103f; border: 1px solid #4a4f58; padding: 0 10px 10px; gap: .5rem !important;}
.st-key-sb_order h3 {margin: 0 -10px !important; border-width: 0 0 1px; background: linear-gradient(#3a3f47, #1d2025); border-color: #4a4f58; color: #f2f4f7;}
.st-key-sb_order [data-testid="stWidgetLabel"] p {color: #c4d0ee;}
.st-key-sb_order :is(.stSelectbox, .stMultiSelect, .stNumberInput) :is([role="group"], [data-testid="stNumberInputContainer"]) {background: #0c0e14; border-color: #5566a0;}
.st-key-sb_order .stMultiSelect [role="group"] [role="group"] {background: transparent;}
.st-key-sb_order .stMultiSelect [data-tag] {background: #2b4a78;}
.st-key-sb_order .stNumberInput [data-testid="stNumberInputContainer"] button {background: #2a2e35; border-color: #5566a0;}
.st-key-sb_order .stButtonGroup button[data-variant] {background: #16181c; border-color: #5566a0;}
.st-key-sb_order .stButtonGroup button:is([aria-checked="true"], [data-selected="true"]) {background: #2b4a78; border-color: #4aa3ff;}
.st-key-sb_order .stButtonGroup button:is([aria-checked="true"], [data-selected="true"]) p {color: #fff;}
.st-key-sb_order div[data-testid="stExpander"] details {background: #050b2c; border-color: #5566a0;}
.st-key-sb_order div[data-testid="stExpander"] summary {background: #121c55;}
.st-key-sb_order [data-testid="stElementContainer"]:has(h3), .st-key-sb_order [data-testid="stMarkdownContainer"]:has(h3) {overflow: visible; margin-bottom: 0 !important;}

/* sidebar watchlist */
.brand {margin: 0 0 10px; padding-bottom: 8px; border-bottom: 1px solid #23272e;}
.brand .name {color: #e6e8eb; font-weight: 700; font-size: 1.05rem;}
.brand .name b {color: #d81222;}
.brand .tag {color: #7b8494; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;}
.board {width: 100%; border-collapse: collapse; font-size: .82rem; font-variant-numeric: tabular-nums;
        background: #08090b; border: 1px solid #23272e;}
.board th {color: #7b8494; font-weight: 700; text-align: right; padding: 2px 6px; background: #15181d;
           border-bottom: 1px solid #23272e; font-size: .76rem;}
.board th:first-child, .board td:first-child {text-align: left;}
.board td {padding: 1px 6px; text-align: right; font-weight: 600; border-bottom: 1px solid #121418; border-right: 1px solid #121418;}
.board tr:hover td {background: #1a2433;}
.board .hdr {display: flex; justify-content: space-between; padding: 4px 6px; color: #e6e8eb; font-weight: 700;
             background: #15181d; font-size: .84rem;}
.pill {color: white; padding: 2px 8px; border-radius: 2px; font-weight: 700; font-size: .8rem;}
</style>""", unsafe_allow_html=True)

IB.css()


def tick(price, exch):
    if exch != "hose":
        return .1
    return .01 if price < 10 else .05 if price < 50 else .1


def price_limits(d, exch):
    """Reference / ceiling / floor in 1,000 VND. UPCoM reference = previous session VWAP."""
    prev = d.iloc[-2]
    ref = prev["close"]
    if exch == "upcom" and pd.notna(prev.get("avg")):
        ref = round(prev["avg"] / .1) * .1
    t, b = tick(ref, exch), BAND[exch]
    return ref, np.floor(ref * (1 + b) / t + 1e-6) * t, np.ceil(ref * (1 - b) / t - 1e-6) * t


def board_color(price, ref, ceil=None, floor=None):
    """Price colour by FireAnt convention."""
    if ceil is not None and price >= ceil - 1e-6:
        return CEIL
    if floor is not None and price <= floor + 1e-6:
        return FLOOR
    if abs(price - ref) < 1e-6:
        return REF
    return UP if price > ref else DOWN


def fmt_vol(v):
    return f"{v / 1e6:.1f}m" if v >= 1e6 else f"{v / 1e3:.1f}k" if v >= 1e3 else f"{v:.0f}"


# ------------------------------------------------------------------ cached loaders
@st.cache_data(ttl=3600, show_spinner=False)
def load_stock(sym):
    h = D.history(sym)
    return h, D.profile(sym), D.ratios_ttm(sym)


@st.cache_data(ttl=3600, show_spinner=False)
def load_index():
    return D.history("VNINDEX")


@st.cache_data(ttl=1800, show_spinner=False)
def load_news(sym, name):
    return pd.concat([D.news_vietcap(sym), D.news_google(sym, name)], ignore_index=True)


@st.cache_resource(show_spinner="Loading forecast model…")
def get_predictor(model_name):
    return F.load_kronos(model_name)


@st.cache_data(show_spinner=False)
def run_forecast(sym, last_date, horizon, lookback, paths, windows, model_name, use_kronos):
    h, _, _ = load_stock(sym)
    pred = get_predictor(model_name)[0] if use_kronos else None
    fc = F.forecast(h, horizon, lookback, paths, pred)
    bt, summ = F.backtest(h, horizon, lookback, windows, max(3, paths // 2), pred)
    return fc, bt, summ


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def ml_table():
    """Latest ML ranker scores for the whole universe (~125 stocks), or (None, error)."""
    try:
        booster = lgb.Booster(model_file=os.path.join(FE.MODEL_DIR, "ranker.txt"))
        raw = FE.load_all(FE.universe())
        return FE.score_latest(raw, load_index(), booster), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def ml_backtest():
    try:
        with open(os.path.join(FE.MODEL_DIR, "backtest.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("<div class='brand'><div class='name'><b>e</b>nguyen</div>"
                    "<div class='tag'>Vietnam transport & ports</div></div>", unsafe_allow_html=True)
board_slot = st.sidebar.container()  # filled with the price board once data is loaded
group = st.sidebar.selectbox("Stock group", list(A.GROUPS))
extra = st.sidebar.text_input("Add tickers (comma separated)", "")
symbols = list(dict.fromkeys(A.GROUPS[group] + [s.strip().upper() for s in extra.split(",") if s.strip()]))

with st.sidebar.expander("Score weights", expanded=False):
    weights = {k: st.slider(k, 0, 50, v, 5) for k, v in A.DEFAULT_WEIGHTS.items()}

with st.sidebar.expander("Macro assumptions (-2 … +2)", expanded=False):
    st.caption("Editable views – set them to your own macro outlook. Sensitivities per sub-sector are in the Macro tab.")
    macro = {k: st.slider(lbl, -2.0, 2.0, dv, 0.5, help=hp) for k, (lbl, dv, hp) in A.MACRO_FACTORS.items()}

with st.sidebar.expander("Forecast settings", expanded=True):
    model_name = st.selectbox("Model size", list(F.TOKENIZERS), index=1,
                              format_func=lambda m: m.split("-")[-1].capitalize())
    horizon = st.slider("Horizon (trading days)", 5, 60, 20, 5)
    lookback = st.slider("Lookback (days of context)", 120, 512, 400, 20)
    paths = st.slider("Sample paths", 1, 10, 5)
    windows = st.slider("Backtest windows", 2, 10, 4)
    use_kronos = st.toggle("Full model (off = quick estimate)", True)

if use_kronos:
    predictor, kerr = get_predictor(model_name)
    if predictor is None:
        st.sidebar.info("Full forecast model unavailable here; using the quick estimate.")
        use_kronos = False

# ------------------------------------------------------------------ build universe table
idx = load_index()
market = D.market_regime(idx)
if "fc" not in st.session_state:
    st.session_state.fc = {}  # sym -> (fc, bt, summary) from explicit Kronos runs
with st.spinner("Scoring ~125 VN stocks with the ML ranker (first load ≈ 30 s)…"):
    ml, ml_err = ml_table()
if ml_err:
    st.sidebar.warning(f"ML ranker unavailable → neutral ML score.\n\n{ml_err}")


def evaluate(sym):
    h, prof, rat = load_stock(sym)
    if h.empty or len(h) < 30:  # newly listed tickers (e.g. ULG) get partial TA
        return None
    d = A.add_indicators(h)
    snap = A.ta_snapshot(d)
    fa = D.fa_dict(rat, prof, snap["close"])
    sub = A.UNIVERSE.get(sym, ("", "logistics"))[1]
    key = (sym, model_name, horizon, use_kronos)
    if key in st.session_state.fc:
        fc, _, summ = st.session_state.fc[key]
    else:  # quick statistical estimate for screening; run Kronos via buttons
        fc, summ = F.forecast(h, horizon, lookback, 200, None), {}
    scores, why = {}, {}
    scores["FA"], why["FA"] = A.score_fa(fa)
    scores["TA"], why["TA"] = A.score_ta(snap)
    scores["Macro"], why["Macro"] = A.score_macro(sub, macro, market)
    scores["ML"], why["ML"] = A.score_ml(ml.loc[sym] if ml is not None and sym in ml.index else None)
    scores["Forecast"], why["Forecast"] = A.score_forecast(fc["exp_ret"], summ.get("hit_rate"), "Forecast", horizon)
    scores["Liquidity"], why["Liquidity"] = A.score_liquidity(snap["value20"])
    total = A.composite(scores, weights)
    tp = prof.get("targetPrice")
    grp = str(prof.get("comGroupCode", "")).lower()
    exch = "hnx" if "hnx" in grp else "upcom" if "upcom" in grp else "hose"
    ref, ceil, floor = price_limits(d, exch)
    return {"sym": sym, "name": prof.get("enOrganShortName") or A.UNIVERSE.get(sym, (sym,))[0], "sub": sub,
            "src": h.attrs.get("source", "?"), "srcs": h.attrs.get("sources", []),
            "fixed": h.attrs.get("fixed_days", 0), "spread": h.attrs.get("last_spread", np.nan), "exch": exch, "ref": ref, "ceil": ceil, "floor": floor,
            "color": board_color(snap["close"], ref, ceil, floor),
            "d": d, "snap": snap, "fa": fa, "rat": rat, "prof": prof, "fc": fc, "summ": summ,
            "scores": scores, "why": why, "total": total, "rating": A.rating(total),
            "chg_1d": snap["close"] / ref - 1,
            "upside": (tp / 1000 / snap["close"] - 1) if tp else np.nan}


with st.spinner(f"Loading {len(symbols)} stocks…"):
    res = {s: r for s in symbols if (r := evaluate(s))}

missing = [s for s in symbols if s not in res]
if missing:
    st.sidebar.warning("No/short price data: " + ", ".join(missing))
if res:
    split ={s: r["spread"] for s, r in res.items() if pd.notna(r["spread"]) and r["spread"] > D.TOLERANCE}
    if split:
        st.sidebar.warning("Sources disagree on the latest price: "
                           + ", ".join(f"{s} ({v:.1%})" for s, v in sorted(split.items(), key=lambda x: -x[1])))
else:
    st.error("Could not load prices. Try again in a minute.")
    st.stop()


if res:  # FireAnt-style watchlist board, sorted by % change like the original
    rows_html = "".join(
        f"<tr style='color:{r['color']}'><td>{r['sym']}</td>"
        f"<td>{r['snap']['close']:.2f}</td><td>{r['chg_1d']:+.2%}</td>"
        f"<td style='color:#d1d4dc'>{fmt_vol(r['d']['volume'].iloc[-1])}</td></tr>"
        for r in sorted(res.values(), key=lambda r: -r["chg_1d"]))
    avg = np.mean([r["chg_1d"] for r in res.values()])
    board_slot.markdown(
        f"<div class='hdr board' style='display:flex;justify-content:space-between;padding:4px 6px;font-weight:600'>"
        f"<span>{group}</span><span style='color:{board_color(avg, 0)}'>{avg:+.2%}</span></div>"
        f"<table class='board'><tr><th>Ticker</th><th>Price</th><th>Chg</th><th>Vol</th></tr>{rows_html}</table>",
        unsafe_allow_html=True)


def rating_color(r):
    return {"STRONG BUY": "#15803d", "BUY": "#22c55e", "HOLD": "#eab308", "REDUCE": "#f97316", "SELL": "#dc2626"}[r]


def reasons_md(items):
    icon = {"+": ":green[▲]", "-": ":red[▼]", "~": ":orange[•]"}
    return "\n".join(f"- {icon[s]} {t}" for s, t in items)


# ------------------------------------------------------------------ header
avg1d = np.mean([r["chg_1d"] for r in res.values()]) if res else 0
n_up = sum(r["chg_1d"] > 1e-9 for r in res.values())
n_dn = sum(r["chg_1d"] < -1e-9 for r in res.values())
traded = sum(r["snap"]["close"] * r["d"]["volume"].iloc[-1] for r in res.values()) / 1e6   # bn VND


def _q(label, value, chg=None, color=None):
    c = f" style='color:{color}'" if color else ""
    return (f"<div class='q'><span class='ql'>{label}</span><span class='qv'{c}>{value}</span>"
            + (f"<span class='qc'{c}>{chg}</span>" if chg else "") + "</div>")


idx_chg = idx["close"].iloc[-1] / idx["close"].iloc[-2] - 1 if idx is not None and len(idx) > 1 else 0
strip = (_q("VN-INDEX", f"{market['close']:,.2f}" if market else "–", f"{idx_chg:+.2%}", board_color(idx_chg, 0))
         + _q("3M", f"{market['ret_3m']:+.1%}" if market else "–", None,
              board_color(market["ret_3m"], 0) if market else None)
         + _q(group.upper(), f"{avg1d:+.2%}", None, board_color(avg1d, 0))
         + _q("ADV / DEC", f"<span style='color:{UP}'>{n_up}</span> / <span style='color:{DOWN}'>{n_dn}</span>")
         + _q("VALUE", f"{traded:,.0f} bn")
         + _q("STOCKS", f"{len(res)}")
         + f"<div class='q qt'>{pd.Timestamp.now(tz='Asia/Ho_Chi_Minh'):%d %b %Y %H:%M} ICT</div>")
st.markdown(f"<div class='qstrip'>{strip}</div>", unsafe_allow_html=True)

tab_rank, tab_stock, tab_ml, tab_fc, tab_macro, tab_news, tab_proj, tab_plan, tab_vol = st.tabs(
    ["Ranking", "Stock detail", "ML ranking", "Forecast & backtest", "Macro", "News", "Projects", "Port plan", "Container volume"])

# Needs no downloads, so it is drawn first instead of waiting for the tabs before it.
with tab_plan:
    PP.render(symbols)
with tab_vol:
    VT.render()

# ------------------------------------------------------------------ ranking
with tab_rank:
    rows = []
    for r in sorted(res.values(), key=lambda r: -r["total"]):
        s, fa = r["snap"], r["fa"]
        rows.append({"Ticker": r["sym"], "Name": r["name"], "Type": r["sub"], "Price": s["close"],
                     "1D": r["chg_1d"], "1M": s["ret_1m"], "3M": s["ret_3m"], "1Y": s["ret_1y"],
                     "P/E": fa.get("pe"), "P/B": fa.get("pb"), "ROE": fa.get("roe"), "D/E": fa.get("de"),
                     "Div yld": fa.get("div_yield"), "RSI": s["rsi"], "Value20 (bn)": s["value20"] / 1e9,
                     **{k: round(v) for k, v in r["scores"].items()},
                     f"Fcst {horizon}d": r["fc"]["exp_ret"], "Analyst upside": r["upside"],
                     "SCORE": round(r["total"], 1), "Rating": r["rating"]})
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        pct = ["1D", "1M", "3M", "1Y", "ROE", "Div yld", f"Fcst {horizon}d", "Analyst upside"]
        sty = (tbl.style.format({**{c: "{:+.1%}" for c in pct}, "Price": "{:.2f}", "P/E": "{:.1f}", "P/B": "{:.2f}",
                                 "D/E": "{:.2f}", "RSI": "{:.0f}", "Value20 (bn)": "{:,.1f}", "SCORE": "{:.1f}"},
                                na_rep="–")
               .map(lambda v: f"color:{UP if v >= 60 else REF if v >= 45 else DOWN};font-weight:600",
                    subset=list(A.DEFAULT_WEIGHTS) + ["SCORE"])
               .map(lambda v: f"color:{UP if v > 0 else DOWN if v < 0 else REF}" if isinstance(v, float) else "",
                    subset=["1M", "3M", "1Y", f"Fcst {horizon}d"])
               .apply(lambda col: [f"color:{res[t]['color']};font-weight:600" for t in tbl["Ticker"]],
                      subset=["Price", "1D"])
               .map(lambda v: "color:#e8eaed;font-weight:700", subset=["Ticker"])
               .map(lambda v: f"background-color:{rating_color(v)};color:white;font-weight:600", subset=["Rating"]))
        st.dataframe(sty, use_container_width=True, hide_index=True, height=26 * len(tbl) + 38, row_height=26)

        fig = go.Figure(go.Bar(x=tbl["Ticker"], y=tbl["SCORE"], text=[f"{v:.0f}" for v in tbl["SCORE"]], textposition="outside",
                               marker=dict(color=[rating_color(x) for x in tbl["Rating"]], line_width=0), customdata=tbl["Rating"],
                               textfont=dict(color=IB.TEXT), hovertemplate="%{x}: %{y:.1f} · %{customdata}<extra></extra>"))
        IB.style(fig, 250, right=36, bargap=.55)
        fig.update_yaxes(side="right", range=[0, 105], tickvals=[0, 25, 50, 75, 100])
        IB.figure_card("Composite score", fig, "rank",
                       items=[(x, rating_color(x), str(n)) for x, n in tbl["Rating"].value_counts(sort=False).items()])
        st.caption("Forecast column is a quick screening estimate until you run the full forecast "
                   "(button below or per stock in the Forecast tab). Prices in 1,000 VND.")

        if st.button(f"Run forecast + backtest for all {len(res)} stocks", disabled=not use_kronos):
            bar = st.progress(0.0)
            for i, sym in enumerate(res):
                bar.progress(i / len(res), text=f"Forecasting {sym}")
                h = res[sym]["d"]
                st.session_state.fc[(sym, model_name, horizon, use_kronos)] = run_forecast(
                    sym, str(h["time"].iloc[-1]), horizon, lookback, paths, windows, model_name, True)
            bar.progress(1.0, text="Done")
            st.rerun()

# ------------------------------------------------------------------ stock detail
with tab_stock:
    if not res:
        st.stop()
    sym = st.selectbox("Ticker", list(res), key="detail_sym")
    r = res[sym]
    d, s, fa, prof = r["d"], r["snap"], r["fa"], r["prof"]
    st.subheader(f"{sym} — {prof.get('enOrganName') or r['name']}")
    st.markdown(f"<span style='background:{rating_color(r['rating'])};color:white;padding:2px 8px;border-radius:2px;"
                f"font-weight:600;font-size:.8rem'>{r['rating']} · {r['total']:.1f}/100</span> &nbsp; "
                f"<span style='color:#7b8494;font-size:.85rem'>{r['sub']} · {prof.get('sector', '–')}</span>",
                unsafe_allow_html=True)
    m = st.columns(6)
    m[0].metric("Price", f"{s['close']:.2f}", f"{r['chg_1d']:+.2%}")
    m[1].metric("52W range", f"{s['lo52']:.1f} – {s['hi52']:.1f}", f"{s['from_hi52']:+.1%} from high")
    m[2].metric("Market cap", f"{fa.get('market_cap_bn', np.nan):,.0f} bn" if fa else "–")
    m[3].metric("Volatility (ann.)", f"{s['volatility']:.0%}")
    tp = prof.get("targetPrice")
    m[4].metric("Analyst target", f"{tp / 1000:.1f}" if tp else "–",
                f"{r['upside']:+.1%} ({prof.get('rating', '')})" if tp else None)
    m[5].metric("Foreign own.", f"{prof.get('foreignerPercentage', 0):.1%}" if prof.get("foreignerPercentage") else "–")

    # --- chart
    C.render(d, sym, fc=r["fc"], height=720, default_range="1Y", key="detail")
    st.caption("Drag to pan, scroll to zoom · toggle indicators in the toolbar · ⚙ changes their settings "
               f"(saved in your browser) · Forecast {horizon} sessions, dotted lines = P10/P90.")

    # --- bull / bear case, adjustable view and the two bots
    TH.render(r, res)

    # --- scorecard
    st.markdown("### Scorecard & reasons")
    cols = st.columns(len(r["scores"]))
    for col, (k, sc) in zip(cols, r["scores"].items()):
        col.metric(f"{k} (w={weights[k]})", f"{sc:.0f}/100")
        with col.expander("Why", expanded=True):
            st.markdown(reasons_md(r["why"][k]))
    # --- fundamentals
    st.markdown(f"### Key ratios (TTM, {fa.get('period', 'n/a')})")
    if fa:
        labels = {"pe": "P/E", "pb": "P/B", "ps": "P/S", "ev_ebitda": "EV/EBITDA", "gross_margin": "Gross margin", "net_margin": "Net margin", "de": "Debt/Equity",
                  "current_ratio": "Current ratio", "quick_ratio": "Quick ratio", "cash_cycle": "Cash cycle (days)",
                  "asset_turnover": "Asset turnover", "div_yield": "Dividend yield"}
        pct_keys = A.PCT_KEYS | {"roic"}
        grid = st.columns(6)
        for i, (k, lb) in enumerate(labels.items()):
            val = fa.get(k)
            grid[i % 6].metric(lb, "n/a" if val is None or pd.isna(val) else f"{val:.1%}" if k in pct_keys else f"{val:.2f}")
        rat = r["rat"].copy()
        rat.index = pd.PeriodIndex(rat["period"].str.replace("-", ""), freq="Q").to_timestamp()
        rat = rat[~rat.index.duplicated(keep="last")].sort_index()
        qtr = lambda x: f"Q{x.quarter} {x.year}"
        opt = dict(ranges={"1Y": 12, "3Y": 36, "5Y": 60, "All": None}, default="5Y", day=qtr, tick=lambda x: f"Q{x.quarter} {x:%y}")
        pos = lambda k: rat[k].where(rat[k] > 0)
        vol = np.log(d.set_index("time")["close"]).diff()
        vol = {f"{n} Day": vol.rolling(n).std() * np.sqrt(252) for n in (30, 50, 100)}
        g1, g2 = st.columns(3), st.columns(3)
        with g1[0]:
            IB.card("Profitability", {
                "Returns": {"series": {"ROE": rat["roe"], "ROA": rat["roa"], "ROIC": rat["roic"]}, "fmt": IB.pct},
                "Margins": {"series": {"Gross": rat["grossMargin"], "EBIT": rat["ebitMargin"],
                                       "Net": rat["afterTaxProfitMargin"]}, "fmt": IB.pct}}, "prof", **opt)
        with g1[1]:
            IB.card("Valuation", {n: {"series": {n: pos(k)}} for n, k in (
                ("P/E", "pe"), ("P/B", "pb"), ("P/S", "ps"), ("EV/EBITDA", "evToEbitda"))}, "val", **opt)
        with g1[2]:
            IB.card("Revenue & Earnings", {"TTM, bn VND": {"series": {
                "Revenue": rat["ttm_revenue"] / 1e9, "Earnings": rat["ttm_earnings"] / 1e9}, "fmt": IB.whole, "bars": True}}, "rev", **opt)
        with g2[0]:
            IB.card("Growth, TTM YoY", {"YoY": {"series": {"Revenue": rat["rev_growth"], "Earnings": rat["eps_growth"]},
                                                "fmt": IB.signed}}, "gro", **opt)
        with g2[1]:
            IB.card("Balance Sheet", {
                "Debt / Equity": {"series": {"Debt / Equity": rat["debtToEquity"]}},
                "Liquidity": {"series": {"Current ratio": rat["currentRatio"], "Quick ratio": rat["quickRatio"]}}}, "bal", **opt)
        with g2[2]:
            IB.card("Historical Volatility", {"Daily": {"series": vol, "fmt": IB.pct}}, "hv",
                    ranges={"3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "All": None}, default="1Y")
    else:
        st.warning("No fundamental data for this ticker.")

    # --- company announcements with short summaries
    st.markdown("### Company announcements")
    NT.render_stock(sym)

    # --- port projects this company builds or competes with
    PT.render_stock(sym)

    # --- news
    st.markdown("### News")
    nw = load_news(sym, prof.get("viOrganShortName", ""))
    if nw.empty:
        st.write("No news found.")
    else:
        nw = nw.drop_duplicates("title").sort_values("date", ascending=False).head(20)
        st.markdown("\n".join(f"- `{row.date}` [{row.title}]({row.link}) — *{row.source}*" for row in nw.itertuples()))

# ------------------------------------------------------------------ forecast & backtest
with tab_fc:
    traded = {s: float((r["d"]["close"] * r["d"]["volume"]).tail(60).mean()) for s, r in res.items()}
    sym_f = st.selectbox("Ticker", list(res), index=list(res).index(max(traded, key=traded.get)), key="fc_sym")
    rf = res[sym_f]
    SB.render(sym_f, res, load_index())
    st.markdown("### Price forecast")
    st.caption(f"Horizon {horizon} sessions · lookback {lookback} · {paths} paths · {windows} backtest windows. "
               "The model samples possible future price paths from the recent candles.")
    if st.button(f"Run forecast + backtest for {sym_f}", type="primary"):
        with st.spinner("Forecasting… (takes a few seconds per path)"):
            out = run_forecast(sym_f, str(rf["d"]["time"].iloc[-1]), horizon, lookback, paths, windows,
                               model_name, use_kronos)
        st.session_state.fc[(sym_f, model_name, horizon, use_kronos)] = out
        st.rerun()

    key = (sym_f, model_name, horizon, use_kronos)
    if key in st.session_state.fc:
        fc, bt, summ = st.session_state.fc[key]
        last = rf["snap"]["close"]
        k = st.columns(5)
        k[0].metric("Expected return", f"{fc['exp_ret']:+.1%}", f"target {fc['mean'][-1]:.2f}", delta_color="off")
        k[1].metric("P10 / P90 at horizon", f"{fc['low'][-1]:.2f} / {fc['high'][-1]:.2f}")
        if summ:
            k[2].metric("Direction hit-rate", f"{summ['hit_rate']:.0%}")
            k[3].metric("MAPE vs naive", f"{summ['mape']:.1%}", f"{summ['mape'] - summ['naive_mape']:+.1%} vs random-walk",
                        delta_color="inverse")
            k[4].metric("P10–P90 coverage", f"{summ['band_coverage']:.0%}")
        C.render(rf["d"], sym_f, fc=fc, paths=True, height=600, default_range="6M", key="forecast")

        # reasoning
        s = rf["snap"]
        trend = "up-trend" if s["close"] > s["ma50"] else "down-trend"
        beats = summ and summ["mape"] < summ["naive_mape"]
        st.markdown(f"""**Why this forecast?**
- The model sees the last {lookback} candles: the stock is in a **{trend}** (price {s['close']:.2f} vs MA50 {s['ma50']:.2f}),
  3-month return {s['ret_3m']:+.1%}, annualised volatility {s['volatility']:.0%} → the P10–P90 band spans
  {(fc['high'][-1] - fc['low'][-1]) / last:.0%} of price.
- {sum(p[-1] > last for p in fc['paths'])}/{len(fc['paths'])} sampled paths finish above today's close.
- Backtest: {'the model **beat** the random-walk benchmark' if beats else 'the model did **not** beat a random-walk benchmark'} —
  {'its signal gets more weight in the Forecast score.' if summ and summ['hit_rate'] >= .55 else 'so its signal is down-weighted in the Forecast score.'}
""")
        if not bt.empty:
            st.markdown("**Backtest windows** (forecast made at *start*, compared with what actually happened)")
            st.dataframe(bt.style.format({"last_close": "{:.2f}", "pred_end": "{:.2f}", "actual_end": "{:.2f}",
                                          "pred_ret": "{:+.1%}", "actual_ret": "{:+.1%}", "mape": "{:.1%}",
                                          "naive_mape": "{:.1%}"}), use_container_width=True, hide_index=True, row_height=26)
    else:
        st.info("Press the button to run the forecast and its rolling backtest for this ticker.")

# ------------------------------------------------------------------ macro
with tab_ml:
    st.markdown(f"""**Cross-sectional ML ranker** — a LightGBM model that ranks ~{len(ml) if ml is not None else 120} liquid
Vietnamese stocks (VN100 + transport/ports) by their expected return over the next **{FE.HORIZON} sessions** relative to
each other. Inputs: momentum & technicals, **foreign net buying / ownership change**, **earnings growth & acceleration**,
live valuation (E/P, B/P, S/P) and quality (ROE, margins, leverage). Fundamentals are used only after they would have been
published. Score = % of the universe the stock is predicted to beat.""")
    if ml is None:
        st.warning(f"ML scores unavailable: {ml_err}")
    else:
        g = ml.loc[[s for s in res if s in ml.index]].copy()
        g["Ticker"] = g.index
        g["ML score"] = g["ml_score"].round(0)
        g["Main drivers"] = g["why"].map(lambda w: " · ".join(("▲ " if s == "+" else "▼ ") + t for s, t in w[:3]))
        g.loc[~g["investable"], "Main drivers"] = "Too illiquid for the model (< 1 bn VND/day)"
        g = g.sort_values("ML score", ascending=False, na_position="last")
        st.markdown(f"##### {group} — ranked by ML score (data as of {ml['date'].iloc[0]:%d/%m/%Y})")
        st.dataframe(g[["Ticker", "ML score", "Main drivers"]].style.format({"ML score": "{:.0f}"}, na_rep="–")
                     .map(lambda v: f"color:{UP if v >= 60 else REF if v >= 40 else DOWN};font-weight:700"
                          if isinstance(v, float) and not pd.isna(v) else "", subset=["ML score"]),
                     use_container_width=True, hide_index=True, row_height=26)
        with st.expander("Top 15 across the whole ML universe"):
            top = ml[ml["investable"]].sort_values("ml_score", ascending=False).head(15)
            st.dataframe(pd.DataFrame({"Ticker": top.index, "ML score": top["ml_score"].round(0),
                                       "Main drivers": top["why"].map(lambda w: " · ".join(t for _, t in w[:2]))}),
                         use_container_width=True, hide_index=True, row_height=26)

    bt = ml_backtest()
    if bt:
        st.markdown(f"### Walk-forward backtest (retrained monthly, tested {bt['test_start'][:7]} → "
                    f"{bt['generated'][:7]}, {bt['universe_size']} stocks)")
        names = {"ml": "ML ranker", "momentum": "Momentum 12-1", "kronos": "Forecast model"}
        rows = []
        for key, v in bt["results"].items():
            scope, mth, window = key.split("|")
            s = v["summary"]
            if s:
                rows.append({"Universe": "All ~120" if scope == "all" else "Transport/ports", "Method": names[mth],
                             "Period": "Full test" if window == "full" else "Forecast window", "Months": s["months"],
                             "Rank IC": s["mean_ic"], "IC t-stat": s["ic_t"], "IC > 0": s["pct_ic_pos"],
                             "Top-quintile excess / mo": s["top_excess_m"], "Q5 − Q1 / mo": s["spread_m"]})
        st.dataframe(pd.DataFrame(rows).style.format(
            {"Rank IC": "{:+.3f}", "IC t-stat": "{:+.1f}", "IC > 0": "{:.0%}", "Top-quintile excess / mo": "{:+.2%}",
             "Q5 − Q1 / mo": "{:+.2%}"}), use_container_width=True, hide_index=True, row_height=26)
        st.caption("Rank IC = correlation between the predicted ranking and the realised 20-day return ranking each "
                   "month (0 = no skill; +0.03–0.05 is useful in practice). t-stat above ~2 means unlikely to be luck. "
                   "Top-quintile excess = return of the top 20% picks minus the average stock.")

        c1, c2 = st.columns(2)
        ser = {}
        for mth in ("ml", "momentum", "kronos"):
            for window in ("full", "kronos_window"):
                v = bt["results"].get(f"all|{mth}|{window}")
                if v and v["series"] and (window == "full" or mth == "kronos"):
                    sr = pd.DataFrame(v["series"])
                    ser[names[mth]] = pd.Series(sr["cum_top_excess"].values, index=pd.to_datetime(sr["date"]))
        with c1:
            IB.card("Cumulative Excess Return, Top Quintile", {"All": {"series": ser, "fmt": IB.signed}}, "mlbt",
                    height=290, day="%b %Y")
        imp = pd.Series(bt.get("importance", {})).head(12)
        with c2:
            IB.figure_card("What the Model Relies On", IB.hbars([FE.FEATURES.get(k, k) for k in imp.index], list(imp.values), IB.pct,
                                                                height=330), "mlimp", items=[("Share of gain", IB.BLUE, "")])
        st.caption("Retrain locally with `python train_ranker.py --kronos 24`, then push models/ to GitHub.")

with tab_macro:
    st.markdown("Macro score = sector sensitivity × your macro view (sidebar) + VN-Index regime (MA200 & 3M trend).")
    sens = pd.DataFrame(A.SENSITIVITY).T.rename(columns={k: v[0] for k, v in A.MACRO_FACTORS.items()})
    st.dataframe(sens.style.background_gradient(cmap="RdYlGn", vmin=-1, vmax=1).format("{:+.1f}"),
                 use_container_width=True)
    if not idx.empty:
        px_ = idx.set_index("time")["close"]
        lr = np.log(px_).diff()
        c1, c2 = st.columns(2)
        rng = dict(ranges={"3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "All": None}, default="1Y", height=230)
        with c1:
            IB.card("VN-Index", {"Level": {"series": {"VN-Index": px_, "50 Day": px_.rolling(50).mean(),
                                                      "200 Day": px_.rolling(200).mean()}, "fmt": IB.whole}}, "vni", **rng)
        with c2:
            IB.card("VN-Index Historical Volatility", {"Daily": {"series": {
                f"{n} Day": lr.rolling(n).std() * np.sqrt(252) for n in (30, 50, 100)}, "fmt": IB.pct}}, "vnihv", **rng)
    st.markdown("""**Macro checklist for Vietnamese ports & shipping**
- **Trade volumes** – monthly GSO export/import data; container throughput at Hai Phong / Cai Mep.
- **Freight rates** – Drewry WCI / SCFI (container), Baltic Dirty/Clean Tanker (PVT, VTO, VIP, PJT).
- **Rates & FX** – SBV policy rate, USD/VND; ports/shipping earn partly in USD.
- **Tariffs** – US reciprocal tariffs / trans-shipment rules hit export volumes.
- **FDI & industrial parks** – northern FDI (Hai Phong, Quang Ninh) feeds GMD, PHP, VSC, CQN, DXP.
- **Infrastructure** – Lach Huyen terminals, Cai Mep–Thi Vai, Lien Chieu (CDN), port tariff floor changes.""")

# News last: its first fetch takes ~10 s and would otherwise hold up the other tabs.
with tab_news:
    NT.render(symbols)

with tab_proj:
    PT.render(symbols)

st.caption("News from Vietnamese press RSS & Google News. Scores are rule-based and for research only "
           "— not investment advice.")
