"""Bull / bear case for one stock, an adjustable overall view, and two rule-based 'bots' that argue
the view towards what the evidence supports.

Every point is built from the stock's own fundamentals (TTM ratios and their history), its peers in the
selected group, the analyst target and a little market context. Each point has a side, a topic and a
weight (1 = minor, 2 = solid, 3 = major). The evidence view is the weighted balance of the points the
user keeps; the bots argue from the strongest points and rebut each other on related topics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

VIEWS = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
LABEL = {-2.0: "Strong bear", -1.5: "Bear", -1.0: "Bear", -0.5: "Lean bear", 0.0: "Neutral",
         0.5: "Lean bull", 1.0: "Bull", 1.5: "Bull", 2.0: "Strong bull"}
TOPIC = {"valuation": "Valuation", "profitability": "Profitability", "growth": "Growth",
         "balance": "Balance sheet", "income": "Dividend", "street": "Analysts", "market": "Market"}
# which topics can answer a point on a given topic
COUNTER = {"valuation": ["growth", "profitability", "balance"], "growth": ["valuation", "balance"],
           "profitability": ["balance", "valuation", "growth"], "balance": ["profitability", "income"],
           "income": ["growth", "balance"], "street": ["valuation", "growth"], "market": ["valuation", "growth"]}
BULL_C, BEAR_C = "#00c076", "#ff3b4e"


def _ok(x):
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def _lc(t: str) -> str:
    """Lower-case the first letter for mid-sentence use, but keep acronyms (P/E, ROE) as they are."""
    return t if len(t) > 1 and (t[1].isupper() or t[1] == "/") else t[:1].lower() + t[1:]


def view_label(v: float) -> str:
    return LABEL[min(VIEWS, key=lambda x: abs(x - v))]


def _hist(rat: pd.DataFrame, col: str, n: int = 12) -> pd.Series:
    if rat is None or rat.empty or col not in rat:
        return pd.Series(dtype=float)
    return pd.to_numeric(rat[col], errors="coerce").tail(n).dropna()


def _ago(rat, col, q=4):
    h = _hist(rat, col, q + 1)
    return float(h.iloc[0]) if len(h) > q else np.nan


def peer_medians(res: dict, sym: str) -> dict:
    rows = [r["fa"] for s, r in res.items() if s != sym and r.get("fa")]
    out = {}
    for k in ("pe", "pb", "roe", "net_margin", "de", "rev_growth"):
        v = pd.Series([f.get(k) for f in rows], dtype=float)
        if k in ("pe", "pb"):
            v = v[(v > 0) & (v < 80)]
        out[k] = float(v.median()) if v.notna().sum() >= 3 else np.nan
    return out


def build_case(r: dict, res: dict) -> list[dict]:
    f, rat, s, sym = r.get("fa") or {}, r.get("rat"), r["snap"], r["sym"]
    peer = peer_medians(res, sym)
    pts = []

    def add(side, topic, w, text):
        pts.append({"id": f"{topic}{len(pts)}", "side": side, "topic": topic, "w": w, "text": text})

    pe, pb, roe = f.get("pe"), f.get("pb"), f.get("roe")
    # ---- valuation
    if _ok(pe) and pe > 0:
        if _ok(peer["pe"]):
            gap = pe / peer["pe"] - 1
            if gap < -.2:
                add("bull", "valuation", 2, f"P/E {pe:.1f}x is {-gap:.0%} below the peer median ({peer['pe']:.1f}x)")
            elif gap > .25:
                add("bear", "valuation", 2, f"P/E {pe:.1f}x is {gap:.0%} above the peer median ({peer['pe']:.1f}x)")
        h = _hist(rat, "pe")
        h = h[(h > 0) & (h < 80)]
        if len(h) >= 6:
            med = float(h.median())
            if pe < .85 * med:
                add("bull", "valuation", 1, f"P/E is below its own 3-year median ({med:.1f}x)")
            elif pe > 1.2 * med:
                add("bear", "valuation", 1, f"P/E is above its own 3-year median ({med:.1f}x)")
    elif _ok(pe) and pe <= 0:
        add("bear", "valuation", 3, "Loss-making over the last 12 months, so there are no earnings to value")
    if _ok(pb) and pb > 0 and _ok(roe):
        if pb < 1 and roe > .08:
            add("bull", "valuation", 2, f"Trades below book value (P/B {pb:.2f}) while earning ROE {roe:.0%}")
        elif pb > 2.5 and roe < .15:
            add("bear", "valuation", 2, f"Pays {pb:.1f}x book value for an ROE of only {roe:.0%}")
    # ---- profitability
    if _ok(roe):
        if roe > .15:
            add("bull", "profitability", 2, f"High return on equity: ROE {roe:.0%}"
                + (f" vs peers {peer['roe']:.0%}" if _ok(peer["roe"]) else ""))
        elif roe < .08:
            add("bear", "profitability", 2, f"Weak return on equity: ROE {roe:.0%}"
                + (f" vs peers {peer['roe']:.0%}" if _ok(peer["roe"]) else ""))
        r0 = _ago(rat, "roe")
        if _ok(r0) and roe - r0 > .03:
            add("bull", "profitability", 1, f"ROE improving: {r0:.0%} a year ago, {roe:.0%} now")
        elif _ok(r0) and roe - r0 < -.03:
            add("bear", "profitability", 1, f"ROE falling: {r0:.0%} a year ago, {roe:.0%} now")
    nm, nm0 = f.get("net_margin"), _ago(rat, "afterTaxProfitMargin")
    if _ok(nm) and _ok(nm0) and abs(nm - nm0) > .02:
        add("bull" if nm > nm0 else "bear", "profitability", 1,
            f"Net margin {'widening' if nm > nm0 else 'shrinking'}: {nm0:.1%} → {nm:.1%} over the year")
    # ---- growth
    rg, eg = f.get("rev_growth"), f.get("eps_growth")
    if _ok(rg):
        if rg > .10:
            add("bull", "growth", 2, f"Revenue growing {rg:.0%} year on year")
        elif rg < -.05:
            add("bear", "growth", 2, f"Revenue shrinking {rg:.0%} year on year")
    if _ok(eg):
        if eg > .15:
            add("bull", "growth", 2, f"Earnings growing {eg:.0%} year on year")
        elif eg < -.10:
            add("bear", "growth", 3 if eg < -.30 else 2, f"Earnings down {eg:.0%} year on year")
    # ---- balance sheet
    de, cr = f.get("de"), f.get("current_ratio")
    if _ok(de):
        if de < .3:
            add("bull", "balance", 1, f"Low debt: debt/equity {de:.2f}, room to fund expansion")
        elif de > 1.2:
            add("bear", "balance", 3 if de > 2 else 2, f"High leverage: debt/equity {de:.2f}")
    if _ok(cr):
        if cr < 1:
            add("bear", "balance", 1, f"Current ratio {cr:.2f}: short-term debts exceed short-term assets")
        elif cr > 2:
            add("bull", "balance", 1, f"Strong liquidity: current ratio {cr:.2f}")
    # ---- dividend
    dy = f.get("div_yield")
    if _ok(dy) and dy > .05:
        add("bull", "income", 2 if dy > .07 else 1, f"Dividend yield {dy:.1%} pays you to wait")
    # ---- analysts
    up = r.get("upside")
    if _ok(up):
        if up > .15:
            add("bull", "street", 1, f"Analyst target implies {up:+.0%} upside")
        elif up < -.05:
            add("bear", "street", 1, f"Price is already {-up:.0%} above the analyst target")
    # ---- market context (light weight: this is a fundamental view)
    if _ok(s.get("ma200")):
        if s["close"] > s["ma200"]:
            add("bull", "market", 1, "Price is above its 200-day average (uptrend)")
        else:
            add("bear", "market", 1, "Price is below its 200-day average (downtrend)")
    mac = r.get("scores", {}).get("Macro")
    if _ok(mac) and mac >= 60:
        add("bull", "market", 1, f"Macro backdrop favours {r['sub']} names (macro score {mac:.0f})")
    elif _ok(mac) and mac <= 40:
        add("bear", "market", 1, f"Macro backdrop is a headwind for {r['sub']} names (macro score {mac:.0f})")
    if _ok(s.get("value20")) and s["value20"] < 1e9:
        add("bear", "market", 1, f"Thin trading: about {s['value20'] / 1e9:.2f} bn VND a day, hard to exit")
    return pts


def evidence_view(pts: list[dict]) -> tuple[float, float]:
    """(view on the -2..+2 scale rounded to 0.5, raw balance -1..1)."""
    bull = sum(p["w"] for p in pts if p["side"] == "bull")
    bear = sum(p["w"] for p in pts if p["side"] == "bear")
    tot = bull + bear
    if tot == 0:
        return 0.0, 0.0
    bal = (bull - bear) / max(tot, 4)            # few points -> pulled towards neutral
    return float(np.clip(round(bal * 2.2 * 2) / 2, -2, 2)), bal


def targets(r: dict, res: dict) -> tuple[float, float]:
    """Bear and bull price targets from low / high multiples (own 3-year history and peers)."""
    f, rat, price = r.get("fa") or {}, r.get("rat"), r["snap"]["close"]
    peer = peer_medians(res, r["sym"])
    lo, hi = [], []
    for k in ("pe", "pb"):
        v = f.get(k)
        if not (_ok(v) and 0 < v < 80):
            continue
        base = price / v                                   # EPS or book value per share
        h = _hist(rat, k)
        h = h[(h > 0) & (h < 80)]
        pool = list(h) + ([peer[k]] if _ok(peer[k]) else [])
        if len(pool) >= 3:
            # bear: de-rate to the historical low end or 20% below today, whichever is lower (at most -50%)
            lo.append(base * float(np.clip(min(np.percentile(pool, 20), v * .8), v * .5, v * .8)))
            # bull: re-rate to the historical high end or 10% above today (at most +60%)
            hi.append(base * float(np.clip(max(np.percentile(pool, 80), v * 1.1), v * 1.1, v * 1.6)))
    if not lo:                                             # no usable multiples: use the 52-week range
        lo52, hi52 = float(r["snap"]["lo52"]), float(r["snap"]["hi52"])
        return float(np.clip(lo52, price * .5, price * .9)), float(np.clip(hi52, price * 1.1, price * 1.6))
    eg = f.get("eps_growth")
    bear = float(np.mean(lo)) * (1 + max(eg, -.3) if _ok(eg) and eg < 0 else 1)   # shrinking earnings deepen it
    return bear, float(np.mean(hi))


def _strongest(pts, side, topics=None, skip=()):
    c = [p for p in pts if p["side"] == side and p["id"] not in skip and (topics is None or p["topic"] in topics)]
    return sorted(c, key=lambda p: -p["w"])


def debate(pts: list[dict], user: float, model: float) -> list[tuple[str, str]]:
    """Messages [(speaker, text)] for the bull bot, the bear bot and the referee."""
    gap = user - model
    bulls, bears = _strongest(pts, "bull"), _strongest(pts, "bear")
    out = []

    def lead_and_reply(lead, other, lead_pts, other_pts, direction):
        if lead_pts:
            top = lead_pts[:2]
            out.append((lead, f"You are more {direction} than the evidence. " +
                        " ".join(f"{p['text']}." for p in top) +
                        (f" That is {sum(p['w'] for p in lead_pts)} points of weight on my side." if len(lead_pts) > 2 else "")))
            reply = _strongest(pts, other.lower(), COUNTER.get(top[0]["topic"]))
            if reply:
                out.append((other, f"Fair point on {TOPIC[top[0]['topic']].lower()}, but {_lc(reply[0]['text'])}. That is why I would not go all the way."))
            elif other_pts:
                out.append((other, f"I have no answer on {TOPIC[top[0]['topic']].lower()}. "
                                   f"My best point stays: {_lc(other_pts[0]['text'])}."))
            else:
                out.append((other, "I have nothing solid against that. The data leans their way."))
        else:
            out.append((lead, "I have no strong points left on my side, so I cannot argue for your view."))

    if abs(gap) <= .25:
        if bulls:
            out.append(("Bull", f"We agree. My best case: {_lc(bulls[0]['text'])}."))
        if bears:
            out.append(("Bear", f"Agreed, but watch this: {_lc(bears[0]['text'])}."))
        out.append(("Referee", f"Your view ({view_label(user)}) matches the evidence. No change needed."))
    elif gap < 0:      # user too bearish: bull pushes up
        lead_and_reply("Bull", "Bear", bulls, bears, "bearish")
        out.append(("Referee", f"The evidence points to {view_label(model)} ({model:+.1f}), you set {view_label(user)} "
                               f"({user:+.1f}). Suggest moving up to {model:+.1f}."))
    else:              # user too bullish: bear pushes down
        lead_and_reply("Bear", "Bull", bears, bulls, "bullish")
        out.append(("Referee", f"The evidence points to {view_label(model)} ({model:+.1f}), you set {view_label(user)} "
                               f"({user:+.1f}). Suggest moving down to {model:+.1f}."))
    return out


# ---------------------------------------------------------------------------------------------- UI
CSS = """<style>
.case {border:1px solid #23272e; background:#0d0f12; padding:0; margin-bottom:6px;}
.case .ch {padding:5px 10px; font-size:.75rem; font-weight:700; letter-spacing:.05em; text-transform:uppercase;
           display:flex; justify-content:space-between; border-bottom:1px solid #23272e;}
.msg {border:1px solid #23272e; border-left:3px solid var(--c); background:#0d0f12; padding:6px 10px; margin:5px 0;
      font-size:.88rem;}
.msg b {color:var(--c); font-size:.72rem; letter-spacing:.05em; text-transform:uppercase; margin-right:8px;}
.vbar {display:flex; gap:18px; flex-wrap:wrap; font-variant-numeric:tabular-nums; font-size:.88rem; margin:4px 0 2px;}
.vbar span {color:#7b8494; font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; margin-right:6px;}
</style>"""


@st.fragment
def render(r: dict, res: dict):
    """Investment view panel for one stock (reruns on its own when you change it)."""
    st.markdown(CSS, unsafe_allow_html=True)
    sym, price = r["sym"], r["snap"]["close"]
    pts = build_case(r, res)
    bear_t, bull_t = targets(r, res)

    st.markdown("### Investment view")
    if r.get("fa"):
        st.caption("Built from the stock's ratios, its own 3-year history and its peers in this group. "
                   "Targets use low / high P/E and P/B multiples. "
                   "Untick any point you disagree with; the bots then argue without it.")
    else:
        st.caption("No fundamental data for this stock, so the case uses market data only and the targets "
                   "come from the 52-week low and high (capped at −50% / +60%). Untick any point you disagree with.")
    kept = []
    cols = st.columns(2)
    for col, side, colr, tgt in ((cols[0], "bull", BULL_C, bull_t), (cols[1], "bear", BEAR_C, bear_t)):
        with col:
            mine = sorted([p for p in pts if p["side"] == side], key=lambda p: -p["w"])
            st.markdown(f"<div class='case'><div class='ch' style='color:{colr}'><span>{side} case · {len(mine)} point{'' if len(mine) == 1 else 's'}"
                        f"</span><span>target {tgt:.2f} ({tgt / price - 1:+.0%})</span></div></div>",
                        unsafe_allow_html=True)
            if not mine:
                st.caption("No clear points on this side.")
            for p in mine:
                if st.checkbox(f"{'●' * p['w']}{'○' * (3 - p['w'])}  {TOPIC[p['topic']]}: {p['text']}",
                               value=True, key=f"pt_{sym}_{p['id']}"):
                    kept.append(p)

    model, _ = evidence_view(kept)
    vkey = f"view_{sym}"
    if vkey not in st.session_state:
        st.session_state[vkey] = model

    def adopt(v=model):
        st.session_state[vkey] = v

    c1, c2 = st.columns([3, 2])
    with c1:
        user = st.select_slider("Your overall view", VIEWS, key=vkey,
                                format_func=lambda v: f"{view_label(v)} ({v:+.1f})")
    # Neutral = today's price is fair; +2 = bull target, -2 = bear target
    implied = price + user / 2 * ((bull_t if user > 0 else price) - (price if user > 0 else bear_t))
    with c2:
        st.markdown(
            f"<div class='vbar'><div><span>Evidence</span>{view_label(model)} ({model:+.1f})</div>"
            f"<div><span>Your view implies</span>{implied:.2f} ({implied / price - 1:+.1%})</div>"
            f"<div><span>Range</span>{bear_t:.2f} – {bull_t:.2f}</div></div>", unsafe_allow_html=True)
        st.button(f"Adopt suggested view ({model:+.1f})", on_click=adopt, key=f"adopt_{sym}",
                  disabled=abs(user - model) < .01)

    color = {"Bull": BULL_C, "Bear": BEAR_C, "Referee": "#7b8494"}
    st.markdown("".join(f"<div class='msg' style='--c:{color[who]}'><b>{who}{' bot' if who != 'Referee' else ''}"
                        f"</b>{txt}</div>" for who, txt in debate(kept, user, model)), unsafe_allow_html=True)
