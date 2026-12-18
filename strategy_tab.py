"""Strategy builder: choose entry and exit rules, see the trades on the price chart, search for better rules.

Used from app.py:   import strategy_tab as SB ... SB.render(sym, res)        Rules and simulation: strategy.py
"""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

import chart as C
import ib_charts as IB
import strategy as S

PERIODS = {"1Y": 250, "2Y": 500, "3Y": 750, "All": 10 ** 6}
LIMITS = {"stop": ("Stop loss, %", 50), "trail": ("Trailing stop, %", 50), "target": ("Take profit, %", 200), "days": ("Longest hold, sessions", 500)}
NUMBERS = {"fast": ("Fast MA", 2, 200, 1), "slow": ("Slow MA", 5, 300, 1), "long": ("Long MA", 20, 300, 10), "rsi_n": ("RSI length", 2, 50, 1),
           "rsi_lo": ("RSI oversold", 5, 50, 1), "rsi_hi": ("RSI overbought", 50, 95, 1), "high_n": ("N for new high", 5, 250, 5),
           "low_n": ("N for new low", 3, 250, 1), "vol_x": ("Volume × average", 1.0, 10.0, .1), "st_n": ("Supertrend length", 3, 50, 1),
           "st_k": ("Supertrend factor", 1.0, 10.0, .5), "bb_n": ("Bollinger length", 5, 100, 1), "bb_k": ("Bollinger width", 1.0, 4.0, .1),
           "window": ("Rules may be N sessions apart", 1, 20, 1), "fee": ("Brokerage fee, % a side", 0.0, 1.0, .05)}
CUSTOM = "Custom"


def _put(p: dict):
    """Write a rule set into the widgets (call before they are drawn)."""
    for k, v in p.items():
        if k == "all":
            v = "All" if v else "Any"
        elif k in NUMBERS:
            v = type(NUMBERS[k][1])(v)
        elif k in LIMITS:
            v = int(v)
        elif isinstance(v, list):
            v = list(v)
        st.session_state[f"sb_{k}"] = v


def _preset():
    n = st.session_state["sb_preset"]
    if n != CUSTOM:
        _put(S.config(**S.PRESETS[n], fee=st.session_state.get("sb_fee", .15)))


def _custom():
    st.session_state["sb_preset"] = CUSTOM


def _use(p: dict):
    _put(p)
    _custom()


def _controls() -> dict:
    if "sb_entry" not in st.session_state:
        st.session_state["sb_preset"] = next(iter(S.PRESETS))
        _preset()
    # widgets that were off screen lose their value; write it back so that it survives
    for k in ("preset", "all", "entry", "exit", *LIMITS, *NUMBERS):
        st.session_state[f"sb_{k}"] = st.session_state[f"sb_{k}"]
    a, b, c = st.columns([2, 3, 3])
    a.selectbox("Strategy", [*S.PRESETS, CUSTOM], key="sb_preset", on_change=_preset)
    a.segmented_control("Entry needs", ["All", "Any"], key="sb_all", on_change=_custom, help="All = every entry rule, Any = one is enough")
    b.multiselect("Entry rules", list(S.ENTRY), format_func=S.ENTRY.get, key="sb_entry", on_change=_custom)
    c.multiselect("Exit rules (any one)", list(S.EXIT), format_func=S.EXIT.get, key="sb_exit", on_change=_custom)
    for col, (k, (label, top)) in zip(st.columns(4), LIMITS.items()):
        col.number_input(label, 0, top, step=1, key=f"sb_{k}", on_change=_custom, help="0 = off")
    with st.expander("Indicator settings and costs"):
        cols = st.columns(5)
        for i, (k, (label, lo, hi, step)) in enumerate(NUMBERS.items()):
            cols[i % 5].number_input(label, lo, hi, step=step, key=f"sb_{k}", on_change=_custom)
    g = lambda k: st.session_state[f"sb_{k}"]
    return {k: (g("all") != "Any") if k == "all" else g(k) for k in S.config()}


def _num(v, f="{:.2f}"):
    return "–" if v is None or math.isnan(v) else f.format(v)


def _markers(bt: dict, days: list[str]) -> list[dict]:
    out = []
    for t in bt["trades"]:
        out.append({"time": days[t["in"]], "position": "belowBar", "color": "#3f7fff", "shape": "arrowUp", "text": f"Buy {t['buy']:.2f}"})
        if not t["open"]:
            out.append({"time": days[t["out"]], "position": "aboveBar", "color": "#00c076" if t["ret"] > 0 else "#ff3b4e",
                        "shape": "arrowDown", "text": f"{t['why']} {t['ret']:+.1%}"})
    return sorted(out, key=lambda m: m["time"])


def _today(sym: str, state: dict, days: list[str]) -> tuple[str, str]:
    """(label, explanation) of what the rules say after the latest close."""
    if state["pos"] == "in":
        s = f"in since {days[state['since']]} at {state['price']:.2f}"
        if state["sell_next"]:
            return "EXIT", f"{s}; exit condition met ({state['why'].lower()}), sale at the next open the shares can be sold"
        s += "".join(f", {n} {state[k]:.2f}" for k, n in (("stop", "stop now"), ("target", "target")) if state.get(k))
        return "HOLD", s
    return ("ENTER", "entry rules met on the last close, purchase at the next open") if state["buy_next"] else ("WAIT", "no position, entry rules not met")


def _legal(p: dict) -> str | None:
    if not p["entry"]:
        return "Choose at least one entry rule."
    if not p["exit"] and not any(p[k] for k in LIMITS):
        return "Choose an exit rule, or set a stop, a target or a longest hold."
    if p["fast"] >= p["slow"]:
        return "The fast MA must be shorter than the slow MA."
    return None


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=60)
def _search(sym: str, last: str, n: int, fee: float, _sig) -> dict | None:
    end = len(_sig.c)
    return S.search(_sig, max(0, end - n), end, fee)


@st.fragment
def render(sym: str, res: dict):
    st.markdown("### Strategy builder")
    p = _controls()
    span = st.segmented_control("Test period", list(PERIODS), default="3Y", key="sb_period") or "3Y"
    if msg := _legal(p):
        st.info(msg)
        return
    sig = S.Signals(res[sym]["d"])
    end = len(sig.c)
    if end < 80:
        st.info("Not enough price history for a test.")
        return
    start = max(0, end - PERIODS[span])
    days = pd.to_datetime(sig.d["time"]).dt.strftime("%Y-%m-%d").tolist()
    bt = S.run(sig, p, start, end)
    m, hv = S.stats(bt), S.hold(sig, start, end, p["fee"])
    hm = S._risk(hv)

    label, text = _today(sym, bt["state"], days)
    colour = {"ENTER": "#00a862", "HOLD": "#1f6feb", "EXIT": "#d81222", "WAIT": "#4a5060"}[label]
    st.markdown(f"<span style='background:{colour};color:#fff;padding:2px 10px;font-weight:700'>{label}</span> "
                f"<b>{sym}</b> after the close of {days[-1]}: {text}.<br><span style='color:#9aa0ab'>{S.describe(p)}</span>",
                unsafe_allow_html=True)

    table = [("Net profit", _num(m["net"], "{:+.1%}")), ("Buy and hold", _num(hm["net"], "{:+.1%}")), ("Profit factor", _num(m["pf"])),
             ("Win rate", _num(m["win"], "{:.0%}")), ("Max drawdown", _num(m["dd"], "{:.1%}")), ("Sharpe", _num(m["sharpe"])),
             ("Sortino", _num(m["sortino"])), ("Trades", str(m["trades"]))]
    C.render(sig.d.iloc[start:], sym, height=620, default_range="1Y", key="strategy",
             markers=_markers(bt, days), table=table)
    for i, (c, (n, v)) in enumerate(zip(st.columns(8), table)):
        c.metric(n, v)
    st.caption("Orders fill at the next open, shares can be sold from T+3, fees and the 0.1% sale tax are included, long only. "
               "Arrow up = buy, arrow down = sell with the result of the trade.")

    idx = pd.to_datetime(sig.d["time"].iloc[start:end]).values
    eq, ho = pd.Series(bt["equity"], index=idx), pd.Series(hv, index=idx)
    a, b = st.columns(2)
    with a:
        IB.card("Equity", {"Return": {"series": {"Strategy": eq - 1, "Buy and hold": ho - 1}, "fmt": IB.signed}}, "sbeq", height=230)
    with b:
        IB.card("Drawdown", {"From peak": {"series": {
            "Strategy": eq / eq.cummax().clip(lower=1) - 1, "Buy and hold": ho / ho.cummax().clip(lower=1) - 1}, "fmt": IB.signed}}, "sbdd", height=230)

    t1, t2, t3 = st.tabs(["Find better rules", f"Trades  {len(bt['trades'])}", "Same rules, other stocks"])
    with t1:
        _finder(sym, sig, days, PERIODS[span], p["fee"], end)
    with t2:
        if bt["trades"]:
            td = pd.DataFrame([{"Buy date": days[t["in"]], "Buy": t["buy"], "Sell date": "" if t["open"] else days[t["out"]], "Sell": t["sell"],
                                "Result": t["ret"], "Sessions": t["out"] - t["in"], "Reason": t["why"]} for t in reversed(bt["trades"])])
            st.dataframe(td.style.format({"Buy": "{:.2f}", "Sell": "{:.2f}", "Result": "{:+.1%}"}).map(
                lambda v: f"color:{'#00c076' if v > 0 else '#ff3b4e'}", subset=["Result"]), hide_index=True, use_container_width=True)
            st.download_button("Download trades", td.to_csv(index=False).encode("utf-8-sig"), f"trades_{sym}.csv", "text/csv", key="sb_csv")
        else:
            st.caption("These rules made no trade in this period.")
    with t3:
        rows = []
        for s, r in res.items():
            g = S.Signals(r["d"])
            if len(g.c) < 80:
                continue
            a0 = max(0, len(g.c) - PERIODS[span])
            x = S.run(g, p, a0)
            y, ds = S.stats(x), pd.to_datetime(g.d["time"]).dt.strftime("%Y-%m-%d").tolist()
            rows.append({"Ticker": s, "Now": _today(s, x["state"], ds)[0], "Net profit": y["net"], "Buy and hold": S._risk(S.hold(g, a0, len(g.c), p["fee"]))["net"],
                         "Max drawdown": y["dd"], "Sharpe": y["sharpe"], "Win rate": y["win"], "Trades": y["trades"]})
        o = pd.DataFrame(rows).sort_values("Sharpe", ascending=False, na_position="last")
        st.dataframe(o.style.format({"Net profit": "{:+.0%}", "Buy and hold": "{:+.0%}", "Max drawdown": "{:.0%}", "Sharpe": "{:.2f}", "Win rate": "{:.0%}"},
                                    na_rep="–"), hide_index=True, use_container_width=True, height=38 + 35 * len(o))
        st.caption(f"Beats buy and hold on {int((o['Net profit'] > o['Buy and hold']).sum())} of {len(o)} stocks. "
                   "Rules that work on one stock only are more likely to be luck.")


def _finder(sym: str, sig, days: list[str], n: int, fee: float, end: int):
    st.caption("Tries several hundred rule sets. They are ranked on the first 70% of the period only; the last 30% was not used for "
               "the choice, so the “unseen” columns are the ones to judge by.")
    if st.button(f"Find the best entry and exit for {sym}", type="primary", key="sb_find"):
        st.session_state["sb_found"] = (sym, n)
    if st.session_state.get("sb_found") != (sym, n):
        return
    with st.spinner("Testing rule sets…"):
        r = _search(sym, days[-1], n, round(fee, 4), sig)
    if r is None:
        st.info("This needs a longer test period: choose 2Y or more.")
        return
    if not r["best"]:
        st.info("No rule set made money with at least 6 trades in the first part of the period.")
        return
    rows = [{"#": i, "Rules": S.describe(b["p"]), "Profit, chosen on": b["train"]["net"], "Sharpe, chosen on": b["train"]["sharpe"],
             "Profit, unseen": b["test"]["net"], "Sharpe, unseen": b["test"]["sharpe"], "Drawdown, unseen": b["test"]["dd"],
             "Trades, unseen": b["test"]["trades"]} for i, b in enumerate(r["best"], 1)]
    rows.append({"#": None, "Rules": "Buy and hold", "Profit, chosen on": r["hold_train"]["net"], "Sharpe, chosen on": r["hold_train"]["sharpe"],
                 "Profit, unseen": r["hold_test"]["net"], "Sharpe, unseen": r["hold_test"]["sharpe"], "Drawdown, unseen": r["hold_test"]["dd"],
                 "Trades, unseen": None})
    pc, f2 = "{:+.1%}", "{:.2f}"
    st.dataframe(pd.DataFrame(rows).style.format({"#": "{:.0f}", "Profit, chosen on": pc, "Sharpe, chosen on": f2, "Profit, unseen": pc, "Sharpe, unseen": f2,
                                                  "Drawdown, unseen": "{:.1%}", "Trades, unseen": "{:.0f}"}, na_rep="–"),
                 hide_index=True, use_container_width=True, column_config={"Rules": st.column_config.TextColumn(width="large")})
    won = sum(b["test"]["net"] > r["hold_test"]["net"] for b in r["best"])
    made = sum(b["test"]["net"] > 0 for b in r["best"])
    st.markdown(f"Of these {len(r['best'])}, **{made}** made money and **{won}** beat buy and hold on unseen prices (from {days[r['cut']]}). "
                f"{r['tried']} rule sets were tried.")
    a, b = st.columns([1, 3], vertical_alignment="bottom")
    k = a.selectbox("Rule set", range(1, len(r["best"]) + 1), key="sb_pick", format_func=lambda i: f"No. {i}")
    b.button("Show it on the chart", key="sb_use", on_click=_use, args=(r["best"][k - 1]["p"],))
