"""Strategy builder: choose entry and exit rules, see the trades on the price chart, search for better rules.

Used from app.py:   import strategy_tab as SB ... SB.render(sym, res)        Rules and simulation: strategy.py
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

import chart as C
import ib_charts as IB
import data as D
import strategy as S

PERIODS30 = {"1M": 190, "3M": 570, "6M": 1120, "1Y": 10 ** 6}         # in 30-minute bars
PERIODS = {"1Y": 250, "2Y": 500, "3Y": 750, "5Y": 1250, "All": 10 ** 6}
LIMITS = {"stop": ("Stop loss, %", 50), "trail": ("Trailing stop, %", 50), "target": ("Take profit, %", 200), "days": ("Longest hold, sessions", 500)}
NUMBERS = {"fast": ("Fast MA", 2, 200, 1), "slow": ("Slow MA", 5, 300, 1), "long": ("Long MA", 20, 300, 10), "rsi_n": ("RSI length", 2, 50, 1),
           "rsi_lo": ("RSI oversold", 5, 50, 1), "rsi_hi": ("RSI overbought", 50, 95, 1), "high_n": ("N for new high", 5, 250, 5),
           "low_n": ("N for new low", 3, 250, 1), "vol_x": ("Volume × average", 1.0, 10.0, .1), "st_n": ("Supertrend length", 3, 50, 1),
           "st_k": ("Supertrend factor", 1.0, 10.0, .5), "bb_n": ("Bollinger length", 5, 100, 1), "bb_k": ("Bollinger width", 1.0, 4.0, .1),
           "window": ("Rules may be N bars apart", 1, 20, 1), "score_in": ("Score to buy", 10, 100, 5), "score_out": ("Score to sell", 0, 90, 5), "atr": ("Trailing stop, × ATR", 0.0, 15.0, .5),
           "fee": ("Brokerage fee, % a side", 0.0, 1.0, .05)}
CUSTOM, MODES, BARS = "Custom", ["Buy / Sell", "Long / Short"], ["Daily", "30 min"]
BULL, BEAR, FLAT = "#3fdca0", "#f23645", "#9a9ea8"
# Fixed test, 18 Dec 2021 to 18 Dec 2026, 20 transport and port stocks with enough history, costs included; medians per stock:
# total return, largest fall, profit factor, win rate of all trades, stocks that made money, stocks that beat buy and hold,
# total return on 88 stocks outside the sector
RECORD = [("Trend following", 0.241, 0.366, 1.77, 0.397, 14, 11, -0.049),
          ("RSI(2) short dip", 0.013, 0.251, 1.09, 0.519, 11, 7, -0.056),
          ("Buy the dip in an uptrend", 0.009, 0.186, 1.17, 0.454, 12, 7, -0.044),
          ("Supertrend", 0.008, 0.426, 1.3, 0.37, 11, 6, 0.033),
          ("Bollinger squeeze", 0.002, 0.405, 1.21, 0.312, 10, 6, -0.034),
          ("Bollinger rebound", -0.012, 0.384, 1.05, 0.453, 10, 6, -0.233),
          ("Candlestick patterns", -0.134, 0.208, 0.66, 0.358, 4, 6, -0.066),
          ("Breakout", -0.166, 0.46, 0.88, 0.284, 8, 3, -0.142),
          ("All-indicator score", -0.167, 0.413, 0.91, 0.291, 8, 6, -0.022),
          ("MACD momentum", -0.227, 0.426, 0.79, 0.332, 5, 4, -0.16),
          ("Ichimoku cloud", -0.273, 0.433, 0.64, 0.296, 4, 2, -0.038),
          ("Support and resistance", -0.287, 0.398, 0.69, 0.361, 5, 2, -0.234),
          ("Buy and hold", 0.222, 0.55, None, None, 12, None, -0.047)]

# The same rules on 30-minute bars, 19 Dec 2025 to 18 Dec 2026: the 10 transport and port stocks that trade 1 bn VND a day or more
RECORD30 = [("Bollinger rebound", .091, .252, 1.15, .595, 6, 4), ("Supertrend", .050, .240, 1.11, .390, 6, 4), ("Breakout", -.051, .234, .92, .365, 5, 4),
            ("MACD momentum", -.058, .216, .90, .439, 3, 4), ("Buy the dip in an uptrend", -.064, .189, .31, .517, 1, 3),
            ("Trend following", -.070, .268, .80, .300, 3, 3), ("All-indicator score", -.132, .258, .71, .320, 1, 5),
            ("Bollinger squeeze", -.027, .270, .94, .360, 4, 5), ("Candlestick patterns", -.068, .206, .66, .398, 4, 4), ("Ichimoku cloud", -.093, .273, .70, .317, 3, 3),
            ("RSI(2) short dip", -.245, .324, .54, .360, 0, 2), ("Support and resistance", -.259, .371, .73, .388, 1, 1), ("Buy and hold", .078, .360, None, None, 5, None)]


def _put(p: dict):
    """Write a rule set into the widgets (call before they are drawn)."""
    for k, v in p.items():
        if k == "short":                       # the mode is the user's choice, not part of a rule set
            continue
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


def _controls() -> tuple[dict, str, bool]:
    """The settings window: (rules, test period, 30-minute bars?)."""
    if "sb_entry" not in st.session_state:
        st.session_state["sb_preset"] = next(iter(S.PRESETS))
        st.session_state["sb_mode"] = MODES[0]
        st.session_state["sb_bar"] = BARS[0]
        _preset()
    # widgets that were off screen lose their value; write it back so that it survives
    for k in ("preset", "mode", "bar", "all", "entry", "exit", *LIMITS, *NUMBERS):
        st.session_state[f"sb_{k}"] = st.session_state[f"sb_{k}"]
    a, b, c = st.columns([2, 3, 3])
    a.selectbox("Strategy", [*S.PRESETS, CUSTOM], key="sb_preset", on_change=_preset)
    b.multiselect("Entry rules", list(S.ENTRY), format_func=S.ENTRY.get, key="sb_entry", on_change=_custom)
    c.multiselect("Exit rules (any one)", list(S.EXIT), format_func=S.EXIT.get, key="sb_exit", on_change=_custom)
    a, t, b, c = st.columns([5, 4, 3, 6])
    a.segmented_control("Mode", MODES, key="sb_mode", help="Buy / Sell: buy shares, then sell them, as on the Vietnamese market. "
                        "Long / Short: also bets on falling prices")
    t.segmented_control("Timeframe", BARS, key="sb_bar", help="Daily: one signal after each close. 30 min: the same rules on 30-minute bars, "
                        "so every length counts bars (MA 20 is about two sessions)")
    b.segmented_control("Entry needs", ["All", "Any"], key="sb_all", on_change=_custom, help="All = every entry rule, Any = one is enough")
    half = st.session_state["sb_bar"] == BARS[1]
    span = (c.segmented_control("Test period", list(PERIODS30), default="1Y", key="sb_period30") or "1Y") if half else \
        (c.segmented_control("Test period", list(PERIODS), default="5Y", key="sb_period") or "5Y")
    for col, (k, (label, top)) in zip(st.columns(4), LIMITS.items()):
        col.number_input(label, 0, top, step=1, key=f"sb_{k}", on_change=_custom, help="0 = off")
    with st.expander("Indicator settings and costs"):
        cols = st.columns(5)
        for i, (k, (label, lo, hi, step)) in enumerate(NUMBERS.items()):
            cols[i % 5].number_input(label, lo, hi, step=step, key=f"sb_{k}", on_change=_custom)
    g = lambda k: st.session_state[f"sb_{k}"]
    return {k: g("all") != "Any" if k == "all" else g("mode") == MODES[1] if k == "short" else g(k) for k in S.config()}, span, half


def _num(v, f="{:.2f}"):
    return "–" if v is None or math.isnan(v) else f.format(v)


def _markers(bt: dict, days: list[str], short: bool) -> list[dict]:
    """Arrow with a word, and next to it the price (opening) or the result (closing)."""
    out, blue, violet = [], "#3f7fff", "#c71fff"

    def add(i, below, colour, word, note, tone):
        pos = "belowBar" if below else "aboveBar"
        out.append({"time": days[i], "position": pos, "color": colour, "shape": "arrowUp" if below else "arrowDown", "text": word})
        out.append({"time": days[i], "position": pos, "color": tone, "shape": "circle", "size": 0, "text": note})

    for t in bt["trades"]:
        up, tone = t["side"] > 0, BULL if t["ret"] > 0 else BEAR
        add(t["in"], up, blue if up else BEAR, ("long" if up else "short") if short else "Buy", f"{t['buy']:.2f}", "#b2b5be")
        if not t["open"]:
            add(t["out"], not up, violet if short else tone, ("exit long" if up else "exit short") if short else "Sell", f"{t['ret']:+.1%}", tone)
    return sorted(out, key=lambda m: m["time"])


def _today(sym: str, state: dict, days: list[str], short: bool) -> tuple[str, str]:
    """(label, explanation) of what the rules say after the latest close."""
    if state["pos"] != "out":
        up = state["pos"] == "in"
        s = f"{'bought' if up else 'sold short'} on {days[state['since']]} at {state['price']:.2f}"
        if state["sell_next"]:
            turn = ", then the other way round" if state["buy_next"] or state["short_next"] else ""
            when = "at the first open the shares can be sold" if up else "at the next open"
            return ("EXIT LONG" if up else "EXIT SHORT") if short else "SELL", f"{s}; {state['why'].lower()} met, close {when}{turn}"
        s += "".join(f", {n} {state[k]:.2f}" for k, n in (("stop", "stop now"), ("target", "target")) if state.get(k))
        return ("HOLD LONG" if up else "HOLD SHORT") if short else "HOLD", s
    if state["buy_next"]:
        return "LONG" if short else "BUY", "entry rules met on the last close, buy at the next open"
    if state["short_next"]:
        return "SHORT", "exit rules met on the last close, sell short at the next open"
    return "WAIT", "no position, entry rules not met"


def _legal(p: dict) -> str | None:
    if not p["entry"]:
        return "Choose at least one entry rule."
    if not p["exit"] and not p["atr"] and not any(p[k] for k in LIMITS):
        return "Choose an exit rule, or set a stop, a target or a longest hold."
    if p["short"] and not p["exit"]:
        return "Long / Short needs an exit rule: it also opens the shorts."
    if p["fast"] >= p["slow"]:
        return "The fast MA must be shorter than the slow MA."
    if "score" in p["entry"] and "score" in p["exit"] and p["score_out"] >= p["score_in"]:
        return "The score to sell must be below the score to buy."
    return None


def _score_panel(sym: str, sig, p: dict):
    """The indicator score of the last close, line by line."""
    sc = sig.score().iloc[-1]
    if math.isnan(sc):
        return
    last, fam = sig.readings().iloc[-1], {}
    for k, (f, w) in S.SCORE.items():
        fam.setdefault(f, []).append((k, w, bool(last[k])))
    colour = BULL if sc >= p["score_in"] else BEAR if sc <= p["score_out"] else "#c9ccd1"
    cells = "".join(
        f"<div style='flex:1 1 170px;border:1px solid #23272e;background:#0d0f12;padding:6px 10px'><div style='color:#8a919c;font-size:.72rem;"
        f"font-weight:700;text-transform:uppercase'>{f} {sum(w for _, w, ok in rows if ok)}/{sum(w for _, w, _ in rows)}</div>"
        + "".join(f"<div style='font-size:.82rem;color:{'#e6e8eb' if ok else '#8a919c'}'><b style='color:{BULL if ok else BEAR}'>{'✓' if ok else '✗'}</b> {k}</div>"
                  for k, _, ok in rows) + "</div>" for f, rows in fam.items())
    st.markdown(f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin:6px 0'><div style='flex:0 0 120px;border:1px solid #23272e;background:#0d0f12;"
                f"padding:6px 10px'><div style='color:#8a919c;font-size:.72rem;font-weight:700'>{sym} SCORE</div><div style='font-size:1.9rem;"
                f"font-weight:700;color:{colour}'>{sc:.0f}<span style='font-size:.9rem;color:#8a919c'>/100</span></div></div>{cells}</div>", unsafe_allow_html=True)


def _record(half: bool = False):
    o = pd.DataFrame(RECORD30 if half else RECORD, columns=["Strategy", "Return", "Largest fall", "Profit factor", "Win rate", "Made money", "Beat buy and hold",
                                                            *([] if half else ["Return, other sectors"])])
    o = o.iloc[o["Return"].where(o["Strategy"] != "Buy and hold", -9).argsort()[::-1]]
    n = lambda v: "–" if pd.isna(v) else f"{v:.0f} of {10 if half else 20}"
    st.dataframe(o.style.format({"Return": "{:+.0%}", "Largest fall": "{:.0%}", "Profit factor": "{:.2f}", "Win rate": "{:.0%}", "Made money": n,
                                 "Beat buy and hold": n, **({} if half else {"Return, other sectors": "{:+.0%}"})}, na_rep="–"), hide_index=True, row_height=26, use_container_width=True, height=38 + 26 * len(o))
    if half:
        st.caption("19 December 2025 to 18 December 2026, the 10 transport and port stocks that trade 1 bn VND a day or more, middle stock of each test, "
                   "Buy / Sell mode, costs included. One year is short, and no rule beat buy and hold on more than half of the stocks. "
                   "Faster signals mean more trades and more fees, so use them with care.")
        return
    st.caption("December 2021 to December 2026, 20 transport and port stocks, middle stock of each test, Buy / Sell mode, costs included. The settings of the score were "
               "chosen on other stocks and earlier years; the other rules use the usual textbook settings. Only Trend following earned about the same as buy and "
               "hold here, with smaller falls, and on 88 stocks of other sectors no rule stood out. With twelve rules tested, the best one is partly "
               "luck. Past results do not promise future ones.")


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=60)
def _search(sym: str, last: str, n: int, fee: float, _sig) -> dict | None:
    end = len(_sig.c)
    return S.search(_sig, max(0, end - n), end, fee)


@st.cache_data(ttl=300, show_spinner=False, max_entries=20)
def _bars30(syms: tuple) -> dict:
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(syms, ex.map(D.intraday, syms)))


@st.fragment(run_every="5m")
def render(sym: str, res: dict, bench: pd.DataFrame | None = None):
    with st.container(key="sb_order"):
        st.markdown("### Strategy builder")
        p, span, half = _controls()
    if msg := _legal(p):
        st.info(msg)
        return
    hist, length = {s: r["d"] for s, r in res.items()}, PERIODS[span] if not half else PERIODS30[span]
    if half:
        with st.spinner("Loading 30-minute prices…"):
            got = _bars30((*res, "VNINDEX"))
        day_bench, bench = bench, got.pop("VNINDEX")
        hist = {s: d for s, d in got.items() if len(d) >= 80}
        if sym not in hist:
            st.info(f"No 30-minute prices for {sym} right now. Choose Daily, or try again in a few minutes.")
            return
    sig = S.Signals(hist[sym], bench)
    end = len(sig.c)
    if end < 80:
        st.info("Not enough price history for a test.")
        return
    start = max(0, end - length)
    fmt = "%Y-%m-%d %H:%M" if half else "%Y-%m-%d"
    days = pd.to_datetime(sig.d["time"]).dt.strftime(fmt).tolist()
    bt = S.run(sig, p, start, end)
    m, hv = S.stats(bt), S.hold(sig, start, end, p["fee"])
    hm = S._risk(hv, sig.year)

    short = p["short"]
    label, text = _today(sym, bt["state"], days, short)
    colour = ("#00a862" if label in ("BUY", "LONG") else "#4a5060" if label == "WAIT" else "#1f6feb" if label.startswith("HOLD") else "#d81222")
    now = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")             # prices are kept for up to an hour, so the 15:00 close is certain from 16:00
    early = not half and days[-1] == f"{now:%Y-%m-%d}" and now.hour < 16
    if early:
        text = text.replace("on the last close", "on the latest price")
    until = f"{pd.Timestamp(days[-1]) + pd.Timedelta(minutes=30):%H:%M on %Y-%m-%d}" if half else days[-1]
    st.markdown(f"<span style='background:{colour};color:#fff;padding:2px 10px;font-weight:700'>{label}</span> "
                f"<b>{sym}</b> {'so far on' if early else 'after the 30-minute bar that ended at' if half else 'after the close of'} {until}: {text}."
                + (" <span style='color:#e9e337'>Not final: check again after 16:00.</span>" if early else ""),
                unsafe_allow_html=True)
    if half:
        g = S.Signals(res[sym]["d"], day_bench)
        st.caption(f"The same rules on daily prices say **{_today(sym, S.run(g, p, max(0, len(g.c) - 1250))['state'], g.d['time'].astype(str).tolist(), short)[0]}**. "
                   "Updates every 5 minutes while this page is open, using finished bars only.")
    _score_panel(sym, sig, p)
    lv = S.levels_now(sig)
    say = [f"{n} **{v:.2f}** ({v / sig.c.iloc[-1] - 1:+.1%})" for n, v in (("Support", lv["sup"]), ("Resistance", lv["res"])) if not math.isnan(v)]
    seen = [(i, k, up) for up in (True, False) for k, v in sig.patterns(up).iloc[-10:].items() for i in v.index[v]]
    if seen:
        i, k, up = max(seen)
        say.append(f"last candlestick pattern: **{k}** ({'bullish' if up else 'bearish'}) on {days[i]}")
    if math.isnan(lv["sup"]):
        say.append("no support level below the price")
    st.caption(" · ".join(say))

    used = {*p["entry"], *p["exit"]}
    lines = [(v, n, c) for v, n, c in ((lv["sup"], "Support", BULL), (lv["res"], "Resistance", BEAR)) if used & {"sup", "res"} and not math.isnan(v)]
    curves = {}
    if "ichi" in used:
        cl = sig.cloud().iloc[start:end]
        curves = {"Conversion": ("#3f7fff", cl["conv"]), "Base": ("#f23645", cl["base"]), "Cloud top": ("#8a919c", cl["top"]), "Cloud bottom": ("#e9e337", cl["bottom"])}
    elif "bb_low" in used or "squeeze" in used:
        _, lo, hi = sig.bands(p["bb_n"], p["bb_k"])
        curves = {"Upper band": ("#8a919c", hi.iloc[start:end]), "Lower band": ("#8a919c", lo.iloc[start:end])}

    warn = "Few trades" if m["trades"] < 10 else "None"
    table = [("Trades", "ON", str(m["trades"]), "good")]
    if short:
        n_up = sum(t["side"] > 0 for t in bt["trades"])
        table += [("Longs", "READY", str(n_up), "good"), ("Shorts", "READY", str(len(bt["trades"]) - n_up), "bad")]
    else:
        last = bt["state"].get("price")
        table += [("Signal", label, f"from {last:.2f}" if last else "None", "good" if label in ("BUY", "HOLD") else "bad" if label == "SELL" else "")]
    table += [("Warnings", "CHECK" if warn != "None" else "OK", warn, "bad" if warn != "None" else "good")]
    pct = lambda v: _num(v * 100)
    table += [(n, "", v, "") for n, v in (("Net Profit %", pct(m["net"])), ("Buy and Hold %", pct(hm["net"])), ("Profit Factor", _num(m["pf"])),
              ("Win Rate %", pct(m["win"])), ("Max Drawdown %", pct(m["dd"])), ("Sharpe", _num(m["sharpe"])), ("Sortino", _num(m["sortino"])))]
    # Long / Short: candles show the indicator score; Buy / Sell keeps the usual green up, red down
    tint = [BULL if x >= p["score_in"] else BEAR if x <= p["score_out"] else FLAT for x in sig.score().iloc[start:end]] if short else None
    C.render(sig.d.iloc[start:], sym, height=640, default_range="1M" if half else "1Y", key="strategy",
             markers=_markers(bt, [int(x.timestamp()) for x in pd.to_datetime(sig.d["time"])] if half else days, short), table=table, colors=tint, levels=lines, curves=curves)
    st.caption(("Orders fill at the open of the next 30-minute bar, shares can be sold from 13:00 two sessions after the purchase, fees" if half else
                "Orders fill at the next open, shares can be sold from T+3, fees")
               + " and the 0.1% sale tax are included. "
               + ("**Shorts are a what-if:** ordinary investors in Vietnam generally cannot sell borrowed shares, and the cost of borrowing is "
                  "not included. A short opens when an exit rule is met and closes when the entry rules are met. "
                  f"Candle colour is the indicator score: green {p['score_in']} or more, red {p['score_out']} or less, grey between." if short else
                  "The reason for each sale is under Trades."))

    idx = pd.to_datetime(sig.d["time"].iloc[start:end]).values
    eq, ho = pd.Series(bt["equity"], index=idx), pd.Series(hv, index=idx)
    if half:                                                      # one point a day keeps the curves readable
        eq, ho = (x.groupby(x.index.normalize()).last() for x in (eq, ho))
    a, b = st.columns(2)
    with a:
        IB.card("Equity", {"Return": {"series": {"Strategy": eq - 1, "Buy and hold": ho - 1}, "fmt": IB.signed}}, "sbeq", height=230)
    with b:
        IB.card("Drawdown", {"From peak": {"series": {
            "Strategy": eq / eq.cummax().clip(lower=1) - 1, "Buy and hold": ho / ho.cummax().clip(lower=1) - 1}, "fmt": IB.signed}}, "sbdd", height=230)

    names = ["1-year record" if half else "5-year record", *([] if half else ["Find better rules"]), f"Trades  {len(bt['trades'])}", "Same rules, other stocks"]
    t0, *t1, t2, t3 = st.tabs(names)
    with t0:
        _record(half)
    if t1:
        with t1[0]:
            _finder(sym, sig, days, length, p["fee"], end)
    with t2:
        a1, a2, b1, b2 = ("Opened", "Open price", "Closed", "Close price") if short else ("Buy date", "Buy", "Sell date", "Sell")
        if bt["trades"]:
            td = pd.DataFrame([{**({"Side": "Long" if t["side"] > 0 else "Short"} if short else {}), a1: days[t["in"]], a2: t["buy"],
                                b1: "" if t["open"] else days[t["out"]], b2: t["sell"],
                                "Result": t["ret"], "Sessions": t["held"], "Reason": t["why"]} for t in reversed(bt["trades"])])
            st.dataframe(td.style.format({a2: "{:.2f}", b2: "{:.2f}", "Result": "{:+.1%}"}).map(
                lambda v: f"color:{'#00c076' if v > 0 else '#ff3b4e'}", subset=["Result"]), hide_index=True, row_height=26, use_container_width=True)
            st.download_button("Download trades", td.to_csv(index=False).encode("utf-8-sig"), f"trades_{sym}.csv", "text/csv", key="sb_csv")
        else:
            st.caption("These rules made no trade in this period.")
    with t3:
        rows = []
        for s, d in hist.items():
            g = S.Signals(d, bench)
            if len(g.c) < 80:
                continue
            a0 = max(0, len(g.c) - length)
            x = S.run(g, p, a0)
            y, ds = S.stats(x), pd.to_datetime(g.d["time"]).dt.strftime(fmt).tolist()
            rows.append({"Ticker": s, "Now": _today(s, x["state"], ds, short)[0], "Score": g.score().iloc[-1], "Net profit": y["net"], "Buy and hold": S._risk(S.hold(g, a0, len(g.c), p["fee"]))["net"],
                         "Max drawdown": y["dd"], "Sharpe": y["sharpe"], "Win rate": y["win"], "Trades": y["trades"]})
        o = pd.DataFrame(rows).sort_values("Sharpe", ascending=False, na_position="last")
        st.dataframe(o.style.format({"Score": "{:.0f}", "Net profit": "{:+.0%}", "Buy and hold": "{:+.0%}", "Max drawdown": "{:.0%}", "Sharpe": "{:.2f}", "Win rate": "{:.0%}"},
                                    na_rep="–"), hide_index=True, row_height=26, use_container_width=True, height=38 + 26 * len(o))
        st.caption(f"Beats buy and hold on {int((o['Net profit'] > o['Buy and hold']).sum())} of {len(o)} stocks. "
                   "Rules that work on one stock only are more likely to be luck.")


def _finder(sym: str, sig, days: list[str], n: int, fee: float, end: int):
    st.caption("Tries several hundred rule sets in Buy / Sell mode. They are ranked on the first 70% of the period only; the last 30% was not used for "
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
                 hide_index=True, row_height=26, use_container_width=True, column_config={"Rules": st.column_config.TextColumn(width="large")})
    won = sum(b["test"]["net"] > r["hold_test"]["net"] for b in r["best"])
    made = sum(b["test"]["net"] > 0 for b in r["best"])
    st.markdown(f"Of these {len(r['best'])}, **{made}** made money and **{won}** beat buy and hold on unseen prices (from {days[r['cut']]}). "
                f"{r['tried']} rule sets were tried.")
    a, b = st.columns([1, 3], vertical_alignment="bottom")
    k = a.selectbox("Rule set", range(1, len(r["best"]) + 1), key="sb_pick", format_func=lambda i: f"No. {i}")
    b.button("Show it on the chart", key="sb_use", on_click=_use, args=(r["best"][k - 1]["p"],))
