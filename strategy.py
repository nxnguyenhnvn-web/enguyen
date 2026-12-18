"""Entry / exit rule tester for Vietnamese stocks (daily or 30-minute bars). No Streamlit code in here.

How a trade is simulated
  * A rule is checked on the close; the order is filled at the NEXT session's open, so nothing looks ahead.
  * Shares bought on day T can be sold from T+3 (they settle in the afternoon of T+2).
  * Stop, target and trailing stop work inside the day once the shares can be sold; a gap through the level fills at the open.
    If stop and target are both touched on one day, the stop is taken.
  * A day locked at the price limit (one price all day) or without volume cannot be traded.
  * With short=True the exit rules also open a short position and the entry rules close it. Stops mirror those of a purchase. A short
    can be closed from the next session; the cost of borrowing the shares is not included.
  * 30-minute bars: "close" and "open" mean those of the bar, and shares can be sold from 13:00 two sessions after the purchase, when
    they arrive. Lengths of indicators count bars; the longest holding time still counts sessions.
  * Costs: brokerage fee on both sides and the 0.1% tax on every sale.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

SETTLE, TAX, YEAR = 3, .001, 250
PARAMS = {"fast": 20, "slow": 50, "long": 200, "rsi_n": 14, "rsi_lo": 35, "rsi_hi": 70, "high_n": 20, "low_n": 10,
          "vol_x": 1.5, "st_n": 10, "st_k": 3.0, "bb_n": 20, "bb_k": 2.0, "score_in": 65, "score_out": 30}

# The score: ten readings from six families of indicators, 100 points in all. Lengths are the usual textbook ones, not tuned.
SCORE = {
    "Close above MA50": ("Trend", 10), "MA20 above MA50": ("Trend", 10), "Close above MA200": ("Trend", 10),
    "Supertrend up": ("Trend strength", 10), "ADX above 20, buyers lead": ("Trend strength", 10),
    "MACD above signal": ("Momentum", 10), "RSI between 50 and 80": ("Momentum", 10),
    "Money flow positive (CMF)": ("Volume", 10), "On-balance volume rising": ("Volume", 5),
    "Stronger than VN-Index": ("Market", 10), "VN-Index above its MA50": ("Market", 5)}

ENTRY = {
    "score": "Score is high enough, market not falling, price not overstretched",
    "cross": "Fast MA crosses above slow MA", "above": "Fast MA is above slow MA", "long": "Close is above long MA",
    "macd": "MACD crosses above its signal", "rsi_dip": "RSI climbs back above the oversold level", "rsi_50": "RSI is above 50",
    "high": "Close at a new N-day high", "bb": "Close climbs back above the lower Bollinger band",
    "st": "Supertrend turns up", "vol": "Volume is well above its 20-day average",
    "ichi": "Ichimoku: pullback ends above the cloud", "rsi2": "RSI(2) is below 10", "squeeze": "Close breaks above the upper Bollinger band after a squeeze",
    "candle": "Bullish candlestick pattern, confirmed", "sup": "Price bounces off support", "res": "Close breaks above resistance"}
EXIT = {
    "score": "Score is low",
    "cross": "Fast MA is below slow MA", "fast": "Close is below fast MA", "macd": "MACD crosses below its signal",
    "rsi_hot": "RSI falls back below the overbought level", "low": "Close at a new N-day low", "st": "Supertrend turns down",
    "ichi": "Close is below the Ichimoku cloud", "ma5": "Close is above the 5-day MA (quick profit)", "bb_low": "Close is below the lower Bollinger band",
    "candle": "Bearish candlestick pattern, confirmed", "sup": "Close breaks below support", "res": "Price is turned back at resistance"}

PRESETS = {
    "Trend following": {"entry": ["cross"], "exit": ["cross"], "trail": 15},
    # settings chosen on 82 stocks outside this sector, before December 2021
    "All-indicator score": {"entry": ["score"], "exit": ["score"], "score_in": 65, "score_out": 30, "atr": 5.0},
    "Breakout": {"entry": ["high", "vol"], "exit": ["low"], "stop": 7},
    "Buy the dip in an uptrend": {"entry": ["rsi_dip", "long"], "exit": ["rsi_hot"], "stop": 7, "target": 15},
    "Supertrend": {"entry": ["st"], "exit": ["st"]},
    "MACD momentum": {"entry": ["macd", "long"], "exit": ["macd"], "stop": 7},
    "Bollinger rebound": {"entry": ["bb"], "exit": ["rsi_hot"], "stop": 7, "target": 10},
    # usual textbook settings, written down before the first test and not changed after it
    "Ichimoku cloud": {"entry": ["ichi"], "exit": ["ichi"], "stop": 7},
    "RSI(2) short dip": {"entry": ["rsi2", "long"], "exit": ["ma5"]},
    "Bollinger squeeze": {"entry": ["squeeze"], "exit": ["bb_low"], "stop": 7},
    "Candlestick patterns": {"entry": ["candle", "long"], "exit": ["candle"], "stop": 7, "days": 10},
    "Support and resistance": {"entry": ["sup"], "exit": ["sup", "res"], "stop": 7},
}


def config(**kw) -> dict:
    """Complete rule set. stop, target, trail in %, 0 = off; days = longest holding time, 0 = off."""
    c = {"entry": [], "exit": [], "all": True, "window": 3, "stop": 0, "target": 0, "trail": 0, "days": 0, "atr": 0.0, "fee": .15, "short": False, **PARAMS}
    c.update(kw)
    return c


# ---------------------------------------------------------------- indicators
class Signals:
    """Rules on one price history; each indicator is worked out once per setting."""

    def __init__(self, d: pd.DataFrame, bench: pd.DataFrame | None = None):
        """bench: VN-Index history; without it the two market readings count as met."""
        d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        self.b = None
        if bench is not None and len(bench):
            x = bench.drop_duplicates("time").set_index("time")["close"]
            t = pd.DatetimeIndex(d["time"])
            self.b = pd.DataFrame({"c": x, "ma": x.rolling(50).mean()}).reindex(x.index.union(t)).ffill().reindex(t).reset_index(drop=True)
        self.d, self.c, self.h, self.l = d, d["close"], d["high"], d["low"]
        self._m: dict = {}
        t = pd.DatetimeIndex(d["time"])
        self.intra = bool((t != t.normalize()).any())
        n, i = len(d), np.arange(len(d))
        self.day = pd.factorize(t.normalize())[0]                              # number of the session of each bar
        if self.intra:
            first = np.searchsorted(self.day, self.day, side="left")
            pm = np.flatnonzero(t.hour >= 13)                                  # afternoon bars
            k = np.searchsorted(pm, np.searchsorted(self.day, self.day + 2, side="left"))
            self.free = np.r_[pm, n][k]                                        # first bar at which shares bought in bar i can be sold
            self.free_short = np.searchsorted(self.day, self.day + 1, side="left")
            self.ref = self.c.to_numpy()[np.maximum(first - 1, 0)] if n else np.array([])   # close of the session before
            self.year = YEAR * max(1, round(n / max(1, self.day[-1] + 1))) if n else YEAR
        else:
            self.free, self.free_short, self.ref, self.year = i + SETTLE, i + 1, self.c.shift().fillna(self.d["open"]).to_numpy(), YEAR

    def _get(self, key, fn):
        if key not in self._m:
            self._m[key] = fn()
        return self._m[key]

    def ma(self, n):
        return self._get(("ma", n), lambda: self.c.rolling(int(n)).mean())

    def rsi(self, n):
        def f():
            x = self.c.diff()
            g, s = x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-x.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
            return (100 - 100 / (1 + g / s.replace(0, np.nan))).where(self.c.index >= n)
        return self._get(("rsi", n), f)

    def macd(self):
        def f():
            m = self.c.ewm(span=12, adjust=False).mean() - self.c.ewm(span=26, adjust=False).mean()
            return (m - m.ewm(span=9, adjust=False).mean()).where(self.c.index >= 34)
        return self._get("macd", f)

    def atr(self, n=14):
        def f():
            pc = self.c.shift().fillna(self.c)
            tr = pd.concat([self.h - self.l, (self.h - pc).abs(), (self.l - pc).abs()], axis=1).max(axis=1)
            return tr.ewm(alpha=1 / n, adjust=False).mean()
        return self._get(("atr", n), f)

    def readings(self) -> pd.DataFrame:
        """One True / False column for each line of SCORE."""
        def f():
            c, v, n = self.c, self.d["volume"], 14
            up, dn = self.h.diff(), -self.l.diff()
            w = lambda x: x.ewm(alpha=1 / n, adjust=False).mean()
            pdi, mdi = w(up.where((up > dn) & (up > 0), 0.0)), w(dn.where((dn > up) & (dn > 0), 0.0))
            adx = w(((pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0)) * 100
            span = (self.h - self.l).replace(0, np.nan)
            flow = (((c - self.l) - (self.h - c)) / span).fillna(0) * v
            obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
            rsi, t = self.rsi(14), pd.Series(True, index=c.index)
            rs = c / self.b["c"] if self.b is not None else None
            cols = [c > self.ma(50), self.ma(20) > self.ma(50), c > self.ma(200), self.supertrend(10, 3.0) > 0, (adx > 20) & (pdi > mdi),
                    self.macd() > 0, (rsi > 50) & (rsi < 80), flow.rolling(20).sum() > 0, obv > obv.ewm(span=20, adjust=False).mean(),
                    rs > rs.rolling(50).mean() if rs is not None else t, self.b["c"] > self.b["ma"] if self.b is not None else t]
            return pd.DataFrame(dict(zip(SCORE, cols)))
        return self._get("readings", f)

    def score(self) -> pd.Series:
        def f():
            x = sum(self.readings()[k] * w for k, (_, w) in SCORE.items()).astype(float)
            return x.where(self.c.index >= 200)                       # needs the 200-day average
        return self._get("score", f)

    def supertrend(self, n, k):
        """+1 / -1 for each bar."""
        def f():
            h, l, c = self.h.values, self.l.values, self.c.values
            pc = np.r_[c[0], c[:-1]]
            atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))).ewm(alpha=1 / n, adjust=False).mean().values
            up, dn, out = (h + l) / 2 + k * atr, (h + l) / 2 - k * atr, np.ones(len(c))
            for i in range(1, len(c)):
                if c[i - 1] <= up[i - 1]:
                    up[i] = min(up[i], up[i - 1])
                if c[i - 1] >= dn[i - 1]:
                    dn[i] = max(dn[i], dn[i - 1])
                out[i] = 1 if c[i] > up[i - 1] else -1 if c[i] < dn[i - 1] else out[i - 1]
            return pd.Series(out)
        return self._get(("st", n, k), f)

    def cloud(self) -> pd.DataFrame:
        """Ichimoku 9 / 26 / 52: conversion line, base line, and the cloud in force on each bar (worked out 26 bars before)."""
        def f():
            mid = lambda n: (self.h.rolling(n).max() + self.l.rolling(n).min()) / 2
            conv, base = mid(9), mid(26)
            a, b = ((conv + base) / 2).shift(26), mid(52).shift(26)
            return pd.DataFrame({"conv": conv, "base": base, "top": np.maximum(a, b), "bottom": np.minimum(a, b)})
        return self._get("cloud", f)

    def bands(self, n, k) -> tuple:
        """Bollinger bands: (middle, lower, upper)."""
        def f():
            m, w = self.ma(n), k * self.c.rolling(int(n)).std(ddof=0)
            return m, m - w, m + w
        return self._get(("bands", n, k), f)

    def patterns(self, up: bool) -> pd.DataFrame:
        """Reversal candlesticks, marked on their last candle. Bullish ones need a fall before them (close under the 20-day EMA), bearish a rise."""
        def f():
            g = 1 if up else -1                                        # bearish patterns are the bullish ones upside down
            o, c, h, l = g * self.d["open"], g * self.c, g * (self.h if up else self.l), g * (self.l if up else self.h)
            body, size = (c - o).abs(), self.atr().shift()
            o1, c1, o2, c2, b1, b2 = o.shift(), c.shift(), o.shift(2), c.shift(2), body.shift(), body.shift(2)
            late = c < g * self.c.ewm(span=20, adjust=False).mean()
            late = late | late.shift(1, fill_value=False) | late.shift(2, fill_value=False)
            rows = {"engulfing": (c1 < o1) & (c > o) & (o <= c1) & (c >= o1) & (b1 > .1 * size) & (body > .5 * size),
                    "piercing line" if up else "dark cloud cover": (c1 < o1) & (c > o) & (o < c1) & (c > (o1 + c1) / 2) & (c < o1) & (b1 > .5 * size),
                    "hammer" if up else "shooting star": (np.minimum(o, c) - l >= 2 * body) & (h - np.maximum(o, c) <= .3 * (h - l).abs()) & (body > 0)
                    & ((h - l).abs() > .7 * size),
                    "morning star" if up else "evening star": (c2 < o2) & (b2 > .5 * size) & (b1 < .4 * b2) & (np.maximum(o1, c1) <= c2 + .2 * b2) & (c > o)
                    & (c > (o2 + c2) / 2)}
            return pd.DataFrame({k: v.fillna(False) & late for k, v in rows.items()})
        return self._get(("patterns", up), f)

    def confirmed(self, up: bool) -> pd.Series:
        """Close beyond the far end of the pattern within three bars after it."""
        def f():
            hit, out = self.patterns(up).any(axis=1), pd.Series(False, index=self.c.index)
            edge = self.h.rolling(3).max() if up else self.l.rolling(3).min()
            one = self.patterns(up).iloc[:, 2]                          # hammer / shooting star: one candle only
            edge = edge.where(~one, self.h if up else self.l).where(hit)
            for k in (1, 2, 3):
                e = edge.shift(k)
                out |= (self.c > e) & (self.c.shift() <= e) if up else (self.c < e) & (self.c.shift() >= e)
            return out
        return self._get(("confirmed", up), f)

    def levels(self) -> pd.DataFrame:
        """Support and resistance for each bar, from earlier bars only: prices where the market turned at least twice in the last 120 bars
        (turning points within 3% of each other). A turning point is the highest or lowest of 5 bars on both sides, so it is known 5 bars later."""
        def f():
            n, w, look = len(self.c), 5, 120
            h, l, c = self.h.to_numpy(), self.l.to_numpy(), self.c.to_numpy()
            top = self.h.rolling(2 * w + 1).max().shift(-w).to_numpy()
            low = self.l.rolling(2 * w + 1).min().shift(-w).to_numpy()
            turns = [(i, x) for i in range(w, n - w) for x in ([h[i]] if h[i] == top[i] else []) + ([l[i]] if l[i] == low[i] else [])]
            out, first, last, lv, seen = np.full((n, 4), np.nan), 0, 0, [], None
            for i in range(1, n):
                while last < len(turns) and turns[last][0] + w < i:
                    last += 1
                while first < last and turns[first][0] < i - look:
                    first += 1
                if (first, last) != seen:
                    seen, lv, grp = (first, last), [], []
                    for x in sorted(t[1] for t in turns[first:last]) + [np.inf]:
                        if grp and x > grp[0] * 1.03:
                            if len(grp) > 1:
                                lv.append(sum(grp) / len(grp))
                            grp = []
                        grp.append(x)
                hi, lo = c[max(0, i - 3):i].max(), c[max(0, i - 3):i].min()
                for j, ref, below in ((0, c[i - 1], True), (1, c[i - 1], False), (2, hi, True), (3, lo, False)):
                    z = [x for x in lv if (x <= ref if below else x > ref)]
                    if z:
                        out[i, j] = z[-1] if below else z[0]
            return pd.DataFrame(out, columns=["sup", "res", "sup3", "res3"])   # ..3: seen from the last three closes, so a slow break counts too
        return self._get("levels", f)

    @staticmethod
    def _up(a, b):
        """a crosses above b"""
        now, b = a > b, b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
        return now & (a.shift() <= b.shift())

    def entry(self, k: str, p: dict) -> np.ndarray:
        def f():
            if k == "score":
                calm = self.c < self.ma(20) + 3 * self.atr()
                return (self.score() >= p["score_in"]) & self.readings()["VN-Index above its MA50"] & calm
            if k == "cross":
                return self._up(self.ma(p["fast"]), self.ma(p["slow"]))
            if k == "above":
                return self.ma(p["fast"]) > self.ma(p["slow"])
            if k == "long":
                return self.c > self.ma(p["long"])
            if k == "macd":
                return self._up(self.macd(), 0)
            if k == "rsi_dip":
                return self._up(self.rsi(p["rsi_n"]), p["rsi_lo"])
            if k == "rsi_50":
                return self.rsi(p["rsi_n"]) > 50
            if k == "high":
                return self.c > self.h.shift().rolling(int(p["high_n"])).max()
            if k == "bb":
                m = self.ma(p["bb_n"])
                return self._up(self.c, m - p["bb_k"] * self.c.rolling(int(p["bb_n"])).std(ddof=0))
            if k == "st":
                s = self.supertrend(p["st_n"], p["st_k"])
                return (s > 0) & (s.shift() < 0)
            if k == "vol":
                v = self.d["volume"]
                return v > p["vol_x"] * v.shift().rolling(20).mean()
            if k == "ichi":
                x = self.cloud()
                dip = (self.c < x["base"]).shift(fill_value=False).rolling(10, min_periods=1).max() > 0
                return (self.c > x["bottom"]) & dip & self._up(self.c, x["conv"])
            if k == "rsi2":
                return self.rsi(2) < 10
            if k == "squeeze":
                m, lo, up = self.bands(p["bb_n"], p["bb_k"])
                w = (up - lo) / m
                a, b = w.rolling(125).min(), w.rolling(125).max()
                tight = (w <= a + .2 * (b - a)).shift(fill_value=False).rolling(10, min_periods=1).max() > 0
                return tight & self._up(self.c, up)
            if k == "candle":
                return self.confirmed(True)
            if k == "sup":
                s = self.levels()["sup"]
                return (self.l <= s * 1.01) & (self.c > s) & (self.c > self.d["open"]) & (self.c > self.c.shift())
            if k == "res":
                return self.c > self.levels()["res3"] * 1.01
            raise KeyError(k)
        return self._get(("in", k) + tuple(p[x] for x in PARAMS), lambda: f().to_numpy(dtype=bool))

    def exit(self, k: str, p: dict) -> np.ndarray:
        def f():
            if k == "score":
                return self.score() <= p["score_out"]
            if k == "cross":
                return self.ma(p["fast"]) < self.ma(p["slow"])
            if k == "fast":
                return self.c < self.ma(p["fast"])
            if k == "macd":
                return self._up(-self.macd(), 0)
            if k == "rsi_hot":
                return self._up(-self.rsi(p["rsi_n"]), -p["rsi_hi"])
            if k == "low":
                return self.c < self.l.shift().rolling(int(p["low_n"])).min()
            if k == "st":
                return self.supertrend(p["st_n"], p["st_k"]) < 0
            if k == "ichi":
                return self.c < self.cloud()["bottom"]
            if k == "ma5":
                return self.c > self.ma(5)
            if k == "bb_low":
                return self.c < self.bands(p["bb_n"], p["bb_k"])[1]
            if k == "candle":
                return self.confirmed(False)
            if k == "sup":
                return self.c < self.levels()["sup3"] * .99
            if k == "res":
                r = self.levels()["res"]
                return (self.h >= r * .99) & (self.c < r) & (self.c < self.d["open"])
            raise KeyError(k)
        return self._get(("out", k) + tuple(p[x] for x in PARAMS), lambda: f().to_numpy(dtype=bool))

    def entries(self, p: dict) -> np.ndarray:
        """All or any of the chosen rules. With "all", a rule stays valid for `window` sessions, so that rules which fire a few
        days apart can work together; the signal comes on the day the last of them is met."""
        if not p["entry"]:
            return np.zeros(len(self.c), bool)
        got = [self.entry(k, p) for k in p["entry"]]
        if not p["all"]:
            return np.logical_or.reduce(got)
        if len(got) == 1:
            return got[0]
        w = max(1, int(p["window"]))
        live = np.logical_and.reduce([pd.Series(g).rolling(w, min_periods=1).max().to_numpy() > 0 for g in got])
        return live & np.logical_or.reduce(got) & ~np.r_[False, live[:-1]]

    def exits(self, p: dict) -> np.ndarray:
        return np.logical_or.reduce([np.zeros(len(self.c), bool)] + [self.exit(k, p) for k in p["exit"]])


def levels_now(sig: Signals) -> dict:
    """Support and resistance around the latest close: what the next bar will be judged by."""
    d = sig.d.tail(200)
    nxt = d.iloc[[-1]].assign(time=pd.to_datetime(d["time"].iloc[-1]) + pd.Timedelta(minutes=30 if sig.intra else 1440))
    return Signals(pd.concat([d, nxt])).levels().iloc[-1].to_dict()


# ---------------------------------------------------------------- simulation
def run(sig: Signals, p: dict, start: int = 0, end: int | None = None) -> dict:
    """Trade the rules on bars start..end-1 with all the money in each trade."""
    end = len(sig.c) if end is None else end
    o, h, l, c = (sig.d[x].tolist() for x in ("open", "high", "low", "close"))
    v, ka, atr = sig.d["volume"].tolist(), p["atr"], sig.atr().tolist()
    buy, sell = sig.entries(p), sig.exits(p)
    free, free_short, ref, day = sig.free.tolist(), sig.free_short.tolist(), sig.ref.tolist(), sig.day.tolist()
    fresh = sell & ~np.r_[True, sell[:-1]]                       # a short opens only on the day the exit rules are first met
    fee, stop, target, trail, limit = p["fee"] / 100, p["stop"] / 100, p["target"] / 100, p["trail"] / 100, int(p["days"])
    cash, n, side, trades, eq = 1.0, 0.0, 0, [], []              # n shares, side +1 bought, -1 sold short, 0 none
    want, want_out = 0, False                                    # position to open / to close at the next open
    why, ei, ep, peak, spent = "", 0, 0.0, 0.0, 0.0

    def worth(px, close=False):
        if side > 0:
            return n * px * ((1 - fee - TAX) if close else 1)
        return max(spent + n * ep * (1 - fee - TAX) - n * px * ((1 + fee) if close else 1), 1e-9)

    def levels(i):
        """(stop, target) prices in force; None = not set."""
        s = ([ep * (1 - side * stop)] if stop else []) + ([peak * (1 - side * trail)] if trail else []) + ([peak - side * ka * atr[i]] if ka else [])
        return (max(s) if side > 0 else min(s)) if s else None, ep * (1 + side * target) if target else None

    for i in range(start, end):
        locked = not v[i] or (h[i] == l[i] and abs(c[i] / ref[i] - 1) > .04)
        if side and not locked and i >= (free if side > 0 else free_short)[ei]:
            px = 0.0
            if want_out:
                px = o[i]
            else:
                st, tg = levels(i - 1)
                if st and (l[i] <= st if side > 0 else h[i] >= st):
                    px = min(o[i], st) if side > 0 else max(o[i], st)
                    why = "Stop" if stop and st == ep * (1 - side * stop) else "Trailing stop"
                elif tg and (h[i] >= tg if side > 0 else l[i] <= tg):
                    px, why = max(o[i], tg) if side > 0 else min(o[i], tg), "Target"
                want = 0 if px else want
            if px:
                cash = worth(px, True)
                trades.append({"in": ei, "out": i, "buy": ep, "sell": px, "ret": cash / spent - 1, "why": why, "open": False, "side": side, "held": day[i] - day[ei]})
                side, want_out = 0, False
                if not p["short"]:
                    want = 0
                elif want:                                       # turn round at the same open
                    side, ep, ei, peak, spent = want, o[i], i, o[i], cash
                    n, want = cash * (1 - fee) / ep if side > 0 else cash / ep, 0
        elif want and not side and not locked:
            side, ep, ei, peak, spent = want, o[i], i, o[i], cash
            n, want = cash * (1 - fee) / ep if side > 0 else cash / ep, 0
        if side:
            peak = max(peak, c[i]) if side > 0 else min(peak, c[i])
            if not want_out:
                if sell[i] if side > 0 else buy[i] and not sell[i]:
                    want_out, why = True, "Exit rule" if side > 0 else "Entry rule"
                    want = -side if p["short"] else 0
                elif limit and day[i] - day[ei] + 1 >= limit:
                    want_out, why = True, "Time limit"
        else:
            want = 1 if buy[i] and not sell[i] else -1 if p["short"] and fresh[i] else 0
        eq.append(worth(c[i]) if side else cash)
    state = {"pos": {1: "in", 0: "out", -1: "short"}[side], "buy_next": want > 0, "short_next": want < 0, "sell_next": want_out, "why": why if want_out else ""}
    if side:
        st, tg = levels(end - 1)
        state |= {"since": ei, "price": ep, "stop": st, "target": tg}
        trades.append({"in": ei, "out": end - 1, "buy": ep, "sell": c[end - 1], "ret": worth(c[end - 1]) / spent - 1,
                       "why": "Still open", "open": True, "side": side, "held": day[end - 1] - day[ei]})
    return {"trades": trades, "equity": np.array(eq), "state": state, "start": start, "end": end, "year": sig.year}


def _risk(eq: np.ndarray, year: int = YEAR) -> dict:
    r = np.diff(np.r_[1.0, eq]) / np.r_[1.0, eq[:-1]]
    down = math.sqrt(np.mean(np.minimum(r, 0) ** 2)) if len(r) else 0
    sd = r.std()
    return {"net": eq[-1] - 1, "cagr": eq[-1] ** (year / len(eq)) - 1, "dd": float((1 - eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]).max()),
            "sharpe": r.mean() / sd * math.sqrt(year) if sd > 0 else math.nan,
            "sortino": r.mean() / down * math.sqrt(year) if down > 0 else math.nan}


def stats(bt: dict) -> dict:
    done = [t for t in bt["trades"] if not t["open"]]
    win, loss = [t["ret"] for t in done if t["ret"] > 0], [t["ret"] for t in done if t["ret"] <= 0]
    days = sum(t["out"] - t["in"] for t in bt["trades"])
    return {**_risk(bt["equity"], bt["year"]), "trades": len(done), "win": len(win) / len(done) if done else math.nan,
            "pf": sum(win) / -sum(loss) if loss and sum(loss) < 0 else math.nan,
            "avg_win": np.mean(win) if win else math.nan, "avg_loss": np.mean(loss) if loss else math.nan,
            "hold": np.mean([t["out"] - t["in"] for t in done]) if done else math.nan, "exposure": days / max(1, len(bt["equity"]))}


def hold(sig: Signals, start: int, end: int, fee: float) -> np.ndarray:
    """Value of buying at the first open and keeping the shares."""
    return sig.c.to_numpy()[start:end] / sig.d["open"].iloc[start] * (1 - fee / 100)


# ---------------------------------------------------------------- search
def candidates(fee: float) -> list[dict]:
    e = []
    for f, s in ((10, 30), (20, 50), (10, 50), (50, 100)):
        e += [dict(entry=["cross"], exit=["cross"], fast=f, slow=s)]
    for n, x in itertools.product((20, 55), (10, 20)):
        e += [dict(entry=["high"], exit=["low"], high_n=n, low_n=x), dict(entry=["high", "vol"], exit=["low"], high_n=n, low_n=x)]
    for k in (2.0, 3.0):
        e += [dict(entry=["st"], exit=["st"], st_k=k), dict(entry=["st", "long"], exit=["st"], st_k=k)]
    e += [dict(entry=["macd"], exit=["macd"]), dict(entry=["macd", "long"], exit=["macd"]), dict(entry=["macd", "above"], exit=["fast"])]
    for lo in (30, 35, 40):
        e += [dict(entry=["rsi_dip"], exit=["rsi_hot"], rsi_lo=lo), dict(entry=["rsi_dip", "long"], exit=["rsi_hot"], rsi_lo=lo)]
    e += [dict(entry=["bb"], exit=["rsi_hot"]), dict(entry=["bb", "long"], exit=["rsi_hot"])]
    e += [dict(entry=["ichi"], exit=["ichi"]), dict(entry=["rsi2", "long"], exit=["ma5"]), dict(entry=["squeeze"], exit=["bb_low"]),
          dict(entry=["candle", "long"], exit=["candle"]), dict(entry=["sup"], exit=["sup", "res"]), dict(entry=["res"], exit=["sup"])]
    out = []
    for x, stop, trail, target in itertools.product(e, (0, 7, 10), (0, 10, 15), (0, 15, 25)):
        if not (stop and trail and trail <= stop):
            out.append(config(**x, stop=stop, trail=trail, target=target, fee=fee))
    return out


def search(sig: Signals, start: int, end: int, fee: float, top: int = 8, split: float = .7, min_trades: int = 6) -> dict | None:
    """Rank the candidates on the first part of the period only; the last part then shows how they do on unseen prices."""
    cut = start + int((end - start) * split)
    if cut - start < 200 or end - cut < 60:
        return None
    found, tried = [], 0
    for p in candidates(fee):
        tried += 1
        a = stats(run(sig, p, start, cut))
        if a["trades"] >= min_trades and a["net"] > 0 and not math.isnan(a["sharpe"]):
            found.append((a["sharpe"], p, a))
    found.sort(key=lambda x: -x[0])
    best, seen = [], set()
    for _, p, a in found:                                    # keep variety: at most two versions of one entry idea
        k = tuple(p["entry"])
        if sum(s == k for s in (tuple(b["p"]["entry"]) for b in best)) >= 2 or (round(a["net"], 6), a["trades"]) in seen:
            continue
        seen.add((round(a["net"], 6), a["trades"]))
        best.append({"p": p, "train": a, "test": stats(run(sig, p, cut, end))})
        if len(best) == top:
            break
    return {"best": best, "tried": tried, "cut": cut, "hold_train": _risk(hold(sig, start, cut, fee)),
            "hold_test": _risk(hold(sig, cut, end, fee))}


def describe(p: dict) -> str:
    """Short text for a rule set."""
    i = {"score": f"score {p['score_in']} or more with VN-Index above its MA50, price not overstretched", "cross": f"MA{p['fast']} crosses above MA{p['slow']}", "above": f"MA{p['fast']} above MA{p['slow']}", "long": f"close above MA{p['long']}",
         "macd": "MACD crosses up", "rsi_dip": f"RSI back above {p['rsi_lo']}", "rsi_50": "RSI above 50", "high": f"new {p['high_n']}-day high",
         "bb": "back above lower Bollinger band", "st": f"Supertrend({p['st_n']}, {p['st_k']:g}) turns up", "vol": f"volume above {p['vol_x']:g}× average",
         "ichi": "Ichimoku pullback ends above the cloud", "rsi2": "RSI(2) below 10", "squeeze": "break above upper band after a squeeze",
         "candle": "bullish candlestick pattern", "sup": "bounce off support", "res": "break above resistance"}
    x = {"score": f"score {p['score_out']} or less", "cross": f"MA{p['fast']} below MA{p['slow']}", "fast": f"close below MA{p['fast']}", "macd": "MACD crosses down",
         "rsi_hot": f"RSI back below {p['rsi_hi']}", "low": f"new {p['low_n']}-day low", "st": "Supertrend turns down",
         "ichi": "close below the cloud", "ma5": "close above MA5", "bb_low": "close below lower Bollinger band", "candle": "bearish candlestick pattern",
         "sup": "close below support", "res": "turned back at resistance"}
    out = [x[k] for k in p["exit"]] + [f"{n} {p[k]:g}%" for k, n in (("stop", "stop"), ("trail", "trailing stop"), ("target", "target")) if p[k]]
    out += [f"trailing stop {p['atr']:g} × ATR"] if p["atr"] else []
    out += [f"after {p['days']} sessions"] if p["days"] else []
    return f"Buy: {(' + ' if p['all'] else ' or ').join(i[k] for k in p['entry']) or '–'} · Sell: {' or '.join(out) or '–'}"
