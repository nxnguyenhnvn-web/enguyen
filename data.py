"""Data access: prices cross-checked across Vietcap, Entrade, VNDirect and Vietstock;
Vietcap IQ (TTM ratios, profile, news) + Google News RSS."""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import pandas as pd

H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Content-Type": "application/json",
     "Referer": "https://trading.vietcap.com.vn/", "Origin": "https://trading.vietcap.com.vn"}
IQ = "https://iq.vietcap.com.vn/api/iq-insight-service/v1"


def _get(url, payload=None, raw=False):
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload else None, headers=H)
    with urllib.request.urlopen(req, timeout=20) as r:
        body = r.read()
    return body if raw else json.loads(body)


UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
      "Accept": "application/json, text/plain, */*"}


def _frame(d, scale=1.0):
    return pd.DataFrame({"time": pd.to_datetime(np.array(d["t"], dtype="int64"), unit="s").normalize(),
                         "open": np.array(d["o"], float) / scale, "high": np.array(d["h"], float) / scale,
                         "low": np.array(d["l"], float) / scale, "close": np.array(d["c"], float) / scale,
                         "volume": np.array(d["v"], float)})


def _vietcap(symbol, days):
    d = _get("https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart",
             {"timeFrame": "ONE_DAY", "symbols": [symbol], "to": int(time.time()) + 86400, "countBack": days})[0]
    df = _frame(d, 1 if "INDEX" in symbol else 1000)
    if "INDEX" not in symbol and d.get("accumulatedValue"):
        # value in million VND → session VWAP in 1,000 VND (UPCoM reference price)
        df["avg"] = np.array(d["accumulatedValue"], dtype=float) * 1000 / df["volume"].replace(0, np.nan)
    return df


def _entrade(symbol, days):  # DNSE; reachable from outside Vietnam
    kind = "index" if "INDEX" in symbol else "stock"
    to = int(time.time()) + 86400
    url = (f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}?from={to - days * 2 * 86400}&to={to}"
           f"&symbol={symbol}&resolution=1D")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        return _frame(json.loads(r.read()))


def _vndirect(symbol, days):
    to = int(time.time()) + 86400
    url = (f"https://dchart-api.vndirect.com.vn/dchart/history?resolution=D&symbol={symbol}"
           f"&from={to - days * 2 * 86400}&to={to}")
    h = {**UA, "Origin": "https://dchart.vndirect.com.vn", "Referer": "https://dchart.vndirect.com.vn/"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=20) as r:
        return _frame(json.loads(r.read()))


def _vietstock(symbol, days):
    to = int(time.time()) + 86400
    url = (f"https://api.vietstock.vn/tvnew/history?symbol={symbol}&resolution=1D"
           f"&from={to - days * 2 * 86400}&to={to}")
    h = {**UA, "Referer": "https://stockchart.vietstock.vn/"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=20) as r:
        return _frame(json.loads(r.read()), 1 if "INDEX" in symbol else 1000)


# Priority order: when sources agree, rows come from the first one that has them.
SOURCES = [("Vietcap", _vietcap), ("Entrade", _entrade), ("VNDirect", _vndirect), ("Vietstock", _vietstock)]
CROSS_CHECK_WAIT = 6   # seconds to wait for all sources before using the ones that answered
TOLERANCE = 0.01  # sources differ by up to ~0.5% after dividend adjustments; >1% is treated as a real disagreement


def _clean(df, symbol, days):
    if df.empty:
        return df
    if "INDEX" not in symbol:
        df = df[df["volume"] > 0]
    return df.drop_duplicates("time").tail(days).reset_index(drop=True)


def _single(symbol, days):
    for name, fn in SOURCES:
        try:
            df = _clean(fn(symbol, days), symbol, days)
        except Exception:
            continue
        if not df.empty:
            df.attrs.update(source=name, sources=[name], fixed_days=0, last_spread=np.nan)
            return df
    return pd.DataFrame()


def history(symbol: str, days: int = 1500, cross_check: bool = True) -> pd.DataFrame:
    """Daily OHLCV in 1,000 VND (index in points). Never raises.

    cross_check=True fetches every source in parallel and, day by day, keeps the close most sources
    agree on: a day where the preferred source is >1% away from the others' median is replaced by a
    row from a source that agrees. cross_check=False takes the first source that answers (fast path,
    used for the ~125-stock ML universe).
    df.attrs: source (main source), sources (all that answered), fixed_days (days corrected),
    last_spread (max % gap between sources on the latest close).
    """
    if not cross_check:
        return _single(symbol, days)
    got = {}
    ex = ThreadPoolExecutor(max_workers=len(SOURCES))
    futs = {ex.submit(fn, symbol, days): name for name, fn in SOURCES}
    # Some sources stall (rather than refuse) from servers outside Vietnam: use whatever answered in time.
    done, _ = wait(futs, timeout=CROSS_CHECK_WAIT)
    ex.shutdown(wait=False, cancel_futures=True)
    for f in done:
        try:
            df = _clean(f.result(), symbol, days)
            if not df.empty:
                got[futs[f]] = df.set_index("time")
        except Exception:
            pass
    if not got:                       # nothing answered in time: fall back to the slow, sequential path
        return _single(symbol, days)
    names = [n for n, _ in SOURCES if n in got]
    closes = pd.DataFrame({n: got[n]["close"] for n in names}).sort_index()
    # Main source: the longest history among sources that match the cross-source median on >=99% of
    # their days (a source that adjusts past prices differently fails this), ties broken by priority.
    med_all = closes.median(axis=1)
    off_rate = {n: float(((closes[n] / med_all - 1).abs() > TOLERANCE).sum()) / len(got[n]) for n in names}
    main = max(names, key=lambda n: (len(names) < 3 or off_rate[n] <= 0.01, len(got[n]), -names.index(n)))
    out = got[main][["open", "high", "low", "close", "volume"]].copy()
    fixed = 0
    if len(names) >= 3:
        others = closes.drop(columns=main).reindex(out.index)
        med = others.median(axis=1)
        suspect = (others.notna().sum(axis=1) >= 2) & ((out["close"] / med - 1).abs() > TOLERANCE)
        for day in out.index[suspect]:
            row = others.loc[day].dropna()
            agree = [n for n in row.index if abs(row[n] / med[day] - 1) <= TOLERANCE]
            if len(agree) >= 2:   # at least two other sources agree with each other, not with the main one
                out.loc[day, ["open", "high", "low", "close", "volume"]] = \
                    got[agree[0]].loc[day, ["open", "high", "low", "close", "volume"]].values
                fixed += 1
    if "avg" in got.get("Vietcap", pd.DataFrame()):
        out["avg"] = got["Vietcap"]["avg"].reindex(out.index)
    out = out.reset_index()
    last = closes.loc[out["time"].iloc[-1]].dropna() if out["time"].iloc[-1] in closes.index else pd.Series()
    out.attrs.update(source=main, sources=names, fixed_days=fixed,
                     last_spread=float(last.max() / last.min() - 1) if len(last) > 1 else np.nan)
    return out


def intraday(symbol: str) -> pd.DataFrame:
    """Finished 30-minute bars in 1,000 VND (index in points), Vietnam time at the START of each bar. Never raises.

    Vietstock has a year; VNDirect about six months and Entrade about three serve when it does not answer."""
    now, kind = int(time.time()), "index" if "INDEX" in symbol else "stock"
    span = f"from={now - 400 * 86400}&to={now + 3600}"
    for url, extra, scale in (
            (f"https://api.vietstock.vn/tvnew/history?symbol={symbol}&resolution=30&{span}", {"Referer": "https://stockchart.vietstock.vn/"}, 1 if kind == "index" else 1000),
            (f"https://dchart-api.vndirect.com.vn/dchart/history?resolution=30&symbol={symbol}&{span}",
             {"Origin": "https://dchart.vndirect.com.vn", "Referer": "https://dchart.vndirect.com.vn/"}, 1),
            (f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}?{span}&symbol={symbol}&resolution=30", {}, 1)):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **extra}), timeout=8) as r:
                d = json.loads(r.read())
            t = pd.to_datetime(np.array(d["t"], dtype="int64"), unit="s")
            df = pd.DataFrame({"time": t + pd.Timedelta(hours=7), **{n: np.array(d[k], float) / scale for n, k in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"))},
                               "volume": np.array(d["v"], float)})
            df = df[t + pd.Timedelta(minutes=30) <= pd.Timestamp(now, unit="s")]             # the bar being formed is left out
            if kind == "stock":
                df = df[df["volume"] > 0]
            df = df.drop_duplicates("time").sort_values("time")
            hole = df["time"].diff() > pd.Timedelta(days=20)                                   # keep only what follows the last long gap
            if hole.any():
                df = df[df["time"] >= df.loc[hole, "time"].iloc[-1]]
            if len(df):
                return df.reset_index(drop=True)
        except Exception:
            continue
    return pd.DataFrame()


def profile(symbol: str) -> dict:
    try:
        return _get(f"{IQ}/company/{symbol}")["data"] or {}
    except Exception:
        return {}


def ratios_ttm(symbol: str) -> pd.DataFrame:
    """Quarterly TTM ratio history (oldest → newest)."""
    try:
        df = pd.DataFrame(_get(f"{IQ}/company/{symbol}/statistics-financial")["data"])
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    df = df[df["ratioType"] == "RATIO_TTM"].copy() if "ratioType" in df else df
    df["period"] = df["yearReport"].astype(str) + "-Q" + df["quarter"].astype(str)
    df = df.sort_values(["yearReport", "quarter"]).reset_index(drop=True)
    # back out TTM revenue & earnings from valuation multiples to compute YoY growth
    with np.errstate(divide="ignore", invalid="ignore"):
        df["ttm_revenue"] = np.where(df["ps"] > 0, df["marketCap"] / df["ps"], np.nan)
        df["ttm_earnings"] = np.where(df["pe"] > 0, df["marketCap"] / df["pe"], np.nan)
    df["rev_growth"] = df["ttm_revenue"] / df["ttm_revenue"].shift(4) - 1
    df["eps_growth"] = df["ttm_earnings"] / df["ttm_earnings"].shift(4) - 1
    return df


def fa_dict(r: pd.DataFrame, prof: dict, price: float) -> dict:
    if r.empty:
        return {}
    last = r.iloc[-1]
    g = lambda k: float(last[k]) if k in last and pd.notna(last[k]) else np.nan
    dps = prof.get("dividendPerShareTsr")
    return {
        "period": last["period"], "pe": g("pe"), "pb": g("pb"), "ps": g("ps"), "ev_ebitda": g("evToEbitda"),
        "roe": g("roe"), "roa": g("roa"), "roic": g("roic"), "gross_margin": g("grossMargin"),
        "net_margin": g("afterTaxProfitMargin"), "de": g("debtToEquity"), "current_ratio": g("currentRatio"),
        "quick_ratio": g("quickRatio"), "cash_cycle": g("cashCycle"), "asset_turnover": g("assetTurnover"),
        "rev_growth": g("rev_growth"), "eps_growth": g("eps_growth"),
        # Vietcap reports 0 when it has no dividend data, so treat 0 as unknown
        "div_yield": (dps / 1000 / price) if dps and price else (g("dividendYield") or np.nan),
        "market_cap_bn": g("marketCap") / 1e9,
    }


def news_vietcap(symbol: str, n: int = 15) -> pd.DataFrame:
    try:
        to = pd.Timestamp.today()
        u = (f"{IQ}/news?ticker={symbol}&page=0&size={n}&languageId=1"
             f"&fromDate={(to - pd.Timedelta(days=365)):%Y%m%d}&toDate={to:%Y%m%d}")
        items = _get(u)["data"]["content"]
        return pd.DataFrame([{"date": i.get("publicDate", "")[:10], "title": i.get("newsTitle"),
                              "source": "Vietcap IQ",
                              "link": "https://www.google.com/search?q=" + urllib.parse.quote(i.get("newsTitle") or "")}
                             for i in items])
    except Exception:
        return pd.DataFrame()


def news_google(symbol: str, name: str = "", n: int = 15) -> pd.DataFrame:
    try:
        q = urllib.parse.quote(f'"{symbol}" cổ phiếu {name}'.strip())
        x = _get(f"https://news.google.com/rss/search?q={q}&hl=vi&gl=VN&ceid=VN:vi", raw=True)
        rows = []
        for it in ET.fromstring(x).iter("item"):
            rows.append({"date": pd.to_datetime(it.findtext("pubDate"), errors="coerce").strftime("%Y-%m-%d"),
                         "title": it.findtext("title"), "source": it.findtext("source") or "Google News",
                         "link": it.findtext("link")})
        return pd.DataFrame(rows).head(n)
    except Exception:
        return pd.DataFrame()


def market_regime(idx: pd.DataFrame) -> dict | None:
    if idx.empty or len(idx) < 200:
        return None
    c = idx["close"]
    return {"close": float(c.iloc[-1]), "above_ma200": bool(c.iloc[-1] > c.tail(200).mean()),
            "ret_3m": float(c.iloc[-1] / c.iloc[-64] - 1)}
