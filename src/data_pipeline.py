"""
Market Data & Quantitative Feature Pipeline (src/data_pipeline.py).

Fetches 15-minute intraday and daily OHLCV across dual watchlists, volatility
term structure (VIX/VIX3M/VIX9D), cross-asset gauges (DXY, TIP, US10Y, Oil,
MOVE, RSP, QQQE, HYG, SMH), informational international macro gauges (zero trade
setups), and computes deterministic indicators:
  - ADX(14), Dreiss Choppiness Index(14), Kaufman Efficiency Ratio(10)
  - ATR(14) & 20-day ATR expansion ratio
  - 10-day / 20-day Realized Volatility & Variance Risk Premium (VRP)
  - RVOL, Intraday VWAP, 15m candle confirmation, Opening Range High/Low
  - 52-week High/Low, PDH/PDL, 20/50/200 SMA, 20-day RS vs SPY
  - Real option-chain dealer GEX sign & walls (never fabricated)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.drive_sync import (
    DEFAULT_LIVE_DIR,
    ET_TZ,
    SEED_STATE_PATH,
    format_et_at,
    get_watchlists,
    load_state,
)

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore


MACRO_SYMBOLS: Dict[str, str] = {
    "VIX": "^VIX",
    "VIX3M": "^VIX3M",
    "VIX9D": "^VIX9D",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "TIP": "TIP",
    "MOVE": "^MOVE",
    "OIL": "CL=F",
    "USDCAD": "CAD=X",
    "RSP": "RSP",
    "QQQE": "QQQE",
    "HYG": "HYG",
    "TLT": "TLT",
    "IWM": "IWM",
    "SMH": "SMH",
    "SPY": "SPY",
    "QQQ": "QQQ",
}

SECTOR_CLUSTER_ETFS: List[str] = [
    "SMH", "IGV", "XLC", "XLF", "XLE", "XLI", "XLY", "XLV", "IWM",
    "XLP", "XLU", "XLB", "XLK",
]


# ---------------------------------------------------------------------------
# Deterministic Quantitative Indicators
# ---------------------------------------------------------------------------

def compute_true_range(df: pd.DataFrame) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    prev_close = df["Close"].astype(float).shift(1)
    return pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = compute_true_range(df)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    if len(df) < period * 2:
        return pd.Series(dtype=float, index=df.index)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    tr = compute_true_range(df)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    s_plus = plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    s_minus = minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    plus_di = 100.0 * (s_plus / atr.replace(0, np.nan))
    minus_di = 100.0 * (s_minus / atr.replace(0, np.nan))
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    if len(df) < period + 1:
        return pd.Series(dtype=float, index=df.index)
    tr = compute_true_range(df)
    sum_tr = tr.rolling(window=period, min_periods=period).sum()
    max_h = df["High"].astype(float).rolling(window=period, min_periods=period).max()
    min_l = df["Low"].astype(float).rolling(window=period, min_periods=period).min()
    hl = (max_h - min_l).replace(0, np.nan)
    ratio = (sum_tr / hl).clip(lower=1e-9)
    return (100.0 * np.log10(ratio) / math.log10(period)).clip(lower=0.0, upper=100.0)


def compute_kaufman_er(close: pd.Series, period: int = 10) -> pd.Series:
    if len(close) < period + 1:
        return pd.Series(dtype=float, index=close.index)
    c = close.astype(float)
    direction = (c - c.shift(period)).abs()
    vol = c.diff().abs().rolling(window=period, min_periods=period).sum().replace(0, np.nan)
    return (direction / vol).clip(lower=0.0, upper=1.0)


def compute_realized_vol(close: pd.Series, window: int = 20) -> Optional[float]:
    if len(close) < window + 1:
        return None
    rets = np.log(close.astype(float) / close.astype(float).shift(1)).dropna()
    if len(rets) < window:
        return None
    return round(float(rets.iloc[-window:].std(ddof=1) * math.sqrt(252) * 100.0), 2)


def compute_rvol(volume: pd.Series, lookback: int = 20) -> Optional[float]:
    v = volume.astype(float).dropna()
    if len(v) < 2:
        return None
    hist = v.iloc[-(lookback + 1) : -1] if len(v) > lookback else v.iloc[:-1]
    avg = float(hist.mean()) if len(hist) > 0 else 0.0
    if avg <= 0:
        return None
    return round(float(v.iloc[-1] / avg), 2)


def compute_intraday_microstructure(
    intraday_df: Optional[pd.DataFrame],
    daily_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute session VWAP, Opening Range (first two 15m bars), and latest 15m close."""
    if intraday_df is not None and not intraday_df.empty and "Volume" in intraday_df.columns:
        vol = intraday_df["Volume"].astype(float)
        if vol.sum() > 0:
            tp = (
                intraday_df["High"].astype(float)
                + intraday_df["Low"].astype(float)
                + intraday_df["Close"].astype(float)
            ) / 3.0
            vwap = round(float((tp * vol).sum() / vol.sum()), 2)
            or_slice = intraday_df.iloc[:2]
            or_high = round(float(or_slice["High"].max()), 2)
            or_low = round(float(or_slice["Low"].min()), 2)
            last_15m_close = round(float(intraday_df["Close"].iloc[-1]), 2)
            return {
                "vwap": vwap,
                "vwap_source": "intraday_15m_vwap",
                "or_high": or_high,
                "or_low": or_low,
                "or_mid": round((or_high + or_low) / 2.0, 2),
                "last_15m_close": last_15m_close,
                "intraday_bar_count": int(len(intraday_df)),
            }

    last = daily_df.iloc[-1]
    tp = round(float((last["High"] + last["Low"] + last["Close"]) / 3.0), 2)
    return {
        "vwap": tp,
        "vwap_source": "daily_typical_price_fallback",
        "or_high": round(float(last["High"]), 2),
        "or_low": round(float(last["Low"]), 2),
        "or_mid": tp,
        "last_15m_close": round(float(last["Close"]), 2),
        "intraday_bar_count": 0,
    }


def _bs_gamma(spot: float, strike: float, t_years: float, iv: float, r: float = 0.04) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    return float(norm.pdf(d1) / (spot * iv * sqrt_t))


def estimate_option_gex(ticker: str, spot: float) -> Dict[str, Any]:
    """Compute net dealer gamma sign and walls strictly from real option chains; never fabricated."""
    empty = {
        "gex_data_available": False,
        "net_gex_billions": None,
        "gex_sign": "UNAVAILABLE",
        "call_wall": None,
        "put_wall": None,
        "atm_iv_pct": None,
    }
    if yf is None or spot <= 0:
        return empty
    try:
        tk = yf.Ticker(ticker)
        expiries = tk.options
        if not expiries:
            return empty
        today = datetime.now().date()
        chosen = expiries[0]
        dte = 1
        for exp in expiries[:4]:
            diff = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
            if diff >= 1:
                chosen = exp
                dte = diff
                break
        chain = tk.option_chain(chosen)
        lo, hi = spot * 0.85, spot * 1.15
        calls = chain.calls[(chain.calls["strike"] >= lo) & (chain.calls["strike"] <= hi)].dropna(
            subset=["openInterest", "impliedVolatility"]
        )
        puts = chain.puts[(chain.puts["strike"] >= lo) & (chain.puts["strike"] <= hi)].dropna(
            subset=["openInterest", "impliedVolatility"]
        )
        if calls.empty or puts.empty:
            return empty

        t_yr = max(dte, 1) / 365.0
        call_gex = sum(
            _bs_gamma(spot, float(r["strike"]), t_yr, float(r["impliedVolatility"]))
            * float(r["openInterest"]) * 100.0 * spot * spot * 0.01
            for _, r in calls.iterrows()
            if float(r["impliedVolatility"]) > 0.01 and float(r["openInterest"]) > 0
        )
        put_gex = -sum(
            _bs_gamma(spot, float(r["strike"]), t_yr, float(r["impliedVolatility"]))
            * float(r["openInterest"]) * 100.0 * spot * spot * 0.01
            for _, r in puts.iterrows()
            if float(r["impliedVolatility"]) > 0.01 and float(r["openInterest"]) > 0
        )
        net_b = round((call_gex + put_gex) / 1e9, 4)
        c_idx = (calls["strike"] - spot).abs().idxmin()
        p_idx = (puts["strike"] - spot).abs().idxmin()
        atm_iv = float((calls.loc[c_idx, "impliedVolatility"] + puts.loc[p_idx, "impliedVolatility"]) / 2.0 * 100.0)
        return {
            "gex_data_available": True,
            "net_gex_billions": net_b,
            "gex_sign": "POSITIVE" if net_b >= 0 else "NEGATIVE",
            "call_wall": round(float(calls.loc[calls["openInterest"].idxmax(), "strike"]), 2),
            "put_wall": round(float(puts.loc[puts["openInterest"].idxmax(), "strike"]), 2),
            "atm_iv_pct": round(atm_iv, 2) if atm_iv > 0 else None,
        }
    except Exception:
        return empty


# ---------------------------------------------------------------------------
# Feature Extraction & Batch Fetching
# ---------------------------------------------------------------------------

def _idx_ny_date(idx_val: Any) -> Optional[date]:
    try:
        ts = pd.Timestamp(idx_val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(ET_TZ)
        return ts.date()
    except Exception:
        return None


def extract_ticker_features(
    ticker: str,
    daily_df: Optional[pd.DataFrame],
    spy_df: Optional[pd.DataFrame] = None,
    intraday_df: Optional[pd.DataFrame] = None,
    include_options_gex: bool = False,
    session_date: Optional[str] = None,
    is_premarket: bool = False,
) -> Dict[str, Any]:
    if daily_df is None or daily_df.empty or len(daily_df) < 5:
        return {"ticker": ticker, "data_status": "UNAVAILABLE", "price": None}

    df = daily_df.dropna(subset=["High", "Low", "Close"]).copy()
    if len(df) < 5:
        return {"ticker": ticker, "data_status": "UNAVAILABLE", "price": None}

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    # Determine whether today's daily session bar is already present in daily_df.
    # Pre-market (before 09:30 ET), daily_df.iloc[-1] IS yesterday's completed session (T-1),
    # NOT today; using iloc[-2] pre-market caused an off-by-one stale PDH/PDL/PDC bug.
    target_dt = None
    if session_date:
        try:
            target_dt = datetime.strptime(session_date, "%Y-%m-%d").date()
        except Exception:
            target_dt = None
    last_daily_dt = _idx_ny_date(df.index[-1])
    has_today_daily = bool(target_dt is not None and last_daily_dt == target_dt)
    prior_idx = -2 if (has_today_daily or (target_dt is None and not is_premarket)) and len(df) >= 2 else -1

    # Filter intraday_df strictly to today's NY date when session_date is provided
    # so prior-day 15m bars are NEVER recycled as today's ORB / RTH open.
    today_intraday = intraday_df
    if today_intraday is not None and not today_intraday.empty and target_dt is not None:
        ny_dates = [_idx_ny_date(ts) for ts in today_intraday.index]
        mask = [d == target_dt for d in ny_dates]
        today_intraday = today_intraday.loc[mask] if any(mask) else today_intraday.iloc[0:0]

    premarket_price: Optional[float] = None
    if is_premarket:
        if today_intraday is not None and not today_intraday.empty and "Close" in today_intraday.columns:
            pm_closes = today_intraday["Close"].astype(float).dropna()
            if not pm_closes.empty:
                premarket_price = float(pm_closes.iloc[-1])
        # Do not treat pre-market bars as a formed RTH Opening Range
        micro = compute_intraday_microstructure(None, df)
        if premarket_price is not None:
            last_price = premarket_price
            micro["last_15m_close"] = round(premarket_price, 2)
        else:
            last_price = float(close.iloc[-1])
    else:
        micro = compute_intraday_microstructure(today_intraday, df)
        last_price = float(micro["last_15m_close"]) if micro["intraday_bar_count"] > 0 else float(close.iloc[-1])

    pdc = round(float(close.iloc[prior_idx]), 2)
    pdh = round(float(high.iloc[prior_idx]), 2)
    pdl = round(float(low.iloc[prior_idx]), 2)
    prev_close = pdc
    chg_pct = ((last_price / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

    adx_s = compute_adx(df, 14)
    chop_s = compute_choppiness_index(df, 14)
    er_s = compute_kaufman_er(close, 10)
    atr_s = compute_atr(df, 14)

    adx_val = round(float(adx_s.iloc[-1]), 2) if not adx_s.empty and pd.notna(adx_s.iloc[-1]) else None
    chop_val = round(float(chop_s.iloc[-1]), 2) if not chop_s.empty and pd.notna(chop_s.iloc[-1]) else None
    er_val = round(float(er_s.iloc[-1]), 3) if not er_s.empty and pd.notna(er_s.iloc[-1]) else None
    atr_val = round(float(atr_s.iloc[-1]), 3) if not atr_s.empty and pd.notna(atr_s.iloc[-1]) else None
    atr_20 = float(atr_s.iloc[-20:].mean()) if len(atr_s.dropna()) >= 20 else None
    atr_exp = round(atr_val / atr_20, 2) if (atr_val and atr_20 and atr_20 > 0) else None

    rv_10 = compute_realized_vol(close, 10)
    rv_20 = compute_realized_vol(close, 20)
    rvol = compute_rvol(vol, 20)

    w52 = df.iloc[-252:] if len(df) >= 252 else df
    high_52w = round(float(w52["High"].max()), 2)
    low_52w = round(float(w52["Low"].min()), 2)
    ref_20_idx = prior_idx - 20
    runup_20d_pct = (
        round(((pdc - float(close.iloc[ref_20_idx])) / float(close.iloc[ref_20_idx])) * 100.0, 2)
        if len(close) >= abs(ref_20_idx) and float(close.iloc[ref_20_idx]) > 0
        else None
    )
    dd_52w_high_pct = round(((pdc - high_52w) / high_52w) * 100.0, 2) if high_52w > 0 else None
    if is_premarket:
        rth_open = round(last_price, 2)
        gap_pct = round(((last_price - pdc) / pdc) * 100.0, 2) if pdc > 0 else 0.0
        day_high = round(last_price, 2)
        day_low = round(last_price, 2)
        day_range = 0.0
    else:
        rth_open = (
            round(float(today_intraday["Open"].iloc[0]), 2)
            if (today_intraday is not None and not today_intraday.empty and "Open" in today_intraday.columns)
            else round(float(df["Open"].iloc[-1]), 2) if "Open" in df.columns else round(last_price, 2)
        )
        gap_pct = round(((rth_open - pdc) / pdc) * 100.0, 2) if pdc > 0 else 0.0
        day_high = (
            round(float(today_intraday["High"].max()), 2)
            if (today_intraday is not None and not today_intraday.empty and "High" in today_intraday.columns)
            else round(float(high.iloc[-1]), 2)
        )
        day_low = (
            round(float(today_intraday["Low"].min()), 2)
            if (today_intraday is not None and not today_intraday.empty and "Low" in today_intraday.columns)
            else round(float(low.iloc[-1]), 2)
        )
        day_range = round(max(day_high - day_low, 0.0), 3)

    rs_spy = None
    beta_spy_20d: Optional[float] = None
    resid_z_1d: Optional[float] = None
    resid_z_5d: Optional[float] = None
    ret_5d_pct: Optional[float] = (
        round(((last_price / float(close.iloc[-6])) - 1.0) * 100.0, 2)
        if len(close) >= 6 and float(close.iloc[-6]) > 0
        else None
    )
    dollar_vol_m: Optional[float] = None
    dv_ema10_m: Optional[float] = None
    if len(vol) >= 11:
        dv_series = (close * vol) / 1e6
        dollar_vol_m = round(float(dv_series.iloc[-1]), 2)
        dv_ema10_m = round(float(dv_series.iloc[-11:-1].ewm(span=10, adjust=False).mean().iloc[-1]), 2)

    if spy_df is not None and not spy_df.empty and len(close) >= 25 and len(spy_df) >= 25:
        t_ret = (last_price / float(close.iloc[-21])) - 1.0
        s_c = spy_df["Close"].astype(float)
        s_ret = (float(s_c.iloc[-1]) / float(s_c.iloc[-21])) - 1.0
        rs_spy = round((t_ret - s_ret) * 100.0, 2)

        # SPY-orthogonalized residual Z-scores (strips market beta contamination)
        aligned = pd.DataFrame({"tk": close.pct_change(), "spy": s_c.pct_change()}).dropna()
        if len(aligned) >= 22:
            tail20 = aligned.iloc[-21:]
            spy_var = float(tail20["spy"].var())
            beta = float(tail20["tk"].cov(tail20["spy"]) / spy_var) if spy_var > 1e-10 else 1.0
            beta_spy_20d = round(beta, 3)
            resid = aligned["tk"] - beta * aligned["spy"]
            sig_e = float(resid.iloc[-21:-1].std(ddof=1))
            if sig_e > 1e-8:
                resid_z_1d = round(float(resid.iloc[-1] / sig_e), 3)
                resid_5d = float(resid.iloc[-5:].sum())
                resid_z_5d = round(resid_5d / (sig_e * math.sqrt(5.0)), 3)
    elif spy_df is not None and not spy_df.empty and len(close) >= 21 and len(spy_df) >= 21:
        t_ret = (last_price / float(close.iloc[-21])) - 1.0
        s_c = spy_df["Close"].astype(float)
        s_ret = (float(s_c.iloc[-1]) / float(s_c.iloc[-21])) - 1.0
        rs_spy = round((t_ret - s_ret) * 100.0, 2)

    gex = estimate_option_gex(ticker, last_price) if include_options_gex else {
        "gex_data_available": False,
        "net_gex_billions": None,
        "gex_sign": "UNAVAILABLE",
        "call_wall": None,
        "put_wall": None,
        "atm_iv_pct": None,
    }
    vrp_pts = round(gex["atm_iv_pct"] - rv_20, 2) if (gex["atm_iv_pct"] is not None and rv_20 is not None) else None

    return {
        "ticker": ticker,
        "data_status": "OK",
        "price": round(last_price, 2),
        "prev_close": round(prev_close, 2),
        "chg_pct": round(chg_pct, 2),
        "adx_14": adx_val,
        "chop_14": chop_val,
        "kaufman_er_10": er_val,
        "atr_14": atr_val,
        "atr_expansion_20d": atr_exp,
        "rv_10d_pct": rv_10,
        "rv_20d_pct": rv_20,
        "vrp_pts": vrp_pts,
        "rvol": rvol,
        "vwap": micro["vwap"],
        "vwap_source": micro["vwap_source"],
        "or_high": micro["or_high"],
        "or_low": micro["or_low"],
        "or_mid": micro["or_mid"],
        "last_15m_close": micro["last_15m_close"],
        "intraday_bar_count": micro["intraday_bar_count"],
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dist_52w_high_pct": round(((last_price / high_52w) - 1.0) * 100.0, 2) if high_52w > 0 else None,
        "dist_52w_low_pct": round(((last_price / low_52w) - 1.0) * 100.0, 2) if low_52w > 0 else None,
        "runup_20d_pct": runup_20d_pct,
        "dd_52w_high_pct": dd_52w_high_pct,
        "rth_open": rth_open,
        "gap_pct": gap_pct,
        "day_range": day_range,
        "pdh": pdh,
        "pdl": pdl,
        "sma_20": round(float(close.iloc[-20:].mean()), 2) if len(close) >= 20 else None,
        "sma_50": round(float(close.iloc[-50:].mean()), 2) if len(close) >= 50 else None,
        "sma_200": round(float(close.iloc[-200:].mean()), 2) if len(close) >= 200 else None,
        "rs_vs_spy_20d_pct": rs_spy,
        "ret_5d_pct": ret_5d_pct,
        "beta_spy_20d": beta_spy_20d,
        "resid_z_1d": resid_z_1d,
        "resid_z_5d": resid_z_5d,
        "dollar_vol_m": dollar_vol_m,
        "dv_ema10_m": dv_ema10_m,
        "options_gex": gex,
    }


def _batch_download(
    symbols: List[str],
    period: str,
    interval: str,
    prepost: bool = False,
) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    if yf is None or not symbols:
        return out
    uniq = list(dict.fromkeys(symbols))
    try:
        raw = yf.download(
            tickers=uniq,
            period=period,
            interval=interval,
            prepost=prepost,
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception:
        return out
    if raw is None or raw.empty:
        return out
    if len(uniq) == 1:
        sym = uniq[0]
        sub = raw[sym].dropna(how="all") if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(how="all")
        if not sub.empty:
            out[sym] = sub
        return out
    for sym in uniq:
        try:
            if isinstance(raw.columns, pd.MultiIndex) and sym in raw.columns.get_level_values(0):
                sub = raw[sym].dropna(how="all")
                if not sub.empty:
                    if interval == "15m":
                        latest_day = _idx_ny_date(sub.index[-1])
                        sub = sub[[_idx_ny_date(i) == latest_day for i in sub.index]]
                    out[sym] = sub
        except Exception:
            continue
    return out


def fetch_market_snapshot(
    state: Dict[str, Any],
    include_options_gex: bool = True,
    include_intraday: bool = True,
) -> Dict[str, Any]:
    """Pull live daily + 15m intraday features across Core, Secondary, Macro, and Informational gauges."""
    ts = format_et_at()
    wl = get_watchlists(state)
    et_mins = int(ts["et_hour"]) * 60 + int(ts["et_minute"])
    is_premarket = (ts["weekday"] < 5) and (et_mins < 9 * 60 + 30)

    all_daily_syms = list(
        dict.fromkeys(
            wl["active_tradeable"]
            + list(MACRO_SYMBOLS.values())
            + SECTOR_CLUSTER_ETFS
            + wl["informational_macro_only"]
        )
    )
    daily_map = _batch_download(all_daily_syms, period="1y", interval="1d")
    intraday_syms = list(dict.fromkeys(wl["active_tradeable"] + SECTOR_CLUSTER_ETFS + ["^VIX"]))
    intraday_map = (
        _batch_download(
            intraday_syms,
            period="2d",
            interval="15m",
            prepost=is_premarket,
        )
        if include_intraday
        else {}
    )

    spy_df = daily_map.get("SPY")
    tickers_data: Dict[str, Any] = {}
    gex_targets = {"SPY", "QQQ"} if include_options_gex else set()

    for t in wl["active_tradeable"]:
        tickers_data[t] = extract_ticker_features(
            ticker=t,
            daily_df=daily_map.get(t),
            spy_df=spy_df,
            intraday_df=intraday_map.get(t),
            include_options_gex=(t in gex_targets),
            session_date=ts["session_date"],
            is_premarket=is_premarket,
        )

    sector_etfs_data: Dict[str, Any] = {}
    resid_21_map: Dict[str, pd.Series] = {}
    spy_rets = spy_df["Close"].astype(float).pct_change() if (spy_df is not None and not spy_df.empty) else None
    for s_etf in SECTOR_CLUSTER_ETFS:
        sector_etfs_data[s_etf] = (
            dict(tickers_data[s_etf])
            if s_etf in tickers_data
            else extract_ticker_features(
                ticker=s_etf,
                daily_df=daily_map.get(s_etf),
                spy_df=spy_df,
                intraday_df=intraday_map.get(s_etf),
                include_options_gex=False,
                session_date=ts["session_date"],
                is_premarket=is_premarket,
            )
        )
        s_df = daily_map.get(s_etf)
        if s_df is not None and not s_df.empty and spy_rets is not None and len(s_df) >= 25:
            al = pd.DataFrame({"s": s_df["Close"].astype(float).pct_change(), "m": spy_rets}).dropna().iloc[-21:]
            if len(al) >= 15 and float(al["m"].var()) > 1e-10:
                b = float(al["s"].cov(al["m"]) / al["m"].var())
                resid_21_map[s_etf] = al["s"] - b * al["m"]

    # Attach 21D SPY-stripped residual correlation matrix across sector ETFs
    for s_etf, s_feat in sector_etfs_data.items():
        corrs: Dict[str, float] = {}
        if s_etf in resid_21_map:
            for other_etf, other_ser in resid_21_map.items():
                joined = pd.concat([resid_21_map[s_etf], other_ser], axis=1).dropna()
                if len(joined) >= 12:
                    c_val = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
                    if pd.notna(c_val):
                        corrs[other_etf] = round(c_val, 3)
        s_feat["resid_corr_21d"] = corrs

    def _gauge(sym: str) -> Tuple[Optional[float], Optional[float]]:
        # Single Source of Truth (SSOT): reuse canonical ticker/sector feature values
        # when available so macro["smh_chg_pct"] etc. can NEVER diverge from tickers_data[sym].
        for src_map in (tickers_data, sector_etfs_data):
            feat = src_map.get(sym)
            if feat and feat.get("data_status") == "OK" and feat.get("price") is not None:
                return round(float(feat["price"]), 4), (
                    round(float(feat["chg_pct"]), 2) if feat.get("chg_pct") is not None else None
                )
        df = daily_map.get(sym)
        if df is None or df.empty or len(df) < 2:
            return None, None
        c = df["Close"].astype(float).dropna()
        if len(c) < 2:
            return None, None
        has_today_daily = _idx_ny_date(df.index[-1]) == ts["session_date"]
        idf = intraday_map.get(sym)
        has_today_intraday = (
            idf is not None
            and not idf.empty
            and _idx_ny_date(idf.index[-1]) == ts["session_date"]
        )
        if has_today_intraday and not has_today_daily:
            last = float(idf["Close"].astype(float).iloc[-1])
            prev = float(c.iloc[-1])
        else:
            last, prev = float(c.iloc[-1]), float(c.iloc[-2])
            if idf is not None and not idf.empty and (has_today_intraday or not is_premarket):
                last = float(idf["Close"].astype(float).iloc[-1])
        chg = ((last / prev) - 1.0) * 100.0 if prev != 0 else 0.0
        return round(last, 4), round(chg, 2)

    vix, vix_chg = _gauge("^VIX")
    vix3m, _ = _gauge("^VIX3M")
    vix9d, _ = _gauge("^VIX9D")
    dxy, dxy_chg = _gauge("DX-Y.NYB")
    us10y, us10y_chg = _gauge("^TNX")
    _, tip_chg = _gauge("TIP")
    move_val, _ = _gauge("^MOVE")
    oil_px, oil_chg = _gauge("CL=F")
    usdcad, _ = _gauge("CAD=X")
    _, rsp_chg = _gauge("RSP")
    _, qqqe_chg = _gauge("QQQE")
    _, hyg_chg = _gauge("HYG")
    _, tlt_chg = _gauge("TLT")
    _, iwm_chg = _gauge("IWM")
    smh_px, smh_chg = _gauge("SMH")

    spy_feat = tickers_data.get("SPY", {})
    spy_rv20 = spy_feat.get("rv_20d_pct")
    spy_vrp = round(vix - spy_rv20, 2) if (vix is not None and spy_rv20 is not None) else None
    vix_ratio = round(vix / vix3m, 4) if (vix is not None and vix3m and vix3m > 0) else None
    spy_gex = spy_feat.get("options_gex", {})

    if spy_gex.get("gex_data_available"):
        gex_sign = spy_gex["gex_sign"]
    else:
        gex_sign = (
            "NEGATIVE_PROXY"
            if ((vix is not None and vix > 20.0) or (vix_ratio is not None and vix_ratio > 1.0))
            else "POSITIVE_PROXY"
        )

    macro = {
        "vix": vix,
        "vix_chg_pct": vix_chg,
        "vix3m": vix3m,
        "vix9d": vix9d,
        "vix_ratio": vix_ratio,
        "vix_term_structure": "BACKWARDATION" if (vix and vix3m and vix > vix3m) else "CONTANGO",
        "vix9d_inverted": bool(vix9d is not None and vix is not None and vix9d > vix),
        "spy_adx_14": spy_feat.get("adx_14"),
        "spy_chop_14": spy_feat.get("chop_14"),
        "spy_kaufman_er": spy_feat.get("kaufman_er_10"),
        "spy_rv_10d_pct": spy_feat.get("rv_10d_pct"),
        "spy_rv_20d_pct": spy_rv20,
        "spy_vrp_pts": spy_vrp,
        "spy_gex_sign": gex_sign,
        "spy_net_gex_billions": spy_gex.get("net_gex_billions"),
        "spy_call_wall": spy_gex.get("call_wall"),
        "spy_put_wall": spy_gex.get("put_wall"),
        "smh_price": smh_px,
        "smh_chg_pct": smh_chg,
        "dxy": dxy,
        "dxy_chg_pct": dxy_chg,
        "dxy_rising": bool(dxy_chg is not None and dxy_chg > 0.15),
        "us10y_yield": round(us10y / 10.0, 3) if (us10y and us10y > 15) else us10y,
        "us10y_chg_pct": us10y_chg,
        "tip_etf_chg_pct": tip_chg,
        "tips_10y_rising": bool(tip_chg is not None and tip_chg < -0.15),
        "move_index": move_val,
        "oil_price": oil_px,
        "oil_chg_pct": oil_chg,
        "fx_usdcad": usdcad if usdcad else 1.40,
        "rsp_chg_pct": rsp_chg,
        "qqqe_chg_pct": qqqe_chg,
        "hyg_chg_pct": hyg_chg,
        "tlt_chg_pct": tlt_chg,
        "iwm_chg_pct": iwm_chg,
        "event_blackout_active": False,
        "minutes_to_tier1_event": None,
    }

    info_macro: Dict[str, Any] = {"no_trade_setups_policy": True, "gauges": {}}
    for sym in wl["informational_macro_only"]:
        px, chg = _gauge(sym)
        info_macro["gauges"][sym] = {"price": px, "chg_pct": chg}

    return {
        "generated_at": ts,
        "data_source": "LIVE_YFINANCE" if daily_map else "UNAVAILABLE",
        "macro": macro,
        "informational_macro_gauges": info_macro,
        "sector_etfs": sector_etfs_data,
        "tickers": tickers_data,
        "watchlists": wl,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Rulebook v3.0 Market Data Pipeline")
    parser.add_argument("--state", type=Path, default=SEED_STATE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_LIVE_DIR / "market_snapshot.json")
    parser.add_argument("--no-gex", action="store_true")
    parser.add_argument("--no-intraday", action="store_true")
    args = parser.parse_args()

    state = load_state(args.state)
    snap = fetch_market_snapshot(
        state=state,
        include_options_gex=not args.no_gex,
        include_intraday=not args.no_intraday,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    ok_cnt = sum(1 for v in snap["tickers"].values() if v.get("data_status") == "OK")
    print(f"[{snap['data_source']}] {snap['generated_at']['dual_display']} | Loaded {ok_cnt}/{len(snap['tickers'])} tickers -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
