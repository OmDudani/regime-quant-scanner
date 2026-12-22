"""
Intraday Trading Cockpit v5.2 (Sniper Quality Edition) Deterministic Engine (src/sniper_cockpit.py).

Computes strictly deterministic:
  1. TradingView Cockpit v5.2 Group 1 Sync Parameters (Regime, Dealer GEX, SPY/QQQ Walls, Blackout).
  2. Auto-Ranked 12-Instrument Sniper Watchlist (0-100 4-bucket score, Grades S-TIER/A++/A+/SKIP).
  3. All 6 Hard Sniper Veto Gates + Permanent 24-Hour Asset Veto (GLD, IBIT, SLV, crypto ETFs).
  4. Equity-Synced Cash-Cap Share Sizing (95% cash cap, Effective R, Counter-Regime 0.5R downgrade)
     and Prop-Micro Futures routing (MES/MNQ for SPY/QQQ).
  5. Pre-Earnings Positioning (20D Runup & 52W High Drawdown) & 4Q Earnings Momentum context.
  6. Top 1-2 Sniper Focus Candidates ONLY (or explicit NO SNIPER ORB TRADES TODAY stand-aside).

Zero PII, zero credentials, and zero personal account names stored in this public module.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from src.sector_rotation import TICKER_TO_SECTOR

# Validated 15-Instrument Sector-Balanced Sniper Universe:
#   - Tier 1 (Core Profit Drivers): MES, MNQ, SPY (-> MES), QQQ (-> MNQ), AMD, RKLB
#   - Tier 2 (High-Quality Leaders & Non-Semi Sector Relays): MSFT, NVDA, ASTS, MU, XLF, IGV, XLE
#   - Tier 3 (Catalyst / Big-Gap Only): AVGO, JPM (demoted from Tier 2 based on 60d 30m-ORB audit)
SNIPER_UNIVERSE: List[Tuple[str, str, str]] = [
    ("MES", "Tier 1 (Core)", "SPY"),
    ("MNQ", "Tier 1 (Core)", "QQQ"),
    ("SPY", "Tier 1 (Core)", "SPY"),
    ("QQQ", "Tier 1 (Core)", "QQQ"),
    ("AMD", "Tier 1 (Core)", "AMD"),
    ("RKLB", "Tier 1 (Core)", "RKLB"),
    ("MSFT", "Tier 2 (Leader)", "MSFT"),
    ("NVDA", "Tier 2 (Leader)", "NVDA"),
    ("ASTS", "Tier 2 (Leader)", "ASTS"),
    ("MU", "Tier 2 (Leader)", "MU"),
    ("XLF", "Tier 2 (Sector Relay)", "XLF"),
    ("IGV", "Tier 2 (Sector Relay)", "IGV"),
    ("XLE", "Tier 2 (Macro Relay)", "XLE"),
    ("AVGO", "Tier 3 (Catalyst)", "AVGO"),
    ("JPM", "Tier 3 (Catalyst)", "JPM"),
]

PERMANENT_24H_VETO_ASSETS = {
    "GLD", "SLV", "IBIT", "FBTC", "GBTC", "ETHA", "BTC-USD", "GC=F",
}

INDEX_MICRO_MAP = {
    "MES": "MES",
    "MNQ": "MNQ",
    "SPY": "MES",
    "QQQ": "MNQ",
}

REGIME_TV_LABEL = {
    "trend_up": "State 1 Bull-Trend",
    "stress_bear": "State 2 Stress (Bear)",
    "ranging_chop": "State 3 Range-Chop",
}


def grade_sniper_score(score: int) -> str:
    if score >= 80:
        return "S-TIER"
    if score >= 75:
        return "A++"
    if score >= 65:
        return "A+"
    return "SKIP"


def classify_positioning(
    runup_20d_pct: Optional[float],
    dd_52w_high_pct: Optional[float],
) -> Dict[str, Any]:
    if runup_20d_pct is not None and runup_20d_pct >= 10.0:
        return {
            "tag": "CROWDED",
            "label": f"CROWDED (+{runup_20d_pct:.1f}% 20D) — Beat & Drop Risk",
            "runup_20d_pct": round(runup_20d_pct, 2),
            "dd_52w_high_pct": round(dd_52w_high_pct, 2) if dd_52w_high_pct is not None else None,
        }
    if (
        dd_52w_high_pct is not None
        and dd_52w_high_pct <= -15.0
        and runup_20d_pct is not None
        and runup_20d_pct <= 5.0
    ):
        return {
            "tag": "DISCOUNTED",
            "label": f"DISCOUNTED ({dd_52w_high_pct:.1f}% off 52W Hi) — Beat & Rip Asymmetry",
            "runup_20d_pct": round(runup_20d_pct, 2),
            "dd_52w_high_pct": round(dd_52w_high_pct, 2),
        }
    return {
        "tag": "NEUTRAL",
        "label": (
            f"NEUTRAL ({runup_20d_pct:+.1f}% 20D)"
            if runup_20d_pct is not None
            else "NEUTRAL"
        ),
        "runup_20d_pct": round(runup_20d_pct, 2) if runup_20d_pct is not None else None,
        "dd_52w_high_pct": round(dd_52w_high_pct, 2) if dd_52w_high_pct is not None else None,
    }


def compute_cash_cap_sizing(
    ticker: str,
    direction: str,
    entry_price: float,
    stop_price: float,
    daily_atr: float,
    regime_key: str,
    gex_sign: str,
    account_equity: float = 5100.36,
    risk_pct: float = 2.0,
    cash_cap_pct: float = 0.95,
) -> Dict[str, Any]:
    """
    Deterministic Cockpit v5.2 sizing & account routing:
      - 1.0R = 2.0% of equity; 0.5R = 1.0% on counter-regime setups
        (Long in State 2 / Negative GEX, or Short in State 1 Bull-Trend).
      - Index instruments (SPY/QQQ/MES/MNQ) -> 1 Micro Contract (PROP_MICRO_FUT).
      - Stock Longs -> Cash-Capped Shares (max 95% equity notional; NO option fallback).
      - Stock Shorts -> Gated Single-Leg Put (14-21 DTE, 0.70-0.80 delta) or Margin Short.
    """
    tk = ticker.upper()
    is_long = direction.upper() == "LONG"
    full_1r_usd = round(account_equity * (risk_pct / 100.0), 2)
    half_05r_usd = round(full_1r_usd * 0.5, 2)

    counter_regime = (
        (is_long and (regime_key == "stress_bear" or gex_sign == "NEGATIVE"))
        or ((not is_long) and regime_key == "trend_up")
    )
    risk_tier = "0.5R" if counter_regime else "1.0R"
    target_risk_usd = half_05r_usd if counter_regime else full_1r_usd

    min_stop_dist = max(daily_atr * 0.05, 0.01)
    stop_dist = max(abs(entry_price - stop_price), min_stop_dist)

    if tk in INDEX_MICRO_MAP:
        micro_sym = INDEX_MICRO_MAP[tk]
        return {
            "route_code": "PROP_MICRO_FUT",
            "route_label": f"Prop 1 Micro ({micro_sym}) | {risk_tier} (${target_risk_usd:.2f})",
            "risk_tier": risk_tier,
            "counter_regime_downgrade": counter_regime,
            "target_risk_usd": target_risk_usd,
            "full_1r_usd": full_1r_usd,
            "stop_distance": round(stop_dist, 2),
            "raw_1r_shares": 1,
            "max_cash_shares": 1,
            "actual_shares": 1,
            "cash_capped": False,
            "effective_r_risked": 0.5 if counter_regime else 1.0,
            "effective_risk_usd": target_risk_usd,
        }

    max_notional = account_equity * cash_cap_pct
    raw_shares = int(math.floor(target_risk_usd / stop_dist))
    max_cash_shares = int(math.floor(max_notional / max(entry_price, 1e-6)))
    actual_shares = min(raw_shares, max_cash_shares)
    cash_capped = raw_shares > max_cash_shares
    eff_risk_usd = round(actual_shares * stop_dist, 2)
    eff_r = round(eff_risk_usd / max(full_1r_usd, 1e-6), 2)

    if is_long:
        route_code = "CASH_CAP_SHARES"
        cap_note = f"Cash-Cap {eff_r:.2f}R" if cash_capped else f"Full {risk_tier}"
        route_label = f"Cash Shares: {actual_shares} sh (${eff_risk_usd:.2f} / {cap_note})"
    else:
        route_code = "GATED_SINGLE_LEG_PUT_OR_MARGIN"
        route_label = (
            f"Single-Leg Put (14-21 DTE, 0.70-0.80d) or Margin Short | "
            f"{risk_tier} (${target_risk_usd:.2f}, {actual_shares} sh eq)"
        )

    return {
        "route_code": route_code,
        "route_label": route_label,
        "risk_tier": risk_tier,
        "counter_regime_downgrade": counter_regime,
        "target_risk_usd": target_risk_usd,
        "full_1r_usd": full_1r_usd,
        "stop_distance": round(stop_dist, 2),
        "raw_1r_shares": raw_shares,
        "max_cash_shares": max_cash_shares,
        "actual_shares": actual_shares,
        "cash_capped": cash_capped,
        "effective_r_risked": eff_r,
        "effective_risk_usd": eff_risk_usd,
    }


def compute_sniper_score(
    direction: str,
    gap_pct: float,
    outside_pd: bool,
    orb_atr_ratio: Optional[float],
    day_atr_pct: Optional[float],
    daily_atr: float,
    pdc: float,
    sma20: Optional[float],
    spy_aligned: bool,
    qqq_aligned: bool,
    rvol: Optional[float],
    et_minutes: int,
    is_earnings_t1: bool = False,
    is_premarket: bool = False,
) -> Dict[str, Any]:
    """
    Exact 4-bucket 0-100 Sniper Auto-Rank Score formula (Cockpit v5.2):
      1. Remaining ATR Fuel & Compression (0-30 pts)
      2. Sweet-Spot Opening Imbalance (0-25 pts)
      3. Broad Market & Daily Macro Confluence (0-25 pts)
      4. Relative Volume & Prime Window Timing (0-20 pts)
    """
    is_long = direction.upper() == "LONG"
    abs_gap = abs(gap_pct)
    gap_dir_ok = (gap_pct >= 0.15) if is_long else (gap_pct <= -0.15)

    # Bucket 1: Remaining ATR Fuel & Compression (0-30)
    if orb_atr_ratio is not None:
        sc_fuel_orb = 15 if orb_atr_ratio <= 0.45 else (10 if orb_atr_ratio <= 0.55 else 0)
    else:
        # Pre-market baseline before 30m ORB forms
        gap_dollars = abs(pdc * (gap_pct / 100.0)) if pdc > 0 else 0.0
        sc_fuel_orb = 10 if (daily_atr > 0 and gap_dollars <= 0.45 * daily_atr) else 0

    if day_atr_pct is not None and not is_premarket:
        sc_fuel_day = 15 if day_atr_pct < 55.0 else (10 if day_atr_pct < 70.0 else 0)
    else:
        gap_dollars = abs(pdc * (gap_pct / 100.0)) if pdc > 0 else 0.0
        sc_fuel_day = 12 if (daily_atr > 0 and gap_dollars <= 0.60 * daily_atr) else 4

    bucket_fuel = sc_fuel_orb + sc_fuel_day

    # Bucket 2: Sweet-Spot Opening Imbalance (0-25)
    if gap_dir_ok and abs_gap <= 1.50:
        sc_gap = 18
    elif gap_dir_ok and abs_gap > 1.50:
        sc_gap = 8
    elif is_earnings_t1:
        sc_gap = 15
    else:
        sc_gap = 0

    sc_out_pd = (7 if abs_gap <= 1.80 else 3) if outside_pd else 0
    bucket_imbalance = sc_gap + sc_out_pd

    # Bucket 3: Broad Market & Daily Macro Confluence (0-25)
    sc_mkt = 15 if (spy_aligned and qqq_aligned) else (7 if qqq_aligned else 0)
    daily_aligned = (
        (pdc > sma20) if is_long else (pdc < sma20)
    ) if (sma20 is not None and pdc > 0) else False
    sc_macro20 = 10 if daily_aligned else 0
    bucket_confluence = sc_mkt + sc_macro20

    # Bucket 4: Relative Volume & Prime Window Timing (0-20)
    rv = float(rvol) if rvol is not None else 1.0
    sc_rvol = 12 if (1.15 <= rv <= 2.20) else (6 if rv >= 1.00 else 0)
    if is_premarket or (605 <= et_minutes <= 665):
        sc_time = 8
    elif 665 < et_minutes <= 675:
        sc_time = 4
    else:
        sc_time = 0
    bucket_rvol_time = sc_rvol + sc_time

    total = int(round(bucket_fuel + bucket_imbalance + bucket_confluence + bucket_rvol_time))
    return {
        "total_score": total,
        "grade": grade_sniper_score(total),
        "passes_min_65": total >= 65,
        "buckets": {
            "atr_fuel_compression": bucket_fuel,
            "opening_imbalance": bucket_imbalance,
            "market_macro_confluence": bucket_confluence,
            "rvol_prime_timing": bucket_rvol_time,
        },
    }


def evaluate_sniper_vetoes(
    ticker: str,
    tier: str,
    direction: str,
    gap_pct: float,
    outside_pd: bool,
    regime_key: str,
    orb_atr_ratio: Optional[float],
    day_atr_pct: Optional[float],
    rvol: Optional[float],
    spy_aligned: bool,
    qqq_aligned: bool,
    pdc: float,
    sma20: Optional[float],
    event_blackout_active: bool,
    is_earnings_t1: bool = False,
    is_premarket: bool = False,
    oil_chg_pct: float = 0.0,
    sector_rule_6: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all 6 Hard Cockpit v5.2 Veto Gates + Permanent 24h Asset Veto + Tier 3 gate + Rule 6."""
    tk = ticker.upper()
    is_long = direction.upper() == "LONG"
    vetoes: List[str] = []

    if tk in PERMANENT_24H_VETO_ASSETS:
        vetoes.append("VETO_24H_ASSET_NO_0930_ORB: 24h commodity/crypto ETFs (0/12 quarters on 09:30 ET ORB).")

    # Gate 1: Auction Imbalance Gate (A+ Requirement)
    gap_aligned = (gap_pct >= 0.15) if is_long else (gap_pct <= -0.15)
    if not gap_aligned and not outside_pd and not is_earnings_t1:
        vetoes.append("GATE_1_BALANCED_CHOP_VETO: Flat inside PDH/PDL without aligned >=0.15% gap or Earnings T+1.")

    # Gate 2: Macro Regime Chop Veto
    if regime_key == "ranging_chop":
        if not (is_earnings_t1 and (rvol or 0.0) >= 1.50):
            vetoes.append("GATE_2_STATE_3_RANGE_CHOP: Standard ORB blocked in State 3 Range-Chop.")

    # Gate 3: Sniper Fuel & Extension Veto
    if orb_atr_ratio is not None and orb_atr_ratio > 0.55:
        vetoes.append(f"GATE_3_ORB_EXTENSION: ORB/ATR={orb_atr_ratio:.2f} > 0.55 fuel cap.")
    if not is_premarket and day_atr_pct is not None and day_atr_pct >= 72.0:
        vetoes.append(f"GATE_3_DAY_ATR_EXHAUSTED: Day ATR used {day_atr_pct:.1f}% >= 72%.")

    # Gate 4: Relative Volume Gate (enforced strictly during RTH; flagged as pending in pre-market)
    if not is_premarket and (rvol is None or rvol < 1.20):
        vetoes.append(f"GATE_4_LOW_RVOL: ToD RVOL {rvol if rvol is not None else 0:.2f}x < 1.20x minimum.")

    # Gate 5: Dual Market Leader VWAP Gate (with XLE geopolitical oil-shock exception)
    xle_oil_exception = (
        tk == "XLE"
        and is_long
        and oil_chg_pct >= 2.5
        and (is_premarket or (rvol or 0.0) >= 1.50)
    )
    if not (spy_aligned and qqq_aligned) and not xle_oil_exception:
        vetoes.append("GATE_5_DUAL_LEADER_VWAP: Requires BOTH SPY and QQQ aligned with trade direction.")

    # Gate 6: Asymmetric Short Gate & Event Blackout
    if (not is_long) and sma20 is not None and pdc >= sma20:
        vetoes.append(f"GATE_6_ASYMMETRIC_SHORT_VETO: PDC {pdc:.2f} >= Daily 20-SMA {sma20:.2f} (no shorting uptrends).")
    if event_blackout_active:
        vetoes.append("GATE_6_EVENT_BLACKOUT: Tier-1 macro blackout window active.")

    # Tier 3 Catalyst / Big-Gap Gate (AVGO, JPM)
    if "Tier 3" in tier:
        if not (is_earnings_t1 or (abs(gap_pct) >= 0.50 and (is_premarket or (rvol or 0.0) >= 1.50))):
            vetoes.append("TIER_3_CATALYST_GATE: Requires Earnings T+1 or |Gap| >= 0.50% + RVOL >= 1.5x.")

    # Two-Sided Blind-Spot Rule #6 (Sector Exhaustion Stall / Capitulation Squeeze Veto)
    if sector_rule_6 and sector_rule_6.get("triggered"):
        vetoes.append(f"{sector_rule_6.get('code')}: {sector_rule_6.get('reason')}")

    return {
        "vetoed": len(vetoes) > 0,
        "veto_count": len(vetoes),
        "reasons": vetoes,
    }


def build_cockpit_v5_2_payload(
    snapshot: Dict[str, Any],
    regime: Dict[str, Any],
    macro: Dict[str, Any],
    generated_at: Dict[str, Any],
    ledger: Optional[Dict[str, Any]] = None,
    feedback: Optional[Dict[str, Any]] = None,
    sector_rotation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete Cockpit v5.2 TradingView Sync, Auto-Ranked 15-Ticker Table & Top 1-2 Focus."""
    tickers = snapshot.get("tickers", {})
    sec_etfs = snapshot.get("sector_etfs", {})
    sec_map = {
        row["sector_etf"]: row
        for row in ((sector_rotation or {}).get("ranked_sectors") or [])
    }
    win_sec = (sector_rotation or {}).get("winning_sector_today") or {}
    oil_chg = float(macro.get("oil_chg_pct") or 0.0)
    regime_key = regime.get("regime_key", "stress_bear")
    gex_sign = str(macro.get("spy_gex_sign", "NEGATIVE")).upper()
    tv_gex = "Positive GEX" if gex_sign == "POSITIVE" else "Negative GEX"
    tv_regime = REGIME_TV_LABEL.get(regime_key, "State 2 Stress (Bear)")

    equity = float((ledger or {}).get("current_equity_usd") or 5100.36)
    full_1r = round(equity * 0.02, 2)
    half_05r = round(full_1r * 0.5, 2)
    max_cash_notional = round(equity * 0.95, 2)

    et_hour = int(generated_at.get("et_hour", 9))
    et_min = int(generated_at.get("et_minute", 15))
    et_mins = et_hour * 60 + et_min
    # Pre-market (<09:30 ET) OR post-close EOD planning (>=16:00 ET for next session)
    is_premarket = (et_mins < 570) or (et_mins >= 960)

    spy_f = tickers.get("SPY", {})
    qqq_f = tickers.get("QQQ", {})
    spy_bull = float(spy_f.get("price") or 0) >= float(spy_f.get("vwap") or spy_f.get("prev_close") or 0)
    qqq_bull = float(qqq_f.get("price") or 0) >= float(qqq_f.get("vwap") or qqq_f.get("prev_close") or 0)

    # Identify Earnings T+1 tickers from model_feedback catalyst_dates (if yesterday or today marked)
    session_date = str(generated_at.get("session_date", ""))
    cat_dates = (feedback or {}).get("catalyst_dates") or {}
    earn_t1_set = set()
    for tk, dt_str in cat_dates.items():
        if isinstance(dt_str, str) and dt_str == session_date:
            earn_t1_set.add(tk.upper())

    spy_gex = spy_f.get("options_gex") or {}
    qqq_gex = qqq_f.get("options_gex") or {}
    event_blk = bool(macro.get("event_blackout_active", False))

    def _index_gamma_entry(feat_d: Dict[str, Any], gex_d: Dict[str, Any], fallback_cw: float = 0.0, fallback_pw: float = 0.0) -> Dict[str, Any]:
        px = feat_d.get("price")
        vw = feat_d.get("vwap")
        return {
            "spot": round(float(px), 2) if px is not None else None,
            "gap_pct": round(float(feat_d["gap_pct"]), 2) if feat_d.get("gap_pct") is not None else (
                round(float(feat_d["chg_pct"]), 2) if feat_d.get("chg_pct") is not None else None
            ),
            "ref_vwap": round(float(vw), 2) if vw is not None else None,
            "pdh": round(float(feat_d["pdh"]), 2) if feat_d.get("pdh") is not None else None,
            "pdc": round(float(feat_d["prev_close"]), 2) if feat_d.get("prev_close") is not None else None,
            "pdl": round(float(feat_d["pdl"]), 2) if feat_d.get("pdl") is not None else None,
            "sma_20": round(float(feat_d["sma_20"]), 2) if feat_d.get("sma_20") is not None else None,
            "atr_14": round(float(feat_d["atr_14"]), 2) if feat_d.get("atr_14") is not None else None,
            "call_wall": gex_d.get("call_wall") or fallback_cw or 0.0,
            "put_wall": gex_d.get("put_wall") or fallback_pw or 0.0,
            "net_gex_billions": gex_d.get("net_gex_billions"),
            "gex_sign": gex_d.get("gex_sign") or gex_sign,
        }

    tv_sync = {
        "indicator_version": "Intraday Trading Cockpit v5.2 [Sniper Quality Edition]",
        "regime_state": tv_regime,
        "dealer_gex": tv_gex,
        "spy_call_wall": spy_gex.get("call_wall") or macro.get("spy_call_wall") or 0.0,
        "spy_put_wall": spy_gex.get("put_wall") or macro.get("spy_put_wall") or 0.0,
        "qqq_call_wall": qqq_gex.get("call_wall") or 0.0,
        "qqq_put_wall": qqq_gex.get("put_wall") or 0.0,
        "index_gamma_map": {
            "spy": _index_gamma_entry(spy_f, spy_gex, macro.get("spy_call_wall") or 0.0, macro.get("spy_put_wall") or 0.0),
            "qqq": _index_gamma_entry(qqq_f, qqq_gex),
        },
        "event_blackout_active": event_blk,
        "account_equity_usd": round(equity, 2),
        "standard_1r_usd": full_1r,
        "tactical_05r_usd": half_05r,
        "max_cash_notional_95pct_usd": max_cash_notional,
        "prime_entry_window_dual": "10:05-11:15 AM ET / 11:05 AM-12:15 PM AT",
        "neg_gex_scaleout_dual": "3:30 PM ET / 4:30 PM AT",
        "mandatory_flatten_dual": "3:50 PM ET / 4:50 PM AT",
        "earnings_t1_tickers": sorted(earn_t1_set),
    }

    ranked: List[Dict[str, Any]] = []
    for display_sym, tier, source_sym in SNIPER_UNIVERSE:
        feat = tickers.get(source_sym) or sec_etfs.get(source_sym)
        if not feat or feat.get("data_status") != "OK" or feat.get("price") is None:
            continue

        price = float(feat["price"])
        pdc = float(feat.get("prev_close") or price)
        pdh = float(feat.get("pdh") or price)
        pdl = float(feat.get("pdl") or price)
        d_atr = float(feat.get("atr_14") or max(price * 0.015, 0.5))
        sma20 = feat.get("sma_20")
        rvol = feat.get("rvol")
        gap_pct = float(feat.get("gap_pct") if feat.get("gap_pct") is not None else feat.get("chg_pct", 0.0))
        rth_open = float(feat.get("rth_open") or price)

        # Bias selection: aligned with gap/open direction; fall back to regime bias if flat
        if gap_pct >= 0.15 or rth_open > pdh:
            direction = "LONG"
        elif gap_pct <= -0.15 or rth_open < pdl:
            direction = "SHORT"
        else:
            direction = "SHORT" if regime_key == "stress_bear" else "LONG"

        is_long = direction == "LONG"
        outside_pd = (rth_open > pdh or price > pdh) if is_long else (rth_open < pdl or price < pdl)

        or_h = feat.get("or_high")
        or_l = feat.get("or_low")
        or_m = feat.get("or_mid")
        has_intraday_orb = (not is_premarket) and (feat.get("intraday_bar_count") or 0) >= 2 and or_h and or_l
        orb_atr_ratio = round((float(or_h) - float(or_l)) / d_atr, 3) if (has_intraday_orb and d_atr > 0) else None
        day_range = feat.get("day_range")
        day_atr_pct = round((float(day_range) / d_atr) * 100.0, 1) if (not is_premarket and day_range and d_atr > 0) else None

        spy_al = spy_bull if is_long else (not spy_bull)
        qqq_al = qqq_bull if is_long else (not qqq_bull)
        is_earn_t1 = display_sym.upper() in earn_t1_set or source_sym.upper() in earn_t1_set

        sec_cluster = TICKER_TO_SECTOR.get(display_sym.upper()) or TICKER_TO_SECTOR.get(source_sym.upper())
        sec_row = sec_map.get(sec_cluster) if sec_cluster else None
        sec_flow_sc = 0
        sec_r6: Optional[Dict[str, Any]] = None
        if sec_row:
            if is_long:
                sec_flow_sc = int(sec_row.get("inflow_score_long") or 0)
                sec_r6 = (sec_row.get("long_detail") or {}).get("rule_6")
            else:
                sec_flow_sc = int(sec_row.get("outflow_score_short") or 0)
                sec_r6 = (sec_row.get("short_detail") or {}).get("rule_6")
        aligned_win_sec = bool(
            win_sec.get("status") == "ACTIONABLE_SECTOR_FOCUS"
            and win_sec.get("direction") == direction
            and (
                sec_cluster == win_sec.get("sector_etf")
                or display_sym.upper() in (win_sec.get("sniper_focus_candidates") or [])
            )
        )

        sc = compute_sniper_score(
            direction=direction,
            gap_pct=gap_pct,
            outside_pd=outside_pd,
            orb_atr_ratio=orb_atr_ratio,
            day_atr_pct=day_atr_pct,
            daily_atr=d_atr,
            pdc=pdc,
            sma20=sma20,
            spy_aligned=spy_al,
            qqq_aligned=qqq_al,
            rvol=rvol,
            et_minutes=et_mins,
            is_earnings_t1=is_earn_t1,
            is_premarket=is_premarket,
        )

        veto = evaluate_sniper_vetoes(
            ticker=display_sym,
            tier=tier,
            direction=direction,
            gap_pct=gap_pct,
            outside_pd=outside_pd,
            regime_key=regime_key,
            orb_atr_ratio=orb_atr_ratio,
            day_atr_pct=day_atr_pct,
            rvol=rvol,
            spy_aligned=spy_al,
            qqq_aligned=qqq_al,
            pdc=pdc,
            sma20=sma20,
            event_blackout_active=event_blk,
            is_earnings_t1=is_earn_t1,
            is_premarket=is_premarket,
            oil_chg_pct=oil_chg,
            sector_rule_6=sec_r6,
        )

        # Projected entry/stop (ORB Midpoint when formed, else projected 0.35 * Daily ATR half-ORB proxy)
        proj_entry = float(or_h if is_long else or_l) if has_intraday_orb else price
        proj_stop = float(or_m) if (has_intraday_orb and or_m) else (
            round(proj_entry - 0.35 * d_atr, 2) if is_long else round(proj_entry + 0.35 * d_atr, 2)
        )
        rk = max(abs(proj_entry - proj_stop), d_atr * 0.05)
        be_1r = round(proj_entry + rk if is_long else proj_entry - rk, 2)
        t1_2r = round(proj_entry + 2.0 * rk if is_long else proj_entry - 2.0 * rk, 2)
        t2_3r = round(proj_entry + 3.0 * rk if is_long else proj_entry - 3.0 * rk, 2)

        sizing = compute_cash_cap_sizing(
            ticker=display_sym,
            direction=direction,
            entry_price=proj_entry,
            stop_price=proj_stop,
            daily_atr=d_atr,
            regime_key=regime_key,
            gex_sign=gex_sign,
            account_equity=equity,
        )
        positioning = classify_positioning(feat.get("runup_20d_pct"), feat.get("dd_52w_high_pct"))

        ranked.append(
            {
                "ticker": display_sym,
                "source_proxy": source_sym,
                "tier": tier,
                "sector_cluster": sec_cluster,
                "sector_flow_score": sec_flow_sc,
                "aligned_with_winning_sector": aligned_win_sec,
                "sniper_score": sc["total_score"],
                "grade": "VETO" if veto["vetoed"] else sc["grade"],
                "raw_grade": sc["grade"],
                "score_buckets": sc["buckets"],
                "direction": direction,
                "price": round(price, 2),
                "gap_pct": round(gap_pct, 2),
                "outside_pdh_pdl": outside_pd,
                "pdh": round(pdh, 2),
                "pdl": round(pdl, 2),
                "pdc": round(pdc, 2),
                "daily_atr_14": round(d_atr, 2),
                "sma_20": round(float(sma20), 2) if sma20 is not None else None,
                "rvol": round(float(rvol), 2) if rvol is not None else None,
                "orb_atr_ratio": orb_atr_ratio,
                "day_atr_pct": day_atr_pct,
                "is_earnings_t1": is_earn_t1,
                "positioning": positioning,
                "projected_bracket": {
                    "entry": round(proj_entry, 2),
                    "stop_orb_mid": round(proj_stop, 2),
                    "be_1r": be_1r,
                    "t1_2r": t1_2r,
                    "t2_3r": t2_3r,
                },
                "sizing_routing": sizing,
                "veto": veto,
                "eligible_sniper_focus": (sc["total_score"] >= 65 and not veto["vetoed"]),
            }
        )

    ranked.sort(
        key=lambda x: (
            x["eligible_sniper_focus"],
            x["sniper_score"],
            x["aligned_with_winning_sector"],
            x["sector_flow_score"],
        ),
        reverse=True,
    )
    for idx, row in enumerate(ranked, 1):
        row["rank"] = idx

    # Strictly max 2 A+/S-Tier Sniper Focus cards (deduplicate MES/SPY and MNQ/QQQ pairs)
    top_focus: List[Dict[str, Any]] = []
    seen_proxies = set()
    for row in ranked:
        if not row["eligible_sniper_focus"]:
            continue
        if row["source_proxy"] in seen_proxies:
            continue
        seen_proxies.add(row["source_proxy"])
        top_focus.append(row)
        if len(top_focus) >= 2:
            break

    permanent_24h_macro_only = [
        {
            "ticker": sym,
            "price": (tickers.get(sym) or {}).get("price"),
            "chg_pct": (tickers.get(sym) or {}).get("chg_pct"),
            "status": "PERMANENT_VETO_24H_MACRO_ONLY",
            "reason": "0/12 positive quarters on 09:30 ET ORB — overnight spot price discovery.",
        }
        for sym in ("GLD", "IBIT", "SLV")
        if sym in tickers
    ]

    # Deduplicated Exception Watchlist (pairs SPY/MES and QQQ/MNQ into 13 unique underlyings)
    pair_labels = {"SPY": "SPY (MES)", "QQQ": "QQQ (MNQ)"}
    deduped_rows: List[Dict[str, Any]] = []
    seen_underlyings = set()
    for row in ranked:
        src_u = row["source_proxy"]
        if src_u in seen_underlyings:
            continue
        seen_underlyings.add(src_u)
        d_row = dict(row)
        d_row["display_instrument"] = pair_labels.get(src_u, row["ticker"])
        deduped_rows.append(d_row)
    for d_idx, d_row in enumerate(deduped_rows, 1):
        d_row["deduped_rank"] = d_idx

    eligible_deduped = [r for r in deduped_rows if r["eligible_sniper_focus"]]
    near_miss_deduped = [
        r for r in deduped_rows
        if (not r["eligible_sniper_focus"])
        and r["sniper_score"] >= 55
        and (r["veto"].get("veto_count", 0) <= 1)
    ]
    cockpit_veto_tally: Dict[str, List[str]] = {}
    for r in deduped_rows:
        for reason in (r["veto"].get("reasons") or []):
            code = reason.split(":", 1)[0].strip()
            cockpit_veto_tally.setdefault(code, []).append(r["display_instrument"])

    stand_aside = (regime_key == "ranging_chop" and not any(r["is_earnings_t1"] for r in top_focus)) or len(top_focus) == 0

    return {
        "version": "5.2",
        "edition": "Sniper Quality Edition",
        "tradingview_sync": tv_sync,
        "ranked_watchlist": ranked,
        "deduped_exception_watchlist": {
            "unique_instrument_count": len(deduped_rows),
            "eligible_setups": eligible_deduped,
            "near_miss_setups": near_miss_deduped,
            "veto_gate_tally": cockpit_veto_tally,
            "all_unique_rows": deduped_rows,
        },
        "top_sniper_focus": [] if stand_aside else top_focus,
        "no_sniper_orb_today": stand_aside,
        "stand_aside_banner": "NO SNIPER ORB TRADES TODAY — STAND ASIDE" if stand_aside else None,
        "permanent_24h_veto_macro_only": permanent_24h_macro_only,
    }
