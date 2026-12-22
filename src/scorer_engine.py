"""
Deterministic Rulebook v3.0 10-Factor 3-State Scorer & Veto Engine (src/scorer_engine.py).

Implements:
- Exact 3-State Regime Classification (trend_up, stress_bear, ranging_chop, baseline fallback)
- 10-Factor Regime-Adaptive Weighted Confluence Scoring (0-100)
- All 4 Hard Pre-Trade Veto Gates (automatic NO-GO regardless of score)
- Generic Account Structure Tags: SINGLE_LEG_ELIGIBLE (SINGLE_LEG_ONLY) vs
  SPREAD_MARGIN_ONLY (MARGIN_FX_HURDLE with annualized borrowing + FX drag math)
- Dual Market Timezone Output: ET and AT (ET + 1h)
- Strict exclusion of informational international macro gauges from trade setups
- Clean daily_payload.json (for pre-market synthesis) and CONDITION_NOT_MET-gated
  intraday_alert.json (never alters weights intraday)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data_pipeline import fetch_market_snapshot
from src.sector_rotation import TICKER_TO_SECTOR, build_sector_rotation_payload
from src.drive_sync import (
    DEFAULT_LIVE_DIR,
    ET_TZ,
    FACTOR_KEYS,
    SEED_STATE_PATH,
    format_et_at,
    get_db_connection,
    init_journal_db,
    is_post_10am_et,
    load_state,
)


# 24-hour global spot/crypto assets excluded from 09:30 ET equity intraday triggers
# (retained strictly for cross-asset macro context; empirically 0/12 positive quarters on 09:30 ET ORB).
PERMANENT_24H_MACRO_ASSETS = {"GLD", "SLV", "IBIT", "BTC-USD", "GC=F"}


def parse_model_feedback_context(
    feedback: Optional[Dict[str, Any]],
    now_et: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Convert verified non-weight enrichment from model_feedback.json (event calendar,
    central-bank flags, sentiment gauges, international enrichment, catalyst dates)
    into deterministic runtime_context for Veto Gates #1 and #3.
    Never modifies numerical factor weights.
    """
    if not feedback or not isinstance(feedback, dict):
        return {}

    dt_now = (
        now_et.astimezone(ET_TZ)
        if (now_et and now_et.tzinfo)
        else datetime.now(ET_TZ)
    )
    cal = feedback.get("event_calendar") or {}
    sent = feedback.get("sentiment_enrichment") or {}

    min_mins: Optional[float] = None
    for raw_ts in cal.get("tier1_events_et") or []:
        try:
            ev_dt = datetime.fromisoformat(str(raw_ts))
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=ET_TZ)
            else:
                ev_dt = ev_dt.astimezone(ET_TZ)
            diff_mins = abs((ev_dt - dt_now).total_seconds()) / 60.0
            if min_mins is None or diff_mins < min_mins:
                min_mins = round(diff_mins, 1)
        except Exception:
            continue

    ctx: Dict[str, Any] = {
        "is_central_bank_day": bool(cal.get("is_central_bank_day", False)),
        "post_presser_confirmed": bool(cal.get("post_presser_confirmed", False)),
        "retail_panic_only_signal": bool(sent.get("retail_panic_only_signal", False)),
        "institutional_flow_or_vix_crush_confirmed": bool(
            sent.get("institutional_flow_or_vix_crush_confirmed", False)
        ),
        "catalyst_dates": feedback.get("catalyst_dates") or {},
        "india_enrichment": feedback.get("india_enrichment") or {},
        "sentiment_enrichment": sent,
    }
    if min_mins is not None:
        ctx["minutes_to_tier1_event"] = min_mins
    return ctx


@dataclass
class RegimeAssessment:
    regime_key: str
    display_name: str
    min_score_threshold: float
    min_rr_ratio: float
    directional_breakouts_allowed: bool
    sentiment_cap_active: bool
    rationale: List[str] = field(default_factory=list)


@dataclass
class VetoResult:
    vetoed: bool
    triggered_gates: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


@dataclass
class AccountTagResult:
    account_tag: str  # "SINGLE_LEG_ELIGIBLE" | "SPREAD_MARGIN_ONLY"
    account_tier: str  # "SINGLE_LEG_ONLY" | "MARGIN_FX_HURDLE"
    instrument_structure: str
    margin_borrow_cost_pct: float
    fx_drag_pct: float
    total_margin_fx_hurdle_pct: float
    expected_move_to_t1_pct: float
    net_edge_after_hurdle_pct: float
    hurdle_cleared: bool


def classify_regime(macro: Dict[str, Any], state: Dict[str, Any]) -> RegimeAssessment:
    thresholds = state["thresholds"]
    veto_cfg = state["veto_gates"]

    vix = macro.get("vix")
    vix3m = macro.get("vix3m")
    adx = macro.get("spy_adx_14")
    chop = macro.get("spy_chop_14")
    vrp = macro.get("spy_vrp_pts")
    gex_sign = str(macro.get("spy_gex_sign", "UNAVAILABLE")).upper()

    is_backwardation = bool(vix is not None and vix3m is not None and vix > vix3m)
    is_contango = bool(vix is not None and vix3m is not None and vix < vix3m)
    is_neg_gex = gex_sign.startswith("NEGATIVE")
    is_pos_gex = gex_sign.startswith("POSITIVE")

    rationale: List[str] = []

    if (vix is not None and vix > 20.0) or is_backwardation or is_neg_gex:
        if vix is not None and vix > 20.0:
            rationale.append(f"VIX={vix:.2f} > 20.0")
        if is_backwardation:
            rationale.append(f"VIX ({vix:.2f}) > VIX3M ({vix3m:.2f}) backwardation")
        if is_neg_gex:
            rationale.append(f"Dealer GEX={gex_sign}")
        return RegimeAssessment(
            regime_key="stress_bear",
            display_name="State 2: Stress / Bear-Trend",
            min_score_threshold=float(thresholds["stress_bear"]),
            min_rr_ratio=float(thresholds["min_rr_ratio"]),
            directional_breakouts_allowed=True,
            sentiment_cap_active=True,
            rationale=rationale,
        )

    chop_cond = bool(
        adx is not None
        and chop is not None
        and adx < float(veto_cfg["ranging_adx_max"])
        and chop > float(veto_cfg["ranging_chop_min"])
    )
    vrp_pin_cond = bool(is_pos_gex and vrp is not None and vrp > float(veto_cfg["vrp_stretch_pts"]))
    if chop_cond or vrp_pin_cond:
        if chop_cond:
            rationale.append(f"ADX={adx:.1f} < {veto_cfg['ranging_adx_max']} and CHOP={chop:.1f} > {veto_cfg['ranging_chop_min']}")
        if vrp_pin_cond:
            rationale.append(f"Positive GEX ({gex_sign}) + stretched VRP={vrp:.2f} pts > {veto_cfg['vrp_stretch_pts']}")
        return RegimeAssessment(
            regime_key="ranging_chop",
            display_name="State 3: Ranging / Chop / Pinning",
            min_score_threshold=float(thresholds["ranging_chop"]),
            min_rr_ratio=float(thresholds["min_rr_ratio"]),
            directional_breakouts_allowed=False,
            sentiment_cap_active=False,
            rationale=rationale,
        )

    if adx is not None and adx > 25.0 and vix is not None and vix < 20.0 and is_contango:
        rationale.append(f"ADX={adx:.1f} > 25, VIX={vix:.2f} < 20, VIX/VIX3M Contango")
        return RegimeAssessment(
            regime_key="trend_up",
            display_name="State 1: Calm / Trend-Up",
            min_score_threshold=float(thresholds["trend_up"]),
            min_rr_ratio=float(thresholds["min_rr_ratio"]),
            directional_breakouts_allowed=True,
            sentiment_cap_active=False,
            rationale=rationale,
        )

    rationale.append(f"Transitional structure (VIX={vix}, ADX={adx}, CHOP={chop}); applying Baseline weights (80/100 bar).")
    return RegimeAssessment(
        regime_key="baseline",
        display_name="Baseline / Transitional",
        min_score_threshold=float(thresholds.get("baseline", thresholds["ranging_chop"])),
        min_rr_ratio=float(thresholds["min_rr_ratio"]),
        directional_breakouts_allowed=True,
        sentiment_cap_active=False,
        rationale=rationale,
    )


def evaluate_veto_gates(
    ticker: str,
    direction: str,
    setup_style: str,
    price: float,
    entry_trigger: float,
    target_1: float,
    macro: Dict[str, Any],
    regime: RegimeAssessment,
    state: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> VetoResult:
    """Evaluate all 4 Hard Pre-Trade Veto Gates (Rulebook v3.0 Section 3.2)."""
    ctx = context or {}
    cfg = state["veto_gates"]
    triggered: List[str] = []
    reasons: List[str] = []

    vix = float(macro.get("vix") or 0.0)
    vix_chg = float(macro.get("vix_chg_pct") or 0.0)
    smh_chg = float(macro.get("smh_chg_pct") or 0.0)
    adx = macro.get("spy_adx_14")
    chop = macro.get("spy_chop_14")
    vrp = macro.get("spy_vrp_pts")
    gex_sign = str(macro.get("spy_gex_sign", "UNAVAILABLE")).upper()

    is_breakout = setup_style.upper() in {"BREAKOUT", "CONTINUATION"}
    t_upper = ticker.upper()
    d_upper = direction.upper()

    # Veto Gate 1: Event Blackout & VIX9D-Inverted Central Bank Wait
    mins_event = ctx.get("minutes_to_tier1_event", macro.get("minutes_to_tier1_event"))
    event_blackout = bool(ctx.get("event_blackout_active", macro.get("event_blackout_active", False)))
    if is_breakout and (
        event_blackout
        or (mins_event is not None and abs(float(mins_event)) <= float(cfg["event_blackout_mins"]))
    ):
        triggered.append("VETO_GATE_1_EVENT_BLACKOUT")
        reasons.append(f"Veto Gate 1: Tier-1 macro event blackout within {cfg['event_blackout_mins']} minutes.")
    if (
        is_breakout
        and bool(macro.get("vix9d_inverted"))
        and bool(ctx.get("is_central_bank_day", False))
        and not bool(ctx.get("post_presser_confirmed", False))
    ):
        triggered.append("VETO_GATE_1_VIX9D_CB_WAIT")
        reasons.append("Veto Gate 1: VIX9D-inverted central-bank day — wait until 2:30 PM ET / 3:30 PM AT.")

    # Veto Gate 2: Opening Extension Gate (10:00 AM ET / 11:00 AM AT close in VIX > 20)
    if is_breakout and bool(ctx.get("is_opening_window", False)) and vix > 20.0 and entry_trigger > 0:
        if d_upper == "LONG":
            ext_pct = ((price - entry_trigger) / entry_trigger) * 100.0
            t1_prog = ((price - entry_trigger) / max(target_1 - entry_trigger, 1e-9)) * 100.0
        else:
            ext_pct = ((entry_trigger - price) / entry_trigger) * 100.0
            t1_prog = ((entry_trigger - price) / max(entry_trigger - target_1, 1e-9)) * 100.0
        if ext_pct > float(cfg["opening_extension_pct_in_high_vix"]) or t1_prog > float(
            cfg.get("opening_t1_progress_pct_in_high_vix", 50.0)
        ):
            triggered.append("VETO_GATE_2_OPENING_EXTENSION")
            reasons.append(
                f"Veto Gate 2: Opening extension {ext_pct:.2f}% ({t1_prog:.1f}% to T1) in VIX>20 — require VWAP/OR midpoint retest."
            )

    # Veto Gate 3: Cross-Asset & Sentiment Contradiction Gate
    if t_upper in {"GLD", "GC=F"} and d_upper == "LONG":
        if bool(macro.get("tips_10y_rising")) and bool(macro.get("dxy_rising")):
            triggered.append("VETO_GATE_3_GOLD_REAL_YIELD_DXY")
            reasons.append("Veto Gate 3: Gold long blocked while 10Y TIPS real yields and DXY both rise.")

    if t_upper in {"SPY", "QQQ", "IWM", "SMH"} and d_upper == "SHORT":
        vix_thresh = float(cfg["vix_crush_short_veto_pct"])
        smh_thresh = float(cfg["smh_squeeze_short_veto_pct"])
        confirmed_15m = bool(ctx.get("confirmed_15m_close_below_trigger_post_10am", False))
        if vix_chg <= vix_thresh and smh_chg >= smh_thresh and not confirmed_15m:
            triggered.append("VETO_GATE_3_INDEX_SHORT_VIX_SMH")
            reasons.append(
                f"Veto Gate 3: Index short blocked into VIX crush ({vix_chg:+.2f}%) + SMH squeeze ({smh_chg:+.2f}%) without clean 15m close post-10:00 AM ET / 11:00 AM AT."
            )

    if (
        regime.regime_key == "stress_bear"
        and d_upper == "LONG"
        and bool(ctx.get("retail_panic_only_signal", False))
        and not bool(ctx.get("institutional_flow_or_vix_crush_confirmed", False))
    ):
        triggered.append("VETO_GATE_3_BEAR_CONTRARIAN_RETAIL_ONLY")
        reasons.append("Veto Gate 3: Contrarian Bear-Trend long blocked on retail panic alone without institutional or VIX-crush confirmation.")

    # Veto Gate 3B: Auction Gap-Alignment Guard (walk-forward validated; aligned with Cockpit Gate #1)
    # Enforced whenever live pre-market or RTH opening gap is available on directional setups.
    if bool(ctx.get("enforce_gap_alignment", False)) and setup_style.upper() != "RANGE_EDGE_FADE":
        gap_pct_val = ctx.get("gap_pct")
        min_gap = float(cfg.get("min_aligned_gap_pct", 0.15))
        if gap_pct_val is not None:
            gp = float(gap_pct_val)
            gap_aligned = (gp >= min_gap) if d_upper == "LONG" else (gp <= -min_gap)
            if not gap_aligned:
                triggered.append("VETO_GATE_3B_AUCTION_GAP_MISMATCH")
                reasons.append(
                    f"Veto Gate 3B: Opening gap ({gp:+.2f}%) does not confirm {d_upper} auction imbalance (requires {'+' if d_upper == 'LONG' else '-'}{min_gap:.2f}%)."
                )

    # Blind-Spot Rule #6 (Two-Sided Sector Exhaustion Stall & Short-Squeeze Guard)
    if bool(ctx.get("sector_rule_6_triggered", False)) and setup_style.upper() != "RANGE_EDGE_FADE":
        r6_code = str(ctx.get("sector_rule_6_code") or "VETO_RULE_6_SECTOR_EXHAUSTION")
        r6_reason = str(ctx.get("sector_rule_6_reason") or "Blind-Spot Rule 6: Sector exhaustion or capitulation squeeze trap.")
        triggered.append(r6_code)
        reasons.append(r6_reason)

    # Veto Gate 4: Ranging/Chop & High-VRP Breakout Gate
    chop_gate = bool(
        adx is not None
        and chop is not None
        and adx < float(cfg["ranging_adx_max"])
        and chop > float(cfg["ranging_chop_min"])
    )
    vrp_gate = bool(gex_sign.startswith("POSITIVE") and vrp is not None and vrp > float(cfg["vrp_stretch_pts"]))
    if is_breakout and (chop_gate or vrp_gate or regime.regime_key == "ranging_chop"):
        triggered.append("VETO_GATE_4_CHOP_OR_HIGH_VRP_BREAKOUT")
        reasons.append("Veto Gate 4: Directional breakout banned in chop/high-VRP pinning — allow only >=80/100 range-edge fades or STAND ASIDE (CASH).")

    return VetoResult(vetoed=len(triggered) > 0, triggered_gates=triggered, reasons=reasons)


def classify_account_structure(
    direction: str,
    instrument_structure: str,
    entry_trigger: float,
    target_1: float,
    state: Dict[str, Any],
    hold_days: int = 10,
) -> AccountTagResult:
    """Tag every setup cleanly as SINGLE_LEG_ELIGIBLE (SINGLE_LEG_ONLY) or SPREAD_MARGIN_ONLY (MARGIN_FX_HURDLE)."""
    params = state.get("account_parameters", {})
    allowed = set(
        params.get(
            "single_leg_allowed_structures",
            ["SINGLE_LEG_LONG_CALL", "SINGLE_LEG_LONG_PUT", "LONG_SHARES"],
        )
    )
    borrow_rate = float(params.get("margin_annual_borrow_rate_pct", 5.0))
    fx_drag = float(params.get("fx_roundtrip_drag_pct", 0.50))

    struct = instrument_structure.upper()
    is_single_leg = struct in allowed and not (struct == "SHORT_SHARES" or struct == "MULTI_LEG_SPREAD")
    account_tag = "SINGLE_LEG_ELIGIBLE" if is_single_leg else "SPREAD_MARGIN_ONLY"
    account_tier = "SINGLE_LEG_ONLY" if is_single_leg else "MARGIN_FX_HURDLE"

    borrow_cost = round((borrow_rate / 365.0) * max(hold_days, 1), 3)
    total_hurdle = round(borrow_cost + fx_drag, 3)
    move_pct = round(abs(target_1 - entry_trigger) / max(entry_trigger, 1e-6) * 100.0, 2)
    net_edge = round(move_pct - total_hurdle, 2)

    return AccountTagResult(
        account_tag=account_tag,
        account_tier=account_tier,
        instrument_structure=struct,
        margin_borrow_cost_pct=borrow_cost,
        fx_drag_pct=round(fx_drag, 3),
        total_margin_fx_hurdle_pct=total_hurdle,
        expected_move_to_t1_pct=move_pct,
        net_edge_after_hurdle_pct=net_edge,
        hurdle_cleared=(net_edge > 0.0),
    )


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, v)), 2)


def _compute_ten_factors(
    feat: Dict[str, Any],
    direction: str,
    setup_style: str,
    macro: Dict[str, Any],
    regime: RegimeAssessment,
    rr_ratio: float,
    acct: AccountTagResult,
    sector_flow_score: Optional[float] = None,
) -> Dict[str, float]:
    is_long = direction == "LONG"
    price = float(feat["price"])
    adx = float(feat.get("adx_14") or 20.0)
    chop = float(feat.get("chop_14") or 50.0)
    er = float(feat.get("kaufman_er_10") or 0.35)
    rvol = float(feat.get("rvol") or 1.0)
    rs_spy = float(feat.get("rs_vs_spy_20d_pct") or 0.0)
    vwap = float(feat.get("vwap") or price)
    sma20 = float(feat.get("sma_20") or price)
    sma50 = float(feat.get("sma_50") or price)
    vix = float(macro.get("vix") or 18.0)
    vix_chg = float(macro.get("vix_chg_pct") or 0.0)
    vix_ratio = float(macro.get("vix_ratio") or 0.95)
    vrp = macro.get("spy_vrp_pts")
    gex_pos = str(macro.get("spy_gex_sign", "")).upper().startswith("POSITIVE")
    rsp_chg = float(macro.get("rsp_chg_pct") or 0.0)
    hyg_chg = float(macro.get("hyg_chg_pct") or 0.0)
    dxy_chg = float(macro.get("dxy_chg_pct") or 0.0)
    oil_chg = float(macro.get("oil_chg_pct") or 0.0)

    vol_s = 62.0
    if regime.regime_key == "stress_bear":
        if not is_long:
            vol_s = 84.0 + (6.0 if vix > 22.0 else 0.0)
        else:
            # Selective RS leaders above both 20 & 50 SMA in Contango / VIX-crush / Positive GEX
            # are evaluated fairly instead of facing a blind bear-market handicap (no dead-cat bounces).
            is_rs_leader = (
                price > sma20
                and price > sma50
                and rs_spy >= 3.0
                and (vix_ratio < 0.98 or vix_chg <= -3.0 or gex_pos)
            )
            vol_s = 78.0 if is_rs_leader else 58.0
    elif regime.regime_key == "trend_up":
        vol_s = 82.0 if is_long else 50.0
    elif regime.regime_key == "ranging_chop":
        vol_s = 82.0 if setup_style == "RANGE_EDGE_FADE" else 40.0
    if vrp is not None and vrp > 4.0 and setup_style != "RANGE_EDGE_FADE":
        vol_s -= 10.0

    macro_s = 74.0 - (35.0 if macro.get("event_blackout_active") else 0.0)
    if macro.get("vix9d_inverted"):
        macro_s += 6.0 if not is_long else -8.0

    cross_s = 68.0
    if feat["ticker"] == "XLE" and not is_long and oil_chg < -1.5:
        cross_s += 18.0
    elif feat["ticker"] in {"GLD", "GC=F"} and is_long:
        cross_s += 14.0 if (not macro.get("dxy_rising") and not macro.get("tips_10y_rising")) else -24.0
    elif is_long:
        cross_s += (8.0 if dxy_chg < 0 else -6.0) + (6.0 if hyg_chg > 0 else -6.0)
    else:
        cross_s += (8.0 if vix_ratio > 1.0 else -4.0) + (6.0 if dxy_chg > 0 or oil_chg < -1.0 else 0.0)

    struct_s = 62.0
    if setup_style == "RANGE_EDGE_FADE":
        # Mean-reversion structure: reward genuine stretch away from SMA20 toward range edges
        dist_sma20_pct = ((price - sma20) / sma20) * 100.0 if sma20 > 0 else 0.0
        if is_long:
            struct_s = 64.0 + (16.0 if dist_sma20_pct <= -1.5 else (8.0 if dist_sma20_pct <= -0.5 else 0.0))
            struct_s += 8.0 if price >= sma50 else 0.0
        else:
            struct_s = 64.0 + (16.0 if dist_sma20_pct >= 1.5 else (8.0 if dist_sma20_pct >= 0.5 else 0.0))
    elif is_long:
        struct_s += (10.0 if price >= sma20 else 0.0) + (8.0 if price >= sma50 else 0.0)
        if feat.get("dist_52w_high_pct") is not None and feat["dist_52w_high_pct"] > -8.0:
            struct_s += 8.0
    else:
        struct_s += (12.0 if price <= sma20 else 0.0) + (8.0 if price <= sma50 else 0.0)
        if feat.get("dist_52w_low_pct") is not None and feat["dist_52w_low_pct"] < 8.0:
            struct_s += 10.0

    if setup_style == "RANGE_EDGE_FADE":
        reg_s = 84.0 if (adx < 22.0 and chop > 54.0) else 62.0
    else:
        # Walk-forward validated ADX sweet spot (20-38) with climax exhaustion penalty (>42)
        if 20.0 <= adx <= 38.0:
            adx_bonus = 18.0 if adx >= 25.0 else 10.0
        elif adx > 42.0:
            adx_bonus = -16.0
        elif adx > 38.0:
            adx_bonus = 4.0
        else:
            adx_bonus = 0.0
        reg_s = 55.0 + adx_bonus
        reg_s += 12.0 if chop < 48.0 else (-20.0 if chop > 56.0 else 0.0)
        reg_s += 8.0 if er > 0.45 else 0.0

    # Breadth-aware internals: never hand shorts a blind +14 bonus into strong RSP/HYG thrust
    int_s = 66.0
    if is_long:
        int_s += 16.0 if (rsp_chg > 0.25 and hyg_chg > 0.1) else (-14.0 if rsp_chg < -0.5 else 0.0)
    else:
        if rsp_chg > 0.50 and hyg_chg > 0.05:
            int_s -= 14.0
        elif rsp_chg < -0.25 or hyg_chg < -0.20:
            int_s += (10.0 if rsp_chg < -0.25 else 0.0) + (10.0 if hyg_chg < -0.20 else 0.0)
        elif regime.regime_key == "stress_bear" and rsp_chg <= 0.25:
            int_s += 6.0

    sent_s = 68.0 if regime.regime_key == "stress_bear" else (78.0 if setup_style == "RANGE_EDGE_FADE" else 66.0)
    stock_rs_s = 65.0 + max(-20.0, min(25.0, (rs_spy if is_long else -rs_spy) * 2.5))
    if sector_flow_score is not None and setup_style != "RANGE_EDGE_FADE":
        # Blend 55% stock-level relative strength with 45% live two-sided sector flow score (scaled around 70 baseline)
        sec_norm = min(96.0, max(35.0, float(sector_flow_score) + 12.0))
        rs_s = 0.55 * stock_rs_s + 0.45 * sec_norm
    else:
        rs_s = stock_rs_s
    flow_s = 60.0 + (20.0 if rvol >= 1.5 else (12.0 if rvol >= 1.2 else (-10.0 if rvol < 0.85 else 0.0)))
    flow_s += 10.0 if ((is_long and price >= vwap) or ((not is_long) and price <= vwap)) else 0.0

    exec_s = 60.0 + (20.0 if rr_ratio >= 2.5 else (12.0 if rr_ratio >= 2.0 else -25.0))
    exec_s += (8.0 if acct.account_tag == "SINGLE_LEG_ELIGIBLE" else 0.0) + (6.0 if acct.hurdle_cleared else 0.0)

    return {
        "vol_gex_vrp": _clamp(vol_s),
        "macro": _clamp(macro_s),
        "cross_asset": _clamp(cross_s),
        "structure": _clamp(struct_s),
        "regime_chop": _clamp(reg_s),
        "internals": _clamp(int_s),
        "sentiment": _clamp(sent_s),
        "rs_alpha": _clamp(rs_s),
        "order_flow": _clamp(flow_s),
        "exec_rr": _clamp(exec_s),
    }


def score_market_snapshot(
    snapshot: Dict[str, Any],
    state: Dict[str, Any],
    runtime_context: Optional[Dict[str, Any]] = None,
    now_et: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Score all active tradeable tickers cleanly without modifying strategy weights."""
    macro = snapshot["macro"]
    tickers = snapshot["tickers"]
    excluded = set(state.get("watchlists", {}).get("informational_macro_only", []))
    regime = classify_regime(macro, state)
    weights = state["weights"][regime.regime_key]
    ts = snapshot.get("generated_at") or format_et_at(now_et)
    post_10am = is_post_10am_et(now_et)
    sector_payload = build_sector_rotation_payload(snapshot, asdict(regime))
    sector_map = {row["sector_etf"]: row for row in sector_payload.get("ranked_sectors", [])}

    actionable: List[Dict[str, Any]] = []
    vetoed: List[Dict[str, Any]] = []
    below_bar: List[str] = []
    macro_context_24h: List[Dict[str, Any]] = []

    for ticker, feat in tickers.items():
        if ticker in excluded or feat.get("data_status") != "OK" or not feat.get("price"):
            continue
        if ticker.upper() in PERMANENT_24H_MACRO_ASSETS:
            macro_context_24h.append(
                {
                    "ticker": ticker,
                    "price": feat.get("price"),
                    "chg_pct": feat.get("chg_pct"),
                    "status": "MACRO_CONTEXT_ONLY_24H_ASSET",
                }
            )
            continue

        price = float(feat["price"])
        chg = float(feat.get("chg_pct") or 0.0)
        atr = float(feat.get("atr_14") or (price * 0.02))
        sma20 = float(feat.get("sma_20") or price)
        sma50 = float(feat.get("sma_50") or price)
        rs_spy = float(feat.get("rs_vs_spy_20d_pct") or 0.0)
        rvol = float(feat.get("rvol") or 1.0)
        vwap = float(feat.get("vwap") or price)
        last_15m = float(feat.get("last_15m_close") or price)

        if regime.regime_key == "ranging_chop":
            setup_style = "RANGE_EDGE_FADE"
            direction = "SHORT" if price > sma20 else "LONG"
        elif regime.regime_key == "stress_bear":
            if price > sma20 and price > sma50 and rs_spy >= 3.0 and chg >= -0.5:
                direction, setup_style = "LONG", "PULLBACK"
            elif chg <= -1.0 or price < sma20:
                direction, setup_style = "SHORT", "CONTINUATION"
            else:
                direction, setup_style = "LONG", "PULLBACK"
        else:
            if price >= sma20 and chg >= -0.5:
                direction = "LONG"
                setup_style = "PULLBACK" if chg < 1.5 else "BREAKOUT"
            else:
                direction, setup_style = "SHORT", "BREAKOUT"

        risk_unit = max(atr * 0.80, price * 0.012)
        if direction == "LONG":
            entry = round(price * 1.002 if setup_style == "BREAKOUT" else min(price, vwap), 2)
            stop = round(entry - risk_unit, 2)
            t1 = round(entry + risk_unit * 2.0, 2)
            t2 = round(entry + risk_unit * 3.0, 2)
            struct = "SINGLE_LEG_LONG_CALL"
            candle_confirmed = post_10am and (last_15m >= entry) and (rvol > 1.2)
        else:
            entry = round(price * 0.998 if setup_style in {"BREAKOUT", "CONTINUATION"} else max(price, vwap), 2)
            stop = round(entry + risk_unit, 2)
            t1 = round(max(0.05, entry - risk_unit * 2.0), 2)
            t2 = round(max(0.05, entry - risk_unit * 3.0), 2)
            struct = "SINGLE_LEG_LONG_PUT"
            candle_confirmed = post_10am and (last_15m <= entry) and (rvol > 1.2)

        rr = round(abs(t1 - entry) / max(abs(entry - stop), 1e-6), 2)
        acct = classify_account_structure(direction, struct, entry, t1, state)

        parent_sec_etf = TICKER_TO_SECTOR.get(ticker.upper())
        sec_row = sector_map.get(parent_sec_etf) if parent_sec_etf else None
        sec_flow_sc: Optional[float] = None
        sec_r6: Optional[Dict[str, Any]] = None
        if sec_row:
            if direction == "LONG":
                sec_flow_sc = float(sec_row["inflow_score_long"])
                sec_r6 = sec_row["long_detail"]["rule_6"]
            else:
                sec_flow_sc = float(sec_row["outflow_score_short"])
                sec_r6 = sec_row["short_detail"]["rule_6"]

        f_scores = _compute_ten_factors(
            feat, direction, setup_style, macro, regime, rr, acct, sector_flow_score=sec_flow_sc
        )
        total = round(sum(f_scores[k] * float(weights[k]) for k in FACTOR_KEYS), 2)

        ctx = dict(runtime_context or {})
        if direction == "SHORT" and candle_confirmed:
            ctx.setdefault("confirmed_15m_close_below_trigger_post_10am", True)
        if sec_r6 and sec_r6.get("triggered"):
            ctx.setdefault("sector_rule_6_triggered", True)
            ctx.setdefault("sector_rule_6_code", sec_r6.get("code"))
            ctx.setdefault("sector_rule_6_reason", sec_r6.get("reason"))
        # Enforce live Auction Gap-Alignment Gate during pre-market & RTH (< 16:00 ET)
        # when gap_pct reflects today's live auction; skip at post-close EOD (>= 16:00 ET)
        # because tomorrow's opening gap is not yet known.
        et_hr = int(ts.get("et_hour", 9)) if isinstance(ts, dict) else 9
        if et_hr < 16 and feat.get("gap_pct") is not None and (
            (feat.get("intraday_bar_count") or 0) > 0 or abs(float(feat.get("gap_pct") or 0.0)) >= 0.05
        ):
            ctx.setdefault("gap_pct", float(feat["gap_pct"]))
            ctx.setdefault("enforce_gap_alignment", True)

        veto = evaluate_veto_gates(
            ticker, direction, setup_style, price, entry, t1, macro, regime, state, context=ctx
        )

        rec = {
            "ticker": ticker,
            "sector_cluster": parent_sec_etf,
            "sector_flow_score": sec_flow_sc,
            "direction": direction,
            "setup_style": setup_style,
            "price": price,
            "last_15m_close": last_15m,
            "chg_pct": chg,
            "rvol": rvol,
            "vwap": vwap,
            "adx_14": feat.get("adx_14"),
            "chop_14": feat.get("chop_14"),
            "atr_expansion_20d": feat.get("atr_expansion_20d"),
            "regime": regime.regime_key,
            "total_score": total,
            "min_threshold": regime.min_score_threshold,
            "factor_scores": f_scores,
            "entry_trigger": entry,
            "stop_loss": stop,
            "target_1": t1,
            "target_2": t2,
            "rr_ratio": rr,
            "trigger_confirmed_post_10am": candle_confirmed,
            "account_structure": asdict(acct),
            "veto": asdict(veto),
            "actionable": (not veto.vetoed) and (total >= regime.min_score_threshold) and (rr >= regime.min_rr_ratio),
        }

        if veto.vetoed:
            vetoed.append(rec)
        elif rec["actionable"]:
            actionable.append(rec)
        else:
            below_bar.append(ticker)

    actionable.sort(key=lambda x: x["total_score"], reverse=True)
    vetoed.sort(key=lambda x: x["total_score"], reverse=True)

    # Pre-computed deterministic veto gate tally (SSOT: exact match to len(vetoed_setups))
    veto_gate_tally: Dict[str, List[str]] = {}
    for v_item in vetoed:
        gates = (v_item.get("veto") or {}).get("triggered_gates") or []
        for g_code in gates:
            veto_gate_tally.setdefault(g_code, []).append(v_item["ticker"])
    for g_code in veto_gate_tally:
        veto_gate_tally[g_code] = sorted(dict.fromkeys(veto_gate_tally[g_code]))

    return {
        "rulebook_version": state["rulebook_version"],
        "engine_revision": "3.4.1-ssot-execution-brief",
        "generated_at": ts,
        "data_source": snapshot.get("data_source", "UNKNOWN"),
        "regime": asdict(regime),
        "active_weights": weights,
        "macro": macro,
        "sector_rotation": sector_payload,
        "informational_macro_gauges": snapshot.get("informational_macro_gauges", {}),
        "macro_context_24h_assets": macro_context_24h,
        "stand_aside_cash_call": len(actionable) == 0,
        "actionable_setups": actionable[:10],
        "vetoed_setups": vetoed,
        "veto_gate_tally": veto_gate_tally,
        "summary_counts": {
            "scanned_tradeable": len(tickers) - len(macro_context_24h),
            "macro_context_24h_excluded": len(macro_context_24h),
            "actionable_passed": len(actionable),
            "hard_vetoed": len(vetoed),
            "below_threshold": len(below_bar),
        },
    }


def build_intraday_alert(
    scored: Dict[str, Any],
    active_journal_setups: Optional[List[Dict[str, Any]]] = None,
    snapshot_tickers: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Gate intraday notifications strictly:
    Return {"status": "CONDITION_NOT_MET"} unless:
      1. An actionable setup crosses trigger confirmation (RVOL > 1.2 + 15m close post-10:00 AM ET), OR
      2. An active journal setup hits Stop Loss or Target 1, OR
      3. A Hard Veto Gate fires on a high-scoring setup.
    """
    events: List[Dict[str, Any]] = []

    for s in scored.get("actionable_setups", []):
        if s.get("trigger_confirmed_post_10am"):
            events.append(
                {
                    "event_type": "TRIGGER_CONFIRMED",
                    "ticker": s["ticker"],
                    "direction": s["direction"],
                    "score": s["total_score"],
                    "rvol": s["rvol"],
                    "entry_trigger": s["entry_trigger"],
                    "stop_loss": s["stop_loss"],
                    "target_1": s["target_1"],
                    "account_tag": s["account_structure"]["account_tag"],
                }
            )

    tickers_map = snapshot_tickers or {}
    for j in active_journal_setups or []:
        if j.get("status") != "ACTIVE":
            continue
        t = j["ticker"]
        px = (tickers_map.get(t) or {}).get("price")
        if px is None:
            continue
        px = float(px)
        d = j["direction"].upper()
        stop = float(j["stop_loss"])
        t1 = float(j["target_1"])
        if (d == "LONG" and px <= stop) or (d == "SHORT" and px >= stop):
            events.append({"event_type": "STOP_HIT", "ticker": t, "direction": d, "price": px, "stop_loss": stop})
        elif (d == "LONG" and px >= t1) or (d == "SHORT" and px <= t1):
            events.append({"event_type": "TARGET_1_HIT", "ticker": t, "direction": d, "price": px, "target_1": t1})

    for v in scored.get("vetoed_setups", []):
        if v["total_score"] >= v["min_threshold"]:
            events.append(
                {
                    "event_type": "VETO_GATE_TRIGGERED",
                    "ticker": v["ticker"],
                    "direction": v["direction"],
                    "score": v["total_score"],
                    "gates": v["veto"]["triggered_gates"],
                }
            )

    if not events:
        return {"status": "CONDITION_NOT_MET"}

    return {
        "status": "ALERT_TRIGGERED",
        "generated_at": scored["generated_at"],
        "regime": scored["regime"]["display_name"],
        "event_count": len(events),
        "events": events,
    }


def record_daily_setups_to_journal(scored: Dict[str, Any], db_path: Path) -> int:
    """Log top actionable and vetoed setups to trade_journal.db for EOD post-mortem grading."""
    init_journal_db(db_path)
    ts = scored["generated_at"]
    session_date = ts["session_date"]
    conn = get_db_connection(db_path)
    inserted = 0
    try:
        rows_to_log = [
            ("ACTIVE", s) for s in scored.get("actionable_setups", [])[:5]
        ] + [
            ("VETOED", v) for v in scored.get("vetoed_setups", [])[:5] if v["total_score"] >= v["min_threshold"]
        ]
        for status, item in rows_to_log:
            uid = f"{item['ticker']}-{item['direction']}-{session_date}"
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO setups (
                    setup_uid, session_date, created_at_et, created_at_at,
                    ticker, direction, setup_style, account_tag, status, regime,
                    total_score, factor_scores_json, entry_trigger, stop_loss,
                    target_1, target_2, rr_ratio, veto_triggered, veto_reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    session_date,
                    ts["et_iso"],
                    ts["at_iso"],
                    item["ticker"],
                    item["direction"],
                    item["setup_style"],
                    item["account_structure"]["account_tag"],
                    status,
                    item["regime"],
                    item["total_score"],
                    json.dumps(item["factor_scores"]),
                    item["entry_trigger"],
                    item["stop_loss"],
                    item["target_1"],
                    item["target_2"],
                    item["rr_ratio"],
                    1 if item["veto"]["vetoed"] else 0,
                    json.dumps(item["veto"]["reasons"]),
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
        conn.commit()
    finally:
        conn.close()
    return inserted


def main() -> int:
    parser = argparse.ArgumentParser(description="Rulebook v3.0 Deterministic Scorer")
    parser.add_argument("--mode", choices=["intraday", "eod", "both"], default="both")
    parser.add_argument("--state", type=Path, default=SEED_STATE_PATH)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--feedback", type=Path, default=None, help="Optional path to model_feedback.json")
    parser.add_argument("--log-journal", action="store_true")
    parser.add_argument("--no-gex", action="store_true")
    args = parser.parse_args()

    state = load_state(args.state)
    if args.snapshot and args.snapshot.exists():
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    else:
        snapshot = fetch_market_snapshot(state, include_options_gex=not args.no_gex, include_intraday=True)

    fb_path = args.feedback or (args.live_dir / "model_feedback.json")
    fb_data = None
    if fb_path.exists():
        try:
            fb_data = json.loads(fb_path.read_text(encoding="utf-8-sig"))
        except Exception:
            fb_data = None
    runtime_ctx = parse_model_feedback_context(fb_data)

    scored = score_market_snapshot(snapshot, state, runtime_context=runtime_ctx)
    if fb_data:
        scored["model_feedback_enrichment"] = {
            "updated_at_et": fb_data.get("updated_at_et"),
            "event_calendar": fb_data.get("event_calendar", {}),
            "sentiment_enrichment": fb_data.get("sentiment_enrichment", {}),
            "india_enrichment": fb_data.get("india_enrichment", {}),
            "catalyst_dates": fb_data.get("catalyst_dates", {}),
        }
    args.live_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.live_dir / "trade_journal.db"

    active_journal: List[Dict[str, Any]] = []
    if db_path.exists():
        init_journal_db(db_path)
        conn = get_db_connection(db_path)
        try:
            active_journal = [dict(r) for r in conn.execute("SELECT * FROM setups WHERE status='ACTIVE'").fetchall()]
        finally:
            conn.close()

    if args.mode in {"eod", "both"}:
        from src.post_mortem_grader import compute_simulated_portfolio_ledger
        from src.sniper_cockpit import build_cockpit_v5_2_payload

        scored["simulated_portfolio_ledger"] = compute_simulated_portfolio_ledger(
            db_path=db_path, starting_capital=5000.0, risk_pct_per_trade=0.02
        )
        scored["cockpit_v5_2"] = build_cockpit_v5_2_payload(
            snapshot=snapshot,
            regime=scored["regime"],
            macro=scored["macro"],
            generated_at=scored["generated_at"],
            ledger=scored["simulated_portfolio_ledger"],
            feedback=fb_data,
            sector_rotation=scored.get("sector_rotation"),
        )
        daily_out = args.live_dir / "daily_payload.json"
        daily_out.write_text(json.dumps(scored, indent=2), encoding="utf-8")
        print(
            f"Wrote {daily_out} | Regime: {scored['regime']['display_name']} | "
            f"Counts: {scored['summary_counts']} | "
            f"Sniper Focus: {[x['ticker'] for x in scored['cockpit_v5_2']['top_sniper_focus']]}"
        )

    if args.mode in {"intraday", "both"}:
        alert = build_intraday_alert(scored, active_journal_setups=active_journal, snapshot_tickers=snapshot["tickers"])
        alert_out = args.live_dir / "intraday_alert.json"
        alert_out.write_text(json.dumps(alert, indent=2), encoding="utf-8")
        print(f"Wrote {alert_out} | Alert Status: {alert['status']}")

    if args.log_journal:
        n_logged = record_daily_setups_to_journal(scored, db_path)
        print(f"Logged {n_logged} new setup(s) to {db_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
