"""
Two-Sided Leading-Indicator Daily Sector-Selection Engine (src/sector_rotation.py).

Implements Rulebook v3.4 Sector Rotation, Macro-Transmission & Baton-Pass Architecture:
  - 9 Non-Overlapping Tradeable Sector Clusters (eliminating SMH/XLK/QQQ triple-counting)
  - Strictly Direction-Agnostic Dual Scoring (0-100):
      * InflowScore_LONG(s)  -> #1 Capital-Inflow Sector (best LONG candidate today)
      * OutflowScore_SHORT(s) -> #1 Capital-Outflow / Distribution Sector (best SHORT candidate today)
  - 75% Leading Indicators / 25% Historical Context split (>=70% forward-looking flow mandate):
      1. Pre-Market / Intraday RVOL & Dollar-Volume Share Surge (0-22 pts, Leading)
      2. Sweet-Spot Gap-vs-ATR Auction Imbalance (0-18 pts, Leading)
      3. Live Macro-to-Sector Tailwind/Headwind Transmission Fit (0-15 pts, Leading)
      4. Options Dealer GEX Wall Unpin & VIX Term-Structure Fit (0-12 pts, Leading)
      5. Constituent Sympathy & Industry-Group Breadth Agreement (0-8 pts, Leading)
      6. SPY-Stripped Residual RS Z-Score & Fresh-Trend ADX 20-38 (0-15 pts, Context)
      7. Baton-Pass De-Correlation vs Stalling Prior Leader (0-10 pts, Context)
  - Two-Sided Blind-Spot Rule #6:
      * Rule 6A (Long Ignition Stall / Exhaustion Veto)
      * Rule 6B (Short Capitulation / Squeeze Veto)
  - 5 Hard 09:30-10:00 AM ET / 10:30-11:00 AM AT Opening-Range Invalidation Gates.

Zero PII, zero credentials, and zero personal identifiers stored in this module.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# 9 Non-Overlapping Tradeable Sector Clusters:
# (etf_symbol, cluster_name, tracked_constituents, mapped_sniper_instruments)
SECTOR_CLUSTERS: List[Tuple[str, str, List[str], List[str]]] = [
    ("SMH", "AI Hardware & Semiconductors", ["NVDA", "AMD", "MU", "AVGO", "MRVL", "ASML", "TSM"], ["NVDA", "AMD", "MU", "AVGO", "MNQ"]),
    ("IGV", "Enterprise Software & Cyber Relay", ["MSFT", "PLTR", "PANW", "NOW", "VEEV", "CRWV", "NBIS"], ["IGV", "MSFT", "MNQ"]),
    ("XLC", "Comm Services & AdTech Relay", ["META", "GOOG", "ASTS"], ["MNQ", "ASTS"]),
    ("XLF", "Financials & Rates Cyclicals", ["JPM", "GS", "XLF"], ["XLF", "JPM", "MES"]),
    ("XLE", "Energy & Geopolitical Real Assets", ["XLE", "CCJ", "FCX"], ["XLE"]),
    ("XLI", "Industrials, Defense & Power Grid", ["GEV", "CEG", "RTX", "RKLB"], ["RKLB", "MES"]),
    ("XLY", "Consumer Discretionary", ["AMZN", "AAPL", "COST", "WMT"], ["MES", "MNQ"]),
    ("XLV", "Healthcare & MedTech", ["LLY", "ISRG", "XLV"], ["MES"]),
    ("IWM", "Small-Cap Domestic Breadth", ["IWM", "RKLB", "ASTS"], ["RKLB", "ASTS", "MES"]),
]

# Ticker -> Primary Sector ETF mapping for scorer_engine & sniper_cockpit integration
TICKER_TO_SECTOR: Dict[str, str] = {
    "NVDA": "SMH", "AMD": "SMH", "MU": "SMH", "MRVL": "SMH", "ASML": "SMH",
    "SNDK": "SMH", "AVGO": "SMH", "TSM": "SMH", "SMH": "SMH",
    "MSFT": "IGV", "PLTR": "IGV", "PANW": "IGV", "NOW": "IGV", "VEEV": "IGV",
    "ANT": "IGV", "NBIS": "IGV", "CRWV": "IGV", "IGV": "IGV",
    "GOOG": "XLC", "META": "XLC", "XLC": "XLC",
    "JPM": "XLF", "GS": "XLF", "XLF": "XLF",
    "XLE": "XLE", "FCX": "XLE", "CCJ": "XLE",
    "GEV": "XLI", "CEG": "XLI", "RTX": "XLI", "RKLB": "XLI", "XLI": "XLI",
    "AMZN": "XLY", "AAPL": "XLY", "COST": "XLY", "WMT": "XLY", "XLY": "XLY",
    "LLY": "XLV", "ISRG": "XLV", "XLV": "XLV",
    "IWM": "IWM", "ASTS": "IWM",
    "SPY": "SPY", "MES": "SPY", "QQQ": "SMH", "MNQ": "SMH",
}


def evaluate_macro_sector_transmission(
    sector_etf: str,
    direction: str,
    macro: Dict[str, Any],
) -> Tuple[int, List[str]]:
    """
    Deterministic Macro-to-Sector Tailwind/Headwind Matrix (0-15 pts Leading).
    Evaluates live US10Y yield, Oil, DXY, VIX delta/term structure, and HYG-TLT credit spreads.
    """
    s = sector_etf.upper()
    is_long = direction.upper() == "LONG"

    us10y = float(macro.get("us10y_yield") or 4.50)
    us10y_chg = float(macro.get("us10y_chg_pct") or 0.0)
    oil_chg = float(macro.get("oil_chg_pct") or 0.0)
    dxy_chg = float(macro.get("dxy_chg_pct") or 0.0)
    vix_chg = float(macro.get("vix_chg_pct") or 0.0)
    vix_ratio = float(macro.get("vix_ratio") or 0.96)
    hyg_chg = float(macro.get("hyg_chg_pct") or 0.0)
    tlt_chg = float(macro.get("tlt_chg_pct") or 0.0)
    credit_spread_chg = hyg_chg - tlt_chg

    net_edge = 0.0  # Positive favors LONG, negative favors SHORT
    notes: List[str] = []

    # 1. US 10Y Yield / 5.00% Threshold
    rates_spiking = (us10y >= 4.98 and us10y_chg > 0.25) or us10y_chg >= 1.0
    rates_dropping = us10y_chg <= -1.0
    if rates_spiking:
        if s in {"XLE", "XLF"}:
            net_edge += 4.5
            notes.append(f"10Y yield firm ({us10y:.2f}%) tailwind for {s}")
        elif s in {"IGV", "IWM", "XLY", "SMH"}:
            net_edge -= 4.5
            notes.append(f"10Y yield pressure ({us10y:.2f}%) headwind on duration/{s}")
    elif rates_dropping:
        if s in {"IGV", "SMH", "IWM", "XLY"}:
            net_edge += 4.5
            notes.append(f"10Y yield drop ({us10y_chg:+.2f}%) duration tailwind for {s}")
        elif s in {"XLF", "XLE"}:
            net_edge -= 2.5

    # 2. Crude Oil Shock (WTI CL=F)
    if oil_chg >= 2.0:
        if s == "XLE":
            net_edge += 6.5
            notes.append(f"Crude surge ({oil_chg:+.2f}%) direct FCF tailwind for XLE")
        elif s in {"XLY", "SMH", "IWM"}:
            net_edge -= 3.0
            notes.append(f"Crude spike ({oil_chg:+.2f}%) margin tax on {s}")
    elif oil_chg <= -2.0:
        if s == "XLE":
            net_edge -= 6.5
            notes.append(f"Crude selloff ({oil_chg:+.2f}%) direct headwind on XLE")
        elif s in {"XLY", "IGV", "XLI"}:
            net_edge += 2.5
            notes.append(f"Lower oil ({oil_chg:+.2f}%) relief tailwind for {s}")

    # 3. DXY / FX Carry Pressure
    if dxy_chg >= 0.40:
        if s in {"IWM", "XLY"}:
            net_edge -= 2.5
            notes.append(f"DXY surge ({dxy_chg:+.2f}%) headwind")
        elif s in {"XLE", "SMH"}:
            net_edge += 1.5
    elif dxy_chg <= -0.40:
        if s in {"SMH", "IGV", "XLC", "XLI"}:
            net_edge += 2.5
            notes.append(f"Softer DXY ({dxy_chg:+.2f}%) multinational tailwind")

    # 4. VIX Crush vs VIX Spike / Term Inversion
    if vix_chg <= -5.0 and vix_ratio < 1.0:
        if s in {"SMH", "IGV", "XLC", "IWM", "XLY"}:
            net_edge += 5.0
            notes.append(f"VIX crush ({vix_chg:+.2f}%) vanna tailwind for {s}")
        elif s in {"XLV", "XLE"}:
            net_edge -= 2.0
    elif vix_chg >= 7.0 or vix_ratio > 1.02:
        if s in {"SMH", "IGV", "IWM", "XLY"}:
            net_edge -= 5.5
            notes.append(f"VIX stress ({vix_chg:+.2f}%, ratio {vix_ratio:.2f}) deleveraging headwind")
        elif s in {"XLV", "XLE"}:
            net_edge += 2.5
            notes.append(f"Defensive/real-asset cushion in VIX spike")

    # 5. High-Yield Credit Appetite (HYG - TLT)
    if credit_spread_chg <= -0.50:
        if s in {"IWM", "IGV", "SMH", "XLY"}:
            net_edge -= 4.0
            notes.append(f"Credit tightening (HYG-TLT {credit_spread_chg:+.2f}%) outflow headwind")
        elif s == "XLV":
            net_edge += 2.5
    elif credit_spread_chg >= 0.45:
        if s in {"IWM", "IGV", "XLF", "XLI"}:
            net_edge += 3.5
            notes.append(f"Credit risk-on (HYG-TLT {credit_spread_chg:+.2f}%) inflow tailwind")

    aligned_val = net_edge if is_long else -net_edge
    if aligned_val >= 5.5:
        pts = 15
    elif aligned_val >= 2.5:
        pts = 12
    elif aligned_val >= 0.5:
        pts = 9
    elif aligned_val >= -1.0:
        pts = 5
    elif aligned_val >= -3.5:
        pts = 2
    else:
        pts = 0
    return pts, notes


def evaluate_blind_spot_rule_6(
    sector_feat: Dict[str, Any],
    direction: str,
    macro: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Two-Sided Blind-Spot Rule #6:
      - 6A (Long Ignition Stall / Exhaustion Veto): blocks chasing over-gapped or low-RVOL stalling
        5Dz >= +1.8 / 5D >= +8% / 1D >= +5% surges.
      - 6B (Short Capitulation / Squeeze Veto): blocks shorting oversold 5Dz <= -1.8 / 5D <= -8%
        flushes when opening flat/green (Gap >= -0.15%), VIX crushes <= -5%, or price >= VWAP.
    """
    is_long = direction.upper() == "LONG"
    ret_1d = float(sector_feat.get("chg_pct") or 0.0)
    ret_5d = float(sector_feat.get("ret_5d_pct") or 0.0)
    z5 = float(sector_feat.get("resid_z_5d") or 0.0)
    gap_pct = float(sector_feat.get("gap_pct") or 0.0)
    price = float(sector_feat.get("price") or 0.0)
    pdc = float(sector_feat.get("prev_close") or price)
    atr = float(sector_feat.get("atr_14") or max(price * 0.02, 0.5))
    rvol = float(sector_feat.get("rvol") or 1.0)
    vwap = float(sector_feat.get("vwap") or price)
    vix_chg = float(macro.get("vix_chg_pct") or 0.0)
    vrp = macro.get("spy_vrp_pts")

    gap_atr = ((price - pdc) / atr) if (atr > 0 and pdc > 0) else 0.0

    if is_long:
        surged = (z5 >= 1.8) or (ret_5d >= 8.0) or (ret_1d >= 5.0)
        blowoff_gap = gap_atr > 0.75 and (vrp is not None and float(vrp) > 4.0)
        stalling_low_vol = abs(ret_1d) < 1.0 and gap_pct <= 0.10 and rvol < 1.20
        if surged and (blowoff_gap or stalling_low_vol):
            return {
                "triggered": True,
                "code": "RULE_6A_LONG_IGNITION_STALL",
                "reason": (
                    f"Rule 6A: Ignition sector extended (5D {ret_5d:+.1f}%, 5Dz {z5:+.2f}) and "
                    f"{'gapped >0.75 ATR into high VRP' if blowoff_gap else 'stalling on low RVOL (<1.2x)'} — rotate to decoupled relay."
                ),
            }
    else:
        flushed = (z5 <= -1.8) or (ret_5d <= -8.0) or (ret_1d <= -5.0)
        squeeze_cond = (gap_pct >= -0.15) or (vix_chg <= -5.0) or (price > vwap * 1.002)
        if flushed and squeeze_cond:
            return {
                "triggered": True,
                "code": "RULE_6B_SHORT_SQUEEZE_TRAP",
                "reason": (
                    f"Rule 6B: Oversold capitulation sector (5D {ret_5d:+.1f}%, 5Dz {z5:+.2f}) showing squeeze risk "
                    f"(Gap {gap_pct:+.2f}%, VIX {vix_chg:+.1f}%) — block breakdown short."
                ),
            }

    return {"triggered": False, "code": None, "reason": None}


def build_sector_rotation_payload(
    snapshot: Dict[str, Any],
    regime: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute the deterministic 0-100 Two-Sided Daily Sector-Selection Engine across all 9 clusters.
    """
    macro = snapshot.get("macro", {})
    tickers = snapshot.get("tickers", {})
    sec_etfs = snapshot.get("sector_etfs", {})
    regime_key = regime.get("regime_key", "baseline")

    # Compute total dollar volume across the 9 clusters for Dollar-Volume Share Surge
    tot_dv_today = 0.0
    tot_dv_ema10 = 0.0
    cluster_feats: Dict[str, Dict[str, Any]] = {}
    for etf, _, _, _ in SECTOR_CLUSTERS:
        f = sec_etfs.get(etf) or tickers.get(etf) or {}
        if f.get("data_status") == "OK" and f.get("price"):
            cluster_feats[etf] = f
            tot_dv_today += float(f.get("dollar_vol_m") or 0.0)
            tot_dv_ema10 += float(f.get("dv_ema10_m") or 0.0)

    # Identify prior 5D ignition leader (highest 5D residual Z-score or 5D return) and whether it is stalling
    ignition_leader: Optional[str] = None
    best_z5 = -999.0
    for etf, f in cluster_feats.items():
        z5_val = float(f.get("resid_z_5d") if f.get("resid_z_5d") is not None else ((f.get("ret_5d_pct") or 0.0) / 3.5))
        if z5_val > best_z5:
            best_z5 = z5_val
            ignition_leader = etf

    leader_stalling = False
    if ignition_leader and ignition_leader in cluster_feats:
        lf = cluster_feats[ignition_leader]
        l_ret5 = float(lf.get("ret_5d_pct") or 0.0)
        l_ret1 = float(lf.get("chg_pct") or 0.0)
        l_z1 = abs(float(lf.get("resid_z_1d") or 0.0))
        leader_stalling = (best_z5 >= 1.4 or l_ret5 >= 6.0) and (abs(l_ret1) <= 1.25 or l_z1 <= 0.45)

    spy_f = tickers.get("SPY") or sec_etfs.get("SPY") or {}
    spy_px = float(spy_f.get("price") or 0.0)
    call_wall = float(macro.get("spy_call_wall") or 0.0)
    put_wall = float(macro.get("spy_put_wall") or 0.0)
    gex_sign = str(macro.get("spy_gex_sign", "UNAVAILABLE")).upper()
    vix_ratio = float(macro.get("vix_ratio") or 0.96)

    ranked_sectors: List[Dict[str, Any]] = []

    for etf, cluster_name, constituents, sniper_syms in SECTOR_CLUSTERS:
        f = cluster_feats.get(etf)
        if not f:
            continue

        price = float(f["price"])
        pdc = float(f.get("prev_close") or price)
        atr = float(f.get("atr_14") or max(price * 0.018, 0.5))
        rvol = float(f.get("rvol") or 1.0)
        adx = float(f.get("adx_14") or 22.0)
        gap_pct = float(f.get("gap_pct") if f.get("gap_pct") is not None else f.get("chg_pct", 0.0))
        chg_pct = float(f.get("chg_pct") or 0.0)
        ret_5d = float(f.get("ret_5d_pct") or 0.0)
        z5 = float(f.get("resid_z_5d") or 0.0)
        dv_now = float(f.get("dollar_vol_m") or 0.0)
        dv_ema = float(f.get("dv_ema10_m") or 0.0)

        share_now = (dv_now / tot_dv_today) if tot_dv_today > 0 else 0.0
        share_ema = (dv_ema / tot_dv_ema10) if tot_dv_ema10 > 0 else 0.0
        flow_surge = round(share_now / share_ema, 2) if share_ema > 1e-6 else 1.0

        # Bucket 1 (Leading, 0-22): RVOL + Dollar-Volume Share Surge (direction-neutral fuel)
        pts_rvol = 14 if rvol >= 1.60 else (10 if rvol >= 1.25 else (5 if rvol >= 1.00 else 0))
        pts_surge = 8 if flow_surge >= 1.30 else (4 if flow_surge >= 1.10 else 0)
        b1_flow = pts_rvol + pts_surge

        # Constituent breadth (% of tracked holdings aligned with LONG vs SHORT)
        c_total = 0
        c_bull = 0
        c_bear = 0
        for c_sym in constituents:
            cf = tickers.get(c_sym) or sec_etfs.get(c_sym)
            if cf and cf.get("data_status") == "OK" and cf.get("price"):
                c_total += 1
                c_chg = float(cf.get("gap_pct") if abs(float(cf.get("gap_pct") or 0.0)) >= 0.05 else (cf.get("chg_pct") or 0.0))
                if c_chg >= 0.15:
                    c_bull += 1
                elif c_chg <= -0.15:
                    c_bear += 1
        bull_breadth_pct = round((c_bull / c_total) * 100.0, 1) if c_total > 0 else (100.0 if gap_pct >= 0.15 else 0.0)
        bear_breadth_pct = round((c_bear / c_total) * 100.0, 1) if c_total > 0 else (100.0 if gap_pct <= -0.15 else 0.0)

        # Residual correlation to prior ignition leader
        rc_map = f.get("resid_corr_21d") or {}
        resid_corr_leader = rc_map.get(ignition_leader) if (ignition_leader and ignition_leader != etf) else (1.0 if ignition_leader == etf else 0.0)

        # Baton-pass decorrelation bonus (Context Bucket 7, 0-10)
        if leader_stalling and ignition_leader and etf != ignition_leader:
            rc_val = float(resid_corr_leader if resid_corr_leader is not None else 0.0)
            b7_baton = 10 if rc_val <= 0.00 else (6 if rc_val <= 0.35 else 2)
        elif not leader_stalling:
            b7_baton = 5  # Neutral baseline when no stall event is active
        else:
            b7_baton = 0  # Stalling leader itself gets 0 baton bonus

        raw_move_dollars = (price - pdc) if abs(price - pdc) > 1e-4 else (pdc * (gap_pct / 100.0))
        gap_atr_signed = round(raw_move_dollars / atr, 3) if atr > 0 else 0.0

        side_results: Dict[str, Any] = {}
        for side in ("LONG", "SHORT"):
            d_sign = 1.0 if side == "LONG" else -1.0
            g_d = d_sign * gap_atr_signed

            # Bucket 2 (Leading, 0-18): Sweet-Spot Gap/Move-vs-ATR Imbalance
            if 0.18 <= g_d <= 0.75:
                b2_gap = 18
            elif 0.75 < g_d <= 1.10:
                b2_gap = 10
            elif 0.10 <= g_d < 0.18:
                b2_gap = 8
            elif g_d > 1.10:
                b2_gap = 3  # Exhaustion penalty
            else:
                b2_gap = 0

            # Bucket 3 (Leading, 0-15): Live Macro Tailwind/Headwind Fit
            b3_macro, macro_notes = evaluate_macro_sector_transmission(etf, side, macro)

            # Bucket 4 (Leading, 0-12): Options GEX Wall Unpin & Term Structure
            if side == "LONG":
                unpin_bull = (call_wall > 0 and spy_px > call_wall) or (gex_sign.startswith("POSITIVE") and vix_ratio < 0.96)
                pinned_cap = call_wall > 0 and 0.0 < (call_wall - spy_px) <= 0.25 * float(spy_f.get("atr_14") or 8.0)
                b4_gex = 12 if (call_wall > 0 and spy_px > call_wall and vix_ratio < 0.98) else (0 if pinned_cap else (8 if unpin_bull else 4))
            else:
                unpin_bear = (put_wall > 0 and spy_px < put_wall) or gex_sign.startswith("NEGATIVE") or vix_ratio >= 1.0
                pinned_floor = put_wall > 0 and 0.0 < (spy_px - put_wall) <= 0.25 * float(spy_f.get("atr_14") or 8.0)
                b4_gex = 12 if (gex_sign.startswith("NEGATIVE") and vix_ratio >= 1.0) else (0 if pinned_floor else (8 if unpin_bear else 4))

            # Bucket 5 (Leading, 0-8): Constituent Sympathy Breadth
            br_pct = bull_breadth_pct if side == "LONG" else bear_breadth_pct
            b5_breadth = 8 if br_pct >= 75.0 else (4 if br_pct >= 50.0 else 0)

            leading_75 = b1_flow + b2_gap + b3_macro + b4_gex + b5_breadth

            # Bucket 6 (Context, 0-15): SPY-Stripped Residual RS Z-Score & Fresh ADX (20-38)
            z_al = d_sign * z5
            if 0.40 <= z_al <= 1.75:
                pts_z = 9
            elif 0.00 <= z_al < 0.40:
                pts_z = 5
            elif z_al > 1.75:
                pts_z = 2  # Climax cap
            else:
                pts_z = 0  # Counter-momentum / squeeze guard
            pts_adx = 6 if (20.0 <= adx <= 38.0) else (3 if (38.0 < adx <= 42.0) else 0)
            b6_rs_adx = pts_z + pts_adx

            context_25 = b6_rs_adx + b7_baton
            raw_total = int(round(leading_75 + context_25))

            r6 = evaluate_blind_spot_rule_6(f, side, macro)
            final_score = max(0, raw_total - 25) if r6["triggered"] else raw_total

            side_results[side] = {
                "score": final_score,
                "raw_score": raw_total,
                "leading_pts_of_75": leading_75,
                "context_pts_of_25": context_25,
                "buckets": {
                    "rvol_flow_surge_22": b1_flow,
                    "gap_atr_imbalance_18": b2_gap,
                    "macro_transmission_15": b3_macro,
                    "gex_term_structure_12": b4_gex,
                    "constituent_breadth_8": b5_breadth,
                    "resid_rs_adx_15": b6_rs_adx,
                    "baton_decorrelation_10": b7_baton,
                },
                "macro_notes": macro_notes,
                "breadth_pct": br_pct,
                "rule_6": r6,
            }

        ranked_sectors.append(
            {
                "sector_etf": etf,
                "cluster_name": cluster_name,
                "price": round(price, 2),
                "chg_pct": round(chg_pct, 2),
                "gap_pct": round(gap_pct, 2),
                "ret_5d_pct": round(ret_5d, 2),
                "rvol": round(rvol, 2),
                "flow_surge_10d": flow_surge,
                "gap_atr_ratio": gap_atr_signed,
                "adx_14": round(adx, 1),
                "beta_spy_20d": f.get("beta_spy_20d"),
                "resid_z_5d": round(z5, 2),
                "resid_corr_leader_21d": resid_corr_leader,
                "sniper_instruments": sniper_syms,
                "inflow_score_long": side_results["LONG"]["score"],
                "outflow_score_short": side_results["SHORT"]["score"],
                "long_detail": side_results["LONG"],
                "short_detail": side_results["SHORT"],
            }
        )

    by_long = sorted(ranked_sectors, key=lambda x: (not x["long_detail"]["rule_6"]["triggered"], x["inflow_score_long"], x["rvol"]), reverse=True)
    by_short = sorted(ranked_sectors, key=lambda x: (not x["short_detail"]["rule_6"]["triggered"], x["outflow_score_short"], x["rvol"]), reverse=True)

    top_long = by_long[0] if by_long else None
    top_short = by_short[0] if by_short else None

    # Direction-Agnostic Single Winning Sector Selection
    min_conviction = 68
    orb_invalidation_gates = [
        "1. ORB Fuel Cap: Cancel if 09:30-10:00 AM ET / 10:30-11:00 AM AT 30m ORB Width / Daily ATR(14) > 0.55 or Day ATR >= 72%.",
        "2. VWAP & PDC Auction Hold: Cancel LONG if 10:00 AM ET bar closes below both RTH VWAP and PDC; cancel SHORT if above both.",
        "3. Constituent Breadth: Require >= 60% of tracked cluster constituents aligned with trade direction vs RTH VWAP at 10:00 AM ET.",
        "4. Dual Index Leader VWAP: Require SPY & QQQ RTH VWAP aligned (exception: XLE oil shock with Crude >= +2.5% & RVOL >= 1.5x).",
        "5. Cash Participation: Cancel if Sector ETF 10:00 AM ET Time-of-Day RVOL < 1.20x.",
    ]

    if regime_key == "ranging_chop" or (not top_long and not top_short):
        winner = {
            "status": "STAND_ASIDE",
            "direction": "STAND_ASIDE",
            "sector_etf": None,
            "cluster_name": None,
            "score": 0,
            "risk_tier": "0.0R",
            "sniper_focus_candidates": [],
            "rationale": "State 3 Range-Chop active or insufficient sector data — directional sector ORB breakouts disabled.",
            "orb_invalidation_checklist": orb_invalidation_gates,
        }
    else:
        l_sc = top_long["inflow_score_long"] if top_long else 0
        s_sc = top_short["outflow_score_short"] if top_short else 0
        l_rv = max(0.85, min(2.0, float(top_long["rvol"]))) if top_long else 1.0
        s_rv = max(0.85, min(2.0, float(top_short["rvol"]))) if top_short else 1.0

        # Regime alignment factor (1.00 aligned, 0.88 counter-regime -> requires >=12% stronger flow*score to override)
        k_long = 0.88 if (regime_key == "stress_bear" or gex_sign.startswith("NEGATIVE")) else 1.00
        k_short = 0.88 if regime_key == "trend_up" else 1.00

        edge_long = l_sc * (0.7 + 0.3 * l_rv) * k_long
        edge_short = s_sc * (0.7 + 0.3 * s_rv) * k_short

        if max(l_sc, s_sc) < min_conviction:
            winner = {
                "status": "STAND_ASIDE",
                "direction": "STAND_ASIDE",
                "sector_etf": None,
                "cluster_name": None,
                "score": max(l_sc, s_sc),
                "risk_tier": "0.0R",
                "sniper_focus_candidates": [],
                "rationale": f"Neither #1 Inflow ({top_long['sector_etf'] if top_long else 'N/A'} {l_sc}/100) nor #1 Outflow ({top_short['sector_etf'] if top_short else 'N/A'} {s_sc}/100) cleared the {min_conviction}/100 conviction bar.",
                "orb_invalidation_checklist": orb_invalidation_gates,
            }
        elif edge_long >= edge_short and top_long:
            rt = "0.5R" if k_long < 1.0 else "1.0R"
            winner = {
                "status": "ACTIONABLE_SECTOR_FOCUS",
                "direction": "LONG",
                "sector_etf": top_long["sector_etf"],
                "cluster_name": top_long["cluster_name"],
                "score": l_sc,
                "leading_share_pct": round((top_long["long_detail"]["leading_pts_of_75"] / max(l_sc, 1)) * 100.0, 1),
                "risk_tier": rt,
                "sniper_focus_candidates": top_long["sniper_instruments"],
                "active_macro_drivers": top_long["long_detail"]["macro_notes"],
                "rationale": (
                    f"#1 Capital-Inflow LONG: {top_long['sector_etf']} ({top_long['cluster_name']}) scored {l_sc}/100 "
                    f"(Leading {top_long['long_detail']['leading_pts_of_75']}/75, RVOL {top_long['rvol']:.2f}x, FlowSurge {top_long['flow_surge_10d']:.2f}x) "
                    f"vs #1 Outflow SHORT {top_short['sector_etf'] if top_short else 'N/A'} ({s_sc}/100)."
                ),
                "orb_invalidation_checklist": orb_invalidation_gates,
            }
        else:
            assert top_short is not None
            rt = "0.5R" if k_short < 1.0 else "1.0R"
            winner = {
                "status": "ACTIONABLE_SECTOR_FOCUS",
                "direction": "SHORT",
                "sector_etf": top_short["sector_etf"],
                "cluster_name": top_short["cluster_name"],
                "score": s_sc,
                "leading_share_pct": round((top_short["short_detail"]["leading_pts_of_75"] / max(s_sc, 1)) * 100.0, 1),
                "risk_tier": rt,
                "sniper_focus_candidates": top_short["sniper_instruments"],
                "active_macro_drivers": top_short["short_detail"]["macro_notes"],
                "rationale": (
                    f"#1 Capital-Outflow SHORT: {top_short['sector_etf']} ({top_short['cluster_name']}) scored {s_sc}/100 "
                    f"(Leading {top_short['short_detail']['leading_pts_of_75']}/75, RVOL {top_short['rvol']:.2f}x, FlowSurge {top_short['flow_surge_10d']:.2f}x) "
                    f"vs #1 Inflow LONG {top_long['sector_etf'] if top_long else 'N/A'} ({l_sc}/100)."
                ),
                "orb_invalidation_checklist": orb_invalidation_gates,
            }

    return {
        "engine_version": "3.4-two-sided-75-25",
        "leading_weight_pct": 75,
        "context_weight_pct": 25,
        "min_conviction_bar": min_conviction,
        "prior_5d_ignition_leader": ignition_leader,
        "ignition_leader_stalling": leader_stalling,
        "top_inflow_long": (
            {
                "sector_etf": top_long["sector_etf"],
                "cluster_name": top_long["cluster_name"],
                "score": top_long["inflow_score_long"],
                "leading_pts": top_long["long_detail"]["leading_pts_of_75"],
                "context_pts": top_long["long_detail"]["context_pts_of_25"],
                "rvol": top_long["rvol"],
                "flow_surge_10d": top_long["flow_surge_10d"],
                "gap_pct": top_long["gap_pct"],
                "resid_z_5d": top_long["resid_z_5d"],
                "resid_corr_leader_21d": top_long["resid_corr_leader_21d"],
                "macro_tailwinds": top_long["long_detail"]["macro_notes"],
                "rule_6": top_long["long_detail"]["rule_6"],
                "sniper_instruments": top_long["sniper_instruments"],
            }
            if top_long
            else None
        ),
        "top_outflow_short": (
            {
                "sector_etf": top_short["sector_etf"],
                "cluster_name": top_short["cluster_name"],
                "score": top_short["outflow_score_short"],
                "leading_pts": top_short["short_detail"]["leading_pts_of_75"],
                "context_pts": top_short["short_detail"]["context_pts_of_25"],
                "rvol": top_short["rvol"],
                "flow_surge_10d": top_short["flow_surge_10d"],
                "gap_pct": top_short["gap_pct"],
                "resid_z_5d": top_short["resid_z_5d"],
                "resid_corr_leader_21d": top_short["resid_corr_leader_21d"],
                "macro_headwinds": top_short["short_detail"]["macro_notes"],
                "rule_6": top_short["short_detail"]["rule_6"],
                "sniper_instruments": top_short["sniper_instruments"],
            }
            if top_short
            else None
        ),
        "winning_sector_today": winner,
        "ranked_sectors": ranked_sectors,
    }
