"""
EOD Post-Mortem Grader (src/post_mortem_grader.py).

Grades all open ACTIVE and VETOED setups stored in live_state/trade_journal.db
against actual session OHLCV close data:
  - ACTIVE setups -> WIN_T2, WIN_T1, PARTIAL_WIN, BREAKEVEN, STOPPED_OUT, EXPIRED_NO_TRIGGER
  - VETOED setups -> VETO_SAVED vs VETO_MISSED (audits Veto Gate efficacy without polluting live PnL)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.drive_sync import DEFAULT_LIVE_DIR, format_et_at, get_db_connection, init_journal_db

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore


def _fetch_bar(ticker: str, session_date: str) -> Optional[Dict[str, float]]:
    if yf is None:
        return None
    try:
        hist = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            return None
        for idx, row in hist.iterrows():
            if idx.strftime("%Y-%m-%d") == session_date:
                return {
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                }
        last = hist.iloc[-1]
        return {
            "open": float(last["Open"]),
            "high": float(last["High"]),
            "low": float(last["Low"]),
            "close": float(last["Close"]),
        }
    except Exception:
        return None


def grade_setup(
    setup: Dict[str, Any],
    bar: Dict[str, float],
    slippage_r: float = 0.05,
    max_gap_chase_t1_frac: float = 0.50,
) -> Dict[str, Any]:
    """
    Grade a setup against actual session OHLC with realistic stop-entry fill physics:
      - If price gaps past entry_trigger by >50% of the distance to T1, enforce Veto Gate #2
        (EXPIRED_GAP_CHASE, 0.0R — never chase an exhausted gap).
      - If price gaps slightly past entry_trigger (<=50% to T1), fill realistically at `open`
        (never crediting an unreachable entry price outside the session's traded range).
      - Conservative intra-bar ordering: if both stop and T1 lie within [low, high], stop wins.
    """
    direction = setup["direction"].upper()
    entry = float(setup["entry_trigger"])
    stop = float(setup["stop_loss"])
    t1 = float(setup["target_1"])
    t2 = float(setup["target_2"]) if setup.get("target_2") is not None else None
    risk = max(abs(entry - stop), 1e-6)

    open_px = float(bar.get("open", entry))
    high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
    is_vetoed = bool(setup.get("veto_triggered")) or setup["status"] == "VETOED"

    gap_chased = False
    gap_prog_pct = 0.0
    if direction == "LONG":
        if open_px >= entry:
            gap_prog = (open_px - entry) / max(t1 - entry, 1e-6)
            gap_prog_pct = round(gap_prog * 100.0, 1)
            gap_chased = gap_prog > max_gap_chase_t1_frac
            triggered = True
            fill = open_px
        elif high >= entry:
            triggered = True
            fill = entry
        else:
            triggered = False
            fill = entry

        hit_stop = triggered and (low <= stop)
        hit_t1 = triggered and (high >= t1)
        hit_t2 = triggered and (t2 is not None) and (high >= t2)
        mfe_r = round((high - fill) / risk, 3)
        mae_r = round((low - fill) / risk, 3)
        close_r = round((close - fill) / risk, 3)
        stop_r = round((stop - fill) / risk, 3)
        t1_r = (t1 - fill) / risk
        t2_r = ((t2 - fill) / risk) if t2 is not None else t1_r
    else:
        if open_px <= entry:
            gap_prog = (entry - open_px) / max(entry - t1, 1e-6)
            gap_prog_pct = round(gap_prog * 100.0, 1)
            gap_chased = gap_prog > max_gap_chase_t1_frac
            triggered = True
            fill = open_px
        elif low <= entry:
            triggered = True
            fill = entry
        else:
            triggered = False
            fill = entry

        hit_stop = triggered and (high >= stop)
        hit_t1 = triggered and (low <= t1)
        hit_t2 = triggered and (t2 is not None) and (low <= t2)
        mfe_r = round((fill - low) / risk, 3)
        mae_r = round((fill - high) / risk, 3)
        close_r = round((fill - close) / risk, 3)
        stop_r = round((fill - stop) / risk, 3)
        t1_r = (fill - t1) / risk
        t2_r = ((fill - t2) / risk) if t2 is not None else t1_r

    if is_vetoed:
        if triggered and not gap_chased and hit_t1 and not hit_stop:
            return {
                "status": "VETO_MISSED",
                "exit_price": t1,
                "pnl_r": None,
                "slippage_r": 0.0,
                "max_favorable_r": mfe_r,
                "max_adverse_r": mae_r,
                "notes": f"Veto missed T1 {t1:.2f} (MFE {mfe_r:+.2f}R).",
            }
        return {
            "status": "VETO_SAVED",
            "exit_price": close,
            "pnl_r": None,
            "slippage_r": 0.0,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Veto confirmed/saved capital (Close {close:.2f}, simulated {close_r:+.2f}R).",
        }

    if not triggered:
        return {
            "status": "EXPIRED_NO_TRIGGER",
            "exit_price": close,
            "pnl_r": 0.0,
            "slippage_r": 0.0,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Trigger {entry:.2f} not reached (H={high:.2f} / L={low:.2f}).",
        }

    if gap_chased:
        return {
            "status": "EXPIRED_GAP_CHASE",
            "exit_price": open_px,
            "pnl_r": 0.0,
            "slippage_r": 0.0,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Skipped (Veto Gate 2): Open {open_px:.2f} already moved {gap_prog_pct:.1f}% toward T1.",
        }

    fill_note = f" [Open fill {fill:.2f}]" if abs(fill - entry) > 1e-4 else ""

    if hit_stop:
        net = round(stop_r - slippage_r, 3)
        return {
            "status": "STOPPED_OUT",
            "exit_price": stop,
            "pnl_r": net,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Stopped out at {stop:.2f}{fill_note} (net {net:+.2f}R).",
        }

    if hit_t2 and t2 is not None:
        blended = round(0.5 * t1_r + 0.5 * t2_r - slippage_r, 3)
        return {
            "status": "WIN_T2",
            "exit_price": t2,
            "pnl_r": blended,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Hit T1 ({t1:.2f}) & T2 ({t2:.2f}){fill_note}; 50/50 scaled net {blended:+.2f}R.",
        }

    if hit_t1:
        net = round(t1_r - slippage_r, 3)
        return {
            "status": "WIN_T1",
            "exit_price": t1,
            "pnl_r": net,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Reached T1 ({t1:.2f}){fill_note}; net {net:+.2f}R.",
        }

    net_c = round(close_r - slippage_r, 3)
    st = "PARTIAL_WIN" if net_c > 0.15 else ("BREAKEVEN" if net_c >= -0.15 else "STOPPED_OUT")
    return {
        "status": st,
        "exit_price": close,
        "pnl_r": net_c,
        "slippage_r": slippage_r,
        "max_favorable_r": mfe_r,
        "max_adverse_r": mae_r,
        "notes": f"Marked to close {close:.2f}{fill_note} (net {net_c:+.2f}R).",
    }


def grade_open_setups(
    db_path: Path,
    session_date: Optional[str] = None,
    price_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    commit: bool = True,
) -> Dict[str, Any]:
    init_journal_db(db_path)
    ts = format_et_at()
    target_date = session_date or ts["session_date"]
    overrides = price_overrides or {}

    conn = get_db_connection(db_path)
    results: List[Dict[str, Any]] = []
    skipped: List[str] = []
    try:
        rows = conn.execute(
            "SELECT * FROM setups WHERE session_date = ? AND status IN ('ACTIVE', 'VETOED') ORDER BY id ASC",
            (target_date,),
        ).fetchall()
        for row in rows:
            setup = dict(row)
            bar = overrides.get(setup["ticker"]) or _fetch_bar(setup["ticker"], target_date)
            if bar is None:
                skipped.append(setup["ticker"])
                continue
            out = grade_setup(setup, bar)
            results.append(
                {
                    "setup_uid": setup["setup_uid"],
                    "ticker": setup["ticker"],
                    "previous_status": setup["status"],
                    "new_status": out["status"],
                    "pnl_r": out["pnl_r"],
                    "notes": out["notes"],
                }
            )
            if commit:
                conn.execute(
                    """
                    UPDATE setups
                    SET status = ?, exit_price = ?, pnl_r = ?, slippage_r = ?,
                        max_favorable_r = ?, max_adverse_r = ?, graded_at_et = ?, post_mortem_notes = ?
                    WHERE setup_uid = ?
                    """,
                    (
                        out["status"],
                        out["exit_price"],
                        out["pnl_r"],
                        out["slippage_r"],
                        out["max_favorable_r"],
                        out["max_adverse_r"],
                        ts["et_iso"],
                        out["notes"],
                        setup["setup_uid"],
                    ),
                )
        if commit:
            conn.commit()
    finally:
        conn.close()

    if commit and results:
        log_path = db_path.parent / "calibration_log.md"
        if not log_path.exists():
            log_path.write_text("# Walk-Forward Calibration & Post-Mortem Log\n\n---\n\n", encoding="utf-8")
        lines = [f"## {target_date} · Session Post-Mortem Recap ({ts['dual_display']})\n"]
        for r in results:
            r_txt = f"{r['pnl_r']:+.2f}R" if r["pnl_r"] is not None else "N/A (Veto Audit)"
            lines.append(
                f"- **`{r['ticker']}`** (`{r['previous_status']}` -> **`{r['new_status']}`**, PnL: `{r_txt}`): {r['notes']}\n"
            )
        lines.append("\n---\n\n")
        with open(log_path, "a", encoding="utf-8") as f:
            f.writelines(lines)

    return {"session_date": target_date, "graded_count": len(results), "skipped": skipped, "results": results}


def compute_simulated_portfolio_ledger(
    db_path: Path,
    starting_capital: float = 5000.0,
    risk_pct_per_trade: float = 0.02,
    max_position_pct: float = 0.35,
) -> Dict[str, Any]:
    """
    Compute cumulative $5,000 simulated trading ledger & prior-session setup results
    strictly from trade_journal.db using fixed-fractional position sizing (2% risk/trade,
    capped at 35% notional allocation per trade).
    """
    init_journal_db(db_path)
    conn = get_db_connection(db_path)
    try:
        all_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM setups ORDER BY session_date ASC, id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    resolved_statuses = {"WIN_T2", "WIN_T1", "PARTIAL_WIN", "BREAKEVEN", "STOPPED_OUT"}
    equity = float(starting_capital)
    peak_equity = equity
    max_dd_usd = 0.0
    max_dd_r = 0.0
    cum_r = 0.0
    peak_r = 0.0

    total_suggested = len(all_rows)
    long_suggested = sum(1 for r in all_rows if str(r.get("direction", "")).upper() == "LONG")
    short_suggested = sum(1 for r in all_rows if str(r.get("direction", "")).upper() == "SHORT")
    vetoed_total = sum(1 for r in all_rows if r.get("veto_triggered") or str(r.get("status", "")).startswith("VETO"))
    veto_saved = sum(1 for r in all_rows if r.get("status") == "VETO_SAVED")
    veto_missed = sum(1 for r in all_rows if r.get("status") == "VETO_MISSED")
    active_open = sum(1 for r in all_rows if r.get("status") == "ACTIVE")

    wins = 0
    losses = 0
    gross_win_usd = 0.0
    gross_loss_usd = 0.0
    resolved_pnls_r: List[float] = []
    long_wins = 0
    long_resolved = 0
    short_wins = 0
    short_resolved = 0

    enriched_rows: List[Dict[str, Any]] = []
    for r in all_rows:
        entry = float(r.get("entry_trigger") or 0.0)
        stop = float(r.get("stop_loss") or 0.0)
        # Fixed-fractional R-sizing for a $5,000 account (options / fractional allocation):
        # 2.0% equity risk allotted per 1R trade; notional sleeve capped at max_position_pct (25%)
        risk_budget_usd = round(equity * risk_pct_per_trade, 2)
        stop_dist_pct = abs(entry - stop) / max(entry, 1e-6) if entry > 0 else 0.05
        ideal_notional = round(risk_budget_usd / max(stop_dist_pct, 0.01), 2)
        allocated_capital_usd = round(min(ideal_notional, equity * max_position_pct), 2)
        effective_risk_usd = risk_budget_usd

        status = str(r.get("status", ""))
        pnl_r = r.get("pnl_r")
        pnl_usd: Optional[float] = None

        if status in resolved_statuses and pnl_r is not None:
            pr = float(pnl_r)
            pnl_usd = round(effective_risk_usd * pr, 2)
            equity = round(equity + pnl_usd, 2)
            cum_r = round(cum_r + pr, 4)
            peak_equity = max(peak_equity, equity)
            peak_r = max(peak_r, cum_r)
            max_dd_usd = max(max_dd_usd, round(peak_equity - equity, 2))
            max_dd_r = max(max_dd_r, round(peak_r - cum_r, 4))
            resolved_pnls_r.append(pr)

            is_long = str(r.get("direction", "")).upper() == "LONG"
            if is_long:
                long_resolved += 1
            else:
                short_resolved += 1

            if pr > 0:
                wins += 1
                gross_win_usd += pnl_usd
                if is_long:
                    long_wins += 1
                else:
                    short_wins += 1
            elif pr < 0:
                losses += 1
                gross_loss_usd += abs(pnl_usd)

        enriched_rows.append(
            {
                "setup_uid": r.get("setup_uid"),
                "session_date": r.get("session_date"),
                "ticker": r.get("ticker"),
                "direction": r.get("direction"),
                "status": status,
                "total_score": r.get("total_score"),
                "entry_trigger": entry,
                "stop_loss": stop,
                "target_1": r.get("target_1"),
                "exit_price": r.get("exit_price"),
                "allocated_capital_usd": allocated_capital_usd,
                "risk_allotted_usd": effective_risk_usd,
                "pnl_r": pnl_r,
                "pnl_usd": pnl_usd,
                "notes": r.get("post_mortem_notes"),
            }
        )

    n_resolved = len(resolved_pnls_r)
    win_rate_pct = round((wins / n_resolved) * 100.0, 1) if n_resolved > 0 else 0.0
    profit_factor = (
        round(gross_win_usd / gross_loss_usd, 2)
        if gross_loss_usd > 1e-6
        else (round(gross_win_usd / 100.0, 2) if gross_win_usd > 0 else 0.0)
    )
    avg_r = round(sum(resolved_pnls_r) / n_resolved, 3) if n_resolved > 0 else 0.0
    total_profit_usd = round(equity - starting_capital, 2)
    total_profit_pct = round((total_profit_usd / starting_capital) * 100.0, 2) if starting_capital > 0 else 0.0

    # Identify most recent session with setups for "Last Session Setups & Results"
    dates = sorted({r["session_date"] for r in enriched_rows if r.get("session_date")})
    last_date = dates[-1] if dates else None
    last_session_setups = [r for r in enriched_rows if r["session_date"] == last_date] if last_date else []

    return {
        "starting_capital_usd": round(starting_capital, 2),
        "current_equity_usd": round(equity, 2),
        "total_profit_usd": total_profit_usd,
        "total_profit_pct": total_profit_pct,
        "risk_pct_per_trade": round(risk_pct_per_trade * 100.0, 2),
        "next_trade_risk_usd": round(equity * risk_pct_per_trade, 2),
        "max_position_alloc_usd": round(equity * max_position_pct, 2),
        "total_suggested": total_suggested,
        "long_suggested": long_suggested,
        "short_suggested": short_suggested,
        "active_open": active_open,
        "resolved_trades": n_resolved,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate_pct,
        "long_win_rate_pct": round((long_wins / long_resolved) * 100.0, 1) if long_resolved > 0 else 0.0,
        "short_win_rate_pct": round((short_wins / short_resolved) * 100.0, 1) if short_resolved > 0 else 0.0,
        "profit_factor": profit_factor,
        "avg_expectancy_r": avg_r,
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_drawdown_r": round(max_dd_r, 3),
        "vetoed_total": vetoed_total,
        "veto_saved": veto_saved,
        "veto_missed": veto_missed,
        "last_session_date": last_date,
        "last_session_setups": last_session_setups,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EOD Post-Mortem Grader")
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = grade_open_setups(
        db_path=args.live_dir / "trade_journal.db",
        session_date=args.date,
        commit=not args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
