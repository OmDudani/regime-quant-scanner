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


def grade_setup(setup: Dict[str, Any], bar: Dict[str, float], slippage_r: float = 0.05) -> Dict[str, Any]:
    direction = setup["direction"].upper()
    entry = float(setup["entry_trigger"])
    stop = float(setup["stop_loss"])
    t1 = float(setup["target_1"])
    t2 = float(setup["target_2"]) if setup.get("target_2") is not None else None
    risk = max(abs(entry - stop), 1e-6)

    high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
    is_vetoed = bool(setup.get("veto_triggered")) or setup["status"] == "VETOED"

    if direction == "LONG":
        triggered = high >= entry
        hit_stop = low <= stop
        hit_t1 = high >= t1
        hit_t2 = (t2 is not None) and (high >= t2)
        mfe_r = round((high - entry) / risk, 3)
        mae_r = round((low - entry) / risk, 3)
        close_r = round((close - entry) / risk, 3)
    else:
        triggered = low <= entry
        hit_stop = high >= stop
        hit_t1 = low <= t1
        hit_t2 = (t2 is not None) and (low <= t2)
        mfe_r = round((entry - low) / risk, 3)
        mae_r = round((entry - high) / risk, 3)
        close_r = round((entry - close) / risk, 3)

    if is_vetoed:
        if triggered and hit_t1 and not hit_stop:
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

    if hit_stop:
        net = round(-1.0 - slippage_r, 3)
        return {
            "status": "STOPPED_OUT",
            "exit_price": stop,
            "pnl_r": net,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Stopped out at {stop:.2f} (net {net:+.2f}R).",
        }

    if hit_t2 and t2 is not None:
        t1_r = abs(t1 - entry) / risk
        t2_r = abs(t2 - entry) / risk
        blended = round(0.5 * t1_r + 0.5 * t2_r - slippage_r, 3)
        return {
            "status": "WIN_T2",
            "exit_price": t2,
            "pnl_r": blended,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Hit T1 ({t1:.2f}) & T2 ({t2:.2f}); 50/50 scaled net {blended:+.2f}R.",
        }

    if hit_t1:
        net = round(abs(t1 - entry) / risk - slippage_r, 3)
        return {
            "status": "WIN_T1",
            "exit_price": t1,
            "pnl_r": net,
            "slippage_r": slippage_r,
            "max_favorable_r": mfe_r,
            "max_adverse_r": mae_r,
            "notes": f"Reached T1 ({t1:.2f}); net {net:+.2f}R.",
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
        "notes": f"Marked to close {close:.2f} (net {net_c:+.2f}R).",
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
