"""
Anti-Overfitting Rolling Walk-Forward Optimizer & Watchlist Conviction Engine
(src/walk_forward_optimizer.py).

Guardrails enforced before any strategy_state.json mutation:
  1. Rolling Walk-Forward Validation: 60-session IS train -> 15-session unseen OOS test.
     Rejects any update where WFE (OOS Expectancy / IS Expectancy) < 0.60.
  2. Damped Step Size & Bounds: max +/-0.03 per factor per calibration,
     stress_bear sentiment <= 0.05, max single factor <= 0.25, re-normalized to 1.00.
  3. Minimum Sample & L2 Regularization: >= 30 resolved setups required;
     maximizes drawdown-penalized Expectancy (R) with L2 weight-concentration penalty.
  4. Watchlist Conviction Decay: -0.10 per inactive session; rotates peripheral
     (secondary) tickers below 0.45 into standby_pool while keeping Core tickers permanent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from src.drive_sync import (
    DEFAULT_LIVE_DIR,
    FACTOR_KEYS,
    format_et_at,
    get_db_connection,
    get_watchlists,
    init_journal_db,
    load_state,
    save_state,
)

RESOLVED_STATUSES = ("WIN_T2", "WIN_T1", "PARTIAL_WIN", "BREAKEVEN", "STOPPED_OUT")


def project_bounded_simplex(
    v: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Exact Euclidean projection onto {w : lower <= w <= upper, sum(w) == target_sum}."""
    if float(np.sum(lower)) > target_sum + 1e-9 or float(np.sum(upper)) < target_sum - 1e-9:
        raise ValueError("Infeasible bounds for simplex projection.")
    lo_tau = float(np.min(v - upper)) - 1.0
    hi_tau = float(np.max(v - lower)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo_tau + hi_tau)
        w = np.clip(v - mid, lower, upper)
        if float(np.sum(w)) > target_sum:
            lo_tau = mid
        else:
            hi_tau = mid
    w = np.round(np.clip(v - 0.5 * (lo_tau + hi_tau), lower, upper), 6)
    diff = round(target_sum - float(np.sum(w)), 6)
    if abs(diff) > 0:
        for idx in np.argsort(-w):
            if lower[idx] <= w[idx] + diff <= upper[idx]:
                w[idx] = round(float(w[idx] + diff), 6)
                break
    return w


def evaluate_weights(
    w: np.ndarray,
    factor_mat: np.ndarray,
    pnl_r: np.ndarray,
    min_score: float,
    l2_lambda: float = 0.50,
) -> Dict[str, float]:
    scores = factor_mat @ w
    sel = pnl_r[scores >= min_score]
    n = int(len(sel))
    if n == 0:
        return {
            "n_trades": 0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "objective": -10.0,
        }
    wins = sel[sel > 0]
    losses = sel[sel < 0]
    gw = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gw / gl) if gl > 1e-9 else (5.0 if gw > 0 else 0.0)
    exp_r = float(np.mean(sel))

    eq = np.cumsum(sel)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    l2 = float(l2_lambda * np.sum(w ** 2))
    obj = (exp_r * min(pf, 5.0)) - (0.15 * dd) - l2
    return {
        "n_trades": n,
        "expectancy_r": round(exp_r, 4),
        "profit_factor": round(pf, 4),
        "max_drawdown_r": round(dd, 4),
        "objective": round(obj, 6),
    }


def _surrogate_loss(
    w_raw: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    factor_mat: np.ndarray,
    pnl_r: np.ndarray,
    min_score: float,
    l2_lambda: float,
) -> float:
    w = project_bounded_simplex(w_raw, lower, upper)
    scores = factor_mat @ w
    probs = 1.0 / (1.0 + np.exp(-0.35 * (scores - min_score)))
    p_sum = float(np.sum(probs))
    if p_sum < 3.0:
        return 10.0
    wr = probs * pnl_r
    exp_r = float(np.sum(wr) / p_sum)
    pos = float(np.sum(wr[pnl_r > 0]))
    neg = float(np.abs(np.sum(wr[pnl_r < 0]))) + 1e-6
    pf = min(pos / neg, 5.0)
    eq = np.cumsum(wr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    l2 = float(l2_lambda * np.sum(w ** 2))
    return -((exp_r * pf) - (0.15 * dd) - l2)


def _rolling_folds(
    trades: List[Dict[str, Any]],
    train_sessions: int,
    test_sessions: int,
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    dates = sorted({t["session_date"] for t in trades})
    if len(dates) < 2:
        return []
    folds: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    if len(dates) >= train_sessions + test_sessions:
        start = 0
        while start + train_sessions + test_sessions <= len(dates):
            tr_d = set(dates[start : start + train_sessions])
            te_d = set(dates[start + train_sessions : start + train_sessions + test_sessions])
            is_t = [t for t in trades if t["session_date"] in tr_d]
            oos_t = [t for t in trades if t["session_date"] in te_d]
            if len(is_t) >= 10 and len(oos_t) >= 3:
                folds.append((is_t, oos_t))
            start += test_sessions
        if folds:
            return folds
    split = max(1, min(len(dates) - 1, int(len(dates) * 0.80)))
    tr_d, te_d = set(dates[:split]), set(dates[split:])
    is_t = [t for t in trades if t["session_date"] in tr_d]
    oos_t = [t for t in trades if t["session_date"] in te_d]
    return [(is_t, oos_t)] if (is_t and oos_t) else []


def _to_arrays(trades: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    mat, pnls = [], []
    for t in trades:
        fs = t["factor_scores"] if isinstance(t["factor_scores"], dict) else json.loads(t["factor_scores_json"])
        mat.append([float(fs.get(k, 50.0)) for k in FACTOR_KEYS])
        pnls.append(float(t["pnl_r"]))
    return np.array(mat, dtype=float), np.array(pnls, dtype=float)


def _bump_version(v: str) -> str:
    parts = v.split(".")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}.{int(parts[1]) + 1}"
    return f"{v}.1"


def _append_audit_log(res: Dict[str, Any], ts: Dict[str, Any], db_path: Path, log_path: Path) -> None:
    init_journal_db(db_path)
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO calibration_runs (
                run_at_et, previous_version, new_version, regime_calibrated,
                train_sessions, test_sessions, sample_trades,
                is_expectancy_r, oos_expectancy_r, wfe_ratio,
                profit_factor, max_drawdown_r, approved, reason,
                old_weights_json, new_weights_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts["et_iso"],
                res["previous_version"],
                res["new_version"],
                res["regime"],
                res.get("train_sessions", 60),
                res.get("test_sessions", 15),
                res["sample_trades"],
                res["is_expectancy_r"],
                res["oos_expectancy_r"],
                res["wfe_ratio"],
                res["profit_factor"],
                res["max_drawdown_r"],
                1 if res["approved"] else 0,
                res["reason"],
                json.dumps(res["old_weights"]),
                json.dumps(res["candidate_weights"]),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    if not log_path.exists():
        log_path.write_text("# Walk-Forward Calibration Audit Log\n\n---\n\n", encoding="utf-8")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            f"## {ts['session_date']} ({ts['dual_display']}) — `{res['regime']}`\n"
            f"- **Decision:** `{res['status']}` | **Version:** `v{res['previous_version']} -> v{res['new_version']}`\n"
            f"- **Samples:** `{res['sample_trades']}` | **WFE:** `{res['wfe_ratio']:.3f}` | "
            f"**IS Exp:** `{res['is_expectancy_r']:+.3f}R` | **OOS Exp:** `{res['oos_expectancy_r']:+.3f}R` | "
            f"**PF:** `{res['profit_factor']:.2f}` | **MaxDD:** `{res['max_drawdown_r']:.2f}R`\n"
            f"- **Reason:** {res['reason']}\n\n---\n\n"
        )


def run_walk_forward_calibration(
    regime: str,
    state_path: Path,
    db_path: Path,
    log_path: Path,
    trades: Optional[List[Dict[str, Any]]] = None,
    commit: bool = True,
) -> Dict[str, Any]:
    state = load_state(state_path)
    guard = state["learning_guardrails"]
    min_trades = int(guard.get("min_resolved_trades", 30))
    train_sess = int(guard.get("walk_forward_train_sessions", 60))
    test_sess = int(guard.get("walk_forward_test_sessions", 15))
    min_wfe = float(guard.get("min_wfe_ratio", 0.60))
    max_shift = float(guard.get("max_daily_weight_shift", 0.03))
    max_w = float(guard.get("max_single_factor_weight", 0.25))
    min_w = float(guard.get("min_active_factor_weight", 0.02))
    bear_sent_cap = float(guard.get("stress_bear_sentiment_cap", 0.05))
    l2_lambda = float(guard.get("l2_lambda", 0.50))

    ts = format_et_at()
    old_dict = dict(state["weights"][regime])
    old_w = np.array([float(old_dict[k]) for k in FACTOR_KEYS], dtype=float)
    min_score = float(state["thresholds"].get(regime, 75.0))

    if trades is None:
        init_journal_db(db_path)
        conn = get_db_connection(db_path)
        try:
            ph = ",".join("?" for _ in RESOLVED_STATUSES)
            rows = conn.execute(
                f"SELECT * FROM setups WHERE regime = ? AND status IN ({ph}) AND pnl_r IS NOT NULL ORDER BY session_date ASC, id ASC",
                (regime, *RESOLVED_STATUSES),
            ).fetchall()
            trades = [dict(r) for r in rows]
        finally:
            conn.close()

    if len(trades) < min_trades:
        res = {
            "approved": False,
            "status": "SKIPPED_INSUFFICIENT_SAMPLES",
            "regime": regime,
            "train_sessions": train_sess,
            "test_sessions": test_sess,
            "sample_trades": len(trades),
            "wfe_ratio": 0.0,
            "is_expectancy_r": 0.0,
            "oos_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "previous_version": state["rulebook_version"],
            "new_version": state["rulebook_version"],
            "old_weights": old_dict,
            "candidate_weights": old_dict,
            "reason": f"Only {len(trades)} resolved setups in '{regime}' (< {min_trades} minimum). Weights unchanged.",
        }
        if commit:
            _append_audit_log(res, ts, db_path, log_path)
        return res

    folds = _rolling_folds(trades, train_sess, test_sess)
    if not folds:
        res = {
            "approved": False,
            "status": "SKIPPED_INSUFFICIENT_SESSIONS",
            "regime": regime,
            "train_sessions": train_sess,
            "test_sessions": test_sess,
            "sample_trades": len(trades),
            "wfe_ratio": 0.0,
            "is_expectancy_r": 0.0,
            "oos_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "previous_version": state["rulebook_version"],
            "new_version": state["rulebook_version"],
            "old_weights": old_dict,
            "candidate_weights": old_dict,
            "reason": "Insufficient distinct session dates for chronological IS/OOS walk-forward split.",
        }
        if commit:
            _append_audit_log(res, ts, db_path, log_path)
        return res

    lower = np.maximum(min_w, old_w - max_shift)
    upper = np.minimum(max_w, old_w + max_shift)
    if regime == "stress_bear":
        s_idx = FACTOR_KEYS.index("sentiment")
        upper[s_idx] = min(upper[s_idx], bear_sent_cap)
        lower[s_idx] = min(lower[s_idx], bear_sent_cap)

    wfes, is_exps, oos_exps, oos_pfs, oos_dds, base_objs, cand_objs = [], [], [], [], [], [], []
    latest_cand = old_w.copy()

    for is_t, oos_t in folds:
        is_mat, is_pnl = _to_arrays(is_t)
        oos_mat, oos_pnl = _to_arrays(oos_t)
        opt = minimize(
            _surrogate_loss,
            x0=old_w.copy(),
            args=(lower, upper, is_mat, is_pnl, min_score, l2_lambda),
            method="Powell",
            bounds=list(zip(lower.tolist(), upper.tolist())),
            options={"maxiter": 200, "ftol": 1e-4},
        )
        cand_w = project_bounded_simplex(opt.x, lower, upper)
        latest_cand = cand_w

        is_m = evaluate_weights(cand_w, is_mat, is_pnl, min_score, l2_lambda)
        oos_m = evaluate_weights(cand_w, oos_mat, oos_pnl, min_score, l2_lambda)
        base_m = evaluate_weights(old_w, oos_mat, oos_pnl, min_score, l2_lambda)

        wfe = (oos_m["expectancy_r"] / is_m["expectancy_r"]) if is_m["expectancy_r"] > 1e-6 else 0.0
        wfes.append(wfe)
        is_exps.append(is_m["expectancy_r"])
        oos_exps.append(oos_m["expectancy_r"])
        oos_pfs.append(oos_m["profit_factor"])
        oos_dds.append(oos_m["max_drawdown_r"])
        base_objs.append(base_m["objective"])
        cand_objs.append(oos_m["objective"])

    avg_wfe = round(float(np.mean(wfes)), 4)
    avg_is = round(float(np.mean(is_exps)), 4)
    avg_oos = round(float(np.mean(oos_exps)), 4)
    avg_pf = round(float(np.mean(oos_pfs)), 4)
    avg_dd = round(float(np.mean(oos_dds)), 4)
    improves = float(np.mean(cand_objs)) >= float(np.mean(base_objs)) - 1e-4

    cand_dict = {k: round(float(latest_cand[i]), 4) for i, k in enumerate(FACTOR_KEYS)}
    rem = round(1.0 - sum(cand_dict.values()), 4)
    if abs(rem) > 0:
        for idx in np.argsort(-latest_cand):
            k = FACTOR_KEYS[idx]
            if lower[idx] <= cand_dict[k] + rem <= upper[idx]:
                cand_dict[k] = round(cand_dict[k] + rem, 4)
                break

    prev_ver = state["rulebook_version"]
    approved = (avg_wfe >= min_wfe) and (avg_oos > 0.0) and improves
    new_ver = _bump_version(prev_ver) if approved else prev_ver
    status = "PROMOTED" if approved else ("REJECTED_WFE_BELOW_060" if avg_wfe < min_wfe else "REJECTED_NO_OOS_EDGE")
    reason = (
        f"PROMOTED v{prev_ver}->v{new_ver}: WFE={avg_wfe:.3f} >= {min_wfe:.2f}, OOS Exp={avg_oos:+.3f}R, PF={avg_pf:.2f}, MaxDD={avg_dd:.2f}R."
        if approved
        else f"REJECTED ({status}): WFE={avg_wfe:.3f} (min {min_wfe:.2f}), OOS Exp={avg_oos:+.3f}R. Current v{prev_ver} preserved."
    )

    res = {
        "approved": approved,
        "status": status,
        "regime": regime,
        "train_sessions": train_sess,
        "test_sessions": test_sess,
        "sample_trades": len(trades),
        "wfe_ratio": avg_wfe,
        "is_expectancy_r": avg_is,
        "oos_expectancy_r": avg_oos,
        "profit_factor": avg_pf,
        "max_drawdown_r": avg_dd,
        "previous_version": prev_ver,
        "new_version": new_ver,
        "old_weights": old_dict,
        "candidate_weights": cand_dict,
        "reason": reason,
    }

    if commit:
        if approved:
            state["rulebook_version"] = new_ver
            state["last_calibrated_utc"] = ts["et_iso"]
            state["weights"][regime] = cand_dict
            save_state(state, state_path)
        _append_audit_log(res, ts, db_path, log_path)

    return res


def update_watchlist_conviction(
    ticker_metrics: Dict[str, Dict[str, Any]],
    actionable_tickers: List[str],
    state_path: Path,
    commit: bool = True,
) -> Dict[str, Any]:
    """
    Decay peripheral (secondary) tickers by -0.10 per inactive session and rotate
    tickers below 0.45 into standby_pool while keeping Core Watchlist permanently active.
    """
    state = load_state(state_path)
    guard = state["learning_guardrails"]
    decay = float(guard.get("watchlist_daily_decay", 0.10))
    min_conv = float(guard.get("watchlist_min_conviction", 0.45))

    wl = get_watchlists(state)
    core_set = set(wl["core"])
    act_set = set(actionable_tickers)
    conv: Dict[str, float] = dict(state.get("watchlist_conviction", {}))

    rotated_out: List[str] = []
    promoted_back: List[str] = []

    for t in list(dict.fromkeys(wl["active_tradeable"] + wl["standby_pool"])):
        cur = float(conv.get(t, 0.70))
        m = ticker_metrics.get(t, {})
        delta = 0.0
        active = False
        if m.get("rvol") is not None and float(m["rvol"]) > 1.5:
            delta += 0.08
            active = True
        if m.get("atr_expansion_20d") is not None and float(m["atr_expansion_20d"]) > 1.3:
            delta += 0.07
            active = True
        if t in act_set:
            delta += 0.12
            active = True
        if not active:
            delta = -decay
        conv[t] = round(max(0.0, min(1.0, cur + delta)), 3)

    secondary = list(wl["secondary"])
    standby = list(wl["standby_pool"])

    keep_secondary = []
    for t in secondary:
        if t not in core_set and conv.get(t, 0.70) < min_conv:
            if t not in standby:
                standby.append(t)
            rotated_out.append(t)
        else:
            keep_secondary.append(t)

    keep_standby = []
    for t in standby:
        if conv.get(t, 0.0) >= 0.60:
            if t not in keep_secondary and t not in core_set:
                keep_secondary.append(t)
            promoted_back.append(t)
        else:
            keep_standby.append(t)

    state["watchlist_conviction"] = conv
    state["watchlists"]["secondary"] = keep_secondary
    state["watchlists"]["standby_pool"] = keep_standby
    if commit:
        save_state(state, state_path)

    return {
        "rotated_to_standby": rotated_out,
        "promoted_from_standby": promoted_back,
        "core_protected": True,
        "standby_pool": keep_standby,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EOD Rolling Walk-Forward Optimizer")
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--daily-payload", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    state_path = args.live_dir / "strategy_state.json"
    db_path = args.live_dir / "trade_journal.db"
    log_path = args.live_dir / "calibration_log.md"

    cal_out = {}
    for reg in ("trend_up", "stress_bear", "ranging_chop"):
        cal_out[reg] = run_walk_forward_calibration(
            regime=reg,
            state_path=state_path,
            db_path=db_path,
            log_path=log_path,
            commit=not args.dry_run,
        )

    decay_out = None
    if args.snapshot and args.snapshot.exists():
        snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
        actionable = []
        if args.daily_payload and args.daily_payload.exists():
            dp = json.loads(args.daily_payload.read_text(encoding="utf-8"))
            actionable = [s["ticker"] for s in dp.get("actionable_setups", [])]
        decay_out = update_watchlist_conviction(
            ticker_metrics=snap.get("tickers", {}),
            actionable_tickers=actionable,
            state_path=state_path,
            commit=not args.dry_run,
        )

    print(json.dumps({"calibrations": cal_out, "watchlist_decay": decay_out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
