"""
Security, Privacy & Quantitative Math Verification Suite (tests/test_security_and_math.py).

Confirms:
1. ZERO hardcoded secrets, API keys, emails, or personal identifiers exist anywhere in tracked files.
2. .gitignore blocks all credentials, databases, and runtime state directories.
3. GitHub Actions workflows never git commit or git push runtime state.
4. Rulebook v3.0 3-state weight matrices, dual watchlists, market-hours guards,
   all 4 Hard Pre-Trade Veto Gates, account tags, intraday alert gating,
   post-mortem grading, rolling walk-forward WFE >= 0.60, and watchlist conviction decay.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    compute_adx,
    compute_choppiness_index,
    compute_kaufman_er,
    compute_realized_vol,
    compute_rvol,
)
from src.drive_sync import (
    FACTOR_KEYS,
    REPO_ROOT,
    SEED_STATE_PATH,
    format_et_at,
    get_watchlists,
    is_eod_calibration_window,
    is_us_rth_window,
    load_state,
    validate_weights_vector,
)
from src.post_mortem_grader import grade_setup
from src.scorer_engine import (
    build_intraday_alert,
    classify_account_structure,
    classify_regime,
    evaluate_veto_gates,
    score_market_snapshot,
)
from src.walk_forward_optimizer import (
    project_bounded_simplex,
    run_walk_forward_calibration,
    update_watchlist_conviction,
)


# ---------------------------------------------------------------------------
# 1. Security, Secrets & Zero-PII Repository Audit
# ---------------------------------------------------------------------------

def _iter_repo_text_files():
    skip_dirs = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", "live_state", "reports"}
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file() and path.suffix in {".py", ".yml", ".yaml", ".json", ".md", ".txt", ""}:
            yield path


def test_zero_secrets_api_keys_or_emails_in_repo():
    secret_patterns = [
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
        re.compile(r"sk-[0-9A-Za-z]{20,}"),
        re.compile(r"ghp_[0-9A-Za-z]{20,}"),
        re.compile(r"BEGIN\s+(RSA\s+)?PRIVATE\s+KEY"),
        re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
    ]
    # Obfuscated personal-context terms constructed dynamically to prevent literal leakage
    blocked_terms = [
        "".join(["h", "a", "l", "i", "f", "a", "x"]),
        "".join(["t", "f", "s", "a"]),
        "".join(["p", "l", "o", "c"]),
        "".join(["c", "a", "n", "a", "d", "a"]),
        "".join(["n", "o", "v", "a", " ", "s", "c", "o", "t", "i", "a"]),
    ]

    for fpath in _iter_repo_text_files():
        content = fpath.read_text(encoding="utf-8", errors="ignore")
        for pat in secret_patterns:
            match = pat.search(content)
            assert match is None, f"Potential secret/email leaked in {fpath}: {match.group(0)}"
        low = content.lower()
        for term in blocked_terms:
            assert term not in low, f"Personal/location identifier '{term}' found in {fpath}"


def test_gitignore_and_workflow_state_hygiene():
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in (".env", "*credentials*.json", "*service_account*.json", "*.db", "*.sqlite", "live_state/", "reports/", "__pycache__/"):
        assert required in gi, f"Missing required .gitignore entry: {required}"

    # Verify workflows never git commit or git push live state
    for wf in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
        txt = wf.read_text(encoding="utf-8").lower()
        assert "git commit" not in txt, f"Workflow {wf.name} must never git commit runtime state"
        assert "git push" not in txt, f"Workflow {wf.name} must never git push runtime state"
        assert "gdrive_service_account_json" in txt
        assert "gdrive_folder_id" in txt


# ---------------------------------------------------------------------------
# 2. Seed State, Watchlists & Market-Hours DST Guards
# ---------------------------------------------------------------------------

def test_seed_weights_and_watchlists():
    state = load_state(SEED_STATE_PATH)
    assert state["rulebook_version"] == "3.4"
    for reg, vec in state["weights"].items():
        ok, msg = validate_weights_vector(vec, max_single=0.25)
        assert ok, f"Regime {reg} failed weight validation: {msg}"
    assert state["weights"]["stress_bear"]["sentiment"] == pytest.approx(0.05)
    assert state["weights"]["baseline"]["rs_alpha"] == pytest.approx(0.11)
    assert state["weights"]["trend_up"]["rs_alpha"] == pytest.approx(0.14)
    assert state["weights"]["stress_bear"]["rs_alpha"] == pytest.approx(0.08)
    assert state["weights"]["ranging_chop"]["rs_alpha"] == pytest.approx(0.05)

    wl = get_watchlists(state)
    assert len(wl["core"]) == 26
    assert len(wl["secondary"]) == 22
    assert "IGV" in wl["secondary"] and "XLF" in wl["secondary"] and "XLE" in wl["secondary"]
    assert wl["informational_macro_only"] == ["^NSEI", "^BSESN", "^NSEBANK", "^INDIAVIX", "INR=X"]
    for info_sym in wl["informational_macro_only"]:
        assert info_sym not in wl["active_tradeable"]


def test_market_hours_and_dual_et_at_timestamps():
    et = ZoneInfo("America/New_York")
    # Weekday RTH inside window
    mid_rth = datetime(2026, 12, 11, 11, 30, tzinfo=et)
    assert is_us_rth_window(mid_rth) is True
    assert is_eod_calibration_window(mid_rth) is False
    ts = format_et_at(mid_rth)
    assert "11:30 AM ET" in ts["dual_display"]
    assert "12:30 PM AT" in ts["dual_display"]

    # EOD calibration window (4:45 PM ET)
    eod_dt = datetime(2026, 12, 11, 16, 45, tzinfo=et)
    assert is_us_rth_window(eod_dt) is False
    assert is_eod_calibration_window(eod_dt) is True

    # Weekend rejected
    sat = datetime(2026, 12, 12, 12, 0, tzinfo=et)
    assert is_us_rth_window(sat) is False
    assert is_eod_calibration_window(sat) is False


# ---------------------------------------------------------------------------
# 3. Indicator Math, 3-State Regime & All 4 Hard Veto Gates
# ---------------------------------------------------------------------------

def test_indicator_math():
    n = 60
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    trend_c = pd.Series(100.0 + np.arange(n) * 1.4, index=idx)
    trend_df = pd.DataFrame({"High": trend_c + 0.5, "Low": trend_c - 0.5, "Close": trend_c, "Volume": np.full(n, 1e6)}, index=idx)

    chop_c = pd.Series(100.0 + np.where(np.arange(n) % 2 == 0, 1.5, -1.5), index=idx)
    chop_df = pd.DataFrame({"High": chop_c + 1.0, "Low": chop_c - 1.0, "Close": chop_c, "Volume": np.full(n, 1e6)}, index=idx)

    assert float(compute_adx(trend_df).iloc[-1]) > 40.0
    assert float(compute_choppiness_index(trend_df).iloc[-1]) < 38.2
    assert float(compute_kaufman_er(trend_df["Close"]).iloc[-1]) > 0.90
    assert float(compute_choppiness_index(chop_df).iloc[-1]) > 56.0
    assert compute_realized_vol(trend_df["Close"], 20) is not None
    assert compute_rvol(pd.Series([100.0] * 20 + [180.0]), 20) == pytest.approx(1.8)


def test_regime_and_all_four_veto_gates():
    state = load_state(SEED_STATE_PATH)

    r_up = classify_regime({"vix": 14.0, "vix3m": 16.5, "spy_adx_14": 28.0, "spy_chop_14": 42.0, "spy_vrp_pts": 1.5, "spy_gex_sign": "POSITIVE"}, state)
    assert r_up.regime_key == "trend_up" and r_up.min_score_threshold == 75.0

    r_bear = classify_regime({"vix": 24.0, "vix3m": 22.8, "spy_adx_14": 26.0, "spy_chop_14": 48.0, "spy_vrp_pts": 3.0, "spy_gex_sign": "NEGATIVE"}, state)
    assert r_bear.regime_key == "stress_bear" and r_bear.sentiment_cap_active is True

    r_chop = classify_regime({"vix": 15.0, "vix3m": 17.0, "spy_adx_14": 16.0, "spy_chop_14": 60.0, "spy_vrp_pts": 2.0, "spy_gex_sign": "POSITIVE"}, state)
    assert r_chop.regime_key == "ranging_chop" and r_chop.min_score_threshold == 80.0

    stress_macro = {
        "vix": 23.8, "vix_chg_pct": -7.5, "vix3m": 22.5, "vix9d_inverted": True,
        "smh_chg_pct": 2.2, "spy_adx_14": 26.0, "spy_chop_14": 48.0, "spy_vrp_pts": 3.0,
        "spy_gex_sign": "NEGATIVE", "tips_10y_rising": True, "dxy_rising": True,
    }
    # Gate 1: Event blackout + VIX9D CB wait
    v1 = evaluate_veto_gates("NVDA", "LONG", "BREAKOUT", 130.0, 129.0, 136.0, stress_macro, r_bear, state, {"minutes_to_tier1_event": 20})
    assert v1.vetoed and "VETO_GATE_1_EVENT_BLACKOUT" in v1.triggered_gates
    v1b = evaluate_veto_gates("SPY", "LONG", "BREAKOUT", 700.0, 699.0, 712.0, stress_macro, r_bear, state, {"is_central_bank_day": True, "post_presser_confirmed": False})
    assert v1b.vetoed and "VETO_GATE_1_VIX9D_CB_WAIT" in v1b.triggered_gates

    # Gate 2: Opening extension (>3% past trigger in VIX>20)
    v2 = evaluate_veto_gates("MU", "LONG", "BREAKOUT", 104.2, 100.0, 110.0, stress_macro, r_bear, state, {"is_opening_window": True})
    assert v2.vetoed and "VETO_GATE_2_OPENING_EXTENSION" in v2.triggered_gates

    # Gate 3: GLD real yields + DXY, Index short into VIX crush + SMH squeeze, Bear contrarian retail-only
    v3a = evaluate_veto_gates("GLD", "LONG", "PULLBACK", 250.0, 250.0, 260.0, stress_macro, r_bear, state)
    assert v3a.vetoed and "VETO_GATE_3_GOLD_REAL_YIELD_DXY" in v3a.triggered_gates
    v3b = evaluate_veto_gates("SPY", "SHORT", "CONTINUATION", 705.0, 702.0, 690.0, stress_macro, r_bear, state)
    assert v3b.vetoed and "VETO_GATE_3_INDEX_SHORT_VIX_SMH" in v3b.triggered_gates
    v3c = evaluate_veto_gates("QQQ", "LONG", "PULLBACK", 640.0, 640.0, 660.0, stress_macro, r_bear, state, {"retail_panic_only_signal": True})
    assert v3c.vetoed and "VETO_GATE_3_BEAR_CONTRARIAN_RETAIL_ONLY" in v3c.triggered_gates

    # Gate 4: Chop/high-VRP breakout banned, range-edge fade allowed
    chop_macro = {"vix": 15.0, "vix3m": 17.0, "spy_adx_14": 16.0, "spy_chop_14": 60.0, "spy_vrp_pts": 5.0, "spy_gex_sign": "POSITIVE"}
    v4_brk = evaluate_veto_gates("AAPL", "LONG", "BREAKOUT", 240.0, 239.0, 250.0, chop_macro, r_chop, state)
    assert v4_brk.vetoed and "VETO_GATE_4_CHOP_OR_HIGH_VRP_BREAKOUT" in v4_brk.triggered_gates
    v4_fade = evaluate_veto_gates("AAPL", "SHORT", "RANGE_EDGE_FADE", 240.0, 240.0, 232.0, chop_macro, r_chop, state)
    assert not v4_fade.vetoed


def test_account_tags_and_intraday_alert_gate():
    state = load_state(SEED_STATE_PATH)
    sl = classify_account_structure("SHORT", "SINGLE_LEG_LONG_PUT", 60.0, 56.0, state)
    assert sl.account_tag == "SINGLE_LEG_ELIGIBLE" and sl.account_tier == "SINGLE_LEG_ONLY"
    sp = classify_account_structure("LONG", "MULTI_LEG_SPREAD", 100.0, 106.0, state)
    assert sp.account_tag == "SPREAD_MARGIN_ONLY" and sp.account_tier == "MARGIN_FX_HURDLE"

    # Quiet scored payload -> CONDITION_NOT_MET
    quiet = {"generated_at": format_et_at(), "regime": {"display_name": "Calm"}, "actionable_setups": [], "vetoed_setups": []}
    assert build_intraday_alert(quiet) == {"status": "CONDITION_NOT_MET"}

    # Confirmed post-10am trigger -> ALERT_TRIGGERED
    active = {
        "generated_at": format_et_at(),
        "regime": {"display_name": "Stress"},
        "actionable_setups": [
            {
                "ticker": "XLE", "direction": "SHORT", "total_score": 82.0, "rvol": 1.6,
                "entry_trigger": 59.0, "stop_loss": 60.2, "target_1": 56.6,
                "trigger_confirmed_post_10am": True,
                "account_structure": {"account_tag": "SINGLE_LEG_ELIGIBLE"},
            }
        ],
        "vetoed_setups": [],
    }
    alert = build_intraday_alert(active)
    assert alert["status"] == "ALERT_TRIGGERED" and alert["event_count"] == 1


# ---------------------------------------------------------------------------
# 4. Post-Mortem Grader, Walk-Forward WFE & Conviction Decay
# ---------------------------------------------------------------------------

def test_post_mortem_and_walk_forward_guardrails(tmp_path: Path):
    # Post-mortem grading (clean trigger cross from open 59.6 -> trigger 59.4 -> T1 57.0)
    s_win = {"direction": "SHORT", "entry_trigger": 59.4, "stop_loss": 60.6, "target_1": 57.0, "target_2": 55.8, "status": "ACTIVE", "veto_triggered": 0}
    res_w = grade_setup(s_win, {"open": 59.6, "high": 59.8, "low": 56.9, "close": 57.1})
    assert res_w["status"] == "WIN_T1" and res_w["pnl_r"] == pytest.approx(1.95)

    s_veto = {"direction": "SHORT", "entry_trigger": 703.5, "stop_loss": 709.5, "target_1": 691.5, "target_2": 685.5, "status": "VETOED", "veto_triggered": 1}
    res_v = grade_setup(s_veto, {"open": 706.0, "high": 711.0, "low": 705.0, "close": 710.0})
    assert res_v["status"] == "VETO_SAVED" and res_v["pnl_r"] is None

    # Walk-forward optimizer tests
    st_file = tmp_path / "strategy_state.json"
    db_file = tmp_path / "trade_journal.db"
    log_file = tmp_path / "calibration_log.md"
    shutil.copy2(SEED_STATE_PATH, st_file)

    # Insufficient samples (< 30)
    r_ins = run_walk_forward_calibration("stress_bear", st_file, db_file, log_file, trades=[], commit=True)
    assert r_ins["approved"] is False and r_ins["status"] == "SKIPPED_INSUFFICIENT_SAMPLES"

    # Overfitting flip -> WFE < 0.60 -> REJECTED
    rng1 = np.random.default_rng(7)
    t0 = datetime(2026, 6, 1)
    bad_trades = []
    for d in range(75):
        sd = (t0 + timedelta(days=d)).strftime("%Y-%m-%d")
        for _ in range(2):
            f = {k: float(rng1.uniform(55, 92)) for k in FACTOR_KEYS}
            pnl = (2.1 if f["vol_gex_vrp"] > 74 else -1.0) if d < 60 else (-1.0 if f["vol_gex_vrp"] > 74 else 0.2)
            bad_trades.append({"session_date": sd, "factor_scores": f, "pnl_r": pnl})
    r_bad = run_walk_forward_calibration("stress_bear", st_file, db_file, log_file, trades=bad_trades, commit=True)
    assert r_bad["approved"] is False and r_bad["wfe_ratio"] < 0.60

    # Persistent OOS alpha -> WFE >= 0.60 -> PROMOTED with +/-0.03 damping & sentiment <= 0.05
    rng2 = np.random.default_rng(42)
    good_trades = []
    for d in range(75):
        sd = (t0 + timedelta(days=d)).strftime("%Y-%m-%d")
        for _ in range(2):
            f = {k: float(rng2.uniform(60, 88)) for k in FACTOR_KEYS}
            sig = 0.45 * f["vol_gex_vrp"] + 0.35 * f["cross_asset"] + 0.20 * f["order_flow"]
            good_trades.append({"session_date": sd, "factor_scores": f, "pnl_r": 2.2 if sig >= 75.5 else -1.0})
    old_w = load_state(st_file)["weights"]["stress_bear"]
    r_ok = run_walk_forward_calibration("stress_bear", st_file, db_file, log_file, trades=good_trades, commit=True)
    assert r_ok["approved"] is True and r_ok["wfe_ratio"] >= 0.60
    new_st = load_state(st_file)
    assert new_st["rulebook_version"] == "3.5"
    new_w = new_st["weights"]["stress_bear"]
    assert new_w["sentiment"] <= 0.05 + 1e-6
    assert sum(new_w.values()) == pytest.approx(1.0, abs=1e-4)
    for k in FACTOR_KEYS:
        assert abs(new_w[k] - old_w[k]) <= 0.0301
        assert new_w[k] <= 0.2501

    # Watchlist conviction decay: secondary < 0.45 rotates to standby, core stays permanent
    new_st["watchlist_conviction"]["VEEV"] = 0.46  # Core
    new_st["watchlist_conviction"]["WMT"] = 0.46   # Secondary
    st_file.write_text(json.dumps(new_st, indent=2), encoding="utf-8")
    dec = update_watchlist_conviction({"VEEV": {}, "WMT": {}}, actionable_tickers=[], state_path=st_file, commit=True)
    final_st = load_state(st_file)
    assert "WMT" in dec["rotated_to_standby"] and "WMT" in final_st["watchlists"]["standby_pool"]
    assert "VEEV" in final_st["watchlists"]["core"] and "VEEV" not in final_st["watchlists"]["standby_pool"]


def test_model_feedback_enrichment_triggers_veto_gates():
    from src.scorer_engine import parse_model_feedback_context

    et = ZoneInfo("America/New_York")
    now = datetime(2026, 12, 16, 8, 15, tzinfo=et)
    fb = {
        "event_calendar": {
            "tier1_events_et": ["2026-12-16T08:30:00-05:00"],
            "is_central_bank_day": True,
            "post_presser_confirmed": False,
        },
        "sentiment_enrichment": {
            "retail_panic_only_signal": True,
            "institutional_flow_or_vix_crush_confirmed": False,
        },
    }
    ctx = parse_model_feedback_context(fb, now_et=now)
    assert ctx["minutes_to_tier1_event"] == pytest.approx(15.0)
    assert ctx["is_central_bank_day"] is True
    assert ctx["retail_panic_only_signal"] is True


def test_simulated_5000_portfolio_ledger(tmp_path: Path):
    from src.drive_sync import get_db_connection, init_journal_db
    from src.post_mortem_grader import compute_simulated_portfolio_ledger

    db = tmp_path / "sim.db"
    init_journal_db(db)
    conn = get_db_connection(db)
    try:
        rows = [
            ("T1", "2026-12-10", "t", "t", "SPY", "SHORT", "CONTINUATION", "SINGLE_LEG_ELIGIBLE", "WIN_T1", "stress_bear", 86.0, "{}", 700.0, 704.0, 692.0, 688.0, 2.0, 0, "[]", 692.0, 1.95, 0.05, 2.0, -0.2, "t", "Hit T1"),
            ("T2", "2026-12-10", "t", "t", "AVGO", "LONG", "BREAKOUT", "SINGLE_LEG_ELIGIBLE", "STOPPED_OUT", "stress_bear", 79.0, "{}", 325.0, 315.0, 345.0, 355.0, 2.0, 0, "[]", 315.0, -1.05, 0.05, 0.5, -1.1, "t", "Stopped"),
            ("T3", "2026-12-10", "t", "t", "QQQ", "SHORT", "CONTINUATION", "SINGLE_LEG_ELIGIBLE", "VETO_SAVED", "stress_bear", 77.0, "{}", 635.0, 641.0, 623.0, 617.0, 2.0, 1, "[]", 642.0, None, 0.0, 0.0, -1.2, "t", "Veto saved"),
        ]
        conn.executemany(
            """INSERT INTO setups (
                setup_uid, session_date, created_at_et, created_at_at, ticker, direction,
                setup_style, account_tag, status, regime, total_score, factor_scores_json,
                entry_trigger, stop_loss, target_1, target_2, rr_ratio, veto_triggered,
                veto_reasons_json, exit_price, pnl_r, slippage_r, max_favorable_r,
                max_adverse_r, graded_at_et, post_mortem_notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        conn.commit()
    finally:
        conn.close()

    ledger = compute_simulated_portfolio_ledger(db, starting_capital=5000.0, risk_pct_per_trade=0.02)
    assert ledger["starting_capital_usd"] == 5000.0
    assert ledger["total_suggested"] == 3
    assert ledger["long_suggested"] == 1
    assert ledger["short_suggested"] == 2
    assert ledger["resolved_trades"] == 2
    assert ledger["win_rate_pct"] == pytest.approx(50.0)
    assert ledger["veto_saved"] == 1
    assert ledger["current_equity_usd"] > 5000.0
    assert ledger["total_profit_usd"] > 0.0
    assert ledger["last_session_date"] == "2026-12-10"
    assert len(ledger["last_session_setups"]) == 3


def test_cloud_backup_email_dedup_and_cover_note(tmp_path: Path, monkeypatch):
    from src.email_backup import build_plain_cover_note, send_backup_email, should_send_cloud_backup

    # Primary already delivered today -> skip backup (zero duplicates)
    ok, code = should_send_cloud_backup("2026-12-14", {"session_date": "2026-12-14"}, force=False)
    assert ok is False and code == "PRIMARY_ALREADY_DELIVERED_SKIPPING_BACKUP"

    # Primary missed (stale session_date) -> trigger cloud backup
    ok2, code2 = should_send_cloud_backup("2026-12-14", {"session_date": "2026-12-11"}, force=False)
    assert ok2 is True and code2 == "PRIMARY_NOT_DETECTED_SENDING_CLOUD_BACKUP"

    # Forced backup send overrides dedup
    ok3, code3 = should_send_cloud_backup("2026-12-14", {"session_date": "2026-12-14"}, force=True)
    assert ok3 is True and code3 == "FORCED_BACKUP_SEND"

    # Cover note stays short plain text (never full HTML)
    sample_payload = {
        "rulebook_version": "3.0",
        "generated_at": {"session_date": "2026-12-14", "dual_display": "Mon, Dec 14, 2026 09:05 AM ET / 10:05 AM AT"},
        "regime": {"display_name": "State 2: Stress / Bear-Trend"},
        "macro": {"vix": 23.2, "vix_term_structure": "CONTANGO", "spy_adx_14": 30.1, "spy_chop_14": 45.7, "spy_gex_sign": "POSITIVE"},
        "summary_counts": {"actionable_passed": 5, "hard_vetoed": 0},
        "actionable_setups": [{"ticker": "JPM", "direction": "SHORT", "total_score": 80.3}],
        "simulated_portfolio_ledger": {"current_equity_usd": 5024.6, "total_profit_pct": 0.49, "win_rate_pct": 60.0, "profit_factor": 2.02},
    }
    subj, body = build_plain_cover_note(sample_payload)
    assert "2026-12-14" in subj and "<html" not in body.lower() and "$5,024.60" in body

    # Missing SMTP secrets -> clean non-failing skip
    pfile = tmp_path / "daily_payload.json"
    fbfile = tmp_path / "model_feedback.json"
    pdf_file = tmp_path / "backup.pdf"
    pfile.write_text(json.dumps(sample_payload), encoding="utf-8")
    fbfile.write_text(json.dumps({"session_date": "2026-12-11"}), encoding="utf-8")
    pdf_file.write_bytes(b"%PDF-1.4 mock")
    monkeypatch.delenv("BACKUP_SMTP_EMAIL", raising=False)
    monkeypatch.delenv("BACKUP_SMTP_APP_PASSWORD", raising=False)
    monkeypatch.delenv("BACKUP_RECIPIENT_EMAIL", raising=False)
    res = send_backup_email(pfile, pdf_file, fbfile)
    assert res["sent"] is False and res["status"] == "SKIPPED_SMTP_SECRETS_NOT_CONFIGURED"


def test_sniper_cockpit_v5_2_scoring_vetoes_and_cash_cap():
    from src.sniper_cockpit import (
        build_cockpit_v5_2_payload,
        classify_positioning,
        compute_cash_cap_sizing,
        compute_sniper_score,
        evaluate_sniper_vetoes,
    )

    # 1. Exact 4-bucket 0-100 S-TIER score
    sc = compute_sniper_score(
        direction="LONG", gap_pct=0.85, outside_pd=True, orb_atr_ratio=0.40,
        day_atr_pct=45.0, daily_atr=5.0, pdc=150.0, sma20=145.0,
        spy_aligned=True, qqq_aligned=True, rvol=1.60, et_minutes=615,
    )
    assert sc["total_score"] == 100 and sc["grade"] == "S-TIER" and sc["passes_min_65"] is True

    # Over-gapped exhaustion penalty (>1.50% gap)
    sc_ext = compute_sniper_score(
        direction="LONG", gap_pct=2.20, outside_pd=True, orb_atr_ratio=0.60,
        day_atr_pct=75.0, daily_atr=5.0, pdc=150.0, sma20=155.0,
        spy_aligned=False, qqq_aligned=False, rvol=0.80, et_minutes=690,
    )
    assert sc_ext["total_score"] < 65 and sc_ext["grade"] == "SKIP"

    # 2. Permanent 24h asset veto (GLD & IBIT)
    v_gld = evaluate_sniper_vetoes(
        "GLD", "Tier 1", "LONG", 0.50, True, "trend_up", 0.40, 40.0, 1.5, True, True, 300.0, 290.0, False
    )
    assert v_gld["vetoed"] and any("VETO_24H_ASSET" in r for r in v_gld["reasons"])
    v_ibit = evaluate_sniper_vetoes(
        "IBIT", "Tier 1", "SHORT", -0.80, True, "stress_bear", 0.40, 40.0, 1.5, True, True, 25.0, 28.0, False
    )
    assert v_ibit["vetoed"] and any("VETO_24H_ASSET" in r for r in v_ibit["reasons"])

    # 3. Asymmetric Short Gate (PDC >= 20-SMA blocks short) & Balanced Chop Gate
    v_short = evaluate_sniper_vetoes(
        "NVDA", "Tier 2", "SHORT", -0.50, True, "stress_bear", 0.40, 40.0, 1.5, True, True, 130.0, 125.0, False
    )
    assert v_short["vetoed"] and any("GATE_6_ASYMMETRIC_SHORT_VETO" in r for r in v_short["reasons"])

    v_bal = evaluate_sniper_vetoes(
        "AMD", "Tier 1", "LONG", 0.05, False, "trend_up", 0.40, 40.0, 1.5, True, True, 200.0, 195.0, False
    )
    assert v_bal["vetoed"] and any("GATE_1_BALANCED_CHOP_VETO" in r for r in v_bal["reasons"])

    # 4. Cash-Cap 95% share sizing + Counter-Regime 0.5R downgrade + Prop Micro routing
    sz_cap = compute_cash_cap_sizing(
        "MSFT", "LONG", entry_price=425.0, stop_price=423.0, daily_atr=10.0,
        regime_key="trend_up", gex_sign="POSITIVE", account_equity=5100.36,
    )
    # Raw 1R = floor(102.01 / 2) = 51 sh, Max 95% Cash = floor(4845.34 / 425) = 11 sh
    assert sz_cap["route_code"] == "CASH_CAP_SHARES"
    assert sz_cap["cash_capped"] is True and sz_cap["actual_shares"] == 11
    assert sz_cap["effective_r_risked"] == pytest.approx(0.22, abs=0.02)

    sz_cnt = compute_cash_cap_sizing(
        "AMD", "LONG", entry_price=100.0, stop_price=98.0, daily_atr=4.0,
        regime_key="stress_bear", gex_sign="NEGATIVE", account_equity=5100.36,
    )
    assert sz_cnt["risk_tier"] == "0.5R" and sz_cnt["counter_regime_downgrade"] is True
    assert sz_cnt["target_risk_usd"] == pytest.approx(51.00, abs=0.02)

    sz_fut = compute_cash_cap_sizing(
        "SPY", "SHORT", entry_price=690.0, stop_price=694.0, daily_atr=10.0,
        regime_key="stress_bear", gex_sign="NEGATIVE", account_equity=5100.36,
    )
    assert sz_fut["route_code"] == "PROP_MICRO_FUT" and sz_fut["actual_shares"] == 1

    # 5. Pre-earnings positioning flags
    assert classify_positioning(12.4, -2.0)["tag"] == "CROWDED"
    assert classify_positioning(2.0, -18.5)["tag"] == "DISCOUNTED"
    assert classify_positioning(3.0, -5.0)["tag"] == "NEUTRAL"

    # 6. Full Cockpit v5.2 payload builder (max 2 focus cards + TradingView Sync box)
    snap = {
        "tickers": {
            "SPY": {"data_status": "OK", "price": 690.0, "prev_close": 695.0, "chg_pct": -0.72, "gap_pct": -0.72, "rth_open": 690.0, "vwap": 693.0, "pdh": 700.0, "pdl": 691.0, "atr_14": 10.0, "sma_20": 710.0, "rvol": 1.5, "options_gex": {"call_wall": 720.0, "put_wall": 670.0}},
            "QQQ": {"data_status": "OK", "price": 625.0, "prev_close": 630.0, "chg_pct": -0.79, "gap_pct": -0.79, "rth_open": 625.0, "vwap": 628.0, "pdh": 635.0, "pdl": 626.0, "atr_14": 12.0, "sma_20": 645.0, "rvol": 1.5, "options_gex": {"call_wall": 660.0, "put_wall": 600.0}},
            "AMD": {"data_status": "OK", "price": 150.0, "prev_close": 151.5, "chg_pct": -0.99, "gap_pct": -0.99, "rth_open": 150.0, "vwap": 151.0, "pdh": 154.0, "pdl": 150.5, "atr_14": 5.0, "sma_20": 160.0, "rvol": 1.6, "runup_20d_pct": -4.0, "dd_52w_high_pct": -22.0},
            "GLD": {"data_status": "OK", "price": 335.0, "chg_pct": -0.5},
            "IBIT": {"data_status": "OK", "price": 25.0, "chg_pct": -1.5},
        }
    }
    cp = build_cockpit_v5_2_payload(
        snapshot=snap,
        regime={"regime_key": "stress_bear"},
        macro={"spy_gex_sign": "NEGATIVE", "event_blackout_active": False},
        generated_at={"session_date": "2026-12-18", "et_hour": 9, "et_minute": 10},
        ledger={"current_equity_usd": 5100.36},
    )
    assert cp["tradingview_sync"]["regime_state"] == "State 2 Stress (Bear)"
    assert cp["tradingview_sync"]["dealer_gex"] == "Negative GEX"
    assert cp["tradingview_sync"]["spy_call_wall"] == 720.0
    assert len(cp["top_sniper_focus"]) <= 2
    assert len(cp["permanent_24h_veto_macro_only"]) == 2


def test_v302_wf_validated_upgrades_and_bug_fixes():
    from src.data_pipeline import extract_ticker_features
    from src.scorer_engine import _compute_ten_factors

    state = load_state(SEED_STATE_PATH)

    # 1. Pre-market off-by-one PDH/PDL/PDC fix (daily_df ends yesterday; must NOT shift to T-2)
    idx_d = pd.date_range("2026-11-20", periods=25, freq="B")  # ends 2026-12-24
    daily = pd.DataFrame({
        "Open": np.linspace(100, 124, 25),
        "High": np.linspace(102, 126, 25),
        "Low": np.linspace(99, 123, 25),
        "Close": np.linspace(101, 125, 25),
        "Volume": np.full(25, 1_000_000.0),
    }, index=idx_d)
    # Yesterday's 15m bars (stale date 2026-12-24) must NOT be treated as 2026-12-28 RTH ORB
    stale_15m = pd.DataFrame(
        {"Open": [124.0, 124.5], "High": [125.0, 126.0], "Low": [123.5, 124.0], "Close": [124.5, 125.0], "Volume": [1e5, 1e5]},
        index=pd.DatetimeIndex(["2026-12-24 09:30:00-05:00", "2026-12-24 09:45:00-05:00"]),
    )
    feat_pm = extract_ticker_features(
        "TEST", daily, intraday_df=stale_15m, session_date="2026-12-28", is_premarket=True
    )
    assert feat_pm["pdh"] == pytest.approx(126.0)
    assert feat_pm["pdl"] == pytest.approx(123.0)
    assert feat_pm["prev_close"] == pytest.approx(125.0)
    assert feat_pm["intraday_bar_count"] == 0

    # 2. Transitional baseline regime uses tighter 80/100 score threshold
    r_base = classify_regime({"vix": 18.0, "vix3m": 19.5, "spy_adx_14": 22.0, "spy_chop_14": 50.0, "spy_vrp_pts": 2.0, "spy_gex_sign": "POSITIVE"}, state)
    assert r_base.regime_key == "baseline" and r_base.min_score_threshold == 80.0

    # 3. ADX climax exhaustion penalty (>42 penalized vs 20-38 sweet spot) & breadth-aware internals
    r_bear = classify_regime({"vix": 21.0, "vix3m": 22.5, "spy_adx_14": 28.0, "spy_chop_14": 44.0, "spy_vrp_pts": -2.0, "spy_gex_sign": "POSITIVE"}, state)
    bull_breadth_macro = {
        "vix": 21.0, "vix_chg_pct": -4.5, "vix3m": 22.5, "vix_ratio": 0.933, "vix9d_inverted": False,
        "spy_adx_14": 28.0, "spy_chop_14": 44.0, "spy_vrp_pts": -2.0, "spy_gex_sign": "POSITIVE",
        "rsp_chg_pct": 1.6, "hyg_chg_pct": 0.25, "dxy_chg_pct": -0.2, "oil_chg_pct": 0.0, "smh_chg_pct": 3.0,
    }
    acct_s = classify_account_structure("SHORT", "SINGLE_LEG_LONG_PUT", 100.0, 92.0, state)
    f_fresh = _compute_ten_factors({"ticker": "X", "price": 100.0, "adx_14": 30.0, "chop_14": 42.0, "kaufman_er_10": 0.5, "rvol": 1.4, "rs_vs_spy_20d_pct": -5.0, "vwap": 101.0, "sma_20": 105.0, "sma_50": 110.0}, "SHORT", "CONTINUATION", bull_breadth_macro, r_bear, 2.0, acct_s)
    f_climax = _compute_ten_factors({"ticker": "X", "price": 100.0, "adx_14": 52.0, "chop_14": 42.0, "kaufman_er_10": 0.5, "rvol": 1.4, "rs_vs_spy_20d_pct": -5.0, "vwap": 101.0, "sma_20": 105.0, "sma_50": 110.0}, "SHORT", "CONTINUATION", bull_breadth_macro, r_bear, 2.0, acct_s)
    assert f_climax["regime_chop"] < f_fresh["regime_chop"] - 25.0
    assert f_fresh["internals"] < 60.0  # Shorts penalized into +1.6% RSP / +0.25% HYG breadth thrust!

    # 4. Selective RS Leader Long in stress_bear clears 75+ AND 24h assets excluded from triggers
    snap_mixed = {
        "generated_at": format_et_at(),
        "data_source": "TEST",
        "macro": bull_breadth_macro,
        "tickers": {
            "MU": {
                "ticker": "MU", "data_status": "OK", "price": 860.0, "chg_pct": 2.1, "gap_pct": 0.85,
                "atr_14": 25.0, "sma_20": 750.0, "sma_50": 700.0, "adx_14": 30.0, "chop_14": 40.0,
                "kaufman_er_10": 0.55, "rvol": 1.6, "vwap": 850.0, "last_15m_close": 860.0,
                "rs_vs_spy_20d_pct": 12.0, "dist_52w_high_pct": -4.0, "intraday_bar_count": 4,
            },
            "IBIT": {
                "ticker": "IBIT", "data_status": "OK", "price": 26.0, "chg_pct": -2.0, "gap_pct": -1.5,
                "atr_14": 1.5, "sma_20": 30.0, "sma_50": 34.0, "adx_14": 30.0, "chop_14": 40.0,
                "rvol": 1.6, "vwap": 26.5, "rs_vs_spy_20d_pct": -10.0, "intraday_bar_count": 4,
            },
        },
    }
    scored = score_market_snapshot(snap_mixed, state)
    assert scored["engine_revision"] == "3.4.1-ssot-execution-brief"
    assert "sector_rotation" in scored
    assert any(s["ticker"] == "MU" and s["direction"] == "LONG" for s in scored["actionable_setups"])
    assert not any(s["ticker"] == "IBIT" for s in scored["actionable_setups"])
    assert any(m["ticker"] == "IBIT" for m in scored["macro_context_24h_assets"])

    # 5. Veto Gate 3B Auction Gap-Alignment + Realistic Grader Gap-Chase Guard
    v_gap = evaluate_veto_gates(
        "JPM", "SHORT", "CONTINUATION", 300.0, 299.4, 287.0, bull_breadth_macro, r_bear, state,
        context={"gap_pct": 0.95, "enforce_gap_alignment": True},
    )
    assert v_gap.vetoed and "VETO_GATE_3B_AUCTION_GAP_MISMATCH" in v_gap.triggered_gates

    s_gap = {"direction": "SHORT", "entry_trigger": 100.0, "stop_loss": 102.0, "target_1": 96.0, "target_2": 94.0, "status": "ACTIVE", "veto_triggered": 0}
    # Open 97.5 already traveled 2.5 / 4.0 = 62.5% toward T1 -> EXPIRED_GAP_CHASE
    g_chase = grade_setup(s_gap, {"open": 97.5, "high": 98.0, "low": 96.5, "close": 97.0})
    assert g_chase["status"] == "EXPIRED_GAP_CHASE" and g_chase["pnl_r"] == 0.0
    # Open 99.0 (25% to T1) fills realistically at 99.0, closes at 99.5 -> loss -0.25R - 0.05R = -0.30R (NOT fake profit!)
    g_open = grade_setup(s_gap, {"open": 99.0, "high": 99.8, "low": 98.8, "close": 99.5})
    assert g_open["pnl_r"] == pytest.approx(-0.30, abs=0.01)

    # 6. Fixed RANGE_EDGE_FADE mean-reversion structure (oversold below SMA20 scores higher for LONG fade)
    r_chop = classify_regime({"vix": 15.0, "vix3m": 17.0, "spy_adx_14": 16.0, "spy_chop_14": 60.0, "spy_vrp_pts": 2.0, "spy_gex_sign": "POSITIVE"}, state)
    acct_l = classify_account_structure("LONG", "SINGLE_LEG_LONG_CALL", 97.0, 103.0, state)
    f_fade = _compute_ten_factors({"ticker": "AAPL", "price": 97.0, "adx_14": 16.0, "chop_14": 60.0, "kaufman_er_10": 0.2, "rvol": 1.3, "rs_vs_spy_20d_pct": 1.0, "vwap": 98.0, "sma_20": 100.0, "sma_50": 95.0}, "LONG", "RANGE_EDGE_FADE", {"vix": 15.0, "vix3m": 17.0, "vix_ratio": 0.88, "spy_gex_sign": "POSITIVE", "rsp_chg_pct": 0.0, "hyg_chg_pct": 0.0, "dxy_chg_pct": 0.0, "oil_chg_pct": 0.0}, r_chop, 2.0, acct_l)
    assert f_fade["structure"] >= 85.0


def test_two_sided_sector_rotation_rule6_and_15_ticker_universe():
    from src.sector_rotation import (
        build_sector_rotation_payload,
        evaluate_blind_spot_rule_6,
    )
    from src.sniper_cockpit import SNIPER_UNIVERSE, evaluate_sniper_vetoes

    # 1. Verify 15-Instrument Sector-Balanced Sniper Universe (XLF/IGV/XLE Tier 2; AVGO/JPM Tier 3)
    assert len(SNIPER_UNIVERSE) == 15
    u_map = {sym: tier for sym, tier, _ in SNIPER_UNIVERSE}
    assert "Tier 2" in u_map["XLF"] and "Tier 2" in u_map["IGV"] and "Tier 2" in u_map["XLE"]
    assert "Tier 3" in u_map["JPM"] and "Tier 3" in u_map["AVGO"]

    # XLE geopolitical oil-shock exception passes Dual-Leader Gate 5 when Oil >= +2.5% & RVOL >= 1.5x
    v_xle_oil = evaluate_sniper_vetoes(
        "XLE", u_map["XLE"], "LONG", gap_pct=0.90, outside_pd=True, regime_key="trend_up",
        orb_atr_ratio=0.35, day_atr_pct=40.0, rvol=1.75, spy_aligned=True, qqq_aligned=False,
        pdc=60.0, sma20=58.0, event_blackout_active=False, oil_chg_pct=3.1,
    )
    assert not v_xle_oil["vetoed"]

    # JPM without catalyst or >=0.50% gap is blocked by Tier 3 Catalyst Gate
    v_jpm_flat = evaluate_sniper_vetoes(
        "JPM", u_map["JPM"], "LONG", gap_pct=0.25, outside_pd=True, regime_key="trend_up",
        orb_atr_ratio=0.35, day_atr_pct=40.0, rvol=1.30, spy_aligned=True, qqq_aligned=True,
        pdc=300.0, sma20=295.0, event_blackout_active=False,
    )
    assert v_jpm_flat["vetoed"] and any("TIER_3_CATALYST_GATE" in r for r in v_jpm_flat["reasons"])

    # 2. Blind-Spot Rule 6A (Long Exhaustion Stall) & Rule 6B (Short Capitulation Squeeze)
    r6a = evaluate_blind_spot_rule_6(
        {"chg_pct": 0.30, "ret_5d_pct": 10.1, "resid_z_5d": 2.1, "gap_pct": 0.05, "price": 470.0, "prev_close": 469.8, "atr_14": 15.0, "rvol": 0.95},
        "LONG", {"vix_chg_pct": -1.0, "spy_vrp_pts": 2.0},
    )
    assert r6a["triggered"] and r6a["code"] == "RULE_6A_LONG_IGNITION_STALL"

    r6b = evaluate_blind_spot_rule_6(
        {"chg_pct": -1.0, "ret_5d_pct": -9.5, "resid_z_5d": -2.2, "gap_pct": 0.40, "price": 100.0, "prev_close": 99.6, "atr_14": 4.0, "rvol": 1.4, "vwap": 99.2},
        "SHORT", {"vix_chg_pct": -8.0, "spy_vrp_pts": -1.0},
    )
    assert r6b["triggered"] and r6b["code"] == "RULE_6B_SHORT_SQUEEZE_TRAP"

    # 3. Two-Sided Sector Engine (75% Leading / 25% Context, direction-agnostic Inflow vs Outflow)
    snap_rot = {
        "macro": {
            "us10y_yield": 4.99, "us10y_chg_pct": 0.60, "oil_chg_pct": 2.8, "dxy_chg_pct": -0.5,
            "vix_chg_pct": -9.5, "vix_ratio": 0.89, "hyg_chg_pct": 0.55, "tlt_chg_pct": -0.40,
            "spy_call_wall": 720.0, "spy_put_wall": 670.0, "spy_gex_sign": "POSITIVE",
        },
        "tickers": {
            "SPY": {"data_status": "OK", "price": 726.0, "atr_14": 12.0},
            "MSFT": {"data_status": "OK", "price": 451.0, "gap_pct": 1.3, "chg_pct": 2.8},
            "PANW": {"data_status": "OK", "price": 486.0, "gap_pct": 3.2, "chg_pct": 4.4},
            "PLTR": {"data_status": "OK", "price": 203.0, "gap_pct": 0.9, "chg_pct": 4.5},
        },
        "sector_etfs": {
            "SMH": {"data_status": "OK", "price": 470.0, "prev_close": 468.0, "chg_pct": 0.43, "gap_pct": 0.05, "ret_5d_pct": 10.1, "atr_14": 16.0, "rvol": 0.95, "adx_14": 34.0, "resid_z_1d": 0.1, "resid_z_5d": 2.1, "dollar_vol_m": 4000.0, "dv_ema10_m": 4500.0, "resid_corr_21d": {"IGV": -0.27, "XLE": -0.38}},
            "IGV": {"data_status": "OK", "price": 104.2, "prev_close": 101.2, "chg_pct": 2.94, "gap_pct": 1.15, "ret_5d_pct": 5.2, "atr_14": 3.1, "rvol": 1.72, "adx_14": 28.0, "resid_z_1d": 1.3, "resid_z_5d": 1.1, "dollar_vol_m": 1500.0, "dv_ema10_m": 900.0, "resid_corr_21d": {"SMH": -0.27}},
            "XLE": {"data_status": "OK", "price": 60.1, "prev_close": 58.7, "chg_pct": 2.32, "gap_pct": 1.10, "ret_5d_pct": 3.1, "atr_14": 1.8, "rvol": 1.65, "adx_14": 26.0, "resid_z_1d": 1.2, "resid_z_5d": 0.8, "dollar_vol_m": 2600.0, "dv_ema10_m": 1800.0, "resid_corr_21d": {"SMH": -0.38}},
            "XLV": {"data_status": "OK", "price": 175.0, "prev_close": 178.0, "chg_pct": -1.68, "gap_pct": -0.95, "ret_5d_pct": -2.4, "atr_14": 2.8, "rvol": 1.45, "adx_14": 25.0, "resid_z_1d": -1.1, "resid_z_5d": -0.9, "dollar_vol_m": 1400.0, "dv_ema10_m": 1000.0, "resid_corr_21d": {"SMH": -0.79}},
        },
    }
    rot = build_sector_rotation_payload(snap_rot, {"regime_key": "trend_up"})
    assert rot["leading_weight_pct"] == 75 and rot["context_weight_pct"] == 25
    assert rot["prior_5d_ignition_leader"] == "SMH" and rot["ignition_leader_stalling"] is True
    assert rot["top_inflow_long"]["sector_etf"] in {"IGV", "XLE"}
    assert rot["top_inflow_long"]["score"] >= 75
    assert rot["top_outflow_short"] is not None
    assert rot["winning_sector_today"]["status"] == "ACTIONABLE_SECTOR_FOCUS"
    assert rot["winning_sector_today"]["direction"] == "LONG"
    assert len(rot["winning_sector_today"]["orb_invalidation_checklist"]) == 5

    # State 3 Range-Chop forces STAND_ASIDE
    rot_chop = build_sector_rotation_payload(snap_rot, {"regime_key": "ranging_chop"})
    assert rot_chop["winning_sector_today"]["direction"] == "STAND_ASIDE"


def test_ssot_fixes_no_truncation_dedup_and_gamma_map():
    from src.sniper_cockpit import build_cockpit_v5_2_payload

    state = load_state(SEED_STATE_PATH)
    # 1. Verify >10 vetoed setups are NEVER truncated and veto_gate_tally matches 100%
    tickers_12 = {}
    for sym in ("SPY", "QQQ", "NVDA", "AMD", "MU", "MSFT", "AAPL", "META", "AMZN", "GOOG", "RKLB", "ASTS"):
        tickers_12[sym] = {
            "ticker": sym, "data_status": "OK", "price": 100.0, "prev_close": 101.0,
            "pdh": 102.0, "pdl": 99.0, "chg_pct": -0.99, "gap_pct": -0.99,
            "atr_14": 2.5, "sma_20": 102.0, "sma_50": 104.0, "rs_vs_spy_20d_pct": -1.0,
            "rvol": 1.3, "vwap": 100.5, "last_15m_close": 100.0,
            "adx_14": 15.0, "chop_14": 62.0, "kaufman_er_10": 0.25,
            "intraday_bar_count": 1, "options_gex": {"call_wall": 105.0, "put_wall": 95.0, "net_gex_billions": 0.4, "gex_sign": "POSITIVE"},
        }
    snap = {
        "generated_at": {"session_date": "2026-12-22", "et_hour": 8, "et_minute": 48, "et_iso": "2026-12-22T08:48:00-05:00", "at_iso": "2026-12-22T09:48:00-04:00", "dual_display": "08:48 AM ET / 09:48 AM AT"},
        "data_source": "TEST",
        "macro": {
            "vix": 22.0, "vix_chg_pct": -6.0, "vix3m": 21.0, "vix_ratio": 1.05,
            "spy_adx_14": 16.0, "spy_chop_14": 61.0, "spy_vrp_pts": 5.0, "spy_gex_sign": "POSITIVE",
            "spy_call_wall": 105.0, "spy_put_wall": 95.0, "smh_chg_pct": 2.0,
            "dxy_chg_pct": 0.1, "oil_chg_pct": 0.5, "hyg_chg_pct": 0.2, "rsp_chg_pct": 0.3,
            "event_blackout_active": True, "minutes_to_tier1_event": 10,
        },
        "sector_etfs": {},
        "tickers": tickers_12,
    }
    scored = score_market_snapshot(snap, state, runtime_context={"minutes_to_tier1_event": 10})
    assert scored["summary_counts"]["hard_vetoed"] == 12
    assert len(scored["vetoed_setups"]) == 12
    assert "VETO_GATE_1_EVENT_BLACKOUT" in scored["veto_gate_tally"]
    assert len(scored["veto_gate_tally"]["VETO_GATE_1_EVENT_BLACKOUT"]) == 12

    # 2. Verify Cockpit v5.2 index_gamma_map has Ref VWAP & deduped_exception_watchlist merges SPY/MES & QQQ/MNQ
    for extra in ("XLF", "IGV", "XLE", "AVGO", "JPM"):
        tickers_12[extra] = dict(tickers_12["MSFT"], ticker=extra)
    cp = build_cockpit_v5_2_payload(snap, scored["regime"], snap["macro"], snap["generated_at"])
    gm = cp["tradingview_sync"]["index_gamma_map"]
    assert gm["spy"]["ref_vwap"] == pytest.approx(100.5)
    assert gm["spy"]["call_wall"] == pytest.approx(105.0)
    assert gm["qqq"]["ref_vwap"] == pytest.approx(100.5)
    dedup = cp["deduped_exception_watchlist"]
    assert len(cp["ranked_watchlist"]) == 15
    assert dedup["unique_instrument_count"] == 13
    names = [r["display_instrument"] for r in dedup["all_unique_rows"]]
    assert "SPY (MES)" in names and "QQQ (MNQ)" in names
    assert "MES" not in names and "MNQ" not in names







