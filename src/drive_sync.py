"""
Private Google Drive State Synchronization & Local State Utilities (src/drive_sync.py).

All live runtime state (strategy_state.json, trade_journal.db, calibration_log.md,
intraday_alert.json, daily_payload.json) resides exclusively in a private Google Drive
folder authenticated via GitHub Secrets:
  - GDRIVE_SERVICE_ACCOUNT_JSON  (raw JSON or base64-encoded service account JSON)
  - GDRIVE_FOLDER_ID             (target private Drive folder ID)

Zero credentials, personal data, or live journals are ever stored in this repository.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_STATE_PATH = REPO_ROOT / "seed" / "default_strategy_state.json"
DEFAULT_LIVE_DIR = REPO_ROOT / "live_state"

ET_TZ = ZoneInfo("America/New_York")

FACTOR_KEYS = [
    "vol_gex_vrp",
    "macro",
    "cross_asset",
    "structure",
    "regime_chop",
    "internals",
    "sentiment",
    "rs_alpha",
    "order_flow",
    "exec_rr",
]

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]


# ---------------------------------------------------------------------------
# Timezone (ET & AT = ET + 1h) and Market Hours Guards
# ---------------------------------------------------------------------------

def format_et_at(dt: Optional[datetime] = None) -> Dict[str, Any]:
    """Format timestamps in Eastern Time (ET) and Atlantic Time (AT = ET + 1h)."""
    if dt is None:
        dt_et = datetime.now(ET_TZ)
    elif dt.tzinfo is None:
        dt_et = dt.replace(tzinfo=ET_TZ)
    else:
        dt_et = dt.astimezone(ET_TZ)

    et_offset = dt_et.utcoffset() or timedelta(hours=-5)
    at_tz = timezone(et_offset + timedelta(hours=1))
    dt_at = dt_et.astimezone(at_tz)

    return {
        "session_date": dt_et.strftime("%Y-%m-%d"),
        "et_iso": dt_et.isoformat(),
        "at_iso": dt_at.isoformat(),
        "et_display": dt_et.strftime("%a, %b %d, %Y %I:%M %p ET"),
        "at_display": dt_at.strftime("%I:%M %p AT"),
        "dual_display": f"{dt_et.strftime('%a, %b %d, %Y %I:%M %p ET')} / {dt_at.strftime('%I:%M %p AT')}",
        "weekday": dt_et.weekday(),  # 0=Mon .. 6=Sun
        "et_hour": dt_et.hour,
        "et_minute": dt_et.minute,
    }


def is_us_rth_window(dt: Optional[datetime] = None) -> bool:
    """True during US Regular Trading Hours: Mon-Fri 09:30-16:00 America/New_York."""
    ts = format_et_at(dt)
    if ts["weekday"] >= 5:
        return False
    mins = ts["et_hour"] * 60 + ts["et_minute"]
    return (9 * 60 + 30) <= mins <= (16 * 60)


def is_eod_calibration_window(dt: Optional[datetime] = None) -> bool:
    """True during daily EOD calibration window: Mon-Fri 16:30-17:15 America/New_York."""
    ts = format_et_at(dt)
    if ts["weekday"] >= 5:
        return False
    mins = ts["et_hour"] * 60 + ts["et_minute"]
    return (16 * 60 + 30) <= mins <= (17 * 60 + 15)


def is_post_10am_et(dt: Optional[datetime] = None) -> bool:
    """True at or after 10:00 AM ET / 11:00 AM AT."""
    ts = format_et_at(dt)
    return (ts["et_hour"] * 60 + ts["et_minute"]) >= (10 * 60)


# ---------------------------------------------------------------------------
# Strategy State & SQLite Journal Helpers
# ---------------------------------------------------------------------------

def validate_weights_vector(
    weights: Dict[str, float],
    max_single: float = 0.25,
    min_active: float = 0.0,
) -> Tuple[bool, str]:
    missing = [k for k in FACTOR_KEYS if k not in weights]
    if missing:
        return False, f"Missing factor keys: {missing}"
    extra = [k for k in weights if k not in FACTOR_KEYS]
    if extra:
        return False, f"Unexpected factor keys: {extra}"
    total = sum(float(weights[k]) for k in FACTOR_KEYS)
    if abs(total - 1.0) > 1e-4:
        return False, f"Weights sum to {total:.6f}, expected 1.000000"
    for k in FACTOR_KEYS:
        val = float(weights[k])
        if val > max_single + 1e-6:
            return False, f"Factor {k}={val:.4f} exceeds max cap {max_single:.4f}"
        if val < min_active - 1e-6:
            return False, f"Factor {k}={val:.4f} below min floor {min_active:.4f}"
    return True, "OK"


def load_state(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: Dict[str, Any], path: Path) -> None:
    guard = state.get("learning_guardrails", {})
    max_w = float(guard.get("max_single_factor_weight", 0.25))
    bear_sent_cap = float(guard.get("stress_bear_sentiment_cap", 0.05))
    for regime_name, vec in state.get("weights", {}).items():
        ok, msg = validate_weights_vector(vec, max_single=max_w)
        if not ok:
            raise ValueError(f"Invalid weight vector for '{regime_name}': {msg}")
        if regime_name == "stress_bear" and float(vec["sentiment"]) > bear_sent_cap + 1e-6:
            raise ValueError(
                f"stress_bear sentiment weight {vec['sentiment']} exceeds hard cap {bear_sent_cap}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def get_watchlists(state: Dict[str, Any]) -> Dict[str, List[str]]:
    wl = state.get("watchlists", {})
    core = list(dict.fromkeys(wl.get("core", [])))
    secondary = list(dict.fromkeys(wl.get("secondary", [])))
    standby = list(dict.fromkeys(wl.get("standby_pool", [])))
    info_only = list(dict.fromkeys(wl.get("informational_macro_only", [])))
    active_tradeable = list(dict.fromkeys(core + secondary))
    return {
        "core": core,
        "secondary": secondary,
        "standby_pool": standby,
        "active_tradeable": active_tradeable,
        "informational_macro_only": info_only,
    }


def get_db_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_journal_db(db_path: Path) -> None:
    """Initialize anonymized SQLite trade journal schema (stored only in live_state / Drive)."""
    conn = get_db_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS setups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                setup_uid TEXT UNIQUE NOT NULL,
                session_date TEXT NOT NULL,
                created_at_et TEXT NOT NULL,
                created_at_at TEXT NOT NULL,
                ticker TEXT NOT NULL,
                direction TEXT NOT NULL,
                setup_style TEXT NOT NULL,
                account_tag TEXT NOT NULL,
                status TEXT NOT NULL,
                regime TEXT NOT NULL,
                total_score REAL NOT NULL,
                factor_scores_json TEXT NOT NULL,
                entry_trigger REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target_1 REAL NOT NULL,
                target_2 REAL,
                rr_ratio REAL NOT NULL,
                veto_triggered INTEGER NOT NULL DEFAULT 0,
                veto_reasons_json TEXT,
                exit_price REAL,
                pnl_r REAL,
                slippage_r REAL DEFAULT 0.0,
                max_favorable_r REAL,
                max_adverse_r REAL,
                graded_at_et TEXT,
                post_mortem_notes TEXT
            );

            CREATE TABLE IF NOT EXISTS calibration_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at_et TEXT NOT NULL,
                previous_version TEXT NOT NULL,
                new_version TEXT NOT NULL,
                regime_calibrated TEXT NOT NULL,
                train_sessions INTEGER NOT NULL,
                test_sessions INTEGER NOT NULL,
                sample_trades INTEGER NOT NULL,
                is_expectancy_r REAL NOT NULL,
                oos_expectancy_r REAL NOT NULL,
                wfe_ratio REAL NOT NULL,
                profit_factor REAL NOT NULL,
                max_drawdown_r REAL NOT NULL,
                approved INTEGER NOT NULL,
                reason TEXT NOT NULL,
                old_weights_json TEXT NOT NULL,
                new_weights_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_setups_date ON setups(session_date);
            CREATE INDEX IF NOT EXISTS idx_setups_status ON setups(status);
            CREATE INDEX IF NOT EXISTS idx_setups_regime ON setups(regime);
            """
        )
        conn.commit()
    finally:
        conn.close()


def ensure_local_bootstrap(live_dir: Path = DEFAULT_LIVE_DIR) -> None:
    """Ensure live_dir has strategy_state.json and initialized trade_journal.db."""
    live_dir.mkdir(parents=True, exist_ok=True)
    state_file = live_dir / "strategy_state.json"
    if not state_file.exists():
        shutil.copy2(SEED_STATE_PATH, state_file)
    db_file = live_dir / "trade_journal.db"
    init_journal_db(db_file)


# ---------------------------------------------------------------------------
# Google Drive API v3 Sync (Authenticated Strictly via Env Secrets)
# ---------------------------------------------------------------------------

def _load_service_account_info(raw_value: str) -> Dict[str, Any]:
    val = raw_value.strip()
    if val.startswith("{"):
        return json.loads(val)
    maybe_path = Path(val)
    if maybe_path.exists() and maybe_path.is_file():
        return json.loads(maybe_path.read_text(encoding="utf-8"))
    decoded = base64.b64decode(val).decode("utf-8")
    return json.loads(decoded)


def _build_drive_service():
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    raw_sa = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "").strip()
    if not raw_sa:
        raise RuntimeError("Missing required secret environment variable: GDRIVE_SERVICE_ACCOUNT_JSON")
    info = _load_service_account_info(raw_sa)
    creds = service_account.Credentials.from_service_account_info(info, scopes=DRIVE_SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _find_drive_file_id(service: Any, folder_id: str, filename: str) -> Optional[str]:
    safe_name = filename.replace("'", "\\'")
    query = f"name = '{safe_name}' and '{folder_id}' in parents and trashed = false"
    resp = (
        service.files()
        .list(
            q=query,
            spaces="drive",
            fields="files(id, name, modifiedTime)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def pull_from_drive(
    target_dir: Path = DEFAULT_LIVE_DIR,
    filenames: Optional[List[str]] = None,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Download runtime state files from private Google Drive folder into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    wanted = filenames or ["strategy_state.json", "trade_journal.db", "calibration_log.md"]
    downloaded: List[str] = []
    bootstrapped: List[str] = []

    if not local_only:
        from googleapiclient.http import MediaIoBaseDownload

        folder_id = os.environ.get("GDRIVE_FOLDER_ID", "").strip()
        if not folder_id:
            raise RuntimeError("Missing required secret environment variable: GDRIVE_FOLDER_ID")
        service = _build_drive_service()

        for fname in wanted:
            fid = _find_drive_file_id(service, folder_id, fname)
            if not fid:
                continue
            request = service.files().get_media(fileId=fid, supportsAllDrives=True)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            dest = target_dir / fname
            dest.write_bytes(buf.getvalue())
            downloaded.append(fname)

    # Bootstrap missing baseline files cleanly on first run
    if not (target_dir / "strategy_state.json").exists():
        shutil.copy2(SEED_STATE_PATH, target_dir / "strategy_state.json")
        bootstrapped.append("strategy_state.json")
    if not (target_dir / "trade_journal.db").exists():
        init_journal_db(target_dir / "trade_journal.db")
        bootstrapped.append("trade_journal.db")
    else:
        init_journal_db(target_dir / "trade_journal.db")

    return {"downloaded": downloaded, "bootstrapped": bootstrapped, "target_dir": str(target_dir)}


def push_to_drive(
    source_dir: Path = DEFAULT_LIVE_DIR,
    filenames: Optional[List[str]] = None,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Upload updated state/report artifacts from source_dir back to private Google Drive folder."""
    files = filenames or ["strategy_state.json", "trade_journal.db", "calibration_log.md"]
    uploaded: List[str] = []
    skipped: List[str] = []

    if local_only:
        return {"uploaded": [], "skipped": files, "mode": "local_only"}

    from googleapiclient.http import MediaFileUpload

    folder_id = os.environ.get("GDRIVE_FOLDER_ID", "").strip()
    if not folder_id:
        raise RuntimeError("Missing required secret environment variable: GDRIVE_FOLDER_ID")
    service = _build_drive_service()

    mime_map = {
        ".json": "application/json",
        ".md": "text/markdown",
        ".db": "application/x-sqlite3",
        ".sqlite": "application/x-sqlite3",
        ".html": "text/html",
    }

    for fname in files:
        src = source_dir / fname
        if not src.exists():
            skipped.append(fname)
            continue
        mime = mime_map.get(src.suffix.lower(), "application/octet-stream")
        media = MediaFileUpload(str(src), mimetype=mime, resumable=False)
        existing_id = _find_drive_file_id(service, folder_id, fname)
        if existing_id:
            service.files().update(
                fileId=existing_id,
                media_body=media,
                supportsAllDrives=True,
            ).execute()
        else:
            metadata = {"name": fname, "parents": [folder_id]}
            service.files().create(
                body=metadata,
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            ).execute()
        uploaded.append(fname)

    return {"uploaded": uploaded, "skipped": skipped, "mode": "drive_api"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Private Google Drive State Sync")
    sub = parser.add_subparsers(dest="action", required=True)

    p_pull = sub.add_parser("pull", help="Download state from private Google Drive folder")
    p_pull.add_argument("--target", type=Path, default=DEFAULT_LIVE_DIR)
    p_pull.add_argument("--files", nargs="*", default=None)
    p_pull.add_argument("--local-only", action="store_true")

    p_push = sub.add_parser("push", help="Upload updated artifacts to private Google Drive folder")
    p_push.add_argument("--source", type=Path, default=DEFAULT_LIVE_DIR)
    p_push.add_argument("--files", nargs="+", required=True)
    p_push.add_argument("--local-only", action="store_true")

    p_guard = sub.add_parser("check-window", help="Verify America/New_York market/EOD schedule guard")
    p_guard.add_argument("--window", choices=["rth", "eod"], required=True)
    p_guard.add_argument("--force", action="store_true")

    args = parser.parse_args()

    if args.action == "check-window":
        ts = format_et_at()
        ok = True if args.force else (is_us_rth_window() if args.window == "rth" else is_eod_calibration_window())
        print(json.dumps({"window": args.window, "in_window": ok, "forced": args.force, "timestamp": ts["dual_display"]}))
        return 0 if ok else 78  # Exit 78 = clean off-hours skip signal

    if args.action == "pull":
        res = pull_from_drive(target_dir=args.target, filenames=args.files, local_only=args.local_only)
        print(json.dumps(res, indent=2))
        return 0

    if args.action == "push":
        res = push_to_drive(source_dir=args.source, filenames=args.files, local_only=args.local_only)
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
