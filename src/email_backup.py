"""
Zero-PII Deduplicated Cloud Backup Email Sender (src/email_backup.py).

Acts as a failsafe cloud backup when the primary local report runner cannot fire
(e.g., local machine powered off or offline). Reads all credentials and addresses
strictly from environment secrets (never committed to the repository):
  - BACKUP_SMTP_EMAIL        (sender address)
  - BACKUP_SMTP_APP_PASSWORD (16-char SMTP app password)
  - BACKUP_RECIPIENT_EMAIL   (recipient address; defaults to BACKUP_SMTP_EMAIL)
  - BACKUP_SMTP_HOST         (optional, default smtp.gmail.com)
  - BACKUP_SMTP_PORT         (optional, default 465)

Deduplication rule:
  Inspects live_state/model_feedback.json -> session_date. If it already matches
  today's daily_payload.json session_date, the primary local report already ran
  and delivered — exits cleanly without sending a duplicate email unless --force.
"""

from __future__ import annotations

import argparse
import json
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def should_send_cloud_backup(
    payload_session_date: str,
    feedback_data: Optional[Dict[str, Any]],
    force: bool = False,
) -> Tuple[bool, str]:
    """Return (should_send, reason_code)."""
    if force:
        return True, "FORCED_BACKUP_SEND"
    fb_date = str((feedback_data or {}).get("session_date", "")).strip()
    if payload_session_date and fb_date == payload_session_date:
        return False, "PRIMARY_ALREADY_DELIVERED_SKIPPING_BACKUP"
    return True, "PRIMARY_NOT_DETECTED_SENDING_CLOUD_BACKUP"


def build_plain_cover_note(payload: Dict[str, Any], drive_folder_id: str = "") -> Tuple[str, str]:
    """Build (subject, short plain-text body) strictly without full HTML body text."""
    gen = payload.get("generated_at", {})
    session_date = gen.get("session_date", "YYYY-MM-DD")
    dual_ts = gen.get("dual_display", session_date)
    reg = payload.get("regime", {})
    reg_name = reg.get("display_name", "Regime Update")
    macro = payload.get("macro", {})
    counts = payload.get("summary_counts", {})
    ledger = payload.get("simulated_portfolio_ledger", {})

    top = payload.get("actionable_setups", [])[:3]
    top_str = ", ".join(f"{s['ticker']} {s['direction']} ({s['total_score']:.1f})" for s in top) or "None (Stand Aside)"

    subject = f"Preflight Market Report - {session_date} (Cloud Backup PDF)"
    lines = [
        "Preflight Market Research — Automated Cloud Backup Report",
        f"Date: {dual_ts}",
        f"Active Regime: {reg_name} (Rulebook v{payload.get('rulebook_version', '3.0')})",
        "",
        "Key Snapshot:",
        f"- Volatility & Trend: VIX {macro.get('vix')} ({macro.get('vix_term_structure')}), SPY ADX {macro.get('spy_adx_14')}, CHOP {macro.get('spy_chop_14')}, Net GEX {macro.get('spy_gex_sign')}.",
        f"- Scanner Output: {counts.get('actionable_passed', 0)} actionable / {counts.get('hard_vetoed', 0)} vetoed | Top: {top_str}.",
    ]
    if ledger:
        lines.append(
            f"- Simulated $5,000 Ledger: Equity ${ledger.get('current_equity_usd', 5000.0):,.2f} "
            f"({ledger.get('total_profit_pct', 0.0):+.2f}%), Win Rate {ledger.get('win_rate_pct', 0.0):.1f}%, "
            f"PF {ledger.get('profit_factor', 0.0):.2f}."
        )
    lines.extend([
        "",
        "This cloud backup was triggered because the primary local runner had not updated today's session marker yet.",
        "The full formatted Broadsheet report is attached as a PDF.",
    ])
    if drive_folder_id:
        lines.append(f"Private Drive Archive: https://drive.google.com/drive/folders/{drive_folder_id}")

    return subject, "\n".join(lines) + "\n"


def send_backup_email(
    payload_path: Path,
    pdf_path: Path,
    feedback_path: Optional[Path] = None,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    payload = json.loads(payload_path.read_text(encoding="utf-8-sig"))
    session_date = str(payload.get("generated_at", {}).get("session_date", ""))

    feedback_data: Optional[Dict[str, Any]] = None
    if feedback_path and feedback_path.exists():
        try:
            feedback_data = json.loads(feedback_path.read_text(encoding="utf-8-sig"))
        except Exception:
            feedback_data = None

    should_send, reason = should_send_cloud_backup(session_date, feedback_data, force=force)
    if not should_send:
        return {"sent": False, "status": reason, "session_date": session_date}

    smtp_user = os.environ.get("BACKUP_SMTP_EMAIL", "").strip()
    smtp_pass = os.environ.get("BACKUP_SMTP_APP_PASSWORD", "").strip()
    recipient = os.environ.get("BACKUP_RECIPIENT_EMAIL", "").strip() or smtp_user
    smtp_host = os.environ.get("BACKUP_SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    smtp_port = int(os.environ.get("BACKUP_SMTP_PORT", "465").strip() or "465")
    folder_id = os.environ.get("GDRIVE_FOLDER_ID", "").strip()

    if not smtp_user or not smtp_pass or not recipient:
        return {
            "sent": False,
            "status": "SKIPPED_SMTP_SECRETS_NOT_CONFIGURED",
            "session_date": session_date,
        }

    if not pdf_path.exists():
        raise FileNotFoundError(f"Backup PDF not found: {pdf_path}")

    subject, body = build_plain_cover_note(payload, drive_folder_id=folder_id)
    if dry_run:
        return {"sent": False, "status": "DRY_RUN_READY", "subject": subject, "reason": reason}

    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)
    msg.add_attachment(
        pdf_path.read_bytes(),
        maintype="application",
        subtype="pdf",
        filename=f"Preflight-Market-Report-{session_date or 'latest'}.pdf",
    )

    with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=30) as server:
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)

    return {"sent": True, "status": reason, "session_date": session_date, "subject": subject}


def main() -> int:
    ap = argparse.ArgumentParser(description="Send deduplicated cloud backup PDF email via SMTP.")
    ap.add_argument("--payload", required=True, help="Path to daily_payload.json")
    ap.add_argument("--pdf", required=True, help="Path to Broadsheet PDF")
    ap.add_argument("--feedback", default="", help="Optional path to model_feedback.json for dedup")
    ap.add_argument("--force", action="store_true", help="Bypass deduplication check")
    ap.add_argument("--dry-run", action="store_true", help="Build message without sending")
    args = ap.parse_args()

    res = send_backup_email(
        payload_path=Path(args.payload),
        pdf_path=Path(args.pdf),
        feedback_path=Path(args.feedback) if args.feedback else None,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
