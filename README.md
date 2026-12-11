# Regime Quant Scanner (Rulebook v3.0)

Cloud-native, anonymized quantitative regime scanner and self-learning walk-forward calibration engine designed for **Public GitHub Actions** execution paired with **Private Google Drive** runtime state storage.

## Privacy & Security Architecture

- **Zero Secrets / Zero PII / Zero Journals in Git:** All runtime state (`strategy_state.json`, `trade_journal.db`, `calibration_log.md`, `intraday_alert.json`, `daily_payload.json`) is stored exclusively inside a private Google Drive folder accessed at runtime via GitHub Secrets.
- **No State Commits:** Workflows never `git commit` or `git push` runtime state back to GitHub. `src/drive_sync.py` pulls state into the gitignored `live_state/` directory at job start and uploads updated artifacts back to Google Drive at job end.
- **Standardized Tags & Timezones:** Outputs use standard market timezones (`ET` and `AT = ET + 1h`) and generic execution structure tags (`SINGLE_LEG_ELIGIBLE` / `SINGLE_LEG_ONLY` vs. `SPREAD_MARGIN_ONLY` / `MARGIN_FX_HURDLE`).

## Repository Layout

```text
regime-quant-scanner/
├── .github/workflows/
│   ├── premarket_report.yml      # 8:00 AM ET Mon-Fri: Stage 1+2 Broadsheet HTML -> Drive
│   ├── intraday_scanner.yml      # Every 30m during US RTH (09:30-16:00 ET, Mon-Fri)
│   └── eod_calibration.yml       # Daily post-close at 4:45 PM ET (Mon-Fri)
├── src/
│   ├── drive_sync.py             # Google Drive API v3 pull/push + market-hours guards
│   ├── data_pipeline.py          # 15m intraday + daily OHLCV, VIX/VIX3M, ADX, Chop, ER, VRP, GEX
│   ├── free_news_feed.py         # Free public RSS + Yahoo Finance headlines (zero paid search)
│   ├── scorer_engine.py          # Rulebook v3.0 10-factor 3-state scorer + 4 Hard Veto Gates
│   ├── report_generator.py       # Free-Tier Gemini Warm Newsprint Broadsheet HTML renderer
│   ├── post_mortem_grader.py     # Grades triggered & vetoed setups vs. actual close
│   └── walk_forward_optimizer.py # Rolling 60->15 OOS WFE>=0.60 optimizer + conviction decay
├── seed/
│   └── default_strategy_state.json
├── tests/
│   └── test_security_and_math.py
├── .gitignore
└── requirements.txt
```

## Setup Guide (GitHub Secrets + Private Google Drive)

1. **Create a Private Google Drive Folder & Service Account:**
   - In Google Cloud Console, enable the **Google Drive API** and create a Service Account with a JSON key.
   - Create a private folder in Google Drive, copy its **Folder ID** from the URL (`https://drive.google.com/drive/folders/<FOLDER_ID>`), and share that folder with the Service Account's client email (`Editor` access).
2. **Add GitHub Repository Secrets:**
   - Go to **Repository → Settings → Secrets and variables → Actions → New repository secret** and create:
     - `GDRIVE_SERVICE_ACCOUNT_JSON`: Full contents of the Service Account JSON key (raw JSON or base64-encoded).
     - `GDRIVE_FOLDER_ID`: The private Google Drive folder ID.
     - `GEMINI_API_KEY`: Free-Tier Google AI Studio API key (used by `premarket_report.yml` for Stage 2 synthesis; optional — falls back cleanly to deterministic synthesis if omitted).
3. **Verify Your First GitHub Actions Run:**
   - Open your repository's **Actions** tab on GitHub.
   - Select **Intraday Regime Scanner** → click **Run workflow** → check `force_run: true` (if testing outside 09:30–16:00 ET) → click **Run workflow**.
   - Click the running workflow job to watch logs confirm:
     1. Bootstrapping `strategy_state.json` from `seed/default_strategy_state.json` (on first run).
     2. Live OHLCV + indicator scoring.
     3. Uploading `intraday_alert.json` to your private Google Drive folder.
   - Repeat on **EOD Post-Mortem & Walk-Forward Calibration** (`force_run: true`) to verify `strategy_state.json`, `trade_journal.db`, `calibration_log.md`, and `daily_payload.json` appear in your private Google Drive folder.

## Local Verification & Dry-Run

```bash
# Run security & math verification suite
pytest -v tests/test_security_and_math.py

# Local dry-run without Google Drive credentials
python -m src.data_pipeline --state seed/default_strategy_state.json --out live_state/market_snapshot.json --no-gex
python -m src.scorer_engine --mode both --state seed/default_strategy_state.json --snapshot live_state/market_snapshot.json --live-dir live_state
```
