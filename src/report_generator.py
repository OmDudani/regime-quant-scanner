"""
Cloud-Native Pre-Market Broadsheet Report Generator (src/report_generator.py).

Pairs deterministic daily_payload.json + zero-cost RSS/Yahoo headlines with
Free-Tier Gemini synthesis (google-genai Interactions API, optional when
GEMINI_API_KEY secret is set; falls back cleanly to deterministic synthesis).
Outputs a self-contained Warm Newsprint Broadsheet HTML artifact directly into
live_state/ for upload to private Google Drive. Zero PII or account details.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.drive_sync import DEFAULT_LIVE_DIR, FACTOR_KEYS
from src.free_news_feed import fetch_free_headlines

try:
    from google import genai
except ImportError:  # pragma: no cover
    genai = None  # type: ignore

DEFAULT_MODEL_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]

SYSTEM_INSTRUCTION = """You are a quantitative market strategist synthesizing a verified Rulebook v3.0 pre-market payload.
STRICT RULES:
1. NEVER alter or invent any number, score, weight, price, trigger, stop, target, or option metric.
2. Output all timing windows in BOTH Eastern Time (ET) and Atlantic Time (AT = ET + 1h).
3. Use ONLY generic structure tags: SINGLE_LEG_ELIGIBLE (SINGLE_LEG_ONLY) vs SPREAD_MARGIN_ONLY (MARGIN_FX_HURDLE).
4. Structure major catalysts strictly as: (1) What Happened, (2) Why It Happened, (3) What It Signals.
5. Include a two-way "How the Market Gears Connect" table (Global -> US Equities and US -> Global Ripple).
6. International macro gauges (^NSEI, ^BSESN, ^NSEBANK, ^INDIAVIX, INR=X) are INFORMATIONAL ONLY — ZERO trade setups.

Return ONLY raw valid JSON (no markdown fences):
{
  "headline": "...",
  "subheadline": "...",
  "catalysts": [
    {"title": "...", "timing_dual": "...", "what_happened": "...", "why_it_happened": "...", "what_it_signals": "..."}
  ],
  "market_gears_two_way": [
    {"channel": "...", "into_us_equities": "...", "us_ripple_global": "..."}
  ],
  "desk_verdict": "..."
}
"""


def _parse_json(raw: str) -> Dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        s = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    if not s.startswith("{"):
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    return json.loads(s)


def _fallback_narrative(scored: Dict[str, Any], headlines: List[Dict[str, str]]) -> Dict[str, Any]:
    reg = scored["regime"]
    m = scored["macro"]
    return {
        "synthesis_mode": "DETERMINISTIC_ENGINE",
        "headline": f"{reg['display_name']} Active — VIX {m.get('vix')} ({m.get('vix_term_structure')})",
        "subheadline": f"Rulebook v{scored['rulebook_version']} publish bar {reg['min_score_threshold']:.0f}/100 | {scored['summary_counts']['actionable_passed']} actionable, {scored['summary_counts']['hard_vetoed']} vetoed.",
        "catalysts": [
            {
                "title": "Volatility Term Structure & Regime State",
                "timing_dual": "9:30 AM – 10:00 AM ET / 10:30 AM – 11:00 AM AT",
                "what_happened": f"VIX at {m.get('vix')} vs VIX3M at {m.get('vix3m')} ({m.get('vix_term_structure')}), SPY ADX(14)={m.get('spy_adx_14')}, CHOP(14)={m.get('spy_chop_14')}.",
                "why_it_happened": "Dealer gamma positioning and implied-vs-realized volatility spreads govern intraday range expansion.",
                "what_it_signals": "Enforce all 4 Hard Pre-Trade Veto Gates and require RVOL > 1.2 + 15m close confirmation post-10:00 AM ET / 11:00 AM AT.",
            }
        ],
        "market_gears_two_way": [
            {
                "channel": "Volatility & Options GEX",
                "into_us_equities": f"Dealer {m.get('spy_gex_sign')} gamma with VIX at {m.get('vix')} drives intraday range expansion or pinning.",
                "us_ripple_global": "US volatility shifts reprice global risk-parity and international equity beta.",
            },
            {
                "channel": "Rates, FX & Commodities",
                "into_us_equities": f"DXY ({m.get('dxy_chg_pct')}%) and Oil ({m.get('oil_chg_pct')}%) steer real-yield pressure and sector rotation.",
                "us_ripple_global": "US rates and USD moves ripple into international FX curves and margin/FX return hurdles.",
            },
        ],
        "desk_verdict": (
            "STAND ASIDE (CASH): Zero setups cleared both threshold and all 4 Hard Veto Gates."
            if scored.get("stand_aside_cash_call")
            else f"Selective execution under {reg['display_name']}: follow verified triggers and SINGLE_LEG_ONLY vs MARGIN_FX_HURDLE tags."
        ),
        "citations": [{"title": f"[{h['source']}] {h['title']}", "url": h["url"]} for h in headlines[:10]],
    }


def synthesize_narrative(scored: Dict[str, Any], headlines: List[Dict[str, str]]) -> Dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return _fallback_narrative(scored, headlines)

    chain_env = os.environ.get("GEMINI_MODEL_CHAIN", "").strip()
    models = [x.strip() for x in chain_env.split(",") if x.strip()] if chain_env else list(DEFAULT_MODEL_CHAIN)

    compact = {
        "rulebook_version": scored["rulebook_version"],
        "generated_at": scored["generated_at"],
        "regime": scored["regime"],
        "macro": scored["macro"],
        "sector_rotation_summary": {
            "winning_sector_today": (scored.get("sector_rotation") or {}).get("winning_sector_today"),
            "top_inflow_long": (scored.get("sector_rotation") or {}).get("top_inflow_long"),
            "top_outflow_short": (scored.get("sector_rotation") or {}).get("top_outflow_short"),
        },
        "informational_macro_gauges": scored.get("informational_macro_gauges", {}),
        "actionable_setups": scored.get("actionable_setups", [])[:5],
        "vetoed_setups": scored.get("vetoed_setups", [])[:5],
    }
    prompt = (
        f"Timestamp: {scored['generated_at']['dual_display']}\n"
        f"Verified Quant Payload:\n{json.dumps(compact, indent=2)}\n\n"
        f"Live Headlines:\n{json.dumps(headlines[:12], indent=2)}"
    )

    for m in models:
        try:
            client = genai.Client(api_key=api_key, http_options={"timeout": 35000})
            res = client.interactions.create(
                model=m,
                system_instruction=SYSTEM_INSTRUCTION,
                input=prompt,
                store=False,
            )
            parsed = _parse_json(res.output_text or "")
            parsed["synthesis_mode"] = f"GEMINI LIVE ({m} · Free Tier + {len(headlines)} RSS/Yahoo Headlines)"
            parsed["citations"] = [{"title": f"[{h['source']}] {h['title']}", "url": h["url"]} for h in headlines[:10]]
            return parsed
        except Exception:
            time.sleep(1.0)
            continue

    return _fallback_narrative(scored, headlines)


def _e(x: Any) -> str:
    return html.escape(str(x if x is not None else "N/A"))


def render_broadsheet_html(scored: Dict[str, Any], nar: Dict[str, Any]) -> str:
    ts = scored["generated_at"]
    reg = scored["regime"]
    macro = scored["macro"]
    info = scored.get("informational_macro_gauges", {}).get("gauges", {})
    sec_rot = scored.get("sector_rotation") or {}
    win_sec = sec_rot.get("winning_sector_today") or {}
    in_sec = sec_rot.get("top_inflow_long") or {}
    out_sec = sec_rot.get("top_outflow_short") or {}
    sec_html = ""
    if win_sec:
        sec_html = (
            f"<h2>Two-Sided Daily Sector-Selection Engine (75% Leading / 25% Context)</h2>"
            f"<section class='card'>"
            f"<p><strong>Winning Directional Sector Call:</strong> <span class='mono navy'>{_e(win_sec.get('sector_etf') or 'STAND ASIDE')} "
            f"({_e(win_sec.get('direction'))} · {_e(win_sec.get('score'))}/100 · Risk {_e(win_sec.get('risk_tier'))})</span> — {_e(win_sec.get('rationale'))}</p>"
            f"<p class='mono muted'>#1 Inflow LONG: {_e(in_sec.get('sector_etf'))} ({_e(in_sec.get('score'))}/100, RVOL {_e(in_sec.get('rvol'))}x) | "
            f"#1 Outflow SHORT: {_e(out_sec.get('sector_etf'))} ({_e(out_sec.get('score'))}/100, RVOL {_e(out_sec.get('rvol'))}x)</p>"
            f"</section>"
        )

    cat_html = "".join(
        f"<article class='card'><h3>{_e(c.get('title'))} <span class='mono muted'>({_e(c.get('timing_dual'))})</span></h3>"
        f"<p><strong>1. What Happened:</strong> {_e(c.get('what_happened'))}</p>"
        f"<p><strong>2. Why It Happened:</strong> {_e(c.get('why_it_happened'))}</p>"
        f"<p><strong>3. What It Signals:</strong> {_e(c.get('what_it_signals'))}</p></article>"
        for c in nar.get("catalysts", [])
    )
    gears_html = "".join(
        f"<tr><td><strong>{_e(g.get('channel'))}</strong></td><td>{_e(g.get('into_us_equities'))}</td><td>{_e(g.get('us_ripple_global'))}</td></tr>"
        for g in nar.get("market_gears_two_way", [])
    )
    setups_html = "".join(
        f"<tr><td class='mono'><strong>{_e(s['ticker'])}</strong> {_e(s['direction'])}</td>"
        f"<td class='mono'>{s['total_score']:.1f}</td>"
        f"<td class='mono'>${s['entry_trigger']:.2f} / ${s['stop_loss']:.2f} / ${s['target_1']:.2f} ({s['rr_ratio']}R)</td>"
        f"<td class='mono'>{_e(s['account_structure']['account_tag'])}</td></tr>"
        for s in scored.get("actionable_setups", [])
    ) or "<tr><td colspan='4'>STAND ASIDE (CASH) — Zero setups passed threshold + 4 Veto Gates.</td></tr>"

    veto_html = "".join(
        f"<tr><td class='mono'><strong>{_e(v['ticker'])}</strong> {_e(v['direction'])}</td>"
        f"<td class='mono'>{v['total_score']:.1f}</td>"
        f"<td class='mono crimson'>{_e(', '.join(v['veto']['triggered_gates']))}</td></tr>"
        for v in scored.get("vetoed_setups", [])
    ) or "<tr><td colspan='3'>No hard veto blocks triggered.</td></tr>"

    info_html = "".join(
        f"<div class='kpi'><div class='muted'>{_e(sym)}</div><div class='mono'><strong>{_e(vals.get('price'))}</strong> ({_e(vals.get('chg_pct'))}%)</div></div>"
        for sym, vals in info.items()
    )
    cit_html = "".join(
        f"<li><a href='{_e(c['url'])}' target='_blank' rel='noopener'>{_e(c['title'])}</a></li>"
        for c in nar.get("citations", [])
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Regime Quant Scanner — {_e(ts['session_date'])}</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600&family=Newsreader:wght@500;700&display=swap" rel="stylesheet">
<style>
  body{{background:#F6F3EB;color:#181614;font-family:'Inter',sans-serif;margin:0;padding:24px;line-height:1.55}}
  .page{{max-width:1120px;margin:0 auto}} h1,h2,h3{{font-family:'Newsreader',Georgia,serif}}
  .mono{{font-family:'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums}}
  .muted{{color:#5C564E;font-size:12px}} .crimson{{color:#B33A2B}} .forest{{color:#1F6B54}} .navy{{color:#234B72}}
  .card{{background:#FFF;border:1px solid #DED7C8;border-radius:6px;padding:16px 18px;margin-bottom:14px}}
  .mast{{border-top:4px solid #181614;border-bottom:2px solid #181614;padding:14px 0;margin-bottom:18px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:14px}}
  .kpi{{background:#FFF;border:1px solid #DED7C8;border-radius:6px;padding:10px 12px}}
  table{{width:100%;border-collapse:collapse;font-size:13.5px}} th{{text-align:left;border-bottom:2px solid #181614;padding:8px;font-size:11px;text-transform:uppercase;color:#5C564E}}
  td{{border-bottom:1px solid #DED7C8;padding:8px}}
</style></head><body><div class="page">
  <header class="mast">
    <div class="mono muted">{_e(ts['dual_display'])} · Rulebook v{_e(scored['rulebook_version'])} · {_e(scored['data_source'])}</div>
    <h1>{_e(nar.get('headline'))}</h1>
    <p>{_e(nar.get('subheadline'))}</p>
  </header>
  <section class="card"><strong>Regime:</strong> <span class="navy">{_e(reg['display_name'])}</span> (Min Bar: {reg['min_score_threshold']:.0f}/100) · <strong>Verdict:</strong> {_e(nar.get('desk_verdict'))}</section>
  <section class="grid mono">
    <div class="kpi"><div class="muted">VIX / VIX3M</div><strong>{_e(macro.get('vix'))} / {_e(macro.get('vix3m'))}</strong></div>
    <div class="kpi"><div class="muted">GEX / VRP</div><strong>{_e(macro.get('spy_gex_sign'))} / {_e(macro.get('spy_vrp_pts'))}</strong></div>
    <div class="kpi"><div class="muted">SPY ADX / CHOP</div><strong>{_e(macro.get('spy_adx_14'))} / {_e(macro.get('spy_chop_14'))}</strong></div>
    <div class="kpi"><div class="muted">SMH / RSP</div><strong>{_e(macro.get('smh_chg_pct'))}% / {_e(macro.get('rsp_chg_pct'))}%</strong></div>
  </section>
  <h2>Major Catalysts (What Happened · Why · Signals)</h2>{cat_html}
  {sec_html}
  <h2>How the Market Gears Connect (Two-Way)</h2><section class="card"><table><thead><tr><th>Channel</th><th>Into US Equities</th><th>US Ripple Globally</th></tr></thead><tbody>{gears_html}</tbody></table></section>
  <h2>Actionable Setups</h2><section class="card"><table><thead><tr><th>Ticker</th><th>Score</th><th>Trigger / Stop / T1</th><th>Account Tag</th></tr></thead><tbody>{setups_html}</tbody></table></section>
  <h2>Hard Pre-Trade Veto Blocks</h2><section class="card"><table><thead><tr><th>Ticker</th><th>Score</th><th>Triggered Gates</th></tr></thead><tbody>{veto_html}</tbody></table></section>
  <h2>International Macro Gauges (Informational Only — Zero Trade Setups)</h2><section class="grid">{info_html}</section>
  <section class="card"><h3>Sources</h3><ol>{cit_html}</ol></section>
  <footer class="muted mono">Engine: {_e(nar.get('synthesis_mode'))} · Zero fabricated option premiums or Greeks.</footer>
</div></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-Market Broadsheet Renderer")
    parser.add_argument("--payload", type=Path, default=DEFAULT_LIVE_DIR / "daily_payload.json")
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    args = parser.parse_args()

    scored = json.loads(args.payload.read_text(encoding="utf-8"))
    news = fetch_free_headlines()
    nar = synthesize_narrative(scored, news.get("headlines", []))
    doc = render_broadsheet_html(scored, nar)

    session_date = scored["generated_at"]["session_date"]
    out_dated = args.live_dir / f"preflight-tracker-{session_date}.html"
    out_latest = args.live_dir / "latest_broadsheet.html"
    out_dated.write_text(doc, encoding="utf-8")
    out_latest.write_text(doc, encoding="utf-8")
    print(f"Generated {out_dated} & {out_latest} | Mode: {nar.get('synthesis_mode')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
