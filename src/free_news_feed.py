"""
Free Live Financial News & Macro Catalyst Feed (src/free_news_feed.py).

Pulls zero-cost financial headlines + clickable URLs from public RSS feeds and
Yahoo Finance ticker news so Free-Tier Gemini synthesis stays grounded in real
headlines without requiring paid search APIs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import requests

from src.drive_sync import format_et_at

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore

FREE_RSS_FEEDS: List[Dict[str, str]] = [
    {
        "category": "US_MACRO",
        "source": "CNBC Markets",
        "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
    },
    {
        "category": "US_EQUITIES",
        "source": "CNBC Investing",
        "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069",
    },
    {
        "category": "US_MACRO",
        "source": "Yahoo Finance",
        "url": "https://finance.yahoo.com/news/rssindex",
    },
    {
        "category": "INTL_MACRO_INFO_ONLY",
        "source": "Economic Times Markets",
        "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    },
]

DEFAULT_TICKERS = ["SPY", "QQQ", "NVDA", "SMH", "XLE", "IBIT", "GLD"]


def _fetch_rss(feed: Dict[str, str], limit: int = 4, timeout: int = 6) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    try:
        r = requests.get(feed["url"], headers={"User-Agent": "RegimeQuantScanner/3.0"}, timeout=timeout)
        if r.status_code != 200 or not r.content:
            return out
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title and link:
                out.append(
                    {
                        "category": feed["category"],
                        "source": feed["source"],
                        "title": title[:220],
                        "url": link,
                        "published": pub,
                    }
                )
    except Exception:
        return out
    return out


def _fetch_yf_news(tickers: List[str], per_ticker: int = 2) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if yf is None:
        return out
    for sym in tickers:
        try:
            for entry in (yf.Ticker(sym).news or [])[:per_ticker]:
                content = entry.get("content", entry) if isinstance(entry, dict) else {}
                title = (content.get("title") or "").strip()
                canon = content.get("canonicalUrl") or {}
                click = content.get("clickThroughUrl") or {}
                url = (
                    (canon.get("url") if isinstance(canon, dict) else "")
                    or (click.get("url") if isinstance(click, dict) else "")
                    or content.get("link")
                    or ""
                ).strip()
                prov = content.get("provider") or {}
                src = (prov.get("displayName") if isinstance(prov, dict) else "") or f"Yahoo Finance ({sym})"
                if title and url:
                    out.append(
                        {
                            "category": f"TICKER_{sym}",
                            "source": str(src),
                            "title": title[:220],
                            "url": url,
                            "published": str(content.get("pubDate") or ""),
                        }
                    )
        except Exception:
            continue
    return out


def fetch_free_headlines(tickers: Optional[List[str]] = None, max_total: int = 16) -> Dict[str, Any]:
    ts = format_et_at()
    items: List[Dict[str, str]] = []
    for feed in FREE_RSS_FEEDS:
        items.extend(_fetch_rss(feed, limit=4))
    items.extend(_fetch_yf_news((tickers or DEFAULT_TICKERS)[:7], per_ticker=2))

    deduped: List[Dict[str, str]] = []
    seen = set()
    for it in items:
        k1, k2 = it["title"].lower(), it["url"]
        if k1 not in seen and k2 not in seen:
            seen.add(k1)
            seen.add(k2)
            deduped.append(it)
        if len(deduped) >= max_total:
            break
    return {"fetched_at": ts, "headline_count": len(deduped), "headlines": deduped}
