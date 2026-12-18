"""
Cross-platform Headless Chromium HTML-to-PDF Builder (src/pdf_builder.py).

Supports Linux (GitHub Actions ubuntu-latest with google-chrome / chromium)
and Windows, with optional 2-pass exact PDF page-number indexing via pypdf.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore

SECTION_PATTERNS: Dict[str, str] = {
    "{{PG_TLDR}}": r"TL;DR",
    "{{PG_01}}": r"01\s*·",
    "{{PG_02}}": r"02\s*·",
    "{{PG_03}}": r"03\s*·",
    "{{PG_04}}": r"04\s*·",
    "{{PG_05}}": r"05\s*·",
    "{{PG_06}}": r"06\s*·",
    "{{PG_07}}": r"07\s*·",
}


def find_browser() -> str:
    candidates: List[str] = [
        "google-chrome",
        "google-chrome-stable",
        "chromium-browser",
        "chromium",
    ]
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    win_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in win_candidates:
        if p.exists():
            return str(p)

    raise FileNotFoundError("No headless Chromium/Chrome/Edge browser found.")


def _render_once(browser: str, html_file: Path, pdf_file: Path) -> None:
    with tempfile.TemporaryDirectory() as profile_dir:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={pdf_file}",
            html_file.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not pdf_file.exists() or pdf_file.stat().st_size == 0:
            raise RuntimeError(
                f"Headless PDF render failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[:300]}"
            )


def _detect_pages(pdf_file: Path) -> Tuple[Dict[str, str], int]:
    if PdfReader is None:
        return {}, 0
    reader = PdfReader(str(pdf_file))
    total = len(reader.pages)
    pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    resolved: Dict[str, str] = {"{{TOTAL_PAGES}}": str(total)}
    for tok, pat in SECTION_PATTERNS.items():
        rx = re.compile(pat, re.IGNORECASE)
        page_num: Optional[int] = None
        for idx, txt in pages:
            if idx == 1 and tok != "{{PG_TLDR}}" and "ON THIS EDITION" in txt.upper():
                if len(list(rx.finditer(txt))) >= 2:
                    page_num = 1
                    break
                continue
            if rx.search(txt):
                page_num = idx
                break
        resolved[tok] = f"p. {page_num}" if page_num else "p. 1"
    return resolved, total


def build_pdf(html_path: Path, pdf_path: Path) -> Tuple[Path, int, Dict[str, str]]:
    src = html_path.resolve()
    dst = pdf_path.resolve()
    if not src.exists():
        raise FileNotFoundError(f"HTML source not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    browser = find_browser()
    raw = src.read_text(encoding="utf-8")
    has_placeholders = any(t in raw for t in list(SECTION_PATTERNS.keys()) + ["{{TOTAL_PAGES}}"])

    if not has_placeholders or PdfReader is None:
        _render_once(browser, src, dst)
        total = len(PdfReader(str(dst)).pages) if PdfReader else 0
        return dst, total, {}

    pass1 = raw
    for t in SECTION_PATTERNS:
        pass1 = pass1.replace(t, "p. 9")
    pass1 = pass1.replace("{{TOTAL_PAGES}}", "9")

    with tempfile.TemporaryDirectory() as td:
        tmp_html = Path(td) / "pass1.html"
        tmp_pdf = Path(td) / "pass1.pdf"
        tmp_html.write_text(pass1, encoding="utf-8")
        _render_once(browser, tmp_html, tmp_pdf)
        resolved, _ = _detect_pages(tmp_pdf)

        final_html = raw
        for k, v in resolved.items():
            final_html = final_html.replace(k, v)
        final_src = Path(td) / "final.html"
        final_src.write_text(final_html, encoding="utf-8")
        _render_once(browser, final_src, dst)
        resolved2, total2 = _detect_pages(dst)
        if resolved2 != resolved:
            final_html = raw
            for k, v in resolved2.items():
                final_html = final_html.replace(k, v)
            final_src.write_text(final_html, encoding="utf-8")
            _render_once(browser, final_src, dst)
            resolved = resolved2
        src.write_text(final_html, encoding="utf-8")
        return dst, total2, resolved


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Broadsheet HTML to PDF via headless Chromium.")
    ap.add_argument("--html", required=True, help="Input HTML path")
    ap.add_argument("--pdf", required=True, help="Output PDF path")
    args = ap.parse_args()
    out, pages, page_map = build_pdf(Path(args.html), Path(args.pdf))
    print(f"PDF generated: {out} ({out.stat().st_size} bytes, {pages} pages)")
    if page_map:
        print(f"Page Index: {page_map}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
