"""Render Paper 3 Camera-Ready PDFs: manuscript_en.pdf and executive_summary_ko.pdf via Chrome/Edge Headless.

Embeds all 300-DPI PNG figures as base64 data URIs, enforces zero-raw-LaTeX,
suppresses browser default print headers/footers (--no-pdf-header-footer),
cleans up temporary HTML files, and audits decompressed PDF streams for zero PII/header leakage.
"""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
import zlib
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent

FORBIDDEN_PDF_SUBSTRINGS = (
    "file:///",
    Path.home().name,
    "C:/Users",
    "C:\\Users",
    "/Users/",
    "paper_print.html",
    "summary_ko_print.html",
    "paper.md",
    "summary_ko.md",
)


def find_chrome() -> str:
    for cand in (
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError("Chrome/Edge headless browser not found.")


def embed_img(rel_path: str) -> str:
    img_path = (PAPER_DIR / rel_path).resolve()
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def inline_fmt(text: str) -> str:
    t = text.replace(r"\$", "$").replace(r"\*", "*")
    t = html.escape(t)
    code_spans: list[str] = []

    def _code_sub(m: re.Match[str]) -> str:
        code_spans.append(f"<code>{m.group(1)}</code>")
        return f"\uE000CODE{len(code_spans)-1}\uE001"

    t = re.sub(r"`([^`]+)`", _code_sub, t)
    t = t.replace("&amp;nbsp;", "&nbsp;")
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    t = re.sub(r"(https?://[^\s<)]+)", r'<a href="\1">\1</a>', t)
    for i, span in enumerate(code_spans):
        t = t.replace(f"\uE000CODE{i}\uE001", span)
    return t


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        line = raw_line.rstrip()
        if not line.strip():
            i += 1
            continue
        if line.strip() == "---":
            out.append("<hr/>")
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m_img:
            alt, path = m_img.group(1), m_img.group(2)
            uri = embed_img(path)
            cap = ""
            if i + 2 < n and lines[i + 1].strip() == "" and lines[i + 2].strip().startswith("*"):
                cap = lines[i + 2].strip().strip("*")
                i += 2
            out.append(
                f'<figure class="fig"><img src="{uri}" alt="{html.escape(alt)}"/>'
                + (f"<figcaption>{inline_fmt(cap)}</figcaption>" if cap else "")
                + "</figure>"
            )
            i += 1
            continue

        m_h = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m_h:
            lvl = len(m_h.group(1))
            cls = ' class="paper-title"' if lvl == 1 else ""
            out.append(f"<h{lvl}{cls}>{inline_fmt(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        if line.strip().startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            hdr = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_lines[2:]]
            cap = ""
            if (i + 1 < n and lines[i].strip() == "" and lines[i + 1].strip().startswith("*Table")) or (
                i + 1 < n and lines[i].strip() == "" and lines[i + 1].strip().startswith("*표")
            ):
                cap = lines[i + 1].strip().strip("*")
                i += 2
            th_html = "".join(f"<th>{inline_fmt(c)}</th>" for c in hdr)
            body_html = "".join(
                "<tr>" + "".join(f"<td>{inline_fmt(c)}</td>" for c in r) + "</tr>" for r in rows
            )
            out.append(
                '<div class="tbl-wrap"><table><thead><tr>'
                + th_html
                + "</tr></thead><tbody>"
                + body_html
                + "</tbody></table>"
                + (f'<div class="tbl-cap">{inline_fmt(cap)}</div>' if cap else "")
                + "</div>"
            )
            continue

        if re.match(r"^(\s*[-*]|\s*\d+\.)\s+", line):
            is_ol = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while i < n and re.match(r"^(\s*[-*]|\s*\d+\.)\s+", lines[i]):
                cur_raw = lines[i].rstrip()
                item_txt = re.sub(r"^(\s*[-*]|\s*\d+\.)\s+", "", cur_raw)
                items.append(f"<li>{inline_fmt(item_txt)}</li>")
                i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue

        raw_para = [raw_line]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].startswith(("#", "|", "![", "---", "- ", "* "))
            and not re.match(r"^\d+\.\s+", lines[i])
        ):
            raw_para.append(lines[i])
            i += 1

        is_meta = any(raw_para[0].startswith(prefix) for prefix in ("**Authors:**", "**저자:**"))
        parts: list[str] = []
        for idx, pl in enumerate(raw_para):
            has_br = pl.endswith("  ")
            parts.append(inline_fmt(pl.rstrip()))
            if idx < len(raw_para) - 1:
                parts.append("<br/>" if (has_br or is_meta) else " ")
        cls_attr = ' class="meta-block"' if is_meta else ""
        out.append(f"<p{cls_attr}>{''.join(parts)}</p>")

    return "\n".join(out)


CSS = """
@page {
  size: A4;
  margin: 15mm 14mm 17mm 14mm;
  @bottom-center {
    content: counter(page);
    font-family: "Segoe UI", "Malgun Gothic", Arial, sans-serif;
    font-size: 8.5pt;
    color: #555555;
  }
}
body {
  font-family: "Segoe UI", "Malgun Gothic", "Noto Sans KR", Arial, sans-serif;
  font-size: 9.4pt;
  line-height: 1.46;
  color: #1A1D24;
  margin: 0;
}
html[lang="ko"] body, html[lang="ko"] h1, html[lang="ko"] h2, html[lang="ko"] h3, html[lang="ko"] th, html[lang="ko"] td {
  word-break: keep-all;
}
h1.paper-title {
  font-size: 16pt;
  line-height: 1.24;
  color: #0D253F;
  margin: 0 0 8px 0;
  border-bottom: 2px solid #0072B2;
  padding-bottom: 6px;
}
h2 {
  font-size: 11.8pt;
  color: #0D253F;
  margin: 13px 0 6px 0;
  border-bottom: 1px solid #D8E0EA;
  padding-bottom: 2px;
  break-after: avoid;
}
h3 { font-size: 10.2pt; color: #1E3A5F; margin: 9px 0 4px 0; break-after: avoid; }
p { margin: 5px 0 7px 0; text-align: justify; }
p.meta-block {
  text-align: left;
  font-size: 8.8pt;
  line-height: 1.52;
  color: #243040;
  background: #F7FAFC;
  border-left: 3px solid #0072B2;
  padding: 6px 10px;
  margin: 6px 0 10px 0;
}
ul, ol { margin: 4px 0 8px 18px; padding: 0; }
li { margin-bottom: 4px; }
code {
  font-family: Consolas, "Cascadia Mono", monospace;
  font-size: 8.3pt;
  background: #F2F5F9;
  padding: 1px 3px;
  border-radius: 3px;
  color: #0F2942;
}
hr { border: none; border-top: 1px solid #DCE3EC; margin: 9px 0; }
.tbl-wrap { margin: 8px 0 10px 0; break-inside: avoid; }
table { width: 100%; border-collapse: collapse; font-size: 7.7pt; }
th { background: #EEF3F8; color: #0D253F; font-weight: 700; text-align: left; padding: 4.5px 5px; border-top: 1.5px solid #0D253F; border-bottom: 1px solid #8AA0B8; }
td { padding: 3.5px 5px; border-bottom: 0.6px solid #D9E1EA; vertical-align: top; }
tr:nth-child(even) td { background: #FAFCFE; }
.tbl-cap { font-size: 8.0pt; color: #4A5568; margin-top: 4px; font-style: italic; }
figure.fig { margin: 9px 0 11px 0; text-align: center; break-inside: avoid; }
figure.fig img { max-width: 100%; height: auto; border: 0.6px solid #DDE4EE; border-radius: 3px; }
figure.fig figcaption { font-size: 8.0pt; color: #4A5568; margin-top: 4px; text-align: left; font-style: italic; }
a { color: #005B96; text-decoration: none; word-break: break-all; }
"""


def audit_pdf_no_leak(pdf_path: Path) -> None:
    raw = pdf_path.read_bytes()
    blobs: list[bytes] = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        try:
            blobs.append(zlib.decompress(m.group(1)))
        except Exception:
            pass
    combined = b"\n".join(blobs).decode("latin-1", errors="ignore")
    for u in re.findall(rb"\xfe\xff([^\x29]{2,200})", raw):
        try:
            combined += "\n" + u.decode("utf-16-be", errors="ignore")
        except Exception:
            pass
    lower = combined.lower()
    found = [s for s in FORBIDDEN_PDF_SUBSTRINGS if s.lower() in lower]
    if found:
        raise RuntimeError(f"[PDF AUDIT FAIL] {pdf_path.name} leaked forbidden strings: {found}")


def render_one(md_name: str, html_name: str, pdf_name: str, lang: str, doc_title: str) -> None:
    md_path = PAPER_DIR / md_name
    html_path = PAPER_DIR / html_name
    pdf_path = PAPER_DIR / pdf_name
    raw_md = md_path.read_text(encoding="utf-8")

    assert r"\frac{" not in raw_md and r"\times" not in raw_md and r"\beta" not in raw_md, (
        f"Raw LaTeX command found in {md_name}!"
    )

    body = md_to_html_body(raw_md)
    full_html = (
        f'<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8"/>'
        f"<title>{html.escape(doc_title)}</title><style>{CSS}</style></head><body>{body}</body></html>"
    )
    html_path.write_text(full_html, encoding="utf-8")

    chrome = find_chrome()
    try:
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=90,
        )
    finally:
        html_path.unlink(missing_ok=True)

    audit_pdf_no_leak(pdf_path)
    print(f"[PASS] Rendered & audited {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")


def main() -> int:
    render_one(
        "paper.md",
        "paper_print.html",
        "manuscript_en.pdf",
        "en",
        "Scaling Laws of Ultra-Fast Alignment, NF4 Snap-Back Erasure, and the Overthinking Paradox in 7B-56.8B Local Open-Weight Security Patching",
    )
    render_one(
        "summary_ko.md",
        "summary_ko_print.html",
        "executive_summary_ko.pdf",
        "ko",
        "Paper 3 Korean Executive Summary: 7B-56.8B Local Open-Weight Security Patching",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
