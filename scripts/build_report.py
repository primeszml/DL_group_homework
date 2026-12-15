"""Build publication-grade PDF and editable DOCX from `docs/CheckWithUs_技术报告.md`.

Uses zero external pip packages (pure Python Markdown->HTML renderer tailored to our report
+ local Google Chrome headless for print-ready PDF + LibreOffice headless for editable DOCX).
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = REPO_ROOT / "docs" / "CheckWithUs_技术报告.md"
OUT_DIR = REPO_ROOT / "deliverables"
OUT_MD = OUT_DIR / "CheckWithUs_技术报告.md"
OUT_PDF = OUT_DIR / "CheckWithUs_技术报告.pdf"
OUT_DOCX = OUT_DIR / "CheckWithUs_技术报告.docx"
OUT_HTML = OUT_DIR / "CheckWithUs_技术报告.html"


def _inline_md(text: str) -> str:
    # Escape HTML first, then restore safe markdown inline syntax
    s = html.escape(text)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Bold
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    # Italic (avoid matching inside URLs)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"<em>\1</em>", s)
    # Links [label](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    # Simple inline LaTeX math prettifier for our handful of formulas
    s = s.replace("$2^{18} = 262{,}144$", '<span style="white-space:nowrap;">2<sup>18</sup> = 262,144</span>')
    s = s.replace("$10^{-6}$", '<span style="white-space:nowrap;">10<sup>-6</sup></span>')
    s = s.replace("$T = 1.4072$", '<span style="white-space:nowrap;"><em>T</em> = 1.4072</span>')
    s = s.replace("$1 / \\sqrt{|F(x)|}$", '<span style="white-space:nowrap;">1 / √|<em>F</em>(<em>x</em>)|</span>')
    s = s.replace("`256×28² ~ 512×28²`", "<code>256×28² ~ 512×28²</code>")
    return s


def _embed_img_tag(alt: str, rel_path: str, base_dir: Path, for_docx: bool = False) -> str:
    img_path = (base_dir / rel_path).resolve()
    if not img_path.exists():
        return f'<p style="color:#DC2626;">[Missing image: {html.escape(rel_path)}]</p>'
    if for_docx:
        src = f"file://{img_path}"
    else:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/jpeg" if img_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        src = f"data:{mime};base64,{b64}"
    return (
        f'<figure class="fig">'
        f'<img src="{src}" alt="{html.escape(alt)}"/>'
        f'<figcaption>{html.escape(alt)}</figcaption>'
        f"</figure>"
    )


def md_to_html_body(md_text: str, base_dir: Path, for_docx: bool = False) -> str:
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Skip Markdown HTML comments (e.g. member-section edit markers)
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr/>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_html = html.escape("\n".join(code_lines))
            out.append(f'<pre class="code-block"><code class="lang-{html.escape(lang)}">{code_html}</code></pre>')
            continue

        # Standalone image ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            out.append(_embed_img_tag(m_img.group(1), m_img.group(2), base_dir, for_docx=for_docx))
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            txt = _inline_md(m_h.group(2).strip())
            cls = ' class="doc-title"' if lvl == 1 else ""
            out.append(f"<h{lvl}{cls}>{txt}</h{lvl}>")
            i += 1
            continue

        # Blockquote (collect consecutive > lines)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(_inline_md(lines[i].strip()[1:].strip()))
                i += 1
            out.append('<div class="meta-box">' + "<br/>".join(q_lines) + "</div>")
            continue

        # Pipe table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            hdr_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for ac in align_cells:
                if ac.startswith(":") and ac.endswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            body_rows = []
            while i < n and lines[i].strip().startswith("|"):
                body_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            nowrap_headers = {"成员编号", "姓名", "学号", "贡献占比", "样本数", "样本编号", "数据划分", "输入模态"}
            nowrap_cols = {idx for idx, hc in enumerate(hdr_cells) if hc in nowrap_headers}
            tbl = ['<div class="tbl-wrap"><table><thead><tr>']
            for idx, hc in enumerate(hdr_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                nw = "white-space:nowrap;" if idx in nowrap_cols else ""
                tbl.append(f'<th style="text-align:{al};{nw}">{_inline_md(hc)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in body_rows:
                tbl.append("<tr>")
                for idx, cell in enumerate(r):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    nw = "white-space:nowrap;" if idx in nowrap_cols else ""
                    tbl.append(f'<td style="text-align:{al};{nw}">{_inline_md(cell)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(f"<li>{_inline_md(item_txt)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list (preserve starting number if list continues after a figure)
        m_ol = re.match(r"^(\d+)\.\s+", stripped)
        if m_ol:
            start_num = int(m_ol.group(1))
            items = []
            while i < n and (re.match(r"^\s*\d+\.\s+", lines[i]) or re.match(r"^\s{2,}-\s+", lines[i])):
                if re.match(r"^\s*\d+\.\s+", lines[i]):
                    item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                    items.append(f"<li>{_inline_md(item_txt)}</li>")
                else:
                    sub_txt = re.sub(r"^\s*-\s+", "", lines[i]).strip()
                    if items:
                        items[-1] = items[-1][:-5] + f'<div class="sub-li">• {_inline_md(sub_txt)}</div></li>'
                i += 1
            ol_open = f'<ol start="{start_num}">' if start_num != 1 else "<ol>"
            out.append(ol_open + "".join(items) + "</ol>")
            continue

        # Paragraph
        para_lines = [stripped]
        i += 1
        while i < n and lines[i].strip() and not re.match(r"^(#{1,4}\s|>|\||```|---|!\[|\d+\.\s|[-*]\s)", lines[i].strip()):
            para_lines.append(lines[i].strip())
            i += 1
        joined = " ".join(para_lines)
        if re.match(r"^\*\*（[一二三四五六七八九十]+）[^*]+\*\*$", joined):
            out.append(f'<p class="sub-head">{_inline_md(joined)}</p>')
        else:
            out.append(f"<p>{_inline_md(joined)}</p>")

    return "\n".join(out)


def wrap_html(body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Check With Us 诈骗信息识别技术报告</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 18mm 18mm 18mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Noto Sans CJK SC', 'Noto Sans CJK HK', 'AR PL UMing CN', sans-serif;
    font-size: 10.2pt;
    line-height: 1.65;
    color: #1F2937;
    max-width: 820px;
    margin: 0 auto;
  }}
  h1.doc-title {{
    font-size: 19pt;
    color: #1E3A8A;
    text-align: center;
    border-bottom: 2.5px solid #1E3A8A;
    padding-bottom: 10px;
    margin: 0 0 14px 0;
    line-height: 1.35;
  }}
  h2 {{
    font-size: 13.5pt;
    color: #1E3A8A;
    border-left: 4.5px solid #2563EB;
    padding-left: 10px;
    margin: 20px 0 9px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11.2pt;
    color: #1E40AF;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p {{ margin: 6px 0 8px 0; text-align: justify; }}
  p.sub-head {{
    margin: 12px 0 5px 0;
    color: #1E3A8A;
    font-size: 10.4pt;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p:has(+ .tbl-wrap), p:has(+ ul), p:has(+ ol) {{
    page-break-after: avoid;
    break-after: avoid;
  }}
  ul, ol {{ margin: 5px 0 9px 0; padding-left: 22px; }}
  li {{ margin: 3.5px 0; }}
  .sub-li {{ margin: 2px 0 2px 10px; color: #374151; }}
  hr {{ border: none; border-top: 1px solid #E5E7EB; margin: 14px 0; }}
  .meta-box {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 4px solid #2563EB;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 10px 0 14px 0;
    font-size: 9.4pt;
    line-height: 1.6;
  }}
  code {{
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 8.8pt;
    background: #F1F5F9;
    color: #0F172A;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.20);
    color: #FFFFFF;
  }}
  pre.code-block {{
    background: #0F172A;
    color: #E2E8F0;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 8.5pt;
    line-height: 1.48;
    white-space: pre-wrap;
    word-break: break-word;
    overflow: hidden;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  pre.code-block code {{ background: transparent; color: inherit; padding: 0; }}
  .tbl-wrap {{
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.7pt;
    line-height: 1.42;
  }}
  thead tr {{ background: #1E3A8A; color: #FFFFFF; }}
  th {{ padding: 6px 7px; border: 1px solid #1E3A8A; font-weight: 700; }}
  td {{ padding: 5.5px 7px; border: 1px solid #CBD5E1; vertical-align: top; }}
  tbody tr:nth-child(even) {{ background: #F8FAFC; }}
  figure.fig {{
    margin: 12px 0 14px 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  figure.fig img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
  }}
  figure.fig figcaption {{
    margin-top: 5px;
    font-size: 8.8pt;
    color: #475569;
    font-weight: 600;
  }}
  a {{ color: #2563EB; text-decoration: none; overflow-wrap: break-word; word-break: normal; }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def _rewrite_md_for_deliverables(md_text: str) -> str:
    """Adjust relative image paths from `docs/` to `deliverables/` so all images render cleanly."""
    return re.sub(
        r"(!\[[^\]]*\]\()(figures/[^)]+\))",
        r"\1../docs/\2",
        md_text,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = REPORT_MD.read_text(encoding="utf-8")

    # 0. Sync Markdown deliverable alongside PDF & DOCX (with relative image paths adjusted for deliverables/)
    OUT_MD.write_text(_rewrite_md_for_deliverables(md_text), encoding="utf-8")
    print(f"[OK] Built MD   -> {OUT_MD} ({OUT_MD.stat().st_size / 1024:.1f} KB)")

    # 1. Build standalone HTML with base64 embedded PNGs -> Chrome headless PDF + LibreOffice DOCX
    pdf_html = wrap_html(md_to_html_body(md_text, REPORT_MD.parent, for_docx=False))
    with tempfile.TemporaryDirectory() as td:
        tmp_html = Path(td) / "CheckWithUs_技术报告.html"
        tmp_html.write_text(pdf_html, encoding="utf-8")

        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                f"file://{tmp_html}",
            ],
            check=True,
        )
        print(f"[OK] Built PDF  -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")

        # 2. Build self-contained editable Word DOCX via LibreOffice from base64-embedded HTML
        # (LibreOffice embeds data:image/png;base64 directly into word/media/*.png)
        subprocess.run(
            [
                "libreoffice",
                "--headless",
                "--convert-to",
                "docx:MS Word 2007 XML",
                "--outdir",
                str(OUT_DIR),
                str(tmp_html),
            ],
            check=True,
        )
        print(f"[OK] Built DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
