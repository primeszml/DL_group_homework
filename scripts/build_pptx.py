"""Build a 14-slide 16:9 widescreen OpenXML `.pptx` presentation in clean Beihang academic blue style.

Design language matched to the user's reference template:
  - Pure white canvas (#FFFFFF), classic academic blue (#154E91), ice-blue headers (#E8F0FA),
    soft cool strips (#F3F6FB), crimson metric accents (#C62828), warm gold highlights on bottom banner (#FDE047).
  - Bold Chinese Serif (Noto Serif CJK SC) for titles, executive leadlines, headers, and bottom takeaway bar;
    Noto Sans CJK SC for clean body text and data tables; DejaVu Sans Mono for IDs/URLs.
  - Signature two-step stepped blue underline bar from left edge + top-right muted page number +
    dashed blue module containers + left-bar content strips + full-width bottom takeaway banner.

Aligned 1-to-1 with the 6-chapter technical report & 6 members:
  P01     封面 (朱明亮)
  P02-P03 01 选题背景与意义（需求调研 + 数据集与截图基准） (章力文)
  P04-P05 02 现有产品调研（主流产品对比 + Check With Us 剖析与改进） (刘沛岩)
  P06-P07 03 n-gram 方法（网络架构与原理 + 纯文本效果与 OCR 局限） (李欣怡)
  P08-P09 04 DistilBERT 方法（蒸馏架构与温度校准 + EasyOCR 两阶段与误差归因） (鞠牧言)
  P10-P12 05 VLM 方法（为什么选择 Qwen2.5-VL-3B + 模型架构与零样本 + 监督数据与 LoRA 消融） (吴泽全)
  P13-P14 06 效果评测（五组全量对比与分类别召回 + 图片与短信文字双模态网页展示） (朱明亮)
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results" / "figures"
DOCS_FIG_DIR = REPO_ROOT / "docs" / "figures"
EX_DIR = REPO_ROOT / "web" / "examples"
OUT_DIR = REPO_ROOT / "deliverables"
OUT_PPTX = OUT_DIR / "CheckWithUs_课堂汇报.pptx"

# 16:9 widescreen dimensions in EMU (13.333 in x 7.5 in)
SLIDE_W = 12192000
SLIDE_H = 6858000
EMU_PER_IN = 914400

FONT_SERIF = "Noto Serif CJK SC"
FONT_SANS = "Noto Sans CJK SC"
FONT_MONO = "DejaVu Sans Mono"

# Beihang Academic Blue Reference Palette
WHITE = "FFFFFF"
PRIMARY = "154E91"       # Classic academic blue (titles, stepped bar, headers, bottom banner)
PRIMARY_DARK = "0E3B70"  # Deep contrast blue
DASH_BLUE = "3B6EA5"     # Dashed module border
ICE_BG = "E8F0FA"        # Ice-blue module header & highlighted metric row
STRIP_BG = "F3F6FB"      # Soft cool content strip with left vertical blue bar
SOFT_GRAY = "F8FAFC"     # Alternating light table row
BORDER_BLUE = "B8CEE8"   # Subtle blue border for flow boxes
LINE = "D6E2F0"          # Clean horizontal hairline divider
INK = "1E293B"           # Primary dark text
BODY = "334155"          # Body text
MUTED = "64748B"         # Muted caption / secondary text
PAGE_GRAY = "94A3B8"     # Top-right subtle page number
CRIMSON = "C62828"       # Highlighted key metric / alert number
CRIMSON_BG = "FEF2F2"    # Light alert background
TEAL = "0F766E"          # Optimal / positive signal
MINT_BG = "ECFDF5"       # Highlighted best-model table row
GOLD = "FDE047"          # Highlighted key figure inside deep-blue bottom banner


def in_emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _rpr(
    size_pt: float = 11.5,
    bold: bool = False,
    italic: bool = False,
    color: str = BODY,
    font: str = FONT_SANS,
) -> str:
    sz = int(round(size_pt * 100))
    b = ' b="1"' if bold else ' b="0"'
    it = ' i="1"' if italic else ""
    return (
        f'<a:rPr lang="zh-CN" sz="{sz}"{b}{it} dirty="0">'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'<a:latin typeface="{font}"/>'
        f'<a:ea typeface="{font}"/>'
        f'<a:cs typeface="{font}"/>'
        f"</a:rPr>"
    )


def _para(
    runs: Sequence[Tuple[str, float, bool, str, str]],
    align: str = "l",
    space_before_pt: float = 0.0,
    space_after_pt: float = 3.0,
    line_pct: int = 120000,
) -> str:
    sb = f'<a:spcBef><a:spcPts val="{int(round(space_before_pt * 100))}"/></a:spcBef>' if space_before_pt > 0 else ""
    sa = f'<a:spcAft><a:spcPts val="{int(round(space_after_pt * 100))}"/></a:spcAft>' if space_after_pt > 0 else ""
    ln = f'<a:lnSpc><a:spcPct val="{line_pct}"/></a:lnSpc>'
    r_xml = [
        f"<a:r>{_rpr(sz, bold, False, color, font)}<a:t>{escape(txt)}</a:t></a:r>"
        for txt, sz, bold, color, font in runs
    ]
    return f'<a:p><a:pPr algn="{align}">{ln}{sb}{sa}</a:pPr>{"".join(r_xml)}</a:p>'


@dataclass
class SlideBuilder:
    index: int
    total: int
    bg_color: str = WHITE
    shapes: List[str] = field(default_factory=list)
    rels: List[Tuple[str, str, str]] = field(default_factory=list)
    media_files: List[Tuple[str, Path]] = field(default_factory=list)
    _shape_id: int = 2
    _rel_id: int = 2

    def next_id(self) -> int:
        sid = self._shape_id
        self._shape_id += 1
        return sid

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: Optional[str] = WHITE,
        line_color: Optional[str] = None,
        line_pt: float = 1.0,
        dashed: bool = False,
        rounded: bool = False,
        adj: int = 3500,
        body_xml: str = "",
        pad_lr: float = 0.12,
        pad_tb: float = 0.06,
        valign: str = "t",
    ) -> None:
        sid = self.next_id()
        geom = "roundRect" if rounded else "rect"
        avlst = f'<a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst>' if rounded else "<a:avLst/>"
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if line_color:
            lw = int(round(line_pt * 12700))
            dash_xml = '<a:prstDash val="dash"/>' if dashed else ""
            ln_xml = f'<a:ln w="{lw}"><a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill>{dash_xml}</a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        l_ins = in_emu(pad_lr)
        t_ins = in_emu(pad_tb)
        if not body_xml:
            body_xml = '<a:p><a:endParaRPr lang="zh-CN"/></a:p>'
        sp = (
            f"<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Shape {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f"<p:spPr>"
            f'<a:xfrm><a:off x="{in_emu(x)}" y="{in_emu(y)}"/><a:ext cx="{in_emu(w)}" cy="{in_emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}">{avlst}</a:prstGeom>'
            f"{fill_xml}{ln_xml}"
            f"</p:spPr>"
            f"<p:txBody>"
            f'<a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="{valign}"/>'
            f"<a:lstStyle/>{body_xml}"
            f"</p:txBody>"
            f"</p:sp>"
        )
        self.shapes.append(sp)

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        body_xml: str,
        pad_lr: float = 0.02,
        pad_tb: float = 0.02,
        valign: str = "t",
    ) -> None:
        self.add_rect(
            x, y, w, h, fill=None, line_color=None, rounded=False, body_xml=body_xml,
            pad_lr=pad_lr, pad_tb=pad_tb, valign=valign,
        )

    def add_arrow_right(self, x: float, y: float, w: float, h: float, fill: str = PRIMARY) -> None:
        sid = self.next_id()
        sp = (
            f"<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f"<p:spPr>"
            f'<a:xfrm><a:off x="{in_emu(x)}" y="{in_emu(y)}"/><a:ext cx="{in_emu(w)}" cy="{in_emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rightArrow"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f"<a:ln><a:noFill/></a:ln>"
            f"</p:spPr>"
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="zh-CN"/></a:p></p:txBody>'
            f"</p:sp>"
        )
        self.shapes.append(sp)

    # ---- Signature Beihang Academic Template Primitives ----

    def add_beihang_chrome(
        self,
        title: str,
        lead: str,
        takeaway_runs: Sequence[Tuple[str, bool, str]],
        section_tag: str = "",
    ) -> None:
        """Apply the exact reference template header, stepped blue underline, leadline, and bottom banner."""
        # Top-left clean serif title in academic blue
        title_runs: List[Tuple[str, float, bool, str, str]] = []
        if section_tag:
            title_runs.append((f"{section_tag}  ", 22.0, True, DASH_BLUE, FONT_SERIF))
        title_runs.append((title, 23.0, True, PRIMARY, FONT_SERIF))
        t_xml = _para(title_runs, align="l", space_after_pt=0, line_pct=105000)
        self.add_textbox(0.45, 0.16, 11.40, 0.54, t_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")

        # Top-right subtle page number (e.g. 02/13)
        p_xml = _para([(f"{self.index:02d}/{self.total:02d}", 9.5, False, PAGE_GRAY, FONT_SANS)], align="r", space_after_pt=0)
        self.add_textbox(12.25, 0.12, 0.85, 0.24, p_xml, pad_lr=0.0, pad_tb=0.0)

        # Signature two-step stepped blue underline from left edge x=0
        self.add_rect(0.0, 0.78, 3.70, 0.072, fill=PRIMARY)
        self.add_rect(3.70, 0.812, 3.05, 0.022, fill=PRIMARY)

        # Executive lead sentence right beneath the stepped bar (Bold Serif Academic Blue)
        l_xml = _para([(lead, 13.6, True, PRIMARY, FONT_SERIF)], align="l", space_after_pt=0, line_pct=112000)
        self.add_textbox(0.45, 0.94, 12.43, 0.36, l_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")

        # Full-bleed solid academic blue bottom takeaway banner
        b_runs = [
            (txt, 13.0, True, col, FONT_SERIF)
            for txt, _is_hi, col in takeaway_runs
        ]
        b_xml = _para(b_runs, align="ctr", space_after_pt=0, line_pct=110000)
        self.add_rect(0.0, 6.94, 13.333, 0.56, fill=PRIMARY, body_xml=b_xml, pad_lr=0.35, pad_tb=0.04, valign="ctr")

    def add_dashed_panel(self, x: float, y: float, w: float, h: float, header: str) -> Tuple[float, float, float, float]:
        """Dashed blue container with top ice-blue centered serif header strip (Ref Slide 2 & 3).
        Returns inner content box `(ix, iy, iw, ih)`.
        """
        self.add_rect(x, y, w, h, fill=WHITE, line_color=DASH_BLUE, line_pt=1.05, dashed=True, rounded=False)
        hx, hy, hw, hh = x + 0.08, y + 0.08, w - 0.16, 0.37
        h_xml = _para([(header, 11.6, True, PRIMARY, FONT_SERIF)], align="ctr", space_after_pt=0, line_pct=105000)
        self.add_rect(hx, hy, hw, hh, fill=ICE_BG, body_xml=h_xml, pad_lr=0.06, pad_tb=0.02, valign="ctr")
        return x + 0.12, y + 0.52, w - 0.24, h - 0.62

    def add_solid_header(self, x: float, y: float, w: float, h: float, title: str) -> None:
        """Solid academic blue rectangular column header bar (Ref Slide 4)."""
        h_xml = _para([(title, 12.0, True, WHITE, FONT_SERIF)], align="ctr", space_after_pt=0, line_pct=105000)
        self.add_rect(x, y, w, h, fill=PRIMARY, body_xml=h_xml, pad_lr=0.08, pad_tb=0.02, valign="ctr")

    def add_left_bar_strip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        desc: str,
        accent: str = PRIMARY,
        bg: str = STRIP_BG,
        title_size: float = 11.2,
        desc_size: float = 10.2,
        title_color: Optional[str] = None,
    ) -> None:
        """Soft cool content strip with crisp left vertical accent bar (Ref Slide 3 right)."""
        self.add_rect(x, y, w, h, fill=bg, line_color=None)
        self.add_rect(x, y, 0.065, h, fill=accent, line_color=None)
        tc = title_color or accent
        body = (
            _para([(title, title_size, True, tc, FONT_SERIF)], space_after_pt=3.0, line_pct=116000)
            + _para([(desc, desc_size, False, BODY, FONT_SANS)], space_after_pt=0, line_pct=126000)
        )
        self.add_textbox(x + 0.16, y + 0.04, w - 0.24, h - 0.08, body, pad_lr=0.02, pad_tb=0.02, valign="ctr")

    def add_split_strip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        desc: str,
        label_w: float = 1.65,
        accent: str = PRIMARY,
    ) -> None:
        """Two-column split strip with vertical hairline divider (Ref Slide 4 right)."""
        self.add_rect(x, y, w, h, fill=STRIP_BG, line_color=None)
        self.add_rect(x, y, 0.065, h, fill=accent, line_color=None)
        l_xml = _para([(label, 11.5, True, PRIMARY, FONT_SERIF)], align="l", space_after_pt=0, line_pct=112000)
        self.add_textbox(x + 0.16, y + 0.04, label_w - 0.14, h - 0.08, l_xml, pad_lr=0.02, pad_tb=0.02, valign="ctr")
        self.add_rect(x + label_w + 0.06, y + 0.14, 0.015, h - 0.28, fill=LINE)
        d_xml = _para([(desc, 10.4, False, BODY, FONT_SANS)], align="l", space_after_pt=0, line_pct=124000)
        self.add_textbox(x + label_w + 0.18, y + 0.04, w - label_w - 0.28, h - 0.08, d_xml, pad_lr=0.02, pad_tb=0.02, valign="ctr")

    def add_flow_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str = "",
        fill: str = STRIP_BG,
        border: str = BORDER_BLUE,
        title_color: str = PRIMARY,
    ) -> None:
        """Clean academic flow node (Ref Slide 1 & Slide 4 bottom-left)."""
        paras = [_para([(title, 11.4, True, title_color, FONT_SERIF)], align="ctr", space_after_pt=2.5 if sub else 0, line_pct=112000)]
        if sub:
            paras.append(_para([(sub, 9.6, False, BODY, FONT_SANS)], align="ctr", space_after_pt=0, line_pct=118000))
        self.add_rect(
            x, y, w, h, fill=fill, line_color=border, line_pt=0.9, rounded=True, adj=4000,
            body_xml="".join(paras), pad_lr=0.08, pad_tb=0.05, valign="ctr",
        )

    def add_metric_row(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        left_txt: str,
        right_txt: str,
        bg: str = STRIP_BG,
        left_color: str = PRIMARY,
        right_color: str = INK,
        size_pt: float = 10.8,
        left_ratio: float = 0.62,
    ) -> None:
        """Clean horizontal key-value metric bar (Ref Slide 2 right)."""
        self.add_rect(x, y, w, h, fill=bg, line_color=None)
        lx = _para([(left_txt, size_pt, True, left_color, FONT_SANS)], align="l", space_after_pt=0, line_pct=110000)
        rx = _para([(right_txt, size_pt, True, right_color, FONT_SANS)], align="r", space_after_pt=0, line_pct=110000)
        self.add_textbox(x + 0.14, y, w * left_ratio, h, lx, pad_lr=0, pad_tb=0, valign="ctr")
        right_start = min(0.56, left_ratio - 0.04) if left_ratio <= 0.62 else left_ratio
        self.add_textbox(x + w * right_start, y, w * (1.0 - right_start) - 0.14, h, rx, pad_lr=0, pad_tb=0, valign="ctr")

    def add_image_fit(
        self,
        img_path: Path,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        frame_border: Optional[str] = None,
        frame_bg: Optional[str] = None,
        pad: float = 0.03,
    ) -> None:
        if frame_bg or frame_border:
            self.add_rect(box_x, box_y, box_w, box_h, fill=frame_bg, line_color=frame_border, line_pt=0.75, rounded=False)
        with Image.open(img_path) as im:
            iw, ih = im.size
        avail_w = box_w - 2 * pad
        avail_h = box_h - 2 * pad
        scale = min(avail_w / iw, avail_h / ih)
        draw_w = iw * scale
        draw_h = ih * scale
        draw_x = box_x + (box_w - draw_w) / 2.0
        draw_y = box_y + (box_h - draw_h) / 2.0

        rid = f"rId{self._rel_id}"
        self._rel_id += 1
        media_name = f"s{self.index}_{rid}_{img_path.name}"
        self.media_files.append((media_name, img_path))
        self.rels.append((
            rid,
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            f"../media/{media_name}",
        ))
        sid = self.next_id()
        pic = (
            f"<p:pic>"
            f'<p:nvPicPr><p:cNvPr id="{sid}" name="{escape(img_path.name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f"<p:spPr>"
            f'<a:xfrm><a:off x="{in_emu(draw_x)}" y="{in_emu(draw_y)}"/><a:ext cx="{in_emu(draw_w)}" cy="{in_emu(draw_h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f"</p:spPr>"
            f"</p:pic>"
        )
        self.shapes.append(pic)

    def add_table(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        col_widths: Sequence[float],
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        font_size: float = 9.8,
        header_size: float = 10.2,
        aligns: Optional[Sequence[str]] = None,
        highlight_row: Optional[int] = None,
        highlight_bg: str = ICE_BG,
        highlight_color: str = CRIMSON,
        row_weights: Optional[Sequence[float]] = None,
        mono_cols: Sequence[int] = (),
    ) -> None:
        sid = self.next_id()
        total_cw = sum(col_widths)
        grid_cols = "".join(f'<a:gridCol w="{in_emu(w * cw / total_cw)}"/>' for cw in col_widths)

        if row_weights is None:
            weights = [1.05] + [1.0] * len(rows)
        else:
            weights = list(row_weights)
        tot_w = sum(weights)
        row_hs = [in_emu(h * rw / tot_w) for rw in weights]

        def cell_xml(
            text: str,
            bg: str,
            fg: str,
            sz: float,
            bold: bool,
            al: str,
            border_h: str = LINE,
            font: str = FONT_SANS,
        ) -> str:
            borders = (
                f'<a:lnL w="3175"><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill></a:lnL>'
                f'<a:lnR w="3175"><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill></a:lnR>'
                f'<a:lnT w="6350"><a:solidFill><a:srgbClr val="{border_h}"/></a:solidFill></a:lnT>'
                f'<a:lnB w="6350"><a:solidFill><a:srgbClr val="{border_h}"/></a:solidFill></a:lnB>'
            )
            lines = text.split("\n")
            p_xml = "".join(
                _para([(ln, sz, bold, fg, font)], align=al, space_after_pt=0, line_pct=114000)
                for ln in lines
            )
            return (
                f"<a:tc>"
                f'<a:txBody><a:bodyPr wrap="square" anchor="ctr"/><a:lstStyle/>{p_xml}</a:txBody>'
                f'<a:tcPr marL="56000" marR="56000" marT="32000" marB="32000" anchor="ctr">'
                f"{borders}"
                f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
                f"</a:tcPr>"
                f"</a:tc>"
            )

        trs = []
        hdr_cells = []
        for idx, htxt in enumerate(headers):
            al = aligns[idx] if aligns and idx < len(aligns) else "ctr"
            hdr_cells.append(cell_xml(htxt, PRIMARY, WHITE, header_size, True, al, PRIMARY, FONT_SERIF))
        trs.append(f'<a:tr h="{row_hs[0]}">{"".join(hdr_cells)}</a:tr>')

        for r_idx, row in enumerate(rows):
            is_hi = highlight_row is not None and r_idx == highlight_row
            bg = highlight_bg if is_hi else (WHITE if r_idx % 2 == 0 else SOFT_GRAY)
            cells = []
            for c_idx, val in enumerate(row):
                al = aligns[c_idx] if aligns and c_idx < len(aligns) else "l"
                if is_hi:
                    fg = PRIMARY if c_idx == 0 else highlight_color
                else:
                    fg = INK if c_idx == 0 else BODY
                fnt = FONT_MONO if c_idx in mono_cols else FONT_SANS
                cells.append(cell_xml(val, bg, fg, font_size, is_hi or c_idx == 0, al, LINE, fnt))
            trs.append(f'<a:tr h="{row_hs[r_idx + 1]}">{"".join(cells)}</a:tr>')

        gf = (
            f"<p:graphicFrame>"
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table {sid}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{in_emu(x)}" y="{in_emu(y)}"/><a:ext cx="{in_emu(w)}" cy="{in_emu(h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(trs)}</a:tbl>'
            f"</a:graphicData></a:graphic>"
            f"</p:graphicFrame>"
        )
        self.shapes.append(gf)

    def to_slide_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld>"
            f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{self.bg_color}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            "<p:spTree>"
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}'
            "</p:spTree>"
            "</p:cSld>"
            "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
            "</p:sld>"
        )

    def to_rels_xml(self) -> str:
        items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ]
        for rid, rtype, target in self.rels:
            items.append(f'<Relationship Id="{rid}" Type="{rtype}" Target="{target}"/>')
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(items)}'
            "</Relationships>"
        )


def build_slides() -> List[SlideBuilder]:
    total = 14
    slides: List[SlideBuilder] = []

    # =========================================================================
    # [成员 6（朱明亮）· 封面] P01
    # =========================================================================
    s1 = SlideBuilder(1, total, bg_color=WHITE)
    # Top signature stepped bar + clean academic cover
    s1.add_rect(0.0, 0.0, 13.333, 0.14, fill=PRIMARY)
    s1.add_rect(0.0, 0.14, 4.40, 0.045, fill=DASH_BLUE)

    course_xml = _para([("研究生《深度学习基础》课程大作业 · 选题一", 12.5, True, DASH_BLUE, FONT_SERIF)], space_after_pt=0)
    s1.add_textbox(0.85, 0.86, 11.6, 0.36, course_xml, pad_lr=0, pad_tb=0)

    cover_xml = (
        _para([("Check With Us", 46.0, True, PRIMARY, FONT_SERIF)], space_after_pt=10, line_pct=105000)
        + _para([("面向老年人与家属的多模态诈骗信息识别", 26.0, True, INK, FONT_SERIF)], space_after_pt=0, line_pct=116000)
    )
    s1.add_textbox(0.85, 1.38, 11.6, 1.85, cover_xml, pad_lr=0, pad_tb=0)

    # Stepped blue accent divider
    s1.add_rect(0.85, 3.42, 3.20, 0.06, fill=PRIMARY)
    s1.add_rect(4.05, 3.45, 3.00, 0.02, fill=DASH_BLUE)

    # Clean 3-stage progression flow strip on cover
    s1.add_flow_box(0.85, 3.84, 3.45, 1.02, "n-gram + 逻辑回归", "特征哈希 · 约 1.1 MB 纯文本基线")
    s1.add_arrow_right(4.42, 4.24, 0.38, 0.22, fill=PRIMARY)
    s1.add_flow_box(4.92, 3.84, 3.55, 1.02, "DistilBERT 与 EasyOCR 两阶段", "温度缩放校准 · 截图误差归因")
    s1.add_arrow_right(8.59, 4.24, 0.38, 0.22, fill=PRIMARY)
    s1.add_flow_box(9.09, 3.84, 3.40, 1.02, "Qwen2.5-VL-3B 零样本与 LoRA", "端到端截图直读 · 原图短语依据", fill=ICE_BG, border=PRIMARY)

    # Clean member & repo strip
    meta_xml = (
        _para([("小组成员：", 11.8, True, PRIMARY, FONT_SERIF), ("章力文 · 刘沛岩 · 李欣怡 · 鞠牧言 · 吴泽全 · 朱明亮（6 人小组）", 11.8, False, INK, FONT_SANS)], space_after_pt=5.0, line_pct=120000)
        + _para([("开源仓库：", 10.6, True, MUTED, FONT_SANS), ("github.com/primeszml/DL_group_homework     ｜     ", 10.6, False, BODY, FONT_MONO), ("在线演示：", 10.6, True, MUTED, FONT_SANS), ("huggingface.co/spaces/brightml/check-with-us", 10.6, True, PRIMARY, FONT_MONO)], space_after_pt=0, line_pct=118000)
    )
    s1.add_rect(0.85, 5.26, 11.64, 1.16, fill=STRIP_BG, line_color=LINE, line_pt=0.8, body_xml=meta_xml, pad_lr=0.26, pad_tb=0.14, valign="ctr")
    s1.add_rect(0.85, 5.26, 0.07, 1.16, fill=PRIMARY)

    # Bottom solid blue ribbon
    foot_xml = _para([("从纯文本轻量基线到端到端视觉语言模型微调的老年防诈识别研究", 12.6, True, WHITE, FONT_SERIF)], align="ctr", space_after_pt=0)
    s1.add_rect(0.0, 6.94, 13.333, 0.56, fill=PRIMARY, body_xml=foot_xml, valign="ctr")
    slides.append(s1)

    # =========================================================================
    # [成员 1（章力文）· 第一章 1/2] P02: 选题背景与核心需求 (Ref Slide 4 layout!)
    # =========================================================================
    s2 = SlideBuilder(2, total)
    s2.add_beihang_chrome(
        "选题背景与核心需求",
        "面向老年人的防诈识别需从纯文本走向手机截屏，并给出清晰可读的原图依据",
        [
            ("研究路线：", False, WHITE),
            ("n-gram 轻量基线", True, GOLD),
            (" → ", False, WHITE),
            ("DistilBERT 与 EasyOCR 两阶段", True, GOLD),
            (" → ", False, WHITE),
            ("Qwen2.5-VL-3B 零样本与 LoRA 微调", True, GOLD),
        ],
        section_tag="01",
    )

    # Left half: solid header + real usage chain + scam scenarios
    s2.add_solid_header(0.45, 1.44, 6.08, 0.42, "老年受骗场景与真实求助链条")

    s2.add_left_bar_strip(0.45, 2.02, 6.08, 0.92, "① 冒充银行与金融机构", "伪造异常扣款、银行卡冻结或安全验证过期，借紧迫话术诱导点击钓鱼链接或泄露验证码。")
    s2.add_left_bar_strip(0.45, 3.06, 6.08, 0.92, "② 冒充快递与缴费通知", "假冒邮政、DHL、PostNord 等物流机构，以包裹滞留、需补缴关税或派送费诱骗填卡。")
    s2.add_left_bar_strip(0.45, 4.10, 6.08, 0.92, "③ 冒充亲友、官方与中奖投资", "冒充子女急用钱、政府罚款补贴通知，或通过高额中奖与投资渠道实施诈骗。")

    # Bottom-left clean 3-node usage flow (just like Ref Slide 4 bottom-left!)
    s2.add_flow_box(0.45, 5.26, 1.78, 1.06, "收到可疑短信", "老人不习惯复制粘贴")
    s2.add_arrow_right(2.30, 5.68, 0.24, 0.20, fill=PRIMARY)
    s2.add_flow_box(2.60, 5.26, 1.78, 1.06, "手机直接截屏", "发给子女或工具求助")
    s2.add_arrow_right(4.45, 5.68, 0.24, 0.20, fill=PRIMARY)
    s2.add_flow_box(4.75, 5.26, 1.78, 1.06, "视觉直读核验", "判风险并标出原图词", fill=ICE_BG, border=PRIMARY)

    cap_s2 = _para([("真实场景：纯文本工具难以适配截屏求助，传统 OCR 识字畸变易引发漏报", 9.6, False, MUTED, FONT_SANS)], align="ctr", space_after_pt=0)
    s2.add_textbox(0.45, 6.42, 6.08, 0.30, cap_s2, pad_lr=0, pad_tb=0)

    # Right half: solid header + 4 split strips (EXACT Ref Slide 4 right style!)
    s2.add_solid_header(6.80, 1.44, 6.08, 0.42, "防诈识别系统的四项核心目标")
    s2.add_split_strip(6.80, 2.02, 6.08, 1.04, "较高召回率", "尽量减少高危银行、快递与亲友诈骗漏报，守住老人财产安全底线。", label_w=1.55)
    s2.add_split_strip(6.80, 3.22, 6.08, 1.04, "较低误报率", "老人日常同样接收银行验证码、账单和亲友聊天，避免频繁误拦导致关闭防护。", label_w=1.55)
    s2.add_split_strip(6.80, 4.42, 6.08, 1.04, "截图直接识别", "直接读取深色/浅色手机截屏，避免两阶段 OCR 字符错识造成的误差传递。", label_w=1.55)
    s2.add_split_strip(6.80, 5.62, 6.08, 1.04, "原图短语依据", "除高/低风险判定外，直接从原图摘出可疑链接、金额与威胁话术辅助核实。", label_w=1.55)
    slides.append(s2)

    # =========================================================================
    # [成员 1（章力文）· 第一章 2/2] P03: 数据集划分与手机截图基准 (Ref Slide 2 layout!)
    # =========================================================================
    s3 = SlideBuilder(3, total)
    s3.add_beihang_chrome(
        "数据集划分与手机截图基准",
        "基于 9,346 条公开短信构建三主题确定性手机截图，验证与测试集全部为真实短信",
        [
            ("全部 ", False, WHITE),
            ("884 条真实测试样本", True, GOLD),
            (" 实现原始文本、手机截图与 OCR 文本 ", False, WHITE),
            ("100% 精确对齐", True, GOLD),
            ("，严格杜绝视觉标签泄漏", False, WHITE),
        ],
        section_tag="01",
    )

    # Left dashed panel: 2x2 real rendered phone screenshots
    ix, iy, iw, ih = s3.add_dashed_panel(0.45, 1.42, 6.28, 5.34, "测试集真实渲染截图样例（iOS 浅/深色 · Android 浅色）")
    shot_specs = [
        (EX_DIR / "scam_bank_test_00010.png", "test_00010 · 仿冒银行（诈骗）", CRIMSON),
        (EX_DIR / "scam_impostor_test_00005.png", "test_00005 · 冒充政府（诈骗）", CRIMSON),
        (EX_DIR / "scam_ocr_rescued_test_00105.png", "test_00105 · 深色 OCR 漏报（诈骗）", CRIMSON),
        (EX_DIR / "legit_chat_test_00001.png", "test_00001 · 日常聊天（正常）", TEAL),
    ]
    cw, ch = (iw - 0.16) / 2.0, 1.96
    for idx, (img_p, cap, col) in enumerate(shot_specs):
        r, c = divmod(idx, 2)
        bx = ix + c * (cw + 0.16)
        by = iy + 0.04 + r * (ch + 0.42)
        s3.add_image_fit(img_p, bx, by, cw, ch, frame_border=LINE, frame_bg=SOFT_GRAY, pad=0.04)
        c_xml = _para([(cap, 9.2, True, col, FONT_SANS)], align="ctr", space_after_pt=0, line_pct=110000)
        s3.add_textbox(bx, by + ch + 0.05, cw, 0.28, c_xml, pad_lr=0, pad_tb=0, valign="ctr")

    # Right dashed panel: Data split table + 3 rendering norms
    rx, ry, rw, rh = s3.add_dashed_panel(6.96, 1.42, 5.92, 5.34, "数据集严格划分与确定性渲染规范")
    s3.add_table(
        rx, ry + 0.04, rw, 2.24,
        col_widths=[1.38, 0.80, 1.15, 2.35],
        headers=["数据划分", "样本数", "诈骗 / 正常", "来源与核心用途"],
        rows=[
            ["训练集 train", "7,608", "2,497 / 5,111", "公开短信 + 455 合成模板；模型训练"],
            ["验证集 val", "854", "219 / 635", "100% 真实短信；校准、阈值与早停"],
            ["测试集 test", "884", "248 / 636", "100% 真实短信；五组方案统一盲测"],
            ["探测集 probe", "85", "55 / 30", "人工构造边界样本；补充泛化探测"],
        ],
        font_size=9.2, header_size=9.6,
        aligns=["l", "ctr", "ctr", "l"],
        highlight_row=2,
        highlight_bg=ICE_BG,
        highlight_color=PRIMARY,
        row_weights=[0.95, 1.05, 1.05, 1.05, 1.0],
    )
    s3.add_left_bar_strip(rx, ry + 2.44, rw, 0.68, "① 全局 sample_id 精确对齐", "确保原始文本、渲染截图、OCR 提取文本与全部模型预测逐条一一对应。", title_size=10.4, desc_size=9.6)
    s3.add_left_bar_strip(rx, ry + 3.22, rw, 0.68, "② SHA-256 跨设备像素级一致", "由 SHA-256(seed:sample_id) 派生独立随机状态，不同机器重跑得到完全相同测试图。", title_size=10.4, desc_size=9.6)
    s3.add_left_bar_strip(rx, ry + 4.00, rw, 0.68, "③ 严防视觉标签泄漏", "界面主题（iOS 浅/深、Android 浅）、发件号与时间完全独立于真实标签随机分配。", title_size=10.4, desc_size=9.6)
    slides.append(s3)

    # =========================================================================
    # [成员 2（刘沛岩）· 第二章 1/2] P04: 现有防诈产品横向对比
    # =========================================================================
    s4 = SlideBuilder(4, total)
    s4.add_beihang_chrome(
        "现有防诈产品横向对比",
        "主流防诈工具偏重黑名单拦截或原生短信过滤，缺乏截屏理解与原图可疑短语解释",
        [
            ("调研发现：现有产品在 ", False, WHITE),
            ("老年截屏求助场景", True, GOLD),
            (" 与 ", False, WHITE),
            ("原图风险短语可解释性", True, GOLD),
            (" 上仍存在明显缺口", False, WHITE),
        ],
        section_tag="02",
    )

    ix, iy, iw, ih = s4.add_dashed_panel(0.45, 1.42, 12.43, 3.82, "国内外代表性防诈产品与开源参考方案对比")
    s4.add_table(
        ix, iy + 0.04, iw, ih - 0.10,
        col_widths=[2.35, 1.75, 3.45, 4.64],
        headers=["产品 / 方案", "目标人群", "核心技术与防护机制", "主要优势与现存不足"],
        rows=[
            ["国家反诈中心 App", "国内全年龄段用户", "官方涉诈号码/网址黑名单库 + 多通道预警", "权威性高、覆盖面广；更依赖已知黑名单，对新型聊天截图缺少逐词解释"],
            ["系统自带短信过滤\n(iOS / Android)", "普通智能手机用户", "端侧关键词规则 + 轻量统计分类器", "系统级集成、响应极快；仅处理原生纯短信，无法识别第三方应用截图"],
            ["Truecaller 等拦截工具", "海外手机用户", "全球众包标记 + 号码声誉数据库", "历史骚扰号段覆盖广；面对一次性虚拟号码或新注册短链容易漏报"],
            ["开源项目 Check With Us", "老年人及协助家属", "n-gram 逻辑回归与 DistilBERT + 家属核验", "聚焦老人与家属场景、重视低误报；仅支持纯文本，无截图模型与短语依据"],
        ],
        font_size=10.0, header_size=10.4,
        aligns=["l", "ctr", "l", "l"],
        highlight_row=3,
        highlight_bg=ICE_BG,
        highlight_color=PRIMARY,
        row_weights=[0.92, 1.15, 1.15, 1.10, 1.18],
    )

    s4.add_left_bar_strip(0.45, 5.44, 6.08, 1.28, "共性局限一 · 难以覆盖截屏求助场景", "黑名单与原生短信过滤均停留在纯文本或号码层，老年人最常用的微信、短信截屏发给子女核验的流程无法直接接入。", title_size=11.0, desc_size=10.0)
    s4.add_left_bar_strip(6.80, 5.44, 6.08, 1.28, "共性局限二 · 拦截理由不透明", "多数方案仅给出二分类拦截提示或黑盒分数，无法直观圈出钓鱼网址、异常金额与威胁措辞，难以说服老人放弃转账。", title_size=11.0, desc_size=10.0)
    slides.append(s4)

    # =========================================================================
    # [成员 2（刘沛岩）· 第二章 2/2] P05: Check With Us 剖析与本项目改进方向 (Ref Slide 3 layout!)
    # =========================================================================
    s5 = SlideBuilder(5, total)
    s5.add_beihang_chrome(
        "Check With Us 剖析与改进方向",
        "在完整复现 Check With Us 双文本基线的基础上，从数据、方法、评测与交互四个维度扩展",
        [
            ("项目定位：继承低误报与轻量端侧优势，补齐 ", False, WHITE),
            ("手机截图基准", True, GOLD),
            ("、", False, WHITE),
            ("OCR 误差归因", True, GOLD),
            (" 与 ", False, WHITE),
            ("端到端视觉语言微调", True, GOLD),
        ],
        section_tag="02",
    )

    # Left dashed panel: Teardown of original Check With Us
    ix, iy, iw, ih = s5.add_dashed_panel(0.45, 1.42, 4.95, 5.34, "原开源项目（builtbyd3v/checkwithus）分析")
    s5.add_left_bar_strip(ix, iy + 0.06, iw, 1.04, "既有优势 · 面向老人与家属协同", "使用约 1.1 MB n-gram 适配移动端内存限制，并用 DistilBERT 提升语义精度、控制正常短信误报。", accent=TEAL, title_size=10.6, desc_size=9.8)
    s5.add_left_bar_strip(ix, iy + 1.24, iw, 1.04, "局限一 · 缺少手机截图输入能力", "仅处理纯文本短信，没有配套短信截图基准与视觉识别模型，无法直接识别手机截屏。", accent=PRIMARY, title_size=10.6, desc_size=9.8)
    s5.add_left_bar_strip(ix, iy + 2.42, iw, 1.04, "局限二 · 缺少直观风险短语依据", "只输出二分类标签或概率数值，未从原始信息中摘出具体钓鱼链接、异常金额或威胁词。", accent=PRIMARY, title_size=10.6, desc_size=9.8)
    s5.add_left_bar_strip(ix, iy + 3.60, iw, 1.04, "局限三 · 缺少截图路线定量对照", "尚未在同一批短信截图上定量比较“OCR + 文本分类”与“端到端视觉语言模型”的优劣。", accent=PRIMARY, title_size=10.6, desc_size=9.8)

    # Right solid header + 4-dimension upgrade table
    s5.add_solid_header(5.68, 1.42, 7.20, 0.42, "原方案 vs 本项目四维度系统扩展")
    s5.add_table(
        5.68, 1.96, 7.20, 3.62,
        col_widths=[1.42, 2.28, 3.50],
        headers=["改进维度", "原开源项目 Check With Us", "本项目扩展方案"],
        rows=[
            ["输入形态", "仅支持纯文本短信输入", "构建 9,346 条三主题手机截图基准，同时支持纯文本与截图输入"],
            ["截图路线对比", "未实现截图识别与对比实验", "构建 EasyOCR + DistilBERT 两阶段基线与 Qwen2.5-VL-3B 端到端微调"],
            ["可解释依据", "仅返回二分类标签或概率分", "从原图逐字摘出可疑链接、异常金额与威胁短语并高亮标红"],
            ["交互与验证", "面向底层短信过滤扩展", "上线适老化网页，支持四模型同图对比、样例标答核验与原始输出展示"],
        ],
        font_size=9.8, header_size=10.2,
        aligns=["ctr", "l", "l"],
        row_weights=[0.90, 1.15, 1.20, 1.15, 1.20],
    )

    s5.add_left_bar_strip(
        5.68, 5.74, 7.20, 1.02,
        "核心改进闭环",
        "完整复现原项目 n-gram 与 DistilBERT 双文本基线作为公平参照，定量定位两阶段 OCR 漏报根因，最终用端到端微调视觉语言模型解决截屏防诈难题。",
        accent=PRIMARY, bg=ICE_BG, title_size=10.6, desc_size=9.8,
    )
    slides.append(s5)

    # =========================================================================
    # [成员 3（李欣怡）· 第三章 1/2] P06: n-gram 网络架构与原理
    # =========================================================================
    s6 = SlideBuilder(6, total)
    s6.add_beihang_chrome(
        "n-gram 方法：特征哈希与线性模型",
        "无需预先构建词表，通过 FNV-1a 特征哈希与单层线性逻辑回归实现约 1.1 MB 超轻量分类",
        [
            ("模型权重仅约 ", False, WHITE),
            ("1.1 MB", True, GOLD),
            ("、CPU 单条推理 ", False, WHITE),
            ("< 1 ms", True, GOLD),
            ("，验证集 97% 召回阈值锁定为 ", False, WHITE),
            ("0.6497", True, GOLD),
        ],
        section_tag="03",
    )

    ix, iy, iw, ih = s6.add_dashed_panel(0.45, 1.42, 7.82, 5.34, "Hashed n-gram + 逻辑回归网络架构（src/baselines/train_ngram.py）")
    s6.add_image_fit(DOCS_FIG_DIR / "arch_ngram_pipeline.png", ix, iy + 0.04, iw, ih - 0.08, pad=0.04)

    s6.add_solid_header(8.52, 1.42, 4.36, 0.42, "核心设计与训练配置")
    s6.add_left_bar_strip(8.52, 1.98, 4.36, 1.08, "① 文本规范化与多粒度切片", "转小写、数字归零（[0-9] → 0）、折叠空白，并行提取字符 3/4/5-gram 与词 1/2-gram。", title_size=10.6, desc_size=9.7)
    s6.add_left_bar_strip(8.52, 3.18, 4.36, 1.08, "② FNV-1a 特征哈希与归一化", "直接映射至固定 2¹⁸ = 262,144 维，单条去重并乘 1/√|F(x)| 长度归一化，无需维护词表。", title_size=10.6, desc_size=9.7)
    s6.add_left_bar_strip(8.52, 4.38, 4.36, 1.12, "③ 线性层本质（wᵀx + b）", "分类器即输入 262,144 维的线性层加 Sigmoid；PyTorch 中用 EmbeddingBag 稀疏查表求和，等价于向量内积。", title_size=10.6, desc_size=9.6)
    s6.add_left_bar_strip(8.52, 5.62, 4.36, 1.14, "④ 训练与验证集阈值标定", "二元交叉熵 + Adam（lr = 0.05，12 轮）；在 854 条真实验证集按 97% 召回确定阈值 0.6497。", bg=ICE_BG, title_size=10.6, desc_size=9.6)
    slides.append(s6)

    # =========================================================================
    # [成员 3（李欣怡）· 第三章 2/2] P07: n-gram 评测效果与 OCR 特征失效分析 (Ref Slide 2 layout!)
    # =========================================================================
    s7 = SlideBuilder(7, total)
    s7.add_beihang_chrome(
        "n-gram 方法：评测效果与截图局限",
        "纯文本测试集 F1 达到 95.01%，但词袋特征难以理解深层语义且极易受 OCR 错字破坏",
        [
            ("纯文本测试集实现 ", False, WHITE),
            ("95.97% 召回 / 95.01% F1", True, GOLD),
            ("，但 test_00105 经 OCR 错识后概率由 ", False, WHITE),
            ("72.65% 骤降至 28.12%", True, GOLD),
        ],
        section_tag="03",
    )

    ix, iy, iw, ih = s7.add_dashed_panel(0.45, 1.42, 12.43, 2.08, "验证集与测试集纯文本定量评测结果（阈值 = 0.6497）")
    s7.add_table(
        ix, iy + 0.04, iw, ih - 0.08,
        col_widths=[2.15, 1.05, 1.35, 1.35, 1.30, 1.25, 1.30, 2.40],
        headers=["数据集", "样本数", "诈骗召回 ↑", "正常误报 ↓", "精确率 ↑", "F1 ↑", "准确率 ↑", "命中 / 误报 / 漏报"],
        rows=[
            ["验证集（val.csv）", "854", "97.26%", "2.20%", "93.83%", "95.52%", "97.66%", "213 / 14 / 6"],
            ["测试集（test.csv）", "884", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "238 / 15 / 10"],
        ],
        font_size=10.2, header_size=10.3,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=1,
        highlight_bg=ICE_BG,
        highlight_color=CRIMSON,
        row_weights=[0.95, 1.0, 1.05],
    )

    # Bottom-left dashed panel: Strengths & limitations
    lx, ly, lw, lh = s7.add_dashed_panel(0.45, 3.68, 5.95, 3.08, "端侧部署优势与纯文本固有局限")
    s7.add_left_bar_strip(lx, ly + 0.06, lw, 0.72, "高危子类召回强", "冒充银行（34/34）、快递（35/35）、中奖（34/34）、投资与礼品卡均达 100% 召回。", accent=TEAL, title_size=10.4, desc_size=9.6)
    s7.add_left_bar_strip(lx, ly + 0.88, lw, 0.72, "极低端侧资源占用", "权重仅 1.1 MB、CPU 推理低于 1 ms，适合手机系统底层快速后台初筛。", accent=PRIMARY, title_size=10.4, desc_size=9.6)
    s7.add_left_bar_strip(lx, ly + 1.70, lw, 0.74, "上下文语义建模不足", "线性词袋易被正常银行/快递通知中的敏感词触发，测试集误报 15 条（2.36%）。", accent=CRIMSON, bg=CRIMSON_BG, title_size=10.4, desc_size=9.6)

    # Bottom-right dashed panel: Ref Slide 2 metric rows for test_00105!
    rx, ry, rw, rh = s7.add_dashed_panel(6.64, 3.68, 6.24, 3.08, "截图场景局限实测：test_00105（原始文本 vs EasyOCR）")
    s7.add_metric_row(rx, ry + 0.06, rw, 0.56, "原始纯文本（375 维特征 · logit +0.9771）", "72.65% → 准确拦截", bg=MINT_BG, left_color=PRIMARY, right_color=TEAL, size_pt=10.4)
    s7.add_metric_row(rx, ry + 0.72, rw, 0.56, "EasyOCR 文本（449 维特征 · logit -0.9388）", "28.12% → 漏报", bg=CRIMSON_BG, left_color=INK, right_color=CRIMSON, size_pt=10.4)
    s7.add_left_bar_strip(
        rx, ry + 1.40, rw, 1.04,
        "特征失效根因解析",
        "原始文本中 c: $0 (+0.231) 与 c:$00 (+0.184) 为最强正向特征；经 OCR 将 $6000 错识为 S6000 后两项货币特征全部消失，状态栏噪声又将特征数增至 449 维稀释权重，导致大幅漏报。",
        accent=PRIMARY, bg=STRIP_BG, title_size=10.2, desc_size=9.4,
    )
    slides.append(s7)

    # =========================================================================
    # [成员 4（鞠牧言）· 第四章 1/2] P08: DistilBERT 网络结构与温度校准
    # =========================================================================
    s8 = SlideBuilder(8, total)
    s8.add_beihang_chrome(
        "DistilBERT 方法：蒸馏架构与温度校准",
        "微调 6 层 DistilBERT 并做概率温度校准，将测试集正常短信误报相比 n-gram 减半",
        [
            ("DistilBERT 纯文本测试误报率降至 ", False, WHITE),
            ("1.26%（8/636）", True, GOLD),
            ("，精确率达 ", False, WHITE),
            ("96.65%", True, GOLD),
            ("，校准误差降至 ", False, WHITE),
            ("0.0160", True, GOLD),
        ],
        section_tag="04",
    )

    ix, iy, iw, ih = s8.add_dashed_panel(0.45, 1.42, 7.82, 5.34, "DistilBERT 6 层编码器与温度缩放校准架构")
    s8.add_image_fit(DOCS_FIG_DIR / "arch_distilbert_pipeline.png", ix, iy + 0.04, iw, ih - 0.08, pad=0.04)

    s8.add_solid_header(8.52, 1.42, 4.36, 0.42, "微调策略与纯文本测试效果")
    s8.add_left_bar_strip(8.52, 1.98, 4.36, 0.96, "① 知识蒸馏架构", "12 层 BERT 蒸馏为 6 层（66M 参数），保留约 97% 语义能力，取 [CLS] 向量做二分类。", title_size=10.4, desc_size=9.5)
    s8.add_left_bar_strip(8.52, 3.04, 4.36, 0.96, "② 2 轮全量微调", "在 7,608 条训练集上用 AdamW（lr = 5e-5，最大长度 128）微调 2 轮，避免过拟合短链模板。", title_size=10.4, desc_size=9.5)
    s8.add_left_bar_strip(8.52, 4.10, 4.36, 1.18, "③ 温度缩放概率校准", "冻结参数后在 Softmax 前将 logits 除以 T = 1.4072 平滑过度自信概率（不改变排序），按 97% 召回锁定阈值 0.8436。", title_size=10.4, desc_size=9.4)

    # Compact Ref-Slide-2 metric box at bottom-right
    s8.add_metric_row(8.52, 5.42, 4.36, 0.42, "正常误报率（测试集）", "1.26%（误报 8 条）", bg=ICE_BG, left_color=PRIMARY, right_color=CRIMSON, size_pt=10.2)
    s8.add_metric_row(8.52, 5.90, 4.36, 0.40, "精确率 / 诈骗召回率", "96.65% / 93.15%", bg=STRIP_BG, left_color=INK, right_color=PRIMARY, size_pt=10.0)
    s8.add_metric_row(8.52, 6.36, 4.36, 0.40, "测试集 F1 / 准确率", "94.87% / 97.17%", bg=STRIP_BG, left_color=INK, right_color=INK, size_pt=10.0)
    slides.append(s8)

    # =========================================================================
    # [成员 4（鞠牧言）· 第四章 2/2] P09: EasyOCR + DistilBERT 两阶段方案与误差归因
    # =========================================================================
    s9 = SlideBuilder(9, total)
    s9.add_beihang_chrome(
        "EasyOCR + DistilBERT：两阶段与误差归因",
        "同一分类器接入手机截图后召回率骤降 7.26 个百分点，超过一半错误来自 OCR 字符畸变",
        [
            ("两阶段方案召回率由 ", False, WHITE),
            ("93.15% 跌至 85.89%", True, GOLD),
            ("，全部 36 条错误中 ", False, WHITE),
            ("19 条（52.78%）", True, GOLD),
            (" 为纯 OCR 诱导高危漏报", False, WHITE),
        ],
        section_tag="04",
    )

    # Left dashed panel: workflow + real OCR distortion table
    lx, ly, lw, lh = s9.add_dashed_panel(0.45, 1.42, 6.45, 5.34, "两阶段处理流程与典型 OCR 畸变漏报案例")
    s9.add_left_bar_strip(lx, ly + 0.04, lw, 0.68, "两阶段流水线", "手机截图 → EasyOCR 识字 → 正则过滤时间/电量/发件号 → 复用同一 DistilBERT、T = 1.4072 与阈值 0.8436。", bg=ICE_BG, title_size=10.0, desc_size=9.3)

    s9.add_table(
        lx, ly + 0.84, lw, 2.94,
        col_widths=[1.22, 1.95, 3.04],
        headers=["样本编号", "原文 → OCR 后概率", "字符畸变原因"],
        rows=[
            ["test_00105", "95.38% → 12.38%\n（高危漏报）", "深色截图下 $→S、7→z、/→l，金额与域名同时损坏，状态栏错识绕过清洗"],
            ["test_00295", "98.78% → 27.91%\n（高危漏报）", "细体短链 haste123.me/2xr 中 /2 粘连错识为 lz，网址结构被破坏"],
            ["test_00474", "97.22% → 47.17%\n（高危漏报）", "仿冒银行链接中 // 错识为 Il、/ 错识为 I，高危网址特征丢失"],
        ],
        font_size=9.3, header_size=9.6,
        aligns=["ctr", "ctr", "l"],
        row_weights=[0.85, 1.25, 1.15, 1.15],
        mono_cols=(0,),
    )

    s9.add_metric_row(lx, ly + 3.92, lw, 0.72, "漏报 17→35 条（+19 OCR 漏报，−1 偶发翻对；F1 92.21%）", "召回 -7.26%", bg=CRIMSON_BG, left_color=INK, right_color=CRIMSON, size_pt=9.6, left_ratio=0.79)

    # Right dashed panel: Error attribution bar chart + breakdown strips
    rx, ry, rw, rh = s9.add_dashed_panel(7.14, 1.42, 5.74, 5.34, "884 条测试集 36 条错误归因拆分")
    s9.add_image_fit(FIG_DIR / "error_attribution.png", rx, ry + 0.04, rw, 3.32, pad=0.04)
    s9.add_metric_row(rx, ry + 3.46, rw, 0.50, "纯 OCR 识别引入错误（全部为诈骗漏报）", "19 条 · 52.78%", bg=CRIMSON_BG, left_color=PRIMARY, right_color=CRIMSON, size_pt=10.2)
    s9.add_metric_row(rx, ry + 4.04, rw, 0.50, "分类器自身固有错误（16 漏报 + 1 误报）", "17 条 · 47.22%", bg=STRIP_BG, left_color=INK, right_color=BODY, size_pt=10.2)
    slides.append(s9)

    # =========================================================================
    # [成员 5（吴泽全）· 第五章 1/3] P10: 为什么选择 Qwen2.5-VL-3B
    # =========================================================================
    s10_sel = SlideBuilder(10, total)
    s10_sel.add_beihang_chrome(
        "VLM 选型：为什么选择 Qwen2.5-VL-3B",
        "在细字截屏辨识力、单卡 16 GB 训练部署显存与结构化 JSON 输出三者间取得最佳平衡",
        [
            ("选型结论：Qwen2.5-VL-3B 兼顾 ", False, WHITE),
            ("动态分辨率细字读图", True, GOLD),
            ("、", False, WHITE),
            ("单卡 LoRA 高效微调", True, GOLD),
            (" 与 ", False, WHITE),
            ("稳定结构化 JSON 输出", True, GOLD),
        ],
        section_tag="05",
    )

    tx, ty, tw, th = s10_sel.add_dashed_panel(0.45, 1.40, 12.43, 2.74, "主流开源视觉语言模型横向选型对比")
    s10_sel.add_table(
        tx, ty + 0.02, tw, th - 0.06,
        col_widths=[2.35, 1.72, 3.22, 2.86, 2.04],
        headers=["候选开源模型", "参数与显存占用", "分辨率机制与细字截屏阅读", "单卡 16 GB 微调与线上部署", "本课题综合适配度"],
        rows=[
            ["LLaVA-1.5 / 1.6 (7B)", "约 7B（~14 GB）", "固定方图 / 切块编码，细小网址与货币符号易模糊", "单卡微调显存紧张，推理吞吐偏低", "细字读图弱、显存高"],
            ["InternVL2.5-4B / 8B", "4B～8B（8～16 GB）", "多图块切分支持高分读字，但视觉 token 数量偏多", "预处理切块复杂，8B 难以单卡双模式部署", "适配复杂度与开销略高"],
            ["Qwen2.5-VL-7B-Instruct", "约 8.3B（~16.6 GB）", "原生动态分辨率，文档与细字理解能力强", "接近单卡 T4 / ZeroGPU 上限，耗时翻倍", "强但超出单卡高效预算"],
            ["Qwen2.5-VL-3B-Instruct\n（本项目选用）", "约 3.79B（~7.6 GB）", "原生动态分辨率 + 窗口注意力，细字 1:1 清晰", "单卡 T4/L4 流畅微调，单底座双模式复用", "精度、显存与速度最优"],
        ],
        font_size=9.2, header_size=9.5,
        aligns=["l", "ctr", "l", "l", "ctr"],
        highlight_row=3,
        highlight_bg=ICE_BG,
        highlight_color=CRIMSON,
        row_weights=[0.90, 1.05, 1.05, 1.05, 1.25],
    )

    s10_sel.add_left_bar_strip(
        0.45, 4.30, 6.08, 1.14,
        "① 原生动态分辨率，不拉伸手机截屏细字",
        "直接按 440 × H 手机截屏原始宽高比编码并配合 2D 位置编码，无需强制裁成正方形，完整保留 $、£、/ 与折行短链细节。",
        title_size=10.6, desc_size=9.6,
    )
    s10_sel.add_left_bar_strip(
        6.80, 4.30, 6.08, 1.14,
        "② 窗口注意力 + 2×2 合并，兼顾清晰度与速度",
        "视觉编码器以局部窗口注意力为主、辅以 4 层全局注意力，再经 2×2 空间合并压缩 4 倍序列，单张截图仅占约 160～180 个视觉位置。",
        title_size=10.6, desc_size=9.6,
    )
    s10_sel.add_left_bar_strip(
        0.45, 5.58, 6.08, 1.16,
        "③ 3.79B 体量适配单卡训练与线上并发复用",
        "在单张 Colab T4（15 GB）/ L4（24 GB）上可稳定完成 7,608 张全量 LoRA 微调；线上以单底座共享 PeftModel 支撑四模型同图对比。",
        bg=ICE_BG, title_size=10.6, desc_size=9.6,
    )
    s10_sel.add_left_bar_strip(
        6.80, 5.58, 6.08, 1.16,
        "④ 强化界面文字解析与原生 JSON 输出生态",
        "官方指令版重点增强了票据/界面文字识别与稳定 JSON 结构化输出，原生兼容 transformers 与 peft，方便复现与云端部署。",
        bg=ICE_BG, title_size=10.6, desc_size=9.6,
    )
    slides.append(s10_sel)

    # =========================================================================
    # [成员 5（吴泽全）· 第五章 2/3] P11: Qwen2.5-VL-3B 架构与零样本基线
    # =========================================================================
    s10 = SlideBuilder(11, total)
    s10.add_beihang_chrome(
        "VLM 方法：模型架构与零样本基线",
        "采用动态分辨率视觉语言模型直接读图，零样本基线过度预警严重需通过领域微调校准",
        [
            ("Qwen2.5-VL-3B 原生支持细字截屏直读，但零样本正常误报率高达 ", False, WHITE),
            ("25.63%（163/636）", True, GOLD),
            ("，必须进行监督微调", False, WHITE),
        ],
        section_tag="05",
    )

    ix, iy, iw, ih = s10.add_dashed_panel(0.45, 1.42, 7.92, 5.34, "Qwen2.5-VL-3B + LoRA 多模态网络架构")
    s10.add_image_fit(DOCS_FIG_DIR / "arch_qwen25vl_lora.png", ix, iy + 0.04, iw, ih - 0.08, pad=0.04)

    s10.add_solid_header(8.62, 1.42, 4.26, 0.42, "多模态架构要点与零样本评测")
    s10.add_left_bar_strip(8.62, 1.98, 4.26, 1.12, "① 动态视觉编码与像素预算", "约束像素 64×28²～200×28²，按 14×14 切块并融合窗口与全局注意力，无拉伸保留细字。", title_size=10.4, desc_size=9.5)
    s10.add_left_bar_strip(8.62, 3.22, 4.26, 1.12, "② 2×2 合并与语言解码器", "相邻 4 个视觉块合并为 1 个特征向量（约 160～180 位置），与提示词拼接自回归输出 JSON。", title_size=10.4, desc_size=9.5)
    s10.add_left_bar_strip(8.62, 4.46, 4.26, 1.06, "③ 零样本直接读图基线", "统一防诈系统提示词 + 贪心解码，可直接识别截图细字，但未微调前风控过严、正常误报偏高。", title_size=10.4, desc_size=9.5)

    s10.add_metric_row(8.62, 5.66, 4.26, 0.50, "零样本正常误报率", "25.63%（163 条）", bg=CRIMSON_BG, left_color=INK, right_color=CRIMSON, size_pt=10.2)
    s10.add_metric_row(8.62, 6.24, 4.26, 0.50, "零样本测试 F1 / 精确率", "62.77% / 53.56%", bg=STRIP_BG, left_color=INK, right_color=BODY, size_pt=10.0)
    slides.append(s10)

    # =========================================================================
    # [成员 5（吴泽全）· 第五章 3/3] P12: 监督数据、LoRA 微调与消融曲线
    # =========================================================================
    s11 = SlideBuilder(12, total)
    s11.add_beihang_chrome(
        "VLM 方法：监督数据、LoRA 与消融",
        "V2 精简短语监督推理提速近 3 倍，仅微调 0.98% 参数在第 2 轮即达到验证集最优",
        [
            ("V2 将验证集耗时由 ", False, WHITE),
            ("18 分 15 秒缩短至 6 分 16 秒（约 3×）", True, GOLD),
            ("，第 2 轮验证 F1 达 ", False, WHITE),
            ("95.91%", True, GOLD),
            ("、测试误报降至 ", False, WHITE),
            ("1.89%", True, GOLD),
        ],
        section_tag="05",
    )

    # Top-left dashed panel: V1 vs V2 table
    lx, ly, lw, lh = s11.add_dashed_panel(0.45, 1.40, 6.08, 2.22, "两版监督目标构造对比（100% 原文逐字截取）")
    s11.add_table(
        lx, ly + 0.02, lw, lh - 0.06,
        col_widths=[1.10, 2.42, 1.12, 1.20],
        headers=["版本", "依据字段（evidence）构造方式", "平均长度", "验证集耗时"],
        rows=[
            ["V1 对照", "短短信整句引用，长短信挑 2 条子句", "约 115 字符", "18 分 15 秒"],
            ["V2 推荐", "按链接/金额/威胁/诱导/机构提取 2～4 条原词", "约 30 字符", "6 分 16 秒\n（提速约 3×）"],
        ],
        font_size=9.2, header_size=9.5,
        aligns=["ctr", "l", "ctr", "ctr"],
        highlight_row=1,
        highlight_bg=ICE_BG,
        highlight_color=CRIMSON,
        row_weights=[0.88, 1.12, 1.32],
    )

    # Top-right dashed panel: LoRA strategy & loss
    rx, ry, rw, rh = s11.add_dashed_panel(6.77, 1.40, 6.11, 2.22, "LoRA 参数高效微调与回复区损失计算")
    s11.add_left_bar_strip(rx, ry + 0.04, rw, 0.74, "低秩适配与优化器", "冻结视觉编码器与语言主干，在注意力与前馈线性层插入 LoRA（r = 16, α = 32），仅训练 0.98% 参数（37.15M）；AdamW lr = 2e-4，等效批大小 16。", title_size=10.0, desc_size=9.1)
    s11.add_left_bar_strip(rx, ry + 0.86, rw, 0.72, "仅在目标回复区计算交叉熵损失", "将系统提示、图像特征、用户问题与补齐位标签置为 -100，损失仅在目标 JSON 回复及结束符上反向传播。", bg=ICE_BG, title_size=10.0, desc_size=9.1)

    # Bottom dashed panel: Training curve + per-epoch metric rows (Ref Slide 2 style!)
    bx, by, bw, bh = s11.add_dashed_panel(0.45, 3.76, 12.43, 3.02, "V2 精简短语 3 轮训练损失与 854 条真实验证集逐轮消融")
    s11.add_image_fit(FIG_DIR / "lora_training_curve.png", bx, by + 0.02, 8.35, bh - 0.04, pad=0.03)

    mx = bx + 8.50
    mw = bw - 8.50
    s11.add_metric_row(mx, by + 0.06, mw, 0.44, "V2 · 第 1 轮 验证 F1", "94.58%", bg=STRIP_BG, left_color=INK, right_color=BODY, size_pt=10.0)
    s11.add_metric_row(mx, by + 0.56, mw, 0.48, "V2 · 第 2 轮（最优早停）", "95.91%", bg=ICE_BG, left_color=PRIMARY, right_color=CRIMSON, size_pt=10.4)
    s11.add_metric_row(mx, by + 1.10, mw, 0.44, "V2 · 第 3 轮 验证 F1", "95.52%", bg=STRIP_BG, left_color=INK, right_color=BODY, size_pt=10.0)
    s11.add_metric_row(mx, by + 1.60, mw, 0.44, "V1（5 轮）第 2 轮峰值", "96.00%", bg=STRIP_BG, left_color=MUTED, right_color=BODY, size_pt=9.8)
    note11 = _para([("两版均在第 2 轮达到验证最优；V2 将测试集误报由 V1 的 2.83% 降至 1.89%。", 9.2, False, BODY, FONT_SANS)], space_after_pt=0, line_pct=118000)
    s11.add_textbox(mx + 0.04, by + 2.08, mw - 0.08, 0.36, note11, pad_lr=0, pad_tb=0)
    slides.append(s11)

    # =========================================================================
    # [成员 6（朱明亮）· 第六章 1/2] P13: 五组方案全量测试对比与分类别召回
    # =========================================================================
    s12 = SlideBuilder(13, total)
    s12.add_beihang_chrome(
        "效果评测：五组方案全量测试对比",
        "端到端 LoRA VLM v2 在 884 条盲测中全面领先两阶段 OCR，微调模型挽回 94.74% 的 OCR 漏报",
        [
            ("LoRA VLM v2 正常误报降至 ", False, WHITE),
            ("1.89%", True, GOLD),
            ("，银行 / 中奖 / 投资 / 礼品卡 ", False, WHITE),
            ("100% 召回", True, GOLD),
            ("，微调 VLM 挽回 ", False, WHITE),
            ("18 / 19（94.74%）", True, GOLD),
            (" OCR 漏报", False, WHITE),
        ],
        section_tag="06",
    )

    tx, ty, tw, th = s12.add_dashed_panel(0.45, 1.38, 12.43, 2.54, "884 条统一真实测试集全量评测总表")
    s12.add_table(
        tx, ty + 0.02, tw, th - 0.06,
        col_widths=[3.18, 1.35, 1.25, 1.25, 1.20, 1.15, 1.18, 1.63],
        headers=["模型方法", "输入模态", "诈骗召回 ↑", "正常误报 ↓", "精确率 ↑", "F1 ↑", "准确率 ↑", "原图依据"],
        rows=[
            ["n-gram + 逻辑回归（轻量基线）", "原始文本", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "否"],
            ["DistilBERT（专用深度基线）", "原始文本", "93.15%", "1.26%", "96.65%", "94.87%", "97.17%", "否"],
            ["EasyOCR + DistilBERT（两阶段）", "同一批截图", "85.89%", "0.16%", "99.53%", "92.21%", "95.93%", "否"],
            ["Zero-shot VLM（零样本基线）", "同一批截图", "75.81%", "25.63%", "53.56%", "62.77%", "74.77%", "是"],
            ["LoRA VLM v2（精简短语·推荐）", "同一批截图", "93.15%", "1.89%", "95.06%", "94.09%", "96.72%", "是（精简短语）"],
            ["LoRA VLM v1（整句引用·对照）", "同一批截图", "97.58%", "2.83%", "93.08%", "95.28%", "97.29%", "是（整句引用）"],
        ],
        font_size=9.1, header_size=9.4,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=4,
        highlight_bg=ICE_BG,
        highlight_color=CRIMSON,
        row_weights=[0.95, 1.0, 1.0, 1.0, 1.0, 1.05, 1.0],
    )

    lx, ly, lw, lh = s12.add_dashed_panel(0.45, 4.04, 6.10, 2.74, "五组方案召回率、F1 与误报率对比")
    s12.add_image_fit(FIG_DIR / "metrics_comparison.png", lx, ly + 0.02, lw, lh - 0.04, pad=0.03)

    rx, ry, rw, rh = s12.add_dashed_panel(6.78, 4.04, 6.10, 2.74, "分诈骗类别测试集召回率对比（4 类 100%）")
    s12.add_image_fit(FIG_DIR / "per_type_recall.png", rx, ry + 0.02, rw, rh - 0.04, pad=0.03)
    slides.append(s12)

    # =========================================================================
    # [成员 6（朱明亮）· 第六章 2/2] P14: 在线交互系统展示（图片 + 短信文字双模态）
    # =========================================================================
    s13 = SlideBuilder(14, total)
    s13.add_beihang_chrome(
        "在线交互防诈系统展示（截图 + 短信文字双模态）",
        "支持图片截图识别与纯文本短信判断双模式，内置 9 组代表性样例标答核验与原始输出透明展示",
        [
            ("在线体验：", False, WHITE),
            ("huggingface.co/spaces/brightml/check-with-us", True, GOLD),
            ("   ｜   源码：", False, WHITE),
            ("github.com/primeszml/DL_group_homework", True, WHITE),
        ],
        section_tag="06",
    )

    ix1, iy1, iw1, ih1 = s13.add_dashed_panel(0.45, 1.42, 4.46, 5.34, "图片模式：四模型同图对比（9 张样例图）")
    s13.add_image_fit(FIG_DIR / "web_demo_compare.png", ix1, iy1 + 0.04, iw1, ih1 - 0.08, pad=0.03)

    ix2, iy2, iw2, ih2 = s13.add_dashed_panel(5.05, 1.42, 3.68, 5.34, "文字模式：短信文字判断（9 条样例）")
    s13.add_image_fit(FIG_DIR / "web_demo_text.png", ix2, iy2 + 0.04, iw2, ih2 - 0.08, pad=0.03)

    s13.add_solid_header(8.92, 1.42, 3.96, 0.42, "核心交互功能与团队分工")
    s13.add_left_bar_strip(8.92, 1.98, 3.96, 0.98, "① 图片 + 短信文字双模态", "图片页支持单测与四模型同图对比；文字页默认 n-gram + DistilBERT 双模型并行判断。", title_size=10.2, desc_size=9.3)
    s13.add_left_bar_strip(8.92, 3.06, 3.96, 0.98, "② 9 组代表性样例与标答核验", "涵盖银行、快递 OCR 漏报、政府、中奖、投资及银行防诈提醒等 6 诈 3 正常样例，自动核验标答。", title_size=10.2, desc_size=9.2)
    s13.add_left_bar_strip(8.92, 4.14, 3.96, 0.94, "③ 原始输出透明展示", "直接呈现未经修饰的线性得分、logits 或模型原始 JSON 回复，便于人工复核。", title_size=10.2, desc_size=9.3)

    div_xml = (
        _para([("6 人小组分工（每人 1 章报告 · 共 14 页 PPT）", 9.4, True, PRIMARY, FONT_SERIF)], space_after_pt=2.5, line_pct=112000)
        + _para([("章力文（背景数据） · 刘沛岩（产品调研）", 8.8, False, INK, FONT_SANS)], space_after_pt=1.8, line_pct=114000)
        + _para([("李欣怡（n-gram） · 鞠牧言（DistilBERT）", 8.8, False, INK, FONT_SANS)], space_after_pt=1.8, line_pct=114000)
        + _para([("吴泽全（VLM） · 朱明亮（评测统稿）", 8.8, False, INK, FONT_SANS)], space_after_pt=3.0, line_pct=114000)
        + _para([("huggingface.co/spaces/brightml/check-with-us", 8.4, True, PRIMARY, FONT_MONO)], space_after_pt=0, line_pct=110000)
    )
    s13.add_rect(8.92, 5.22, 3.96, 1.54, fill=ICE_BG, line_color=BORDER_BLUE, line_pt=0.8, body_xml=div_xml, pad_lr=0.12, pad_tb=0.08, valign="ctr")
    s13.add_rect(8.92, 5.22, 0.065, 1.54, fill=PRIMARY)
    slides.append(s13)

    return slides


def write_pptx(slides: Sequence[SlideBuilder], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(slides)

    slide_overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
        f"{slide_overrides}"
        "</Types>"
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        "</Relationships>"
    )

    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="screen16x9"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        "</p:presentation>"
    )
    pres_rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
    ] + [
        f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, n + 1)
    ]
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(pres_rels_items)}'
        "</Relationships>"
    )

    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld><p:spTree>"
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        "</p:sldMaster>"
    )
    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        "</Relationships>"
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
        "</p:sldLayout>"
    )
    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        "</Relationships>"
    )
    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="BeihangAcademic">'
        "<a:themeElements>"
        '<a:clrScheme name="BeihangAcademic">'
        '<a:dk1><a:srgbClr val="1E293B"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="154E91"/></a:dk2><a:lt2><a:srgbClr val="F3F6FB"/></a:lt2>'
        '<a:accent1><a:srgbClr val="154E91"/></a:accent1><a:accent2><a:srgbClr val="3B6EA5"/></a:accent2>'
        '<a:accent3><a:srgbClr val="C62828"/></a:accent3><a:accent4><a:srgbClr val="0F766E"/></a:accent4>'
        '<a:accent5><a:srgbClr val="FDE047"/></a:accent5><a:accent6><a:srgbClr val="E8F0FA"/></a:accent6>'
        '<a:hlink><a:srgbClr val="154E91"/></a:hlink><a:folHlink><a:srgbClr val="0E3B70"/></a:folHlink>'
        "</a:clrScheme>"
        '<a:fontScheme name="BeihangAcademic">'
        f'<a:majorFont><a:latin typeface="{FONT_SERIF}"/><a:ea typeface="{FONT_SERIF}"/><a:cs typeface="{FONT_SERIF}"/></a:majorFont>'
        f'<a:minorFont><a:latin typeface="{FONT_SANS}"/><a:ea typeface="{FONT_SANS}"/><a:cs typeface="{FONT_SANS}"/></a:minorFont>'
        "</a:fontScheme>"
        '<a:fmtScheme name="BeihangAcademic">'
        '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="28575"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        "</a:fmtScheme>"
        "</a:themeElements>"
        "</a:theme>"
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
        zf.writestr("ppt/theme/theme1.xml", theme_xml)

        written_media = set()
        for idx, sld in enumerate(slides, start=1):
            zf.writestr(f"ppt/slides/slide{idx}.xml", sld.to_slide_xml())
            zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", sld.to_rels_xml())
            for media_name, src_path in sld.media_files:
                if media_name not in written_media:
                    zf.write(src_path, f"ppt/media/{media_name}")
                    written_media.add(media_name)


def main() -> None:
    slides = build_slides()
    write_pptx(slides, OUT_PPTX)
    print(f"[OK] Built editable {len(slides)}-slide PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
