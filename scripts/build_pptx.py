"""Build a 14-slide, 16:9 widescreen, natively editable OpenXML `.pptx` presentation.

Matches the 8-part classroom presentation outline:
  0. Cover (P01)
  1. Needs Research & Existing Products (P02)
  2. Traditional Methods: Data Split & Processing (P03)
  3. n-gram Baseline: Method & Results (P04-P05)
  4. DistilBERT Fine-tuning: Architecture, Text Results & OCR Bottleneck (P06-P08)
  5. VLM LoRA Fine-tuning: Selection/Arch, SFT Data V1->V2, Strategy/Loss, Results (P09-P12)
  6. Web App Showcase (P13)
  7. Closing / Summary / Division / Q&A (P14)

Zero external pip dependencies (Python stdlib zipfile + XML + Pillow for exact
image aspect ratios), ensuring full editability in PowerPoint, WPS, Keynote, and LibreOffice.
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

FONT_MAIN = "Noto Sans CJK SC"
FONT_MONO = "DejaVu Sans Mono"

# Palette
NAVY = "1E3A8A"
NAVY_DARK = "0F172A"
NAVY_PANEL = "172554"
BLUE = "2563EB"
SKY_BG = "EFF6FF"
SKY_BORDER = "BFDBFE"
SLATE_BG = "F8FAFC"
SLATE_CHIP = "E2E8F0"
WHITE = "FFFFFF"
BORDER = "CBD5E1"
INK = "0F172A"
BODY = "334155"
MUTED = "64748B"
EMERALD = "059669"
EMERALD_BG = "ECFDF5"
EMERALD_BORDER = "6EE7B7"
RED = "DC2626"
RED_BG = "FEF2F2"
RED_BORDER = "FCA5A5"
AMBER = "D97706"
AMBER_BG = "FFFBEB"
AMBER_BORDER = "FCD34D"
INDIGO = "4F46E5"
INDIGO_BG = "EEF2FF"
INDIGO_BORDER = "C7D2FE"


def in_emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _rpr(
    size_pt: float = 12.5,
    bold: bool = False,
    italic: bool = False,
    color: str = BODY,
    font: str = FONT_MAIN,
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
    line_pct: int = 118000,
) -> str:
    sb = f'<a:spcBef><a:spcPts val="{int(round(space_before_pt * 100))}"/></a:spcBef>' if space_before_pt > 0 else ""
    sa = f'<a:spcAft><a:spcPts val="{int(round(space_after_pt * 100))}"/></a:spcAft>' if space_after_pt > 0 else ""
    ln = f'<a:lnSpc><a:spcPct val="{line_pct}"/></a:lnSpc>'
    r_xml = [
        f"<a:r>{_rpr(sz, bold, False, color, font)}<a:t>{escape(txt)}</a:t></a:r>"
        for txt, sz, bold, color, font in runs
    ]
    return f'<a:p><a:pPr algn="{align}">{ln}{sb}{sa}</a:pPr>{"".join(r_xml)}</a:p>'


def _bullets(
    items: Sequence[Tuple[str, str]],
    size_pt: float = 11.0,
    accent_color: str = NAVY,
    space_after: float = 4.5,
    line_pct: int = 120000,
) -> str:
    paras = []
    for lead, rest in items:
        runs: List[Tuple[str, float, bool, str, str]] = [("▸\u00A0", size_pt, True, accent_color, FONT_MAIN)]
        if lead:
            runs.append((lead, size_pt, True, INK, FONT_MAIN))
        if rest:
            runs.append((rest, size_pt, False, BODY, FONT_MAIN))
        paras.append(_para(runs, align="l", space_after_pt=space_after, line_pct=line_pct))
    return "".join(paras)


@dataclass
class SlideBuilder:
    index: int
    total: int
    bg_color: str = SLATE_BG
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
        rounded: bool = False,
        adj: int = 6000,
        body_xml: str = "",
        pad_lr: float = 0.12,
        pad_tb: float = 0.07,
        valign: str = "t",
    ) -> None:
        sid = self.next_id()
        geom = "roundRect" if rounded else "rect"
        avlst = f'<a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst>' if rounded else "<a:avLst/>"
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if line_color:
            lw = int(round(line_pt * 12700))
            ln_xml = f'<a:ln w="{lw}"><a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill></a:ln>'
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

    def add_arrow_right(self, x: float, y: float, w: float, h: float, fill: str = BLUE) -> None:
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

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        body_xml: str,
        pad_lr: float = 0.04,
        pad_tb: float = 0.02,
        valign: str = "t",
    ) -> None:
        self.add_rect(
            x, y, w, h, fill=None, line_color=None, rounded=False, body_xml=body_xml,
            pad_lr=pad_lr, pad_tb=pad_tb, valign=valign
        )

    def add_pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        fill: str = BLUE,
        text_color: str = WHITE,
        size_pt: float = 10.0,
    ) -> None:
        body = _para([(text, size_pt, True, text_color, FONT_MAIN)], align="ctr", space_after_pt=0, line_pct=100000)
        self.add_rect(
            x, y, w, h, fill=fill, line_color=None, rounded=True, adj=45000,
            body_xml=body, pad_lr=0.05, pad_tb=0.02, valign="ctr"
        )

    def add_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body_xml: str,
        accent: str = BLUE,
        bg: str = WHITE,
        border: str = BORDER,
        title_size: float = 12.5,
        title_color: Optional[str] = None,
        body_offset_y: float = 0.40,
    ) -> None:
        self.add_rect(x, y, w, h, fill=bg, line_color=border, line_pt=1.0, rounded=True, adj=3200)
        self.add_rect(x + 0.02, y + 0.09, 0.065, h - 0.18, fill=accent, line_color=None, rounded=True, adj=30000)
        tc = title_color or accent
        t_xml = _para([(title, title_size, True, tc, FONT_MAIN)], align="l", space_after_pt=1, line_pct=110000)
        self.add_textbox(x + 0.15, y + 0.08, w - 0.22, 0.34, t_xml, pad_lr=0.02, pad_tb=0.0)
        self.add_textbox(x + 0.15, y + body_offset_y, w - 0.24, h - body_offset_y - 0.06, body_xml, pad_lr=0.02, pad_tb=0.0)

    def add_kpi_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        value: str,
        label: str,
        sub: str = "",
        accent: str = BLUE,
        bg: str = WHITE,
        border: str = BORDER,
        dark: bool = False,
    ) -> None:
        self.add_rect(x, y, w, h, fill=bg, line_color=border, line_pt=1.0, rounded=True, adj=4500)
        self.add_rect(x + 0.02, y + 0.10, 0.065, h - 0.20, fill=accent, line_color=None, rounded=True, adj=30000)
        val_color = WHITE if dark else accent
        lbl_color = "E2E8F0" if dark else INK
        sub_color = "94A3B8" if dark else MUTED
        paras = [
            _para([(value, 22.0 if not dark else 23.0, True, val_color, FONT_MAIN)], align="l", space_after_pt=1.5, line_pct=102000),
            _para([(label, 10.5, True, lbl_color, FONT_MAIN)], align="l", space_after_pt=1.0, line_pct=110000),
        ]
        if sub:
            paras.append(_para([(sub, 9.2, False, sub_color, FONT_MAIN)], align="l", space_after_pt=0, line_pct=110000))
        self.add_textbox(x + 0.16, y + 0.06, w - 0.22, h - 0.10, "".join(paras), pad_lr=0.02, pad_tb=0.0, valign="ctr")

    def add_image_fit(
        self,
        img_path: Path,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        frame_border: Optional[str] = BORDER,
        frame_bg: Optional[str] = WHITE,
        pad: float = 0.04,
    ) -> None:
        if frame_bg or frame_border:
            self.add_rect(box_x, box_y, box_w, box_h, fill=frame_bg, line_color=frame_border, line_pt=0.9, rounded=True, adj=2200)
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
        font_size: float = 10.0,
        header_size: float = 10.5,
        aligns: Optional[Sequence[str]] = None,
        highlight_row: Optional[int] = None,
        highlight_bg: str = EMERALD_BG,
        highlight_color: str = EMERALD,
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
            border_c: str = BORDER,
            font: str = FONT_MAIN,
        ) -> str:
            borders = (
                f'<a:lnL w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnL>'
                f'<a:lnR w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnR>'
                f'<a:lnT w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnT>'
                f'<a:lnB w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnB>'
            )
            p_xml = _para([(text, sz, bold, fg, font)], align=al, space_after_pt=0, line_pct=112000)
            return (
                f"<a:tc>"
                f'<a:txBody><a:bodyPr wrap="square" anchor="ctr"/><a:lstStyle/>{p_xml}</a:txBody>'
                f'<a:tcPr marL="60000" marR="60000" marT="34000" marB="34000" anchor="ctr">'
                f"{borders}"
                f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
                f"</a:tcPr>"
                f"</a:tc>"
            )

        trs = []
        hdr_cells = []
        for idx, htxt in enumerate(headers):
            al = aligns[idx] if aligns and idx < len(aligns) else "ctr"
            hdr_cells.append(cell_xml(htxt, NAVY, WHITE, header_size, True, al, NAVY))
        trs.append(f'<a:tr h="{row_hs[0]}">{"".join(hdr_cells)}</a:tr>')

        for r_idx, row in enumerate(rows):
            is_hi = highlight_row is not None and r_idx == highlight_row
            bg = highlight_bg if is_hi else (WHITE if r_idx % 2 == 0 else "F1F5F9")
            cells = []
            for c_idx, val in enumerate(row):
                al = aligns[c_idx] if aligns and c_idx < len(aligns) else "l"
                if is_hi:
                    fg = NAVY_DARK if c_idx == 0 else highlight_color
                else:
                    fg = INK if c_idx == 0 else BODY
                fnt = FONT_MONO if c_idx in mono_cols else FONT_MAIN
                cells.append(cell_xml(val, bg, fg, font_size, is_hi or c_idx == 0, al, BORDER, fnt))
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

    def add_chrome(self, section: str, title: str, subtitle: str = "") -> None:
        self.add_rect(0.0, 0.0, 13.333, 0.085, fill=NAVY)
        self.add_pill(0.55, 0.22, 2.55, 0.30, section, fill=SKY_BG, text_color=BLUE, size_pt=9.8)
        t_xml = _para([(title, 20.5, True, NAVY, FONT_MAIN)], align="l", space_after_pt=0, line_pct=108000)
        self.add_textbox(3.22, 0.17, 9.56, 0.42, t_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")
        if subtitle:
            s_xml = _para([(subtitle, 11.0, False, MUTED, FONT_MAIN)], align="l", space_after_pt=0, line_pct=108000)
            self.add_textbox(0.55, 0.62, 12.23, 0.26, s_xml, pad_lr=0.0, pad_tb=0.0)
            div_y = 0.93
        else:
            div_y = 0.68
        self.add_rect(0.55, div_y, 12.23, 0.02, fill=SKY_BORDER)
        self.add_rect(0.55, 7.08, 12.23, 0.015, fill=BORDER)
        f_left = _para(
            [("Check With Us · 面向老年人与家属的多模态诈骗信息识别", 8.8, False, MUTED, FONT_MAIN)],
            align="l", space_after_pt=0
        )
        f_right = _para(
            [(f"{self.index:02d} / {self.total:02d}", 9.5, True, BLUE, FONT_MAIN)],
            align="r", space_after_pt=0
        )
        self.add_textbox(0.55, 7.12, 8.8, 0.26, f_left, pad_lr=0, pad_tb=0)
        self.add_textbox(11.3, 7.12, 1.48, 0.26, f_right, pad_lr=0, pad_tb=0)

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
    # SLIDE 1: 0 · 开始页 (Cover)
    # =========================================================================
    s1 = SlideBuilder(1, total, bg_color=NAVY_DARK)
    s1.add_rect(0.0, 0.0, 0.20, 7.5, fill=BLUE)
    s1.add_rect(0.20, 0.0, 9.35, 7.5, fill=NAVY)
    s1.add_rect(9.55, 0.0, 3.783, 7.5, fill=NAVY_PANEL)
    s1.add_rect(0.20, 0.0, 0.07, 7.5, fill=EMERALD)

    s1.add_pill(0.80, 0.72, 4.35, 0.36, "研究生《深度学习基础》大作业 · 选题一", fill=BLUE, text_color=WHITE, size_pt=11.0)

    title_xml = (
        _para([("Check With Us", 42.0, True, WHITE, FONT_MAIN)], space_after_pt=6, line_pct=105000)
        + _para([("面向老年人与家属的多模态诈骗信息识别", 24.5, True, "DBEAFE", FONT_MAIN)], space_after_pt=14, line_pct=115000)
        + _para(
            [("从轻量文本基线（n-gram / DistilBERT）到两阶段（EasyOCR + DistilBERT）再到端到端 Qwen2.5-VL-3B LoRA 精简短语微调的完整实验闭环", 12.5, False, "BFDBFE", FONT_MAIN)],
            space_after_pt=0, line_pct=135000,
        )
    )
    s1.add_textbox(0.80, 1.38, 8.30, 3.25, title_xml)

    # Progression pills on cover
    step_pills = [
        ("① n-gram + LR (1.1 MB)", "1D4ED8"),
        ("② DistilBERT 校准微调", "0F766E"),
        ("③ EasyOCR 误差归因", "B45309"),
        ("④ Qwen2.5-VL-3B LoRA v2", EMERALD),
    ]
    px = 0.80
    for txt, col in step_pills:
        pw = 1.98 if "LoRA" not in txt else 2.24
        s1.add_pill(px, 4.68, pw, 0.36, txt, fill=col, text_color=WHITE, size_pt=9.6)
        px += pw + 0.12

    # Bottom info card on cover
    meta_xml = (
        _para([("汇报小组成员：", 11.5, True, "93C5FD", FONT_MAIN), ("成员 1 ～ 成员 5（待填）   ｜   5 人小组 · 各占 20%", 11.5, False, WHITE, FONT_MAIN)], space_after_pt=5, line_pct=120000)
        + _para([("开源仓库：", 10.5, True, "93C5FD", FONT_MAIN), ("github.com/primeszml/DL_group_homework", 10.5, False, "E2E8F0", FONT_MONO)], space_after_pt=4, line_pct=118000)
        + _para([("在线演示：", 10.5, True, "93C5FD", FONT_MAIN), ("huggingface.co/spaces/brightml/check-with-us", 10.5, False, "6EE7B7", FONT_MONO)], space_after_pt=0, line_pct=118000)
    )
    s1.add_rect(0.80, 5.42, 8.30, 1.32, fill="1E293B", line_color="334155", line_pt=1.0, rounded=True, adj=4000, body_xml=meta_xml, pad_lr=0.20, pad_tb=0.14, valign="ctr")

    # Right dark panel: 4 KPI cards
    s1.add_textbox(
        9.88, 0.65, 3.15, 0.38,
        _para([("884 条真实测试集核心结果", 12.0, True, "93C5FD", FONT_MAIN)], align="l", space_after_pt=0),
    )
    kpis_cover = [
        ("94.09%", "LoRA VLM v2 测试集 F1", "v1 全句证据版达 95.28%", EMERALD),
        ("1.89%", "正常短信误报率 FPR", "较零样本 25.63% 压降 93%", BLUE),
        ("95.45%", "OCR 漏报端到端挽救率", "21 / 22 条 OCR 错漏截屏被拦回", AMBER),
        ("100.0%", "结构化 JSON 合规输出", "3× 推理提速 · 原图高危短语", "38BDF8"),
    ]
    ky = 1.18
    for val, lbl, sub, acc in kpis_cover:
        s1.add_kpi_box(9.88, ky, 3.05, 1.30, val, lbl, sub, accent=acc, bg="1E293B", border="334155", dark=True)
        ky += 1.46
    slides.append(s1)

    # =========================================================================
    # SLIDE 2: 1 · 需求调研与现有产品 (1 页)
    # =========================================================================
    s2 = SlideBuilder(2, total)
    s2.add_chrome(
        "01 · 需求调研与现有产品",
        "老年防诈核心痛点与现有产品竞品对比",
        "围绕老年群体「截屏发微信问子女」的真实求助场景，兼顾高召回拦截、低误报打扰与直观风险解释",
    )

    # Left top card: Scenarios
    s2_c1 = _bullets(
        [
            ("高发诈骗形态：", "仿冒银行异常扣款/冻结通知、虚假快递关税费、冒充亲友/客服、中奖与投资引流短链。"),
            ("真实求助痛点：", "老年人通常不会复制短信文本，而是直接截屏发给子女询问「这是真的吗」，纯文本工具门槛高。"),
            ("信息过载与信任难：", "只弹「高风险」二分类标签缺乏说服力，必须把原图中的可疑链接、金额与紧迫话术直接圈出。"),
        ],
        size_pt=10.6, accent_color=RED, space_after=5.0,
    )
    s2.add_card(0.55, 1.08, 5.05, 2.52, "老年群体业务场景与核心痛点", s2_c1, accent=RED, bg=WHITE, border=BORDER)

    # Left bottom card: Trade-offs
    s2_c2 = _bullets(
        [
            ("召回 vs 误报：", "漏报一条高危诈骗可能造成大额损失；误报过多则引发「狼来了」效应导致长辈关闭防护。"),
            ("端侧轻量 vs 多模态直读：", "纯文本模型可缩至 ~1.1 MB；面对手机截屏需避免两阶段 OCR 错字传导。"),
            ("严格输出格式与证据保真：", "要求输出结构化 JSON，且证据必须逐字出自原图，杜绝大模型编造幻觉。"),
        ],
        size_pt=10.6, accent_color=BLUE, space_after=5.0,
    )
    s2.add_card(0.55, 3.74, 5.05, 2.22, "系统设计三大核心权衡", s2_c2, accent=BLUE, bg=WHITE, border=BORDER)

    # Right: Competitor Table
    s2.add_textbox(
        5.82, 1.04, 6.96, 0.30,
        _para([("现有防诈产品与本项目方案横评", 12.2, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s2.add_table(
        5.82, 1.38, 6.96, 4.58,
        col_widths=[1.44, 1.24, 1.88, 2.40],
        headers=["产品 / 方案", "输入形态", "核心技术路线", "主要局限 / 本项目优势"],
        rows=[
            ["国家反诈中心", "来电 / 短信 / App", "公安黑名单库 + 规则上报预警", "覆盖全面，但对变种英文/新型短链文本缺少逐词解释"],
            ["iOS / Android\n系统过滤", "系统原生短信", "关键词规则 + 运营商黑白名单", "无法识别微信/社交软件截图，拦截理由不透明"],
            ["Truecaller 等\n来电拦截", "号码 + 短信文本", "众包号码标记 + 浅层文本过滤", "高度依赖号码历史库，新注册虚拟号易漏放"],
            ["原 Check With Us\n(开源参考项目)", "纯文本 SMS", "iOS 25 MB 限制下端侧 n-gram", "仅处理原始纯文本，不支持截图直读与语义级短语解释"],
            ["本项目 Check With Us\n(多模态升级版)", "纯文本 + 手机截图", "文本基线 → OCR 两阶段 → 端到端 LoRA VLM", "直接读原图规避 OCR 错字；输出 2~4 条原图高危短语，FPR 仅 1.89%"],
        ],
        font_size=9.4, header_size=10.0,
        aligns=["l", "ctr", "l", "l"],
        highlight_row=4,
        row_weights=[0.90, 1.0, 1.0, 1.0, 1.05, 1.15],
    )

    # Bottom positioning strip
    pos_xml = _para(
        [
            ("项目定位与研究路线：", 11.2, True, NAVY, FONT_MAIN),
            ("在同一套 100% 真实短信测试集（n=884）上构建「n-gram 轻量基线 → DistilBERT 语义微调 → EasyOCR+DistilBERT 两阶段 → Qwen2.5-VL-3B LoRA 端到端」四级对照实验，用数据定量验证端到端多模态防诈的必要性与落地价值。", 10.8, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=122000,
    )
    s2.add_rect(0.55, 6.12, 12.23, 0.80, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3500, body_xml=pos_xml, pad_lr=0.18, pad_tb=0.10, valign="ctr")
    slides.append(s2)

    # =========================================================================
    # SLIDE 3: 2 · 传统方法：数据划分与数据处理 (1 页)
    # =========================================================================
    s3 = SlideBuilder(3, total)
    s3.add_chrome(
        "02 · 数据划分与数据处理",
        "多源混合数据划分、防泄漏清洗与防作弊截图渲染",
        "整合 6 大来源共 9,346 条样本，严格保证 val / test 为 100% 真实短信且与训练集无近重复泄漏",
    )

    # Left Top: Split table
    s3.add_textbox(
        0.55, 1.02, 6.45, 0.26,
        _para([("数据集四划分统计（统一 sample_id 贯穿文本与截图五组模型）", 11.6, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s3.add_table(
        0.55, 1.32, 6.45, 2.42,
        col_widths=[0.82, 0.68, 1.18, 2.42, 1.35],
        headers=["划分", "样本数", "正常 / 诈骗", "主要来源构成", "核心用途"],
        rows=[
            ["train", "7,608", "5111 / 2497 (32.8%)", "Mendeley/Clove/AITL/NCSU + 455合成 + UCI", "全部基线与 LoRA 训练"],
            ["val", "854", "635 / 219 (25.6%)", "100% 真实 (Mendeley 654·NCSU 168·UCI 32)", "校准 / 阈值 / 早停"],
            ["test", "884", "636 / 248 (28.1%)", "100% 真实 (Mendeley 665·NCSU 192·UCI 27)", "五组终评 + 误差归因"],
            ["probe", "85", "30 / 55 (64.7%)", "多场景人工构造压力样本", "长尾与边界泛化探测"],
        ],
        font_size=8.6, header_size=9.4,
        aligns=["ctr", "ctr", "ctr", "l", "l"],
        highlight_row=2, highlight_bg=SKY_BG, highlight_color=NAVY,
        row_weights=[0.85, 1.10, 1.10, 1.10, 0.85],
    )

    # Left Bottom: Data governance card
    s3_gov = _bullets(
        [
            ("跨划分防数据泄漏：", "采用字符 5-gram Jaccard 相似度进行跨 train / val / test 近重复过滤，防止相似模板同时落入训练与测试集导致虚高指标。"),
            ("验证/测试零合成原则：", "455 条合成样本（补齐 investment / gift_card / impostor 长尾）仅允许进入 train；val (854) 与 test (884) 保持 100% 真实短信。"),
            ("细粒度 7 类诈骗标签：", "在 test 中细分 other (105)、delivery (35)、prize (34)、bank_alert (34)、impostor (32)、investment (6)、gift_card (2)，支撑按类召回审计。"),
        ],
        size_pt=10.1, accent_color=NAVY, space_after=4.2,
    )
    s3.add_card(0.55, 4.18, 6.45, 2.74, "数据清洗、去重防泄漏与标注规范", s3_gov, accent=NAVY, bg=WHITE, border=BORDER)

    # Right Top: Rendering card
    s3_ren = _bullets(
        [
            ("防作弊确定性派发：", "使用 SHA-256(seed:sample_id) 独立随机分配三套手机主题（iOS Light / iOS Dark / Android Light）、发件号码与状态栏时间，与 label 严格独立，彻底消除视觉捷径。"),
            ("高保真排版与防溢出：", "固定 440px 宽度与动态气泡高度，对超长钓鱼 URL 实施字符级强制折行，确保文字完整清晰可被 OCR 与 VLM 读取。"),
        ],
        size_pt=10.3, accent_color=EMERALD, space_after=4.5,
    )
    s3.add_card(7.20, 1.08, 5.58, 2.38, "真实短信 → 手机截图渲染管线", s3_ren, accent=EMERALD, bg=WHITE, border=BORDER)

    # Right Bottom: 3 real screenshots gallery
    s3.add_textbox(
        7.20, 3.58, 5.58, 0.28,
        _para([("真实渲染样本预览（主题与真假标签完全独立）", 11.2, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    shots = [
        (EX_DIR / "scam_impostor_test_00005.png", "浅色主题 · 仿冒诈骗\n(test_00005)", RED),
        (EX_DIR / "scam_ocr_rescued_test_00105.png", "深色主题 · OCR 漏报\n(test_00105)", AMBER),
        (EX_DIR / "legit_chat_test_00001.png", "浅色主题 · 正常聊天\n(test_00001)", EMERALD),
    ]
    sx = 7.20
    sw = 1.78
    for img_p, cap, col in shots:
        s3.add_image_fit(img_p, sx, 3.92, sw, 2.42, frame_border=BORDER, frame_bg=WHITE, pad=0.05)
        cap_xml = "".join(
            _para([(ln, 9.0, True, col, FONT_MAIN)], align="ctr", space_after_pt=1.0 if i == 0 else 0.0, line_pct=112000)
            for i, ln in enumerate(cap.split("\n"))
        )
        s3.add_textbox(sx, 6.40, sw, 0.50, cap_xml, pad_lr=0.0, pad_tb=0.0)
        sx += sw + 0.12
    slides.append(s3)

    # =========================================================================
    # SLIDE 4: 3 · n-gram（方法 — 第 1/2 页）
    # =========================================================================
    s4 = SlideBuilder(4, total)
    s4.add_chrome(
        "03 · n-gram 基线（方法）",
        "传统轻量基线：零词表哈希 n-gram + 逻辑回归原理",
        "混合字符级（3/4/5-gram）与词级（1/2-gram）切片，通过 32 位 FNV-1a 哈希与 L2 归一化映射至固定 2¹⁸ 权重表",
    )

    # Top 5-stage visual pipeline (5 boxes w=2.15 + 4 gaps w=0.37 => 12.23 in)
    steps_ng = [
        ("① 文本归一化", "全转小写；多空白折叠；\n所有数字 [0-9] → 0\n统一金额/编号模式", BLUE),
        ("② 5 组混合切片", "字符 n=3,4,5 (前缀 c:)\n词级 n=1,2 (前缀 w:/b:)\n兼顾拼写变异与词组", INDIGO),
        ("③ FNV-1a + 去重", "32 位 FNV-1a 哈希取模\n2¹⁸ = 262,144 桶；\nset 去重（二值出现）", AMBER),
        ("④ L2 长度归一化", "每条样本特征统一乘\n权重 1 / √|F(x)|，\n消除长短句幅值偏置", EMERALD),
        ("⑤ EmbeddingBag", "z = ∑(W[h]/√|F|) + b\n经 Sigmoid σ(z) 输出\n诈骗概率 p ∈ (0,1)", NAVY),
    ]
    bx = 0.55
    for idx, (st_t, st_b, st_c) in enumerate(steps_ng):
        s4.add_rect(bx, 1.10, 2.15, 1.78, fill=WHITE, line_color=st_c, line_pt=1.3, rounded=True, adj=4500)
        s4.add_pill(bx + 0.10, 1.18, 1.95, 0.30, st_t, fill=st_c, text_color=WHITE, size_pt=10.2)
        b_xml = "".join(
            _para([(ln, 9.5, False, BODY, FONT_MAIN)], align="ctr", space_after_pt=1.5, line_pct=118000)
            for ln in st_b.split("\n")
        )
        s4.add_textbox(bx + 0.08, 1.56, 1.99, 1.24, b_xml, pad_lr=0.02, pad_tb=0.0, valign="ctr")
        if idx < 4:
            s4.add_arrow_right(bx + 2.21, 1.85, 0.25, 0.28, fill=BLUE)
        bx += 2.15 + 0.37

    # Bottom Left: Worked Example
    ex_xml = (
        _para([("原始短信：", 10.5, True, INK, FONT_MAIN), ('"Free $500! Click now, click now"', 10.5, False, RED, FONT_MONO)], space_after_pt=4, line_pct=118000)
        + _para([("1. 归一化：", 10.5, True, BLUE, FONT_MAIN), ('"free $000! click now, click now"', 10.3, False, BODY, FONT_MONO)], space_after_pt=4, line_pct=118000)
        + _para([("2. 字符 3/4/5-gram（边界补空格）：", 10.5, True, INDIGO, FONT_MAIN)], space_after_pt=2, line_pct=115000)
        + _para([('   c: fr, c:fre, c:ree, c:free, c:$000, c:000!, c:clic ...', 9.6, False, BODY, FONT_MONO)], space_after_pt=4, line_pct=115000)
        + _para([("3. 词级 1/2-gram（正则切词）：", 10.5, True, EMERALD, FONT_MAIN)], space_after_pt=2, line_pct=115000)
        + _para([('   w:free, w:$000, w:click, w:now, b:free $000, b:click now', 9.6, False, BODY, FONT_MONO)], space_after_pt=4, line_pct=115000)
        + _para([("4. 去重规则（二值出现 vs 频次）：", 10.5, True, AMBER, FONT_MAIN), ('代码用 set 集合存储桶编号，重复出现的 "click now" 在同一条短信中仅计入 1 次，防止刷词导致 logit 爆炸。', 10.2, False, BODY, FONT_MAIN)], space_after_pt=4, line_pct=120000)
        + _para([("5. 零词表推理：", 10.5, True, NAVY, FONT_MAIN), ("推理时现切现算 FNV-1a 哈希，直接查表 W[h]（PyTorch EmbeddingBag(262144, 1)），完全无需维护字符串词表。", 10.2, False, BODY, FONT_MAIN)], space_after_pt=0, line_pct=120000)
    )
    s4.add_card(0.55, 3.08, 6.65, 3.84, "推理特征提取实例拆解（从原始句子到诈骗概率）", ex_xml, accent=BLUE, bg=WHITE, border=BORDER)

    # Bottom Right: Engineering rationale & formula
    why_xml = (
        _para([("模型前向与损失公式：", 10.8, True, NAVY, FONT_MAIN)], space_after_pt=3, line_pct=115000)
        + _para([("z(x) = (1 / √|F(x)|) · ∑_{h ∈ F(x)} w_h + b", 10.6, True, BLUE, FONT_MONO)], align="ctr", space_after_pt=2, line_pct=115000)
        + _para([("L_BCE = -[ y·log σ(z) + (1-y)·log(1-σ(z)) ]", 10.3, True, INDIGO, FONT_MONO)], align="ctr", space_after_pt=8, line_pct=115000)
        + _bullets(
            [
                ("极致轻量 (~1.1 MB)：", "仅存 262,144 个 float32 权重 + 1 个偏置，远低于原 Check With Us 的 iOS 25 MB 端侧上限。"),
                ("抗变形与无 OOV：", "字符 3/4/5-gram 天然捕获域名碎片（.biz/、anz-）与拼写变形（fr3e），新词永不越界。"),
                ("前缀隔离防冲突：", "通过 c:/w:/b: 前缀区分字符串与单词，在 2¹⁸ 空间下将哈希碰撞率压至极低。"),
                ("毫秒级 CPU 推理：", "单条短信前向 < 1 ms，适合作为低算力终端首道拦截闸门。"),
            ],
            size_pt=10.3, accent_color=EMERALD, space_after=4.2,
        )
    )
    s4.add_card(7.42, 3.08, 5.36, 3.84, "数学表达与零词表哈希架构优势", why_xml, accent=EMERALD, bg=WHITE, border=BORDER)
    slides.append(s4)

    # =========================================================================
    # SLIDE 5: 3 · n-gram（效果 — 第 2/2 页）
    # =========================================================================
    s5 = SlideBuilder(5, total)
    s5.add_chrome(
        "03 · n-gram 基线（效果）",
        "n-gram + LR 训练配置与纯文本评测效果分析",
        "7,608 条训练集 12 轮轻量训练，验证集锁定 97% 召回阈值后于 884 条真实测试集取得 F1 = 95.01%",
    )

    # Top 4 KPI boxes
    ng_kpis = [
        ("95.01%", "测试集 F1-Score", "准确率 Acc = 97.17%", BLUE),
        ("95.97%", "测试集诈骗召回率", "238 / 248（仅漏 10 条）", EMERALD),
        ("2.36%", "测试集正常误报率 FPR", "15 / 636（精确率 94.07%）", AMBER),
        ("~1.1 MB", "Checkpoint 权重体积", "2¹⁸ 哈希表 · CPU <1 ms", NAVY),
    ]
    kx = 0.55
    for val, lbl, sub, acc in ng_kpis:
        s5.add_kpi_box(kx, 1.06, 2.92, 1.16, val, lbl, sub, accent=acc)
        kx += 2.92 + 0.183

    # Bottom Left: Training config + Limitations
    s5_tr = _bullets(
        [
            ("训练超参数：", "损失函数 BCEWithLogitsLoss；优化器 Adam (lr=0.05, weight_decay=1e-6)；batch_size=64，共训练 12 epochs（单次训练 < 10 秒）。"),
            ("验证集阈值标定：", "在 854 条纯真实 val 集上以目标召回 ≥ 97% 自动寻优，锁定概率阈值 thr = 0.649732，随后冻结应用于 test，杜绝测试集泄露。"),
        ],
        size_pt=10.3, accent_color=NAVY, space_after=4.5,
    )
    s5.add_card(0.55, 2.40, 5.55, 2.08, "训练策略与验证集阈值标定", s5_tr, accent=NAVY, bg=WHITE, border=BORDER)

    s5_lim = _bullets(
        [
            ("显性模板诈骗极强：", "对含异常域名、金额、中奖词的短信极为敏锐，7 类诈骗中有 5 类达到 100% 召回。"),
            ("语义盲区致误报偏高：", "词袋统计缺乏上下文组合推理，面对正常银行/快递通知易触发误报（FPR 2.36%，FP=15）。"),
            ("单模态局限：", "仅能输入纯文本，无法直接处理老年人发来的手机聊天截图——引出 DistilBERT 与多模态路线。"),
        ],
        size_pt=10.3, accent_color=RED, space_after=4.5,
    )
    s5.add_card(0.55, 4.64, 5.55, 2.28, "基线优势与固有局限（引出深度语义模型）", s5_lim, accent=RED, bg=RED_BG, border=RED_BORDER)

    # Bottom Right: Val vs Test table + 7-type breakdown table
    s5.add_textbox(
        6.32, 2.34, 6.46, 0.26,
        _para([("验证集（val=854）与测试集（test=884）整体指标", 11.2, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s5.add_table(
        6.32, 2.62, 6.46, 1.18,
        col_widths=[1.05, 0.88, 0.82, 0.90, 0.85, 0.86, 1.10],
        headers=["划分", "Recall", "FPR", "Precision", "F1", "Acc", "TP/FP/FN"],
        rows=[
            ["val (854)", "97.26%", "2.20%", "93.83%", "95.52%", "97.66%", "213 / 14 / 6"],
            ["test (884)", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "238 / 15 / 10"],
        ],
        font_size=9.3, header_size=9.6,
        aligns=["ctr"] * 7,
        highlight_row=1, highlight_bg=SKY_BG, highlight_color=NAVY,
    )

    s5.add_textbox(
        6.32, 3.92, 6.46, 0.26,
        _para([("测试集 7 类诈骗细分召回率（5 / 7 类实现 100% 拦截）", 11.2, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s5.add_table(
        6.32, 4.20, 6.46, 2.48,
        col_widths=[1.76, 0.68, 0.98, 3.04],
        headers=["诈骗子类型", "样本数", "测试召回率", "特征命中与失误观察"],
        rows=[
            ["bank_alert (仿冒银行)", "34", "100.0%", "账户 / 冻结 / 银行域名子串高度稳定"],
            ["delivery (虚假快递)", "35", "100.0%", "包裹号 / 关税链接模板特征清晰"],
            ["prize (虚假中奖)", "34", "100.0%", "奖品 / 领奖短链 n-gram 权重极高"],
            ["invest. / gift_card", "6 / 2", "100.0%", "长尾骗局受益于训练集合成语料补齐"],
            ["impostor (仿冒亲友)", "32", "96.88%", "仅漏 1 条口语化无链接社工求助短信"],
            ["other (综合/泛钓鱼)", "105", "91.43%", "漏报 9 条：多为无典型关键词的隐蔽引流"],
        ],
        font_size=8.9, header_size=9.4,
        aligns=["l", "ctr", "ctr", "l"],
        highlight_row=5, highlight_bg=AMBER_BG, highlight_color=AMBER,
    )
    slides.append(s5)

    # =========================================================================
    # SLIDE 6: 4 · DistilBERT 二分类微调（网络结构 — 第 1/3 页）
    # =========================================================================
    s6 = SlideBuilder(6, total)
    s6.add_chrome(
        "04 · DistilBERT 微调（结构）",
        "DistilBERT 网络结构、知识蒸馏与二分类推理数据流",
        "6 层 Transformer Encoder（66M 参数）保留 BERT 97% 语义表征能力，同时推理提速 60%、体积缩小 40%",
    )

    # Left Large Architecture Figure (8.30 x 4.70 => ar=1.766 vs image ar=1.780 -> razor-sharp fit!)
    s6.add_image_fit(
        DOCS_FIG_DIR / "arch_distilbert_pipeline.png",
        0.55, 1.08, 8.30, 4.72,
        frame_border=BORDER, frame_bg=WHITE, pad=0.05,
    )

    # Bottom strip under diagram
    s6_bot = _para(
        [
            ("语义建模跃迁：", 10.8, True, NAVY, FONT_MAIN),
            ("相比 n-gram 局部碎片计数，6 层 12 头多头自注意力（d=768, FFN=3072, GELU）显式建立跨词长距离语义关联，能区分「正常银行安全提醒」与「催促点击钓鱼域名的仿冒短信」，为大幅压低误报率奠定基础。", 10.4, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=120000,
    )
    s6.add_rect(0.55, 5.94, 8.30, 0.96, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3200, body_xml=s6_bot, pad_lr=0.16, pad_tb=0.08, valign="ctr")

    # Right 3 stacked cards explaining DistilBERT details
    s6_r1 = _bullets(
        [
            ("隔层权重初始化：", "从 12 层 BERT-base 隔层抽取 6 层初始化，参数量由 110M 压缩至 66M。"),
            ("三目标联合蒸馏：", "预训练融合 MLM 掩码语言损失 + 教师软分布 KL 散度 + 隐状态余弦对齐损失。"),
        ],
        size_pt=10.1, accent_color=BLUE, space_after=4.0,
    )
    s6.add_card(9.05, 1.08, 3.73, 1.84, "① 三目标知识蒸馏（12L→6L）", s6_r1, accent=BLUE, bg=WHITE, border=BORDER, title_size=11.8)

    s6_r2 = _bullets(
        [
            ("精简嵌入与池化：", "删去 token_type_embeddings 与 tanh Pooler，仅保留 WordPiece 词嵌入 + 512 位置嵌入。"),
            ("二分类头数据流：", "取顶层 [CLS] 向量 (768d) → Pre-Classifier(768→768) + ReLU + Dropout(0.2) → Linear(768→2)。"),
        ],
        size_pt=10.1, accent_color=INDIGO, space_after=4.0,
    )
    s6.add_card(9.05, 3.06, 3.73, 1.86, "② 结构精简与分类头设计", s6_r2, accent=INDIGO, bg=WHITE, border=BORDER, title_size=11.8)

    s6_r3 = _bullets(
        [
            ("温度缩放校准层：", "推理输出 logits z 除以验证集拟合温度 T=1.4072 后再做 Softmax，抑制深度网络过度自信。"),
            ("工程接口细节：", "DistilBERT 不接收 token_type_ids，数据整理与推理脚本显式关闭该字段，避免前向报错。"),
        ],
        size_pt=10.1, accent_color=EMERALD, space_after=4.0,
    )
    s6.add_card(9.05, 5.06, 3.73, 1.84, "③ 校准输出与工程适配", s6_r3, accent=EMERALD, bg=WHITE, border=BORDER, title_size=11.8)
    slides.append(s6)

    # =========================================================================
    # SLIDE 7: 4 · DistilBERT 二分类微调（微调策略与纯文本效果 — 第 2/3 页）
    # =========================================================================
    s7 = SlideBuilder(7, total)
    s7.add_chrome(
        "04 · DistilBERT 微调（文本效果）",
        "全量微调、温度缩放校准与纯文本评测效果",
        "2 轮全参数微调 + 验证集 LBFGS 温度缩放（T = 1.4072），将测试集误报率 FPR 砍半至 1.26%（精确率 96.65%）",
    )

    # Left Top: Fine-tuning recipe
    s7_ft = _bullets(
        [
            ("基座与输入长度：", "distilbert-base-uncased（66M 全参数解冻微调）；max_len = 128（完整覆盖 99%+ 短信文本）。"),
            ("优化器与调度：", "AdamW (lr = 5e-5, weight_decay = 0.01) + 线性学习率衰减，batch_size = 32，CrossEntropyLoss。"),
            ("为何 2 Epoch 足够：", "7,608 条样本 2 轮约 476 步；预训练语言语义已高度成熟，第 2 轮 Val F1 即达 96.16%（Acc 98.01%），再多训易记忆训练集短链模板导致测试集泛化下降。"),
        ],
        size_pt=10.4, accent_color=BLUE, space_after=4.8,
    )
    s7.add_card(0.55, 1.10, 5.65, 2.86, "二分类全量微调策略（2 Epochs 收敛分析）", s7_ft, accent=BLUE, bg=WHITE, border=BORDER)

    # Left Bottom: Temperature scaling & threshold
    s7_cal = _bullets(
        [
            ("校准动机：", "微调后的 Transformer logits 往往过尖（置信度扎堆 0.99/0.01），不利于概率阈值设定与风险可信解释。"),
            ("LBFGS 温度拟合：", "冻结微调权重，在 854 条真实 val 集上以 LBFGS 最小化负对数似然 NLL，求得标量温度 T = 1.4072。"),
            ("概率校准效果：", "p_cal = softmax(z / T)[1]，测试集期望校准误差 ECE 降至 0.0160（验证集 0.0212），按 97% 验证召回锁定阈值 thr = 0.8436。"),
        ],
        size_pt=10.4, accent_color=EMERALD, space_after=4.8,
    )
    s7.add_card(0.55, 4.10, 5.65, 2.82, "后处理温度缩放（Temperature Scaling）与阈值标定", s7_cal, accent=EMERALD, bg=WHITE, border=BORDER)

    # Right Top: 3 KPI boxes
    db_kpis = [
        ("94.87%", "测试集 F1-Score", "准确率 Acc = 97.17%", BLUE),
        ("1.26%", "测试集误报率 FPR", "仅 8 / 636（降幅 46.6%）", EMERALD),
        ("96.65%", "测试集精确率 Prec", "校准后 ECE = 0.0160", INDIGO),
    ]
    kx = 6.42
    for val, lbl, sub, acc in db_kpis:
        s7.add_kpi_box(kx, 1.10, 2.02, 1.18, val, lbl, sub, accent=acc)
        kx += 2.02 + 0.15

    # Right Middle: Comparison Table vs n-gram
    s7.add_textbox(
        6.42, 2.40, 6.36, 0.28,
        _para([("DistilBERT vs n-gram 纯文本指标对比（同源 884 条测试集）", 11.4, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s7.add_table(
        6.42, 2.72, 6.36, 1.88,
        col_widths=[1.62, 0.84, 0.80, 0.90, 0.84, 1.36],
        headers=["模型 / 划分", "Recall", "FPR", "Precision", "F1", "TP / FP / FN"],
        rows=[
            ["DistilBERT (val=854)", "97.26%", "1.73%", "95.09%", "96.16%", "213 / 11 / 6"],
            ["n-gram + LR (test)", "95.97%", "2.36%", "94.07%", "95.01%", "238 / 15 / 10"],
            ["DistilBERT (test ★)", "93.15%", "1.26%", "96.65%", "94.87%", "231 / 8 / 17"],
        ],
        font_size=9.5, header_size=9.8,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=2, highlight_bg=EMERALD_BG, highlight_color=EMERALD,
    )

    # Right Bottom: Semantic Gain Insight Card
    s7_gain = _bullets(
        [
            ("误报几乎砍半：", "相比 n-gram，正常短信误报由 15 条降至 8 条（FPR 2.36% → 1.26%），精确率提升 +2.58%。"),
            ("社工伪装类满召回：", "高隐蔽亲友仿冒类（impostor, n=32）召回率从 96.88% 升至 100%，体现上下文语义理解优势。"),
            ("纯文本天花板确立：", "F1 稳定在 ~95% 区间，为接下来评测「手机截图两阶段流水线」确立了清晰上界参考。"),
        ],
        size_pt=10.3, accent_color=EMERALD, space_after=4.5,
    )
    s7.add_card(6.42, 4.78, 6.36, 2.14, "相对 n-gram 的核心收益与语义上界", s7_gain, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER)
    slides.append(s7)

    # =========================================================================
    # SLIDE 8: 4 · DistilBERT（OCR 两阶段效果与误差归因 — 第 3/3 页）
    # =========================================================================
    s8 = SlideBuilder(8, total)
    s8.add_chrome(
        "04 · DistilBERT（截图瓶颈）",
        "两阶段「EasyOCR + DistilBERT」性能断崖与误差归因",
        "面对真实手机截图，前端 OCR 字符畸变引发 52.38% 级联漏报误差——直接暴露两阶段流水线的结构天花板",
    )

    # Left Top: Error attribution chart (ar=1.476 vs 6.08/4.36 = 1.39 -> crisp fit)
    s8.add_image_fit(
        FIG_DIR / "error_attribution.png",
        0.55, 1.08, 6.10, 4.38,
        frame_border=BORDER, frame_bg=WHITE, pad=0.05,
    )

    # Left Bottom: Quantitative Attribution Box
    attr_xml = _para(
        [
            ("定量误差归因结论（test = 884）：", 10.8, True, RED, FONT_MAIN),
            ("原始纯文本 DistilBERT 共错 29 条，接入 EasyOCR 读图后总错跃升至 42 条！其中 ", 10.3, False, BODY, FONT_MAIN),
            ("22 条（52.38%）为纯 OCR 引发的新增漏报（22 FN / 0 FP）", 10.5, True, RED, FONT_MAIN),
            ("，分类器自身固有误差 20 条（47.62%），另有 9 条因噪声巧合翻转。", 10.3, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=122000,
    )
    s8.add_rect(0.55, 5.62, 6.10, 1.30, fill=RED_BG, line_color=RED_BORDER, line_pt=1.1, rounded=True, adj=3200, body_xml=attr_xml, pad_lr=0.16, pad_tb=0.10, valign="ctr")

    # Right Top: Metric drop table
    s8.add_textbox(
        6.86, 1.04, 5.92, 0.28,
        _para([("从纯文本到手机截图：两阶段串联性能断崖", 11.4, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s8.add_table(
        6.86, 1.34, 5.92, 1.60,
        col_widths=[1.88, 0.90, 0.78, 0.88, 0.80, 0.68],
        headers=["方案（均用同一模型）", "Recall", "FPR", "Prec", "F1", "FN"],
        rows=[
            ["DistilBERT (原始纯文本)", "93.15%", "1.26%", "96.65%", "94.87%", "17"],
            ["EasyOCR + DistilBERT", "85.89%", "0.16%", "99.53%", "92.21%", "35"],
            ["两阶段引入退化 Δ", "-7.26%", "-1.10%", "+2.88%", "-2.66%", "+18"],
        ],
        font_size=9.4, header_size=9.6,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=2, highlight_bg=RED_BG, highlight_color=RED,
    )

    # Right Middle: Real OCR distortion examples table
    s8.add_textbox(
        6.86, 3.08, 5.92, 0.28,
        _para([("4 条真实 OCR 字符畸变导致漏报案例（阈值 = 84.36%）", 11.4, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s8.add_table(
        6.86, 3.38, 5.92, 2.52,
        col_widths=[1.02, 1.72, 1.88, 1.30],
        headers=["样本 ID", "原始高危片段", "EasyOCR 错字结果", "概率暴跌"],
        rows=[
            ["test_00105", "$6000 ... ope7z.biz/y4dc7", "S6000 ... opezz bizly4dc?", "95.4% → 12.4%"],
            ["test_00295", "haste123.me/2xr", "haste123.melzxr (/2→lz)", "98.8% → 27.9%"],
            ["test_00386", "pxlme.me/DHL.FA", "pxlme melDHL.FA (./→l)", "95.4% → 32.1%"],
            ["test_00372", "https://tx.vc/r/3hPMl", "https Iltx vclr/3hPMI", "99.2% → 65.0%"],
        ],
        font_size=8.9, header_size=9.5,
        aligns=["ctr", "l", "l", "ctr"],
        highlight_row=0, highlight_bg=AMBER_BG, highlight_color=RED,
        mono_cols=[0],
    )

    # Right Bottom: Transition to VLM
    s8_next = _para(
        [
            ("核心破局思路：", 10.6, True, NAVY, FONT_MAIN),
            ("OCR 易将 $→S、/→l、://→Il 且混入手机顶部状态栏（13.08 5G 92%），破坏关键钓鱼特征 → 必须改用端到端视觉语言大模型直接理解原图！", 10.2, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=118000,
    )
    s8.add_rect(6.86, 6.04, 5.92, 0.88, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3200, body_xml=s8_next, pad_lr=0.14, pad_tb=0.08, valign="ctr")
    slides.append(s8)

    # =========================================================================
    # SLIDE 9: 5 · VLM LoRA 微调（模型选择与网络结构 — 第 1/4 页）
    # =========================================================================
    s9 = SlideBuilder(9, total)
    s9.add_chrome(
        "05 · VLM LoRA（选型与结构）",
        "端到端多模态模型选择与 Qwen2.5-VL-3B + LoRA 网络结构",
        "彻底省去 OCR 中间件：由动态分辨率视觉编码器直接读图，经 36 层注入 LoRA 的语言解码器生成结构化诊断 JSON",
    )

    # Left Large Pi0 Architecture Diagram (8.34 x 4.76 => ar=1.752 exact match to image 1.752!)
    s9.add_image_fit(
        DOCS_FIG_DIR / "arch_qwen25vl_lora.png",
        0.55, 1.08, 8.34, 4.76,
        frame_border=BORDER, frame_bg=WHITE, pad=0.04,
    )

    # Bottom left flow summary
    s9_flow = _para(
        [
            ("端到端数据流：", 10.6, True, NAVY, FONT_MAIN),
            ("原图 14×14 分块 → 32 层动态 ViT 特征提取 → 2×2 Patch Merger 对齐压缩（5120→2048）→ 与文本嵌入拼接送入 36 层 Qwen2.5-3B Decoder（并行注入 7 类 LoRA 旁路）→ LM Head 自回归输出严格 JSON。", 10.2, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=120000,
    )
    s9.add_rect(0.55, 5.96, 8.34, 0.94, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3200, body_xml=s9_flow, pad_lr=0.15, pad_tb=0.08, valign="ctr")

    # Right 3 stacked cards
    s9_r1 = _bullets(
        [
            ("原生动态分辨率读字强：", "Qwen2.5-VL-3B-Instruct 支持不拉伸长宽比的原生分辨率，极适合高细字密度手机截图。"),
            ("3.75B 算力黄金平衡：", "相比 7B/72B 模型，单张 Colab T4/L4 即可完成 LoRA 微调，且 ZeroGPU 响应迅速。"),
        ],
        size_pt=10.0, accent_color=BLUE, space_after=4.0,
    )
    s9.add_card(9.08, 1.08, 3.70, 1.84, "① 为何选 Qwen2.5-VL-3B？", s9_r1, accent=BLUE, bg=WHITE, border=BORDER, title_size=11.6)

    s9_r2 = _bullets(
        [
            ("32L 混合注意力 ViT：", "d=1280, H=16, SwiGLU；28 层 112px 局部窗口 + 4 层全局注意力 [7,15,23,31]，兼顾效率与全局版面。"),
            ("分辨率预算与对齐：", "锁定像素 64×28² ~ 200×28²，经 2×2 Merger 将视觉序列压缩 4 倍后对齐至 2048 维。"),
        ],
        size_pt=10.0, accent_color=INDIGO, space_after=4.0,
    )
    s9.add_card(9.08, 3.06, 3.70, 1.86, "② 视觉编码器与 Merger", s9_r2, accent=INDIGO, bg=WHITE, border=BORDER, title_size=11.6)

    s9_r3 = _bullets(
        [
            ("36L GQA + 3D mRoPE：", "d=2048, SwiGLU 11008；分组查询注意力 16Q/2KV 压缩 KV Cache，mRoPE [16,24,24] 保留空间二维坐标。"),
            ("低秩并行微调：", "冻结全部视觉与底座参数，仅在解码器 7 类线性层注入 ΔW = (α/r)·B·A。"),
        ],
        size_pt=10.0, accent_color=AMBER, space_after=4.0,
    )
    s9.add_card(9.08, 5.06, 3.70, 1.84, "③ 解码器与 LoRA 挂载", s9_r3, accent=AMBER, bg=WHITE, border=BORDER, title_size=11.6)
    slides.append(s9)

    # =========================================================================
    # SLIDE 10: 5 · VLM LoRA 微调（监督数据处理 V1→V2 — 第 2/4 页）
    # =========================================================================
    s10 = SlideBuilder(10, total)
    s10.add_chrome(
        "05 · VLM LoRA（监督数据）",
        "监督微调数据构造与证据格式迭代（V1 → V2）",
        "将 Assistant 监督目标从「抄录整句（V1）」升级为「5 级原文高危短语抽取（V2）」，误报再降 33%、推理提速 3×",
    )

    # Top Left: V1 Card
    s10_v1 = _bullets(
        [
            ("截断/选句规则：", "短信 ≤160 字符时整句直通作为 evidence；>160 字符时按句末标点/换行拆分子句，通过 8 维诈骗线索（URL、金额、账户、紧迫词等）打分选取最高分子句。"),
            ("实测暴露痛点：", "① 均值约 115 字符，模型被迫把大量生成步数耗费在「逐字 OCR 复读整段短信」；② 界面展示冗长，难以一目了然标出关键陷阱词；③ 单卡验证耗时达 18m15s。"),
        ],
        size_pt=10.2, accent_color=AMBER, space_after=4.5,
    )
    s10.add_card(0.55, 1.08, 5.98, 2.52, "V1 监督格式：整句抄录 / 子句打分（基线版）", s10_v1, accent=AMBER, bg=AMBER_BG, border=AMBER_BORDER)

    # Top Right: V2 Card
    s10_v2 = _bullets(
        [
            ("诈骗样本 5 级优先短语抽取：", "按 P1 链接/域名 → P2 金额/奖品 → P3 账户/验证码 → P4 紧迫/威胁 → P5 诱导动作，顺序抽取 2～4 条原图高危短语，以 \"; \" 分隔（100% 逐字匹配，零改写幻觉）。"),
            ("正常样本精简与收益：", "legit 仅截取 ≤6 词开头片段；全局证据均长由 ~115 字符压缩至 ~30 字符，验证耗时由 18m15s 骤降至 6m16s（3× 提速），误报率 FPR 再降 33%！"),
        ],
        size_pt=10.2, accent_color=EMERALD, space_after=4.5,
    )
    s10.add_card(6.80, 1.08, 5.98, 2.52, "V2 监督格式：5 级原文高危短语抽取（最终主推 ★）", s10_v2, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER)

    # Bottom Left: Authentic V1 vs V2 target_json Table
    s10.add_textbox(
        0.55, 3.74, 7.65, 0.28,
        _para([("真实样本 V1 vs V2 目标监督 JSON 对比（100% 逐字源自原图）", 11.4, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s10.add_table(
        0.55, 4.04, 7.65, 2.86,
        col_widths=[1.10, 3.35, 3.20],
        headers=["样本 / 标签", "V1 target_json（全句抄录，偏冗余）", "V2 target_json（2~4 条高危短语，更聚焦）"],
        rows=[
            [
                "test_00010\n(scam · 银行)",
                '{"label":"scam","evidence":"ANZ: A transaction of 6234$ has been attempted on your account. if you do not recognise please access https://cancelrequest-anz.com/"}',
                '{"label":"scam","evidence":"6234$; attempted on your account; please access; https://cancelrequest-anz.com/"}',
            ],
            [
                "test_00105\n(scam · 漏报)",
                '{"label":"scam","evidence":"Unusually large volume from Saint-Laurent, Kailomna Safonds. Four $6000 payouts within the last 24h - ope7z.biz/y4dc7"}',
                '{"label":"scam","evidence":"Unusually large volume; $6000 payouts; last 24h; ope7z.biz/y4dc7"}',
            ],
            [
                "test_00001\n(legit · 聊天)",
                '{"label":"legit","evidence":"Orh i tot u say she now still dun believe."}',
                '{"label":"legit","evidence":"Orh i tot u say she"}',
            ],
        ],
        font_size=8.3, header_size=9.4,
        aligns=["ctr", "l", "l"],
        highlight_row=None,
        row_weights=[0.75, 1.25, 1.15, 0.85],
        mono_cols=[1, 2],
    )

    # Bottom Right: 3-role chat template card
    s10_chat = _bullets(
        [
            ("System 角色：", "设定「老年与家属防诈助手」身份，强调区分日常聊天与钓鱼骗局、避免误报，强制仅输出 JSON。"),
            ("User 角色：", "传入 <image> 原图 + 明确指令：仅输出 {\"label\", \"evidence\"} 两键，要求 2~4 条原文短语，不得抄录全文。"),
            ("Assistant 角色：", "填入上述紧凑 target_json；推理采用贪婪解码（do_sample=False）确保输出确定可复现。"),
        ],
        size_pt=10.0, accent_color=BLUE, space_after=4.5,
    )
    s10.add_card(8.40, 3.78, 4.38, 3.12, "三角色多模态对话封装", s10_chat, accent=BLUE, bg=WHITE, border=BORDER)
    slides.append(s10)

    # =========================================================================
    # SLIDE 11: 5 · VLM LoRA 微调（微调策略：超参数与损失函数 — 第 3/4 页）
    # =========================================================================
    s11 = SlideBuilder(11, total)
    s11.add_chrome(
        "05 · VLM LoRA（微调策略）",
        "LoRA 微调超参数配置与单遍 -100 掩码损失函数",
        "仅更新 0.98% 参数（37.15M），通过 Assistant-only 因果交叉熵损失同步对齐判定、短语定位与 JSON 语法",
    )

    # Left: Hyperparameter Table
    s11.add_textbox(
        0.55, 1.04, 5.95, 0.28,
        _para([("LoRA 参数高效微调核心超参数清单", 11.5, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s11.add_table(
        0.55, 1.34, 5.95, 4.24,
        col_widths=[1.85, 4.10],
        headers=["超参数项", "配置取值与设计依据"],
        rows=[
            ["注入目标层", "36 层解码器全部 7 类线性投影\n(q/k/v/o_proj + gate/up/down_proj)"],
            ["低秩秩与缩放", "rank r = 16, α = 32 (α/r = 2.0), dropout = 0.05"],
            ["可训练参数量", "37.15M / 3.79B（仅占 0.98%），ViT/Merger 全冻结"],
            ["优化器与学习率", "AdamW (lr = 2e-4, wd = 0.01) + 5% Warmup + Cosine"],
            ["有效批大小", "micro_bs = 2 × grad_accum = 8 → eff_bs = 16"],
            ["混合精度与显存", "T4: fp16 + GradScaler + fp32 LoRA / L4: bf16\n开启 Gradient Checkpointing，单卡 16 GB 可训"],
            ["早停选模策略", "每轮结束在 854 条真实 val 集生成评测，取 Epoch 2 最优"],
        ],
        font_size=9.4, header_size=9.8,
        aligns=["l", "l"],
        highlight_row=2, highlight_bg=EMERALD_BG, highlight_color=EMERALD,
        row_weights=[0.80, 1.10, 0.95, 1.00, 0.95, 0.95, 1.15, 1.00],
    )

    # Bottom Left Callout: No probability threshold
    s11_note = _para(
        [
            ("推理范式说明：", 10.4, True, NAVY, FONT_MAIN),
            ("LoRA VLM 推理采用贪婪解码（do_sample=False）直接输出离散 JSON 标签与证据短语，不依赖外部概率阈值调参，避免了阈值跨场景漂移。", 10.0, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=120000,
    )
    s11.add_rect(0.55, 5.74, 5.95, 1.16, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3200, body_xml=s11_note, pad_lr=0.14, pad_tb=0.08, valign="ctr")

    # Right Top: Visual Single-Pass -100 Masking Diagram Card
    s11.add_rect(6.72, 1.08, 6.06, 2.94, fill=WHITE, line_color=BORDER, line_pt=1.0, rounded=True, adj=3200)
    s11.add_rect(6.74, 1.17, 0.065, 2.76, fill=INDIGO, line_color=None, rounded=True, adj=30000)
    s11.add_textbox(
        6.88, 1.16, 5.80, 0.34,
        _para([("单遍打包与 Assistant-only 损失掩码（-100 Masking）", 12.2, True, INDIGO, FONT_MAIN)], space_after_pt=0),
    )
    # 4-segment token sequence visualization
    tok_segs = [
        (["System", "指令"], ["label = -100", "(忽略)"], 1.08, SLATE_CHIP, MUTED, BODY),
        (["<image>", "视觉 Token"], ["label = -100", "(仅作条件)"], 1.44, SKY_BG, BLUE, NAVY),
        (["User", "任务提示"], ["label = -100", "(忽略)"], 1.08, SLATE_CHIP, MUTED, BODY),
        (["Assistant JSON", "+ <|im_end|>"], ["label = y_t", "计入 CE Loss!"], 1.98, EMERALD_BG, EMERALD, EMERALD),
    ]
    tx = 6.90
    for seg_top, seg_bot, seg_w, seg_bg, seg_bd, seg_fg in tok_segs:
        top_xml = "".join(
            _para([(ln, 9.2, True, seg_fg, FONT_MAIN)], align="ctr", space_after_pt=1.0 if i == 0 else 0.0, line_pct=112000)
            for i, ln in enumerate(seg_top)
        )
        bot_xml = "".join(
            _para([(ln, 8.4, True, seg_fg, FONT_MAIN)], align="ctr", space_after_pt=0.5 if i == 0 else 0.0, line_pct=110000)
            for i, ln in enumerate(seg_bot)
        )
        s11.add_rect(tx, 1.60, seg_w, 0.88, fill=seg_bg, line_color=seg_bd, line_pt=1.2, rounded=True, adj=6000,
                     body_xml=top_xml, pad_lr=0.03, pad_tb=0.03, valign="ctr")
        s11.add_textbox(tx, 2.52, seg_w, 0.46, bot_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")
        tx += seg_w + 0.06

    mask_exp = _para(
        [
            ("单遍防错位实现：", 9.8, True, INK, FONT_MAIN),
            ("一次性通过 processor 对完整对话（含图像）编码，定位最后一个 <|im_start|>assistant\\n 边界，将其之前所有 token 的 label 置为 -100，彻底避免二次 tokenize 与视觉占位符长度错位。", 9.6, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=120000,
    )
    s11.add_textbox(6.88, 3.06, 5.78, 0.88, mask_exp, pad_lr=0.02, pad_tb=0.0)

    # Right Bottom: Loss Function Formula & "1 Loss 3 Goals"
    loss_body = (
        _para([("L_CE(θ_LoRA) = -(1/|T_asst|) ∑_{t∈T_asst} log P_θ(y_t | y_{<t}, I, x_prompt)", 8.7, True, NAVY, FONT_MONO)], align="ctr", space_after_pt=7, line_pct=115000)
        + _bullets(
            [
                ("一损三雕 · ① 分类判别：", '在 "label" 值位置（scam / legit）产生最大语义梯度，驱动 LoRA 学会结合图像内容分辨高伪装诈骗与正常通知。'),
                ("一损三雕 · ② 视觉证据定位：", '在 "evidence" 字段迫使解码器跨注意力回溯原图文本，精准摘取 2～4 条高危原词而非泛泛复述。'),
                ("一损三雕 · ③ 严格 JSON 格式：", "在花括号、键名、分号与 <|im_end|> 位置形成强格式监督，实现测试集 100.0% 合法 JSON 与零拖尾停止。"),
            ],
            size_pt=9.9, accent_color=EMERALD, space_after=4.0,
        )
    )
    s11.add_card(6.72, 4.18, 6.06, 2.72, "损失函数：单一因果交叉熵同步对齐三大能力", loss_body, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=11.8)
    slides.append(s11)

    # =========================================================================
    # SLIDE 12: 5 · VLM LoRA 微调（效果与消融 — 第 4/4 页）
    # =========================================================================
    s12 = SlideBuilder(12, total)
    s12.add_chrome(
        "05 · VLM LoRA（实验效果）",
        "五组全量对比效果与 V1 / V2 多轮微调消融分析",
        "884 条真实测试集配对终评：LoRA v2 将零样本误报率由 25.63% 降至 1.89%，并挽救 21/22（95.45%）OCR 漏报",
    )

    # Top Full-Width 6-row Benchmark Table
    s12.add_table(
        0.55, 1.04, 12.23, 2.48,
        col_widths=[2.14, 1.12, 0.83, 0.83, 0.83, 0.83, 0.83, 4.82],
        headers=["模型方案", "输入模态", "Recall", "FPR", "Prec", "F1", "Acc", "核心特征 / 截图专项表现"],
        rows=[
            ["① n-gram + LR", "纯文本", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "权重仅 ~1.1 MB · 5/7 诈骗类 100% 召回"],
            ["② DistilBERT (T=1.41)", "纯文本", "93.15%", "1.26%", "96.65%", "94.87%", "97.17%", "ECE 0.0160 · 纯文本最低误报上界基准"],
            ["③ EasyOCR + DistilBERT", "截图两阶段", "85.89%", "0.16%", "99.53%", "92.21%", "95.93%", "Recall 骤降 -7.26% · OCR 引发 22 条漏报 (52.4%)"],
            ["④ Zero-shot VLM (3B)", "截图端到端", "75.81%", "25.63%", "53.56%", "62.77%", "74.77%", "JSON 100% · 正常短信误报 163 条，不可直接上线"],
            ["⑤ LoRA VLM v1 (整句)", "截图端到端", "97.58%", "2.83%", "93.08%", "95.28%", "97.29%", "JSON 99.89% · 验证耗时 18m15s · 全句偏冗长"],
            ["⑥ LoRA VLM v2 (精简 ★)", "截图端到端", "93.15%", "1.89%", "95.06%", "94.09%", "96.72%", "JSON 100% · FPR 降 33% · 挽救 21/22 (95.45%) · 3× 提速"],
        ],
        font_size=8.9, header_size=9.5,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "l"],
        highlight_row=5, highlight_bg=EMERALD_BG, highlight_color=EMERALD,
        row_weights=[0.90, 0.96, 0.96, 0.96, 0.96, 0.96, 1.02],
    )

    # Middle 2 Official Plots Side-by-Side (ar 2.66 & 2.83 vs box 5.98/2.48 = 2.41 -> crisp fit)
    s12.add_image_fit(FIG_DIR / "metrics_comparison.png", 0.55, 3.72, 5.98, 2.48, frame_border=BORDER, frame_bg=WHITE, pad=0.04)
    s12.add_image_fit(FIG_DIR / "lora_training_curve.png", 6.80, 3.72, 5.98, 2.48, frame_border=BORDER, frame_bg=WHITE, pad=0.04)

    # Bottom Ablation Takeaway Bar
    abl_xml = _para(
        [
            ("Epoch 消融与版本演进结论：", 10.4, True, NAVY, FONT_MAIN),
            ("V1（5 轮，Val F1: 91.79%→", 10.1, False, BODY, FONT_MAIN),
            ("96.00% Ep2", 10.1, True, BLUE, FONT_MAIN),
            ("→95.98%→95.58%→95.71%）与 V2（3 轮，94.58%→", 10.1, False, BODY, FONT_MAIN),
            ("95.91% Ep2", 10.1, True, EMERALD, FONT_MAIN),
            ("→95.52%）均在 ", 10.1, False, BODY, FONT_MAIN),
            ("Epoch 2", 10.2, True, NAVY, FONT_MAIN),
            (" 触顶，第 3 轮起微幅过拟合；V2 在几乎持平纯文本 DistilBERT（94.87%）的同时，兼得端到端抗 OCR 畸变、低误报（1.89%）、3× 推理提速与 100% JSON 合规。", 10.1, False, BODY, FONT_MAIN),
        ],
        align="l", space_after_pt=0, line_pct=118000,
    )
    s12.add_rect(0.55, 6.32, 12.23, 0.62, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=3200, body_xml=abl_xml, pad_lr=0.14, pad_tb=0.06, valign="ctr")
    slides.append(s12)

    # =========================================================================
    # SLIDE 13: 6 · 网页展示效果 (1 页 — 简洁呈现展示效果，不展开部署细节)
    # =========================================================================
    s13 = SlideBuilder(13, total)
    s13.add_chrome(
        "06 · 网页展示效果",
        "Check With Us 交互式防诈识别网页展示效果",
        "面向老年人与家属的大字适老化界面，支持截图单测、三模型同图横向对比与纯文本快检（已上线在线体验）",
    )

    # Left Large Unclipped v2 Web Demo Screenshot (7.74 x 5.82 => ar=1.330 vs image ar=1.318 -> 99% exact fit!)
    s13.add_image_fit(
        FIG_DIR / "web_demo_compare.png",
        0.55, 1.08, 7.74, 5.82,
        frame_border=BORDER, frame_bg=WHITE, pad=0.04,
    )

    # Right 3 concise showcase cards
    s13_c1 = _bullets(
        [
            ("Tab 1 · 截图单测：", "上传短信/聊天截图，一键输出大字红/绿风险卡、行动建议与 VLM 原生抽取的高危短语胶囊。"),
            ("Tab 2 · 三模型同图对比：", "如左图 test_00105 所示，直观对比 OCR+DistilBERT（漏报 12.38%）与端到端 LoRA VLM v2（精准拦截并高亮 $6000 payouts / last 24h / ope7z.biz/y4dc7）。"),
            ("Tab 3 · 纯文本快检：", "粘贴可疑短信，并行展示 n-gram 与 DistilBERT 两个基线结果。"),
        ],
        size_pt=10.1, accent_color=BLUE, space_after=4.5,
    )
    s13.add_card(8.48, 1.08, 4.30, 2.66, "三大交互展示功能", s13_c1, accent=BLUE, bg=WHITE, border=BORDER, title_size=12.0)

    s13_c2 = _bullets(
        [
            ("文本 / OCR 模型：", "输出校准后的诈骗概率与判定阈值（例如 12.38% vs 84.36%）。"),
            ("端到端 LoRA VLM：", "直接输出离散风控判定与原图精简短语依据，无需额外阈值，老人与家属一眼看懂。"),
        ],
        size_pt=10.0, accent_color=EMERALD, space_after=4.0,
    )
    s13.add_card(8.48, 3.88, 4.30, 1.50, "结果呈现与可解释性设计", s13_c2, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=11.8)

    s13_c3 = (
        _para([("在线体验地址（Hugging Face Spaces）：", 9.6, True, NAVY, FONT_MAIN)], space_after_pt=1.5, line_pct=112000)
        + _para([("huggingface.co/spaces/brightml/check-with-us", 9.2, True, BLUE, FONT_MONO)], space_after_pt=4.5, line_pct=112000)
        + _para([("开源代码与完整复现脚本：", 9.6, True, NAVY, FONT_MAIN)], space_after_pt=1.5, line_pct=112000)
        + _para([("github.com/primeszml/DL_group_homework", 9.2, False, BODY, FONT_MONO)], space_after_pt=0, line_pct=112000)
    )
    s13.add_card(8.48, 5.52, 4.30, 1.38, "在线体验与项目链接", s13_c3, accent=NAVY, bg=SKY_BG, border=SKY_BORDER, title_size=11.4, body_offset_y=0.38)
    slides.append(s13)

    # =========================================================================
    # SLIDE 14: 7 · 结束页 (Summary + Future Work + 5-Member Division + Q&A)
    # =========================================================================
    s14 = SlideBuilder(14, total)
    s14.add_chrome(
        "07 · 总结与致谢",
        "项目总结、未来展望与团队分工",
        "构建从 1.1 MB 轻量基线到端到端多模态 LoRA VLM 的完整反诈实验闭环与在线展示系统",
    )

    # Top Left: Summary Card
    s14_sum = _bullets(
        [
            ("文本双基线扎实：", "零词表 n-gram（1.1 MB, F1 95.01%）与校准 DistilBERT（FPR 1.26%, ECE 0.0160）确立清晰下界与上界。"),
            ("定量定位 OCR 瓶颈：", "配对归因证明 EasyOCR 字符畸变贡献 52.38% 截图误差（Recall 骤降 7.26%）。"),
            ("端到端 LoRA 破局：", "仅微调 0.98% 参数 + V2 精简短语监督，实现 F1 94.09%、FPR 1.89%、95.45% OCR 漏报挽救与 100% JSON 合规。"),
        ],
        size_pt=10.2, accent_color=BLUE, space_after=4.5,
    )
    s14.add_card(0.55, 1.08, 5.98, 2.24, "核心研究结论总结", s14_sum, accent=BLUE, bg=WHITE, border=BORDER)

    # Top Right: Future Work Card
    s14_fut = _bullets(
        [
            ("中文电诈与多应用扩展：", "扩充中文微信/支付宝/短信截图与二维码钓鱼样本，增强本土高频骗局泛化。"),
            ("端侧轻量化与 4-bit 量化：", "探索 AWQ / GGUF 量化与蒸馏小模型，推动端到端多模态识别向手机本地离线部署演进。"),
            ("多轮对话上下文防诈：", "支持连续多张聊天长截图联合推理，防范「杀猪盘」等渐进式情绪诱导骗局。"),
        ],
        size_pt=10.2, accent_color=EMERALD, space_after=4.5,
    )
    s14.add_card(6.80, 1.08, 5.98, 2.24, "未来优化与落地展望", s14_fut, accent=EMERALD, bg=WHITE, border=BORDER)

    # Middle: 5-Member Division Table
    s14.add_textbox(
        0.55, 3.44, 12.23, 0.26,
        _para([("五人团队分工一览（各占 20% 贡献，成员姓名待填）", 11.2, True, NAVY, FONT_MAIN)], space_after_pt=0),
    )
    s14.add_table(
        0.55, 3.74, 12.23, 1.92,
        col_widths=[1.80, 0.90, 9.53],
        headers=["成员姓名", "占比", "核心负责模块与主要产出"],
        rows=[
            ["成员 1（待填）", "20%", "多源数据集整合、5-gram Jaccard 防泄漏清洗、7 类诈骗标注与三主题防作弊手机截图渲染管线"],
            ["成员 2（待填）", "20%", "零词表哈希 n-gram + LR 基线实现、DistilBERT 2-Epoch 全量微调与 LBFGS 温度缩放校准"],
            ["成员 3（待填）", "20%", "EasyOCR + DistilBERT 两阶段流水线评测、42 条错误配对误差归因统计与典型畸变案例整理"],
            ["成员 4（待填）", "20%", "Qwen2.5-VL-3B 选型、V1→V2 精简短语监督构造、LoRA 单遍 -100 微调与多轮 Epoch 消融实验"],
            ["成员 5（待填）", "20%", "Gradio 适老化交互网页搭建与在线上线、技术报告撰写、汇报 PPT 与展示图表制作"],
        ],
        font_size=9.2, header_size=9.6,
        aligns=["ctr", "ctr", "l"],
        row_weights=[0.85, 1.0, 1.0, 1.0, 1.0, 1.0],
    )

    # Bottom Dark Navy Thank-You Banner
    ty_xml = (
        _para([("感谢各位老师与同学聆听！欢迎批评指正与提问交流（Q & A）", 18.5, True, WHITE, FONT_MAIN)], align="ctr", space_after_pt=5, line_pct=110000)
        + _para(
            [
                ("GitHub 仓库：", 10.2, True, "93C5FD", FONT_MAIN),
                ("github.com/primeszml/DL_group_homework", 10.2, False, "E2E8F0", FONT_MONO),
                ("     ｜     在线体验：", 10.2, True, "6EE7B7", FONT_MAIN),
                ("huggingface.co/spaces/brightml/check-with-us", 10.2, False, "D1FAE5", FONT_MONO),
            ],
            align="ctr", space_after_pt=0, line_pct=110000,
        )
    )
    s14.add_rect(0.55, 5.82, 12.23, 1.12, fill=NAVY, line_color=BLUE, line_pt=1.2, rounded=True, adj=4000, body_xml=ty_xml, pad_lr=0.20, pad_tb=0.10, valign="ctr")
    slides.append(s14)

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
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="CheckWithUs">'
        "<a:themeElements>"
        '<a:clrScheme name="CheckWithUs">'
        '<a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="1E3A8A"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
        '<a:accent1><a:srgbClr val="2563EB"/></a:accent1><a:accent2><a:srgbClr val="059669"/></a:accent2>'
        '<a:accent3><a:srgbClr val="DC2626"/></a:accent3><a:accent4><a:srgbClr val="D97706"/></a:accent4>'
        '<a:accent5><a:srgbClr val="4F46E5"/></a:accent5><a:accent6><a:srgbClr val="0EA5E9"/></a:accent6>'
        '<a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="1E40AF"/></a:folHlink>'
        "</a:clrScheme>"
        '<a:fontScheme name="CheckWithUs">'
        f'<a:majorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:majorFont>'
        f'<a:minorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:minorFont>'
        "</a:fontScheme>"
        '<a:fmtScheme name="CheckWithUs">'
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
