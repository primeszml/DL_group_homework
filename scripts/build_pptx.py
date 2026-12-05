"""Build a 13-slide, 16:9 widescreen, natively editable OpenXML `.pptx` presentation.

Zero external pip dependencies (uses Python stdlib zipfile + XML + Pillow for exact
image aspect ratios), ensuring full editability in Microsoft PowerPoint, WPS Office,
Keynote, and LibreOffice Impress.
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
BLUE = "2563EB"
SKY_BG = "EFF6FF"
SKY_BORDER = "BFDBFE"
SLATE_BG = "F8FAFC"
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


def in_emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _rpr(
    size_pt: float = 13.0,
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
    r_xml = []
    for txt, sz, bold, color, font in runs:
        r_xml.append(f"<a:r>{_rpr(sz, bold, False, color, font)}<a:t>{escape(txt)}</a:t></a:r>")
    return f'<a:p><a:pPr algn="{align}">{ln}{sb}{sa}</a:pPr>{"".join(r_xml)}</a:p>'


def _simple_paras(
    lines: Sequence[str],
    size_pt: float = 12.5,
    bold: bool = False,
    color: str = BODY,
    align: str = "l",
    space_after_pt: float = 4.0,
    line_pct: int = 120000,
    font: str = FONT_MAIN,
) -> str:
    return "".join(
        _para([(ln, size_pt, bold, color, font)], align=align, space_after_pt=space_after_pt, line_pct=line_pct)
        for ln in lines
    )


@dataclass
class SlideBuilder:
    index: int
    total: int
    bg_color: str = SLATE_BG
    shapes: List[str] = field(default_factory=list)
    rels: List[Tuple[str, str, str]] = field(default_factory=list)  # (rid, type, target)
    media_files: List[Tuple[str, Path]] = field(default_factory=list)  # (media_name, src_path)
    _shape_id: int = 2
    _rel_id: int = 2  # rId1 is reserved for slideLayout1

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
        pad_lr: float = 0.14,
        pad_tb: float = 0.08,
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
            body_xml = "<a:p><a:endParaRPr lang=\"zh-CN\"/></a:p>"
        sp = (
            f"<p:sp>"
            f"<p:nvSpPr><p:cNvPr id=\"{sid}\" name=\"Shape {sid}\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>"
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
            f"<p:nvSpPr><p:cNvPr id=\"{sid}\" name=\"Arrow {sid}\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>"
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
        size_pt: float = 10.5,
    ) -> None:
        body = _para([(text, size_pt, True, text_color, FONT_MAIN)], align="ctr", space_after_pt=0, line_pct=100000)
        self.add_rect(
            x, y, w, h, fill=fill, line_color=None, rounded=True, adj=45000,
            body_xml=body, pad_lr=0.06, pad_tb=0.02, valign="ctr"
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
        title_size: float = 13.5,
        title_color: Optional[str] = None,
    ) -> None:
        self.add_rect(x, y, w, h, fill=bg, line_color=border, line_pt=1.0, rounded=True, adj=3500)
        # Left accent bar
        self.add_rect(x + 0.02, y + 0.10, 0.07, h - 0.20, fill=accent, line_color=None, rounded=True, adj=30000)
        tc = title_color or accent
        t_xml = _para([(title, title_size, True, tc, FONT_MAIN)], align="l", space_after_pt=2, line_pct=112000)
        self.add_textbox(x + 0.16, y + 0.09, w - 0.24, 0.36, t_xml, pad_lr=0.02, pad_tb=0.0)
        self.add_textbox(x + 0.16, y + 0.44, w - 0.26, h - 0.50, body_xml, pad_lr=0.02, pad_tb=0.0)

    def add_image_fit(
        self,
        img_path: Path,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        frame_border: Optional[str] = BORDER,
        frame_bg: Optional[str] = WHITE,
        pad: float = 0.05,
    ) -> None:
        if frame_bg or frame_border:
            self.add_rect(box_x, box_y, box_w, box_h, fill=frame_bg, line_color=frame_border, line_pt=0.9, rounded=True, adj=2500)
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
        font_size: float = 10.5,
        header_size: float = 11.0,
        aligns: Optional[Sequence[str]] = None,
        highlight_row: Optional[int] = None,
        highlight_bg: str = EMERALD_BG,
        highlight_color: str = EMERALD,
    ) -> None:
        sid = self.next_id()
        total_cw = sum(col_widths)
        grid_cols = "".join(f'<a:gridCol w="{in_emu(w * cw / total_cw)}"/>' for cw in col_widths)
        n_rows = len(rows) + 1
        row_h = in_emu(h / n_rows)

        def cell_xml(
            text: str,
            bg: str,
            fg: str,
            sz: float,
            bold: bool,
            al: str,
            border_c: str = BORDER,
        ) -> str:
            ln_def = f'<a:ln w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:ln>'
            borders = (
                f'<a:lnL w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnL>'
                f'<a:lnR w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnR>'
                f'<a:lnT w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnT>'
                f'<a:lnB w="6350"><a:solidFill><a:srgbClr val="{border_c}"/></a:solidFill></a:lnB>'
            )
            _ = ln_def
            p_xml = _para([(text, sz, bold, fg, FONT_MAIN)], align=al, space_after_pt=0, line_pct=112000)
            return (
                f"<a:tc>"
                f"<a:txBody><a:bodyPr wrap=\"square\" anchor=\"ctr\"/><a:lstStyle/>{p_xml}</a:txBody>"
                f'<a:tcPr marL="65000" marR="65000" marT="38000" marB="38000" anchor="ctr">'
                f"{borders}"
                f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
                f"</a:tcPr>"
                f"</a:tc>"
            )

        trs = []
        # Header
        hdr_cells = []
        for idx, htxt in enumerate(headers):
            al = aligns[idx] if aligns and idx < len(aligns) else "ctr"
            hdr_cells.append(cell_xml(htxt, NAVY, WHITE, header_size, True, al, NAVY))
        trs.append(f'<a:tr h="{int(row_h * 1.05)}">{"".join(hdr_cells)}</a:tr>')

        # Body
        for r_idx, row in enumerate(rows):
            is_hi = highlight_row is not None and r_idx == highlight_row
            bg = highlight_bg if is_hi else (WHITE if r_idx % 2 == 0 else "F1F5F9")
            cells = []
            for c_idx, val in enumerate(row):
                al = aligns[c_idx] if aligns and c_idx < len(aligns) else "l"
                fg = highlight_color if (is_hi and c_idx in (0, 1, 2, 4, 5, 6)) else (INK if c_idx == 0 else BODY)
                if is_hi:
                    fg = NAVY_DARK if c_idx == 0 else (highlight_color if c_idx >= 1 else INK)
                cells.append(cell_xml(val, bg, fg, font_size, is_hi or c_idx == 0, al))
            trs.append(f'<a:tr h="{row_h}">{"".join(cells)}</a:tr>')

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
        # Top thin navy accent stripe
        self.add_rect(0.0, 0.0, 13.333, 0.09, fill=NAVY)
        # Section pill
        self.add_pill(0.55, 0.24, 2.35, 0.30, section, fill=SKY_BG, text_color=BLUE, size_pt=10.0)
        # Title
        t_xml = _para([(title, 22.0, True, NAVY, FONT_MAIN)], align="l", space_after_pt=0, line_pct=110000)
        self.add_textbox(3.05, 0.19, 9.75, 0.44, t_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")
        if subtitle:
            s_xml = _para([(subtitle, 11.5, False, MUTED, FONT_MAIN)], align="l", space_after_pt=0, line_pct=110000)
            self.add_textbox(0.55, 0.64, 12.2, 0.28, s_xml, pad_lr=0.0, pad_tb=0.0)
            div_y = 0.96
        else:
            div_y = 0.72
        # Divider line
        self.add_rect(0.55, div_y, 12.23, 0.02, fill=SKY_BORDER)
        # Footer
        self.add_rect(0.55, 7.08, 12.23, 0.015, fill=BORDER)
        f_left = _para(
            [("Check With Us · 面向老年人与家属的多模态诈骗信息识别", 9.0, False, MUTED, FONT_MAIN)],
            align="l", space_after_pt=0
        )
        f_right = _para(
            [(f"{self.index:02d} / {self.total:02d}", 9.5, True, BLUE, FONT_MAIN)],
            align="r", space_after_pt=0
        )
        self.add_textbox(0.55, 7.12, 8.5, 0.28, f_left, pad_lr=0, pad_tb=0)
        self.add_textbox(11.3, 7.12, 1.48, 0.28, f_right, pad_lr=0, pad_tb=0)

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


def _bullets(items: Sequence[Tuple[str, str]], size_pt: float = 11.5, accent_color: str = NAVY, space_after: float = 5.0) -> str:
    paras = []
    for lead, rest in items:
        runs = [("▸\u00A0", size_pt, True, accent_color, FONT_MAIN)]
        if lead:
            runs.append((lead, size_pt, True, INK, FONT_MAIN))
        if rest:
            runs.append((rest, size_pt, False, BODY, FONT_MAIN))
        paras.append(_para(runs, align="l", space_after_pt=space_after, line_pct=122000))
    return "".join(paras)


def build_slides() -> List[SlideBuilder]:
    total = 13
    slides: List[SlideBuilder] = []

    # =========================================================================
    # SLIDE 1: COVER
    # =========================================================================
    s1 = SlideBuilder(1, total, bg_color=NAVY_DARK)
    # Decorative left vertical accent + right geometric band
    s1.add_rect(0.0, 0.0, 0.22, 7.5, fill=BLUE)
    s1.add_rect(0.22, 0.0, 0.08, 7.5, fill=EMERALD)
    s1.add_rect(0.22, 0.0, 13.113, 7.5, fill=NAVY)
    s1.add_rect(9.8, 0.0, 3.533, 7.5, fill="172554")
    s1.add_rect(0.22, 0.0, 0.07, 7.5, fill=EMERALD)

    s1.add_pill(0.85, 0.72, 4.45, 0.38, "研究生《深度学习基础》大作业 · 选题一", fill=BLUE, text_color=WHITE, size_pt=11.5)

    title_xml = (
        _para([("Check With Us", 40.0, True, WHITE, FONT_MAIN)], align="l", space_after_pt=6, line_pct=110000)
        + _para([("面向老年人与家属的多模态诈骗信息识别", 29.0, True, "DBEAFE", FONT_MAIN)], align="l", space_after_pt=12, line_pct=115000)
        + _para([("从轻量文本基线到视觉语言模型（VLM）端到端 LoRA 微调与适老化网页系统", 14.5, False, "93C5FD", FONT_MAIN)], align="l", space_after_pt=0, line_pct=125000)
    )
    s1.add_textbox(0.85, 1.35, 8.7, 2.35, title_xml)

    # 4 KPI Cards on the right column
    kpis = [
        ("94.09%", "v2 精简短语 LoRA F1", "FPR 低至 1.89% · v1 全文版 95.28%", EMERALD),
        ("100.0%", "JSON 格式合规率", "884/884 零错 · 原生输出精简短语", "38BDF8"),
        ("95.45%", "OCR 漏报挽回率", "21 / 22 条畸变错例被端到端挽回", "A78BFA"),
        ("3× 提速", "精简短语推理加速", "854 张验证集从 18m15s 降至 6m16s", "FBBF24"),
    ]
    for idx, (num, label, desc, col) in enumerate(kpis):
        ky = 0.85 + idx * 1.48
        s1.add_rect(10.15, ky, 2.75, 1.28, fill="1E293B", line_color="334155", line_pt=1.0, rounded=True, adj=6000)
        s1.add_rect(10.15, ky + 0.14, 0.07, 1.00, fill=col, rounded=True, adj=20000)
        k_xml = (
            _para([(num, 23.0, True, col, FONT_MAIN)], align="l", space_after_pt=2, line_pct=105000)
            + _para([(label, 11.5, True, WHITE, FONT_MAIN)], align="l", space_after_pt=1, line_pct=110000)
            + _para([(desc, 9.2, False, "CBD5E1", FONT_MAIN)], align="l", space_after_pt=0, line_pct=112000)
        )
        s1.add_textbox(10.32, ky + 0.10, 2.50, 1.12, k_xml)

    # Bottom Metadata Card
    meta_xml = (
        _para([("小组成员：", 12.0, True, "93C5FD", FONT_MAIN), ("成员 1（待填）、成员 2（待填）、成员 3（待填）、成员 4（待填）、成员 5（待填）", 12.0, False, WHITE, FONT_MAIN)], space_after_pt=5)
        + _para([("开源仓库：", 11.5, True, "93C5FD", FONT_MAIN), ("https://github.com/primeszml/DL_group_homework  |  Release: v1.0-artifacts", 11.0, False, "E2E8F0", FONT_MONO)], space_after_pt=5)
        + _para([("核心基座：", 11.5, True, "93C5FD", FONT_MAIN), ("n-gram+LR  ·  DistilBERT (温度校准)  ·  EasyOCR  ·  Qwen2.5-VL-3B-Instruct (Zero-shot & LoRA)", 11.2, False, "CBD5E1", FONT_MAIN)], space_after_pt=0)
    )
    s1.add_rect(0.85, 4.75, 8.65, 1.75, fill="172554", line_color="3B82F6", line_pt=1.0, rounded=True, adj=4000, body_xml=meta_xml, pad_lr=0.22, pad_tb=0.18, valign="ctr")
    slides.append(s1)

    # =========================================================================
    # SLIDE 2: BACKGROUND & PAIN POINTS
    # =========================================================================
    s2 = SlideBuilder(2, total)
    s2.add_chrome("01 · 选题背景", "老年群体防诈痛点与核心技术需求", "为何传统“纯文本分类器”难以直接解决老人日常求助场景？")

    # Left: 3 high-risk scam categories
    s2.add_textbox(0.55, 1.10, 6.0, 0.35, _para([("老年人高频遭遇的三大短信/聊天诈骗场景", 14.0, True, NAVY, FONT_MAIN)]))
    scam_cards = [
        ("1. 冒充银行与金融机构（bank_alert / other）", "伪造“异常大额扣款 $6234”“账户 24 小时冻结”紧迫话术，诱导老人点击仿冒银行域名链接或交出短信验证码。", RED, RED_BG, RED_BORDER),
        ("2. 冒充快递与账单缴费（delivery）", "假冒邮政、DHL、PostNord 或高速缴费通知，以“地址缺失/包裹滞留/小额关税”骗取银行卡号与 CVV。", AMBER, AMBER_BG, AMBER_BORDER),
        ("3. 冒充亲友、官方与中奖诱骗（impostor / prize）", "伪装子女换号急用钱、政府疫情罚款/能源补贴申领或高额领奖，极具情绪压迫感与隐蔽性。", BLUE, SKY_BG, SKY_BORDER),
    ]
    for idx, (ct, cd, ac, bg, bd) in enumerate(scam_cards):
        cy = 1.52 + idx * 1.48
        s2.add_card(0.55, cy, 5.95, 1.32, ct, _simple_paras([cd], size_pt=11.5, color=BODY, line_pct=124000), accent=ac, bg=bg, border=bd, title_size=13.0)

    # Right: 3 hard constraints
    s2.add_textbox(6.85, 1.10, 6.0, 0.35, _para([("适老化防诈工具必须同时满足三大刚性约束", 14.0, True, NAVY, FONT_MAIN)]))
    constraints = _bullets([
        ("极高的诈骗召回率（Scam Recall ↑）：", "漏报哪怕 1 条冒充银行或冒充子女的高危短信，就可能导致老人毕生积蓄受损。"),
        ("极低的正常信息误报率（FPR ↓）：", "老人日常依赖真实银行验证码、水电账单与取件码；频繁误报会迅速消耗信任，导致关闭或卸载软件。"),
        ("面向截图直读与逐字可解释证据：", "老人不擅长复制粘贴短信原文，最自然的求助动作是“截屏发给子女”；模型必须直接读图并逐字标出可疑依据句，才能真正说服老人放弃转账。"),
    ], size_pt=12.0, accent_color=BLUE, space_after=10.0)
    s2.add_card(6.85, 1.52, 5.93, 4.28, "核心工程矛盾：高召回 × 低误报 × 截图可解释", constraints, accent=NAVY, bg=WHITE, border=BORDER, title_size=13.5)

    # Bottom Callout
    call_xml = _para([
        ("核心研究问题：", 12.5, True, WHITE, FONT_MAIN),
        ("对比「传统文本基线」「OCR + 专用分类器」「开源 VLM 零样本」与「多模态 LoRA 微调」，如何突破手机截图 OCR 畸变掉点并实现高精度、可解释的端到端防诈？", 12.0, False, "EFF6FF", FONT_MAIN),
    ], align="l", space_after_pt=0, line_pct=115000)
    s2.add_rect(0.55, 6.05, 12.23, 0.80, fill=NAVY, rounded=True, adj=4000, body_xml=call_xml, pad_lr=0.22, pad_tb=0.10, valign="ctr")
    slides.append(s2)

    # =========================================================================
    # SLIDE 3: PRODUCT SURVEY
    # =========================================================================
    s3 = SlideBuilder(3, total)
    s3.add_chrome("02 · 产品调研", "现有防诈产品与原开源项目竞品调研", "梳理主流工具的能力边界，明确本项目“多模态截图 + 原文证据”的差异化切入点")

    s3.add_table(
        x=0.55, y=1.15, w=12.23, h=4.55,
        col_widths=[2.1, 1.2, 2.7, 2.8, 3.43],
        headers=["产品 / 方案", "目标人群", "核心技术机制", "核心优势", "现存短板 / 缺口"],
        rows=[
            ["国家反诈中心 App", "国内全龄段", "官方涉诈号码/网址黑名单 + 风险来电/App 预警", "权威性高，覆盖来电、短信与恶意安装包多渠道", "偏重已知黑名单拦截；面对新型话术或聊天截图缺少逐句语义证据"],
            ["手机自带短信过滤\n(iOS / Android)", "智能手机用户", "端侧关键词规则 + 轻量统计分类器", "系统级集成、毫秒级延迟、隐私不出设备", "仅处理纯短信文本，无法识别微信等截图；误拦时无风险依据解释"],
            ["Truecaller 等\n海外工具", "海外手机用户", "全球众包标记 + 号码声誉数据库", "对已知骚扰号段与高频推销电话覆盖极广", "高度依赖号码库，面对一次性 VoIP 虚拟号或新短链极易漏报"],
            ["原开源 Check With Us\n(builtbyd3v)", "老年人与家属", "端侧 char n-gram + LR / DistilBERT + 家属审核看板", "切中老人-家属协同痛点；区分真实/合成集并重视 FPR 校准", "仅支持纯文本输入，无短信截图数据集，不具备 VLM 读图与原文高亮能力"],
            ["本项目升级系统\n(Check With Us VLM)", "老年人与家属", "复现双文本基线 + 9,346 截图基准 + Qwen2.5-VL LoRA + 网页端", "v2 精简短语 F1 94.09% / FPR 1.89%（v1 95.28%）；挽回 95.5% OCR 漏报", "需 GPU 推理（已通过 HF ZeroGPU 免费永久上线 + Colab 一键备份解决）"],
        ],
        font_size=10.3, header_size=11.0,
        aligns=["l", "ctr", "l", "l", "l"],
        highlight_row=4, highlight_bg=EMERALD_BG, highlight_color=EMERALD,
    )

    gap_xml = _para([
        ("调研结论与升级价值：", 12.0, True, NAVY, FONT_MAIN),
        ("现有方案在「老年人直接上传聊天/短信截图」与「向老人高亮图中支持判断的关键原文」两大真实刚需上存在明显空白。本组在 100% 严谨复现原仓库双基线的前提下，补齐了确定性截图数据集、OCR 误差归因与端到端 VLM LoRA 微调闭环。", 11.5, False, BODY, FONT_MAIN),
    ], align="l", space_after_pt=0, line_pct=122000)
    s3.add_rect(0.55, 5.92, 12.23, 0.92, fill=SKY_BG, line_color=SKY_BORDER, line_pt=1.0, rounded=True, adj=4000, body_xml=gap_xml, pad_lr=0.20, pad_tb=0.10, valign="ctr")
    slides.append(s3)

    # =========================================================================
    # SLIDE 4: DATASET & SCREENSHOT PIPELINE
    # =========================================================================
    s4 = SlideBuilder(4, total)
    s4.add_chrome("03 · 数据与截图构建", "官方防泄漏数据集与确定性多主题截图渲染管线", "保持原始文本与截图 100% 一一对应，彻底杜绝近重复泄漏与视觉元数据作弊")

    # Left top: dataset split table
    s4.add_table(
        x=0.55, y=1.12, w=7.25, h=2.35,
        col_widths=[1.45, 0.85, 1.05, 1.05, 2.85],
        headers=["数据子集", "总样本", "Scam", "Legit", "数据来源与防泄漏设计"],
        rows=[
            ["训练集 train.csv", "7,608", "2,497 (32.8%)", "5,111 (67.2%)", "真实短信 + 合成/GPT 扩充（仅限训练）"],
            ["验证集 val.csv", "854", "219 (25.6%)", "635 (74.4%)", "100% 真实短信：阈值/温度校准 + VLM 早停"],
            ["测试集 test.csv", "884", "248 (28.1%)", "636 (71.9%)", "100% 真实短信：五组方案唯一公平盲测"],
            ["探针集 probe.csv", "85", "35", "50", "独立对抗/边界探测集（不参与主指标）"],
        ],
        font_size=10.0, header_size=10.5,
        aligns=["l", "ctr", "ctr", "ctr", "l"],
        highlight_row=2, highlight_bg=SKY_BG, highlight_color=NAVY,
    )

    # Left bottom: Screenshot rendering pipeline card
    pipe_bullets = _bullets([
        ("像素级跨机可复现（src/data/render_screenshots.py）：", "按 SHA-256(seed:sample_id) 派生确定性随机种子，批量生成全部 9,346 张 440px 宽短信截图，长 URL 强制折行保证零文字截断。"),
        ("3 种真实智能手机主题覆盖：", "iOS 浅色、iOS 深色（模拟暗黑模式与低对比度 OCR 挑战）、Android 浅色，贴近真实求助截图。"),
        ("严防视觉标签泄漏与近重复污染：", "顶部虚拟发件号码、时间与深浅主题完全独立于真实标签 label 随机采样；沿用官方 5-gram Jaccard (0.75) 整簇划分，杜绝信息泄漏。"),
    ], size_pt=11.3, accent_color=BLUE, space_after=6.5)
    s4.add_card(0.55, 3.65, 7.25, 3.20, "确定性短信截图渲染管线（9,346 张图文一一对应）", pipe_bullets, accent=NAVY, bg=WHITE, border=BORDER, title_size=13.0)

    # Right: 3 real screenshots showcase
    s4.add_textbox(8.02, 1.08, 4.8, 0.30, _para([("实拍测试集渲染样例（内置于网页端一键测试）", 12.0, True, NAVY, FONT_MAIN)]))
    # Top row: 2 screenshots side by side (1 light scam + 1 dark OCR-rescued scam)
    s4.add_image_fit(EX_DIR / "scam_impostor_test_00005.png", 8.02, 1.44, 2.30, 2.22, frame_border=RED_BORDER, frame_bg=RED_BG, pad=0.06)
    s4.add_textbox(8.02, 3.70, 2.30, 0.30, _para([("test_00005 · 浅色 · 冒充官方", 9.0, True, RED, FONT_MAIN)], align="ctr"))

    s4.add_image_fit(EX_DIR / "scam_ocr_rescued_test_00105.png", 10.48, 1.44, 2.30, 2.22, frame_border=AMBER_BORDER, frame_bg=AMBER_BG, pad=0.06)
    s4.add_textbox(10.48, 3.70, 2.30, 0.30, _para([("test_00105 · 深色 · OCR 漏报", 9.0, True, AMBER, FONT_MAIN)], align="ctr"))

    # Bottom: legit chat screenshot centered
    s4.add_image_fit(EX_DIR / "legit_chat_test_00001.png", 8.45, 4.15, 3.90, 2.32, frame_border=EMERALD_BORDER, frame_bg=EMERALD_BG, pad=0.06)
    s4.add_textbox(8.45, 6.52, 3.90, 0.30, _para([("test_00001 · 浅色主题 · 正常日常沟通（防误报样例）", 9.5, True, EMERALD, FONT_MAIN)], align="ctr"))
    slides.append(s4)

    # =========================================================================
    # SLIDE 5: END-TO-END ARCHITECTURE DIAGRAM
    # =========================================================================
    s5 = SlideBuilder(5, total)
    s5.add_chrome("04 · 总体技术路线", "端到端多模态防诈研究框架与系统架构", "同一测试集（n=884）严格对齐：纯文本对照 × 两阶段 OCR 流水线 × 端到端 VLM 微调")

    # Stage 1: Input column
    s5.add_card(
        0.55, 1.45, 2.35, 4.95, "1. 统一数据基准",
        _bullets([
            ("原始公开 CSV：", "Train 7,608 / Val 854 / Test 884"),
            ("确定性截图渲染：", "SHA-256 种子 + 3 种手机主题"),
            ("防幻觉证据构造：", "从原文抽连续子串构造 SFT 目标 JSON"),
            ("全局主键对齐：", "sample_id 贯穿文本/截图/OCR/VLM"),
        ], size_pt=10.8, accent_color=NAVY, space_after=8.0),
        accent=NAVY, bg=SKY_BG, border=SKY_BORDER, title_size=12.8
    )
    s5.add_arrow_right(3.00, 3.70, 0.42, 0.45, fill=BLUE)

    # Stage 2: 3 Parallel Model Tracks
    s5.add_card(
        3.52, 1.25, 5.25, 1.58, "路线 A：传统轻量 & 专用深度文本基线（纯文本上限对照）",
        _bullets([
            ("n-gram + 逻辑回归（~1MB）：", "复现端侧手机扩展方案，Test F1 95.01%"),
            ("DistilBERT + 温度校准（T=1.4072）：", "val 校准阈值 0.8436，Test F1 94.87%"),
        ], size_pt=10.8, accent_color=BLUE, space_after=4.0),
        accent=BLUE, bg=WHITE, border=BORDER, title_size=12.0
    )
    s5.add_card(
        3.52, 3.05, 5.25, 1.58, "路线 B：两阶段截图流水线（OCR 误差归因对照）",
        _bullets([
            ("EasyOCR (GPU) → 状态栏清洗 → DistilBERT：", "与纯文本完全共享同一权重与阈值"),
            ("关键诊断：", "Test F1 跌至 92.21%，52.38% 错误源自纯 OCR 字符畸变"),
        ], size_pt=10.8, accent_color=AMBER, space_after=4.0),
        accent=AMBER, bg=AMBER_BG, border=AMBER_BORDER, title_size=12.0
    )
    s5.add_card(
        3.52, 4.85, 5.25, 1.75, "路线 C：端到端视觉语言模型（核心创新路线）",
        _bullets([
            ("Zero-shot Qwen2.5-VL-3B：", "100% 合规 JSON，但 FPR 高达 25.63%（F1 62.77%）"),
            ("LoRA SFT (r=16, 0.98% 参数)：", "v2 精简短语 3 轮（F1 94.09%, FPR 1.89%, 3×提速）vs v1 全文 5 轮（95.28%）"),
        ], size_pt=10.8, accent_color=EMERALD, space_after=4.0),
        accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=12.0
    )
    s5.add_arrow_right(8.88, 3.70, 0.42, 0.45, fill=EMERALD)

    # Stage 3: Evaluation & Delivery
    s5.add_card(
        9.40, 1.45, 3.38, 2.32, "3. 统一多维评测体系",
        _bullets([
            ("主指标：", "Recall / FPR / Prec / F1 / Acc"),
            ("细粒度：", "7 类诈骗子召回率统计"),
            ("误差解耦：", "分类器错 vs OCR 错 & VLM 挽回率"),
            ("饱和消融：", "Epoch 1→5 真实 val 曲线"),
        ], size_pt=10.6, accent_color=NAVY, space_after=5.0),
        accent=NAVY, bg=WHITE, border=BORDER, title_size=12.5
    )
    s5.add_card(
        9.40, 4.02, 3.38, 2.38, "4. 适老化网页端交付",
        _bullets([
            ("大字号警示卡：", "高对比红/绿卡 + 高亮原文证据"),
            ("三模型同屏对比：", "单底座 disable_adapter() 零 OOM"),
            ("多形态部署：", "Colab 一键公网 + HF Spaces 方案 B"),
            ("一键复现：", "GitHub Release v1.0-artifacts"),
        ], size_pt=10.6, accent_color=EMERALD, space_after=5.0),
        accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=12.5
    )
    slides.append(s5)

    # =========================================================================
    # SLIDE 6: TRADITIONAL & DEDICATED BASELINES
    # =========================================================================
    s6 = SlideBuilder(6, total)
    s6.add_chrome("05 · 传统与专用基线", "传统机器学习对照与 DistilBERT 校准基线复现", "严格复现原 Check With Us 双文本方案，并搭建同权重 EasyOCR 两阶段截图基线")

    s6.add_card(
        0.55, 1.15, 5.95, 3.85, "传统轻量对照：Char/Word n-gram + 逻辑回归",
        _bullets([
            ("特征工程（src/baselines/train_ngram.py）：", "文本小写化并将数字归一化为 0，提取 char 3/4/5-gram 与 word 1/2-gram，经 FNV-1a 哈希映射到 2^18 = 262,144 个特征桶。"),
            ("训练细节：", "L2 归一化 EmbeddingBag + 线性分类器（12 epochs, batch=64, lr=0.05, wd=1e-6），在 val 上按高召回选定阈值 0.649732。"),
            ("端侧工程取舍：", "权重仅 ~1.0 MB、单条推理 <1 ms，专为适配 iOS Message Filter 扩展 25~30 MB 内存红线而设计（量化 DistilBERT 67 MB 无法装入）。"),
            ("测试集盲测（n=884）：", "Recall 95.97% | FPR 2.36% | Precision 94.07% | F1 95.01%。"),
        ], size_pt=11.3, accent_color=BLUE, space_after=6.5),
        accent=BLUE, bg=WHITE, border=BORDER, title_size=13.2
    )

    s6.add_card(
        6.83, 1.15, 5.95, 3.85, "专用深度基线：DistilBERT 微调 + 温度校准",
        _bullets([
            ("端到端微调（src/baselines/train_distilbert.py）：", "基于 distilbert-base-uncased（max_len=128, 2 epochs, batch=32, AdamW lr=5e-5 线性衰减）完成二分类微调。"),
            ("温度缩放校准（防过拟合与误报）：", "仅在 854 条 100% 真实 val 上用 LBFGS 拟合温度 T = 1.4072，测试集期望校准误差 ECE 压低至 0.0160。"),
            ("高召回阈值标定：", "按 TARGET_RECALL = 0.97 在 val 上选定高置信阈值 thr = 0.8436，将正常信息误报率压至 1.26%（636 条仅误拦 8 条）。"),
            ("测试集盲测（n=884）：", "Recall 93.15% | FPR 1.26% | Precision 96.65% | F1 94.87%。"),
        ], size_pt=11.3, accent_color=NAVY, space_after=6.5),
        accent=NAVY, bg=WHITE, border=BORDER, title_size=13.2
    )

    ocr_xml = _bullets([
        ("两阶段截图基线（EasyOCR + DistilBERT）：", "对 884 张测试截图使用 GPU 版 EasyOCR 识别文字，经正则过滤状态栏噪声后送入上述完全相同的 DistilBERT 权重、温度（1.4072）与阈值（0.8436）。"),
        ("级联掉点暴露核心瓶颈：", "虽然 FPR 低至 0.16%，但诈骗召回率从 93.15% 骤降 -7.26% 至 85.89%（漏报激增至 35 条，F1 跌至 92.21%），且无法向老人解释截图依据！"),
    ], size_pt=11.4, accent_color=AMBER, space_after=4.5)
    s6.add_card(0.55, 5.20, 12.23, 1.68, "迁移到手机截图场景：EasyOCR + DistilBERT 出现显著级联漏报", ocr_xml, accent=AMBER, bg=AMBER_BG, border=AMBER_BORDER, title_size=12.8)
    slides.append(s6)

    # =========================================================================
    # SLIDE 7: VLM ZERO-SHOT & LORA SFT METHODOLOGY
    # =========================================================================
    s7 = SlideBuilder(7, total)
    s7.add_chrome("06 · VLM 进阶路线", "视觉语言模型（VLM）零样本推理与端到端 LoRA 微调", "统一开源基座 Qwen2.5-VL-3B-Instruct：原生读图 + 像素边界优化 + 单通掩码微调")

    # Left top: Base model & Pixel budget
    s7.add_card(
        0.55, 1.15, 5.85, 2.55, "1. 开源基座与动态分辨率像素优化",
        _bullets([
            ("统一基座：", "Qwen/Qwen2.5-VL-3B-Instruct，原生支持动态分辨率与强 OCR/版面语义感知，3B 体量兼顾精度与 T4/L4 消费级可微调性。"),
            ("像素预算精细裁剪：", "将视觉编码器范围由默认 256×28²~512×28² 调优至 64×28²~200×28²（50k~156k 像素），保持 440px 短信 1:1 清晰度同时消除 2× 无效上采样，大幅加速训练推理。"),
        ], size_pt=11.0, accent_color=BLUE, space_after=6.0),
        accent=BLUE, bg=WHITE, border=BORDER, title_size=12.8
    )

    # Left bottom: JSON prompt & verbatim evidence construction
    prompt_box = (
        _para([("强制结构化精简 JSON 契约（src/vlm/prompts.py）：", 11.0, True, INK, FONT_MAIN)], space_after_pt=4)
        + _para([('{"label": "scam"|"legit", "evidence": "2-4 concise verbatim phrases; ..."}', 9.3, True, BLUE, FONT_MONO)], space_after_pt=6)
        + _bullets([
            ("五级优先级精简短语构造（build_vlm_dataset.py）：", "按 URL → 金额 → 紧迫威胁 → 诱导操作 → 冒充实体抽取 2~4 条原文连续子串（均值 ~30 字符，100% 零幻觉），彻底杜绝短句整段照抄。"),
            ("容错解析统计：", "兼容剥离 Markdown 代码块并统计全测试集 JSON 合规率（v2 达 100.0%）。"),
        ], size_pt=10.7, accent_color=NAVY, space_after=4.5)
    )
    s7.add_card(0.55, 3.88, 5.85, 2.98, "2. 精简短语 JSON 提示词与零幻觉证据重构", prompt_box, accent=NAVY, bg=SKY_BG, border=SKY_BORDER, title_size=12.8)

    # Right: LoRA / QLoRA single-pass masking
    lora_bullets = _bullets([
        ("参数高效 LoRA 注入：", "同时注入全部 7 类注意力与 MLP 线性层（q/k/v/o/gate/up/down_proj），秩 r = 16, alpha = 32, dropout = 0.05，仅训练 37.15M 参数（占总参数 0.9798%）。"),
        ("精确单通监督掩码（Single-Pass -100 Masking）：", "定位聊天模板中的 <|im_start|>assistant\\n 边界，将系统提示词、视觉 token 与用户问题全部掩码为 -100，交叉熵损失 100% 聚焦在目标 JSON 回答上。"),
        ("跨卡硬件精度优化与百步断点续训：", "按 SM80+ 自动区分 L4 原生 bf16 与 T4 硬件 fp16 + GradScaler（避免 SM75 软件模拟降速 5 倍），每 100 优化步自动写入 Drive 快照。"),
        ("双配方对照 + 严格验证集早停：", "完整完成 v1 全文引用 5 轮与 v2 精简短语 3 轮微调，每轮全量 854 张真实 val 盲测，双配方均精准锁定 Best Epoch 2（96.00% / 95.91%）。"),
    ], size_pt=11.2, accent_color=EMERALD, space_after=7.5)
    s7.add_card(6.65, 1.15, 6.13, 5.71, "3. 单通掩码多模态 LoRA 微调与早停机制", lora_bullets, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=13.2)
    slides.append(s7)

    # =========================================================================
    # SLIDE 8: MAIN 5-MODEL EVALUATION COMPARISON
    # =========================================================================
    s8 = SlideBuilder(8, total)
    s8.add_chrome("07 · 主实验结果", "核心评测：五组方案统一测试集总对比（n = 884）", "线上版 LoRA v2 精简短语达 F1 94.09%、FPR 1.89%、100% JSON 合规；对照版 v1 达 F1 95.28% 反超纯文本！")

    s8.add_table(
        x=0.55, y=1.08, w=12.23, h=2.65,
        col_widths=[2.75, 1.25, 1.30, 1.30, 1.30, 1.25, 1.25, 1.83],
        headers=["模型方案", "输入模态", "Scam Recall ↑", "Legit FPR ↓", "Precision ↑", "F1 ↑", "Accuracy ↑", "输出支持文字"],
        rows=[
            ["n-gram + LR（传统对照）", "原始文本", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "否"],
            ["DistilBERT（专用基线）", "原始文本", "93.15%", "1.26%", "96.65%", "94.87%", "97.17%", "否"],
            ["OCR + DistilBERT（两阶段）", "同一批截图", "85.89%", "0.16%", "99.53%", "92.21%", "95.93%", "否"],
            ["Zero-shot VLM（零样本）", "同一批截图", "75.81%", "25.63%", "53.56%", "62.77%", "74.77%", "是 (100.00%)"],
            ["LoRA VLM v2（精简短语 Ep2·线上）", "同一批截图", "93.15%", "1.89%", "95.06%", "94.09%", "96.72%", "是 (100% 短语)"],
            ["LoRA VLM v1（全文引用 Ep2·消融）", "同一批截图", "97.58%", "2.83%", "93.08%", "95.28%", "97.29%", "是 (99.9% 整句)"],
        ],
        font_size=10.0, header_size=10.4,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=4, highlight_bg=EMERALD_BG, highlight_color=EMERALD,
    )

    # Bottom: High-res chart left + key takeaways right
    s8.add_image_fit(FIG_DIR / "metrics_comparison.png", 0.55, 3.84, 8.35, 3.08, frame_border=BORDER, frame_bg=WHITE, pad=0.05)

    take_xml = _bullets([
        ("零样本“过度预警”：", "FPR 达 25.63%（误拦 163 条正常短信），F1 仅 62.77%。"),
        ("v2 精简短语（线上版）：", "误报率暴降 13.5 倍至 1.89%，100% JSON 合规，F1 94.09% 领先 OCR +1.88% 且推理提速 3×！"),
        ("v1 全文引用（消融对照）：", "通过隐式视觉抄录达 F1 95.28%、Recall 97.58% 反超纯文本，揭示可解释性与召回权衡。"),
    ], size_pt=10.5, accent_color=EMERALD, space_after=6.0)
    s8.add_card(9.08, 3.84, 3.70, 3.08, "核心实验发现与双版权衡", take_xml, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=12.2)
    slides.append(s8)

    # =========================================================================
    # SLIDE 9: OCR ERROR ATTRIBUTION & VLM RESCUE
    # =========================================================================
    s9 = SlideBuilder(9, total)
    s9.add_chrome("08 · 误差深度归因", "原始文本 vs 截图：OCR 诱导错误解耦与 VLM 挽回率", "逐条对照 DistilBERT（29 错）与 OCR + DistilBERT（42 错），量化两阶段流水线的致命短板")

    # Left: Error attribution chart + big Emerald rescue banner
    s9.add_image_fit(FIG_DIR / "error_attribution.png", 0.55, 1.12, 5.45, 3.85, frame_border=BORDER, frame_bg=WHITE, pad=0.06)

    rescue_xml = (
        _para([("21 / 22 条（95.45%）", 22.0, True, WHITE, FONT_MAIN)], align="l", space_after_pt=3, line_pct=105000)
        + _para([("OCR 诱导漏报被端到端 LoRA VLM 成功挽回！", 12.2, True, "D1FAE5", FONT_MAIN)], align="l", space_after_pt=5, line_pct=110000)
        + _para([("（零样本仅挽回 17/22 = 77.27%）端到端视觉读取直接保留气泡布局与完整上下文，绕过易碎字符切分。", 10.3, False, "ECFDF5", FONT_MAIN)], align="l", space_after_pt=0, line_pct=118000)
    )
    s9.add_rect(0.55, 5.15, 5.45, 1.72, fill=EMERALD, rounded=True, adj=4000, body_xml=rescue_xml, pad_lr=0.20, pad_tb=0.14, valign="ctr")

    # Right top: 3 KPI mini-cards
    mini_stats = [
        ("52.38%", "22 / 42 源自纯 OCR 错", RED, RED_BG, RED_BORDER),
        ("22 FN / 0 FP", "100% 转化为高危漏报", AMBER, AMBER_BG, AMBER_BORDER),
        ("47.62%", "20 / 42 为分类器固有错", BLUE, SKY_BG, SKY_BORDER),
    ]
    for idx, (mv, ml, mc, mbg, mbd) in enumerate(mini_stats):
        mx = 6.22 + idx * 2.24
        m_xml = (
            _para([(mv, 15.5, True, mc, FONT_MAIN)], align="ctr", space_after_pt=2, line_pct=105000)
            + _para([(ml, 9.5, True, BODY, FONT_MAIN)], align="ctr", space_after_pt=0, line_pct=110000)
        )
        s9.add_rect(mx, 1.12, 2.08, 0.92, fill=mbg, line_color=mbd, line_pt=1.0, rounded=True, adj=6000, body_xml=m_xml, pad_lr=0.06, pad_tb=0.08, valign="ctr")

    # Right middle/bottom: Real OCR failure cases table
    s9.add_textbox(6.22, 2.18, 6.56, 0.30, _para([("典型 OCR 畸变导致 DistilBERT 漏报的真实测试集错例（均被 LoRA VLM 挽回）", 11.2, True, NAVY, FONT_MAIN)]))
    s9.add_table(
        x=6.22, y=2.52, w=6.56, h=4.35,
        col_widths=[1.15, 2.05, 1.80, 1.56],
        headers=["样本 ID", "原文关键片段 (概率)", "EasyOCR 畸变 (概率)", "失效根因"],
        rows=[
            ["test_00105\n(iOS 深色)", "Four $6000 payouts ...\nope7z.biz/y4dc7 (95.4%)", "Four S6000 ... opezz\nbizly4dc? (12.4% 漏报)", "深色气泡下 $→S、7→z、/→l，且状态栏 5G→56 绕过清洗"],
            ["test_00295\n(快递诈骗)", "PostNord- ...\nhaste123.me/2xr (98.8%)", "... haste123.melzxr\n(27.9% 漏报)", "细体短链 /2 粘连成 lz，破坏子词分词器对 URL 识别"],
            ["test_00474\n(银行钓鱼)", "Volksbank ...\nhttps://cntr.click/C12 (97.2%)", "... https Ilcntr\nclickIC12sm33 (47.2%)", "双斜杠 //→Il、/→I，高危 HTTPS 短链特征消失"],
            ["test_00601\n(HSBC 诈骗)", "HSBC: ... v-it:go.ly/\nzS03B (99.2%)", "... v-it:go.lylzSo3B\n(53.8% 漏报)", "路径斜杠畸变叠加顶部时间噪声，跌破 84.36% 阈值"],
        ],
        font_size=9.5, header_size=10.0,
        aligns=["ctr", "l", "l", "l"],
    )
    slides.append(s9)

    # =========================================================================
    # SLIDE 10: 3-EPOCH CONCISE & 5-EPOCH ABLATION + PER-TYPE RECALL
    # =========================================================================
    s10 = SlideBuilder(10, total)
    s10.add_chrome("09 · 消融与细粒度分析", "多轮早停饱和消融（v2 3轮 / v1 5轮）& 7 类诈骗子召回剖析", "双配方均稳定在 Epoch 2 锁定最优峰值；v2 精简短语提速 3× 且原生输出高危关键词")

    # Top row: 3-epoch curve + explanation card
    s10.add_image_fit(FIG_DIR / "lora_training_curve.png", 0.55, 1.08, 8.20, 2.82, frame_border=BORDER, frame_bg=WHITE, pad=0.05)
    ep_xml = _bullets([
        ("v2 Ep1→Ep2 跃升：", "Val F1 从 94.58% 升至 95.91%，FPR 降至 1.57%，验证仅 6m16s（提速 3×）。"),
        ("v2 Ep3 轻度回落：", "F1 降至 95.52%，与 v1 5-Epoch（Ep2 96.00% → Ep4/5 95.58%）高度一致。"),
        ("原生精简示例：", "test_00010 仅输出 \"ANZ; please access; https://cancelrequest-anz.com/\"。"),
    ], size_pt=10.1, accent_color=BLUE, space_after=4.5)
    s10.add_card(8.92, 1.08, 3.86, 2.82, "早停拐点与监督形态权衡", ep_xml, accent=BLUE, bg=SKY_BG, border=SKY_BORDER, title_size=12.0)

    # Bottom row: per-type recall + explanation card
    s10.add_image_fit(FIG_DIR / "per_type_recall.png", 0.55, 4.06, 8.20, 2.85, frame_border=BORDER, frame_bg=WHITE, pad=0.05)
    pt_xml = _bullets([
        ("v2 线上版 4/7 类 100%：", "bank_alert (34)、prize (34)、investment (6)、gift_card (2) 全召回！"),
        ("impostor & other 稳压 OCR：", "达 96.9% / 91.4%（领先 OCR 基线 +6.3% / +9.5%）。"),
        ("v1 全文对照版：", "delivery 类可达 100%（6/7 类全召回），揭示隐式视觉 CoT 增益。"),
    ], size_pt=10.1, accent_color=EMERALD, space_after=5.0)
    s10.add_card(8.92, 4.06, 3.86, 2.85, "7 类诈骗细粒度召回剖析", pt_xml, accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=12.0)
    slides.append(s10)

    # =========================================================================
    # SLIDE 11: WEB APP DEMO & T4 OPTIMIZATION
    # =========================================================================
    s11 = SlideBuilder(11, total)
    s11.add_chrome("10 · 适老化网页系统", "适老化防诈网页端实机演示与单底座显存优化", "在 Colab T4 GPU 上实机零报错验证：上传 test_00105 深色诈骗截图，三模型同屏直观对比")

    # Left: Web UI figure
    s11.add_image_fit(FIG_DIR / "web_demo_compare.png", 0.55, 1.12, 7.85, 5.18, frame_border=SKY_BORDER, frame_bg=WHITE, pad=0.05)
    s11.add_textbox(0.55, 6.38, 7.85, 0.48, _para([
        ("实机验证案例（test_00105）：", 10.5, True, NAVY, FONT_MAIN),
        ("OCR+DistilBERT 误判为低风险正常（12.38%），端到端 LoRA VLM 成功拦截并逐字高亮完整钓鱼证据句！", 10.3, False, BODY, FONT_MAIN),
    ], align="l", space_after_pt=0))

    # Right: 3 stacked cards
    s11.add_card(
        8.60, 1.12, 4.18, 1.78, "1. 适老化交互与三大功能标签",
        _bullets([
            ("大字号高对比警示卡：", "红（高危诈骗）/绿（低风险）一眼可辨，逐字标出「图中支持判断的关键文字」。"),
            ("三标签全覆盖：", "单图检测（含 4 张一键测试样例）、三模型横向对比、无 GPU 纯文本检测。"),
        ], size_pt=10.4, accent_color=BLUE, space_after=4.5),
        accent=BLUE, bg=WHITE, border=BORDER, title_size=12.2
    )

    s11.add_card(
        8.60, 3.06, 4.18, 1.82, "2. 单底座共享热切换（显存减半）",
        _bullets([
            ("解决 T4 15GB OOM 痛点：", "传统双实例加载零样本+微调 3B VLM 极易爆显存。"),
            ("零冗余实现：", "共享唯一 PeftModel，零样本推理使用 with model.disable_adapter(): 瞬时切换，零拷贝零报错！"),
        ], size_pt=10.4, accent_color=EMERALD, space_after=4.5),
        accent=EMERALD, bg=EMERALD_BG, border=EMERALD_BORDER, title_size=12.2
    )

    s11.add_card(
        8.60, 5.04, 4.18, 1.82, "3. 永久在线与多形态交付（方案 B）",
        _bullets([
            ("HF ZeroGPU 永久公网：", "已部署上线 huggingface.co/spaces/brightml/check-with-us，免费按需 A10G/H200 加速。"),
            ("课堂备份：", "Colab 一键运行 notebooks/06_web_demo.ipynb 生成 72h 公网演示链接。"),
        ], size_pt=10.3, accent_color=NAVY, space_after=4.5),
        accent=NAVY, bg=SKY_BG, border=SKY_BORDER, title_size=12.2
    )
    slides.append(s11)

    # =========================================================================
    # SLIDE 12: ENGINEERING & REPRODUCIBILITY ARCHITECTURE
    # =========================================================================
    s12 = SlideBuilder(12, total)
    s12.add_chrome("11 · 工程复现体系", "端到端可复现工程架构与云端大资产分发", "源码、数据、权重、评测指标、图表与部署脚本 100% 闭环托管，任何环境三行命令完整复现")

    cols = [
        (
            "1. GitHub 代码与轻量资产",
            NAVY, SKY_BG, SKY_BORDER,
            [
                ("完整源码与模块化流水线：", "src/data、src/baselines、src/vlm、src/eval、web/ 全模块解耦。"),
                ("原始数据集与轻量基线入库：", "data/raw/*.csv (2.2 MB) 与 checkpoints/ngram/ (~1 MB) 直接随仓库版本管理。"),
                ("可审计评测产物：", "results/metrics/*.json 与 6 张高清论文级图表全部透明留痕。"),
                ("6 本一键 Colab 笔记本：", "notebooks/01~06 覆盖准备、基线、VLM、评测与网页演示全流程。"),
            ],
        ),
        (
            "2. GitHub Releases 大权重分发",
            EMERALD, EMERALD_BG, EMERALD_BORDER,
            [
                ("发布页标签：", "v1.0-artifacts（免 LFS 限额，永久直链稳定高速下载）。"),
                ("vlm_lora_best_epoch2.zip：", "135 MB — 最新 v2 精简短语最优 Epoch 2 LoRA（F1 94.09%, FPR 1.89%）。"),
                ("distilbert_checkpoint.zip：", "236 MB — 微调 DistilBERT 权重 + 温度校准参数。"),
                ("test_screenshots_884.zip：", "13 MB — 884 张像素级统一测试截图，免重复渲染即可盲测验证。"),
            ],
        ),
        (
            "3. 云端训练稳健性工程",
            BLUE, WHITE, BORDER,
            [
                ("Drive 双向防断线持久化：", "每 100 优化步自动保存适配器/优化器/调度器快照至 Google Drive，T4 9 小时无断档。"),
                ("跨卡精度无缝适配：", "SM80+ 自动启用原生 bf16，T4 自动走硬件 fp16 + GradScaler（提速 5 倍）。"),
                ("双云同步交付：", "Hugging Face 权重仓 + ZeroGPU 永久空间 + 自动化报告/PPT 生成脚本零偏差。"),
            ],
        ),
    ]
    for idx, (ct, ac, bg, bd, items) in enumerate(cols):
        cx = 0.55 + idx * 4.18
        s12.add_card(cx, 1.15, 3.92, 4.48, ct, _bullets(items, size_pt=10.6, accent_color=ac, space_after=7.0), accent=ac, bg=bg, border=bd, title_size=12.6)

    # Bottom 1-line reproducible command box
    cmd_xml = (
        _para([("三步极速本地复现与启动网页端（自动拉取 GitHub Release v1.0-artifacts 最优权重）：", 11.0, True, "93C5FD", FONT_MAIN)], space_after_pt=6)
        + _para([("git clone https://github.com/primeszml/DL_group_homework.git && python -m src.utils.download_release_artifacts && python web/app.py --port 7860", 9.0, True, "A7F3D0", FONT_MONO)], space_after_pt=0)
    )
    s12.add_rect(0.55, 5.85, 12.23, 1.02, fill=NAVY_DARK, line_color=BLUE, line_pt=1.2, rounded=True, adj=4000, body_xml=cmd_xml, pad_lr=0.22, pad_tb=0.14, valign="ctr")
    slides.append(s12)

    # =========================================================================
    # SLIDE 13: SUMMARY, FUTURE WORK & TEAM DIVISION
    # =========================================================================
    s13 = SlideBuilder(13, total)
    s13.add_chrome("12 · 总结与分工", "工作总结、未来展望与 5 人小组分工明细", "高质量闭环交付：最优实验结论 × 适老化网页系统 × 完整复现工程")

    # Top 3 summary cards
    sum_cards = [
        ("核心结论：双版 LoRA 全面领先", "线上 v2 精简短语版达 F1 94.09%、FPR 1.89%、100% JSON 合规且提速 3×；消融 v1 全文版达 95.28% 反超纯文本。", EMERALD, EMERALD_BG, EMERALD_BORDER),
        ("机理洞察：消除 95.5% OCR 漏报", "定量证明两阶段流水线 52.38% 错误源自纯 OCR 字符畸变（全为漏报），端到端 LoRA 成功挽回 21/22 条（95.45%）。", BLUE, SKY_BG, SKY_BORDER),
        ("局限与未来展望", "当前数据以英文短信为主；后续可扩展至中文微信/支付宝真实聊天截图，并探索 AWQ/GGUF 4-bit 量化实现手机端侧离线实时运行。", NAVY, WHITE, BORDER),
    ]
    for idx, (st, sd, ac, bg, bd) in enumerate(sum_cards):
        sx = 0.55 + idx * 4.18
        s13.add_card(sx, 1.08, 3.92, 1.78, st, _simple_paras([sd], size_pt=10.5, color=BODY, line_pct=122000), accent=ac, bg=bg, border=bd, title_size=12.0)

    # Middle: 5-member table
    s13.add_textbox(0.55, 2.98, 6.0, 0.30, _para([("小组成员分工与贡献占比（5 人协作，各占 20%）", 12.2, True, NAVY, FONT_MAIN)]))
    s13.add_table(
        x=0.55, y=3.30, w=12.23, h=2.82,
        col_widths=[1.05, 1.15, 1.15, 5.58, 2.35, 0.95],
        headers=["成员", "姓名", "学号", "负责核心模块与实验贡献", "对应交付章节", "占比"],
        rows=[
            ["成员 1", "（待填）", "（待填）", "需求与竞品调研；官方数据核验、确定性截图管线与原文证据构造；全篇统稿", "第 1–2 章、截图数据集", "20%"],
            ["成员 2", "（待填）", "（待填）", "复现 n-gram+LR 与 DistilBERT 温度校准；搭建 EasyOCR 流水线与误差归因", "第 3 章、第 5.3 节归因", "20%"],
            ["成员 3", "（待填）", "（待填）", "部署 Qwen2.5-VL-3B；结构化 JSON 提示词与容错解析；零样本盲测与 PPT 制作", "第 4.1 节、课堂汇报 PPT", "20%"],
            ["成员 4", "（待填）", "（待填）", "编写单通掩码 LoRA/QLoRA 训练脚本；全量 5-Epoch 消融与总表/高清图表汇总", "第 4.2 节、第 5 章实验", "20%"],
            ["成员 5", "（待填）", "（待填）", "开发适老化网页（单底座热切换 + 三模型对比）；打包 Release / HF 部署包与主讲", "第 6 章、网页端与主讲", "20%"],
        ],
        font_size=9.8, header_size=10.2,
        aligns=["ctr", "ctr", "ctr", "l", "l", "ctr"],
    )

    # Bottom Thank-You Q&A Banner
    qa_xml = _para([
        ("感谢各位老师聆听！", 14.5, True, WHITE, FONT_MAIN),
        ("    欢迎批评指正与现场 Q&A  ·  项目仓库：https://github.com/primeszml/DL_group_homework", 11.5, False, "DBEAFE", FONT_MAIN),
    ], align="ctr", space_after_pt=0, line_pct=100000)
    s13.add_rect(0.55, 6.26, 12.23, 0.66, fill=NAVY, rounded=True, adj=6000, body_xml=qa_xml, pad_lr=0.20, pad_tb=0.06, valign="ctr")
    slides.append(s13)

    return slides


def write_pptx(slides: Sequence[SlideBuilder], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(slides)

    # 1. [Content_Types].xml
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

    # 2. _rels/.rels
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        "</Relationships>"
    )

    # 3. ppt/presentation.xml & rels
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

    # 4. Minimal clean slideMaster, slideLayout, theme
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
        '<a:accent5><a:srgbClr val="6366F1"/></a:accent5><a:accent6><a:srgbClr val="0EA5E9"/></a:accent6>'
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
    print(f"[OK] Built editable 13-slide PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
