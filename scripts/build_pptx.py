"""Build a clean, minimalist 13-slide 16:9 widescreen OpenXML `.pptx` presentation.

Balanced 1-to-1 with the 6-chapter technical report & 6 team members (2 content slides per person):
  P01     封面 (朱明亮)
  P02-P03 01 选题背景与意义（需求调研 + 数据集与截图基准） (章力文)
  P04-P05 02 现有产品调研（主流产品对比 + Check With Us 剖析与扩展） (刘沛岩)
  P06-P07 03 n-gram 方法（架构与原理 + 纯文本评测与 OCR 局限） (李欣怡)
  P08-P09 04 DistilBERT 方法（蒸馏与温度校准 + EasyOCR 两阶段与误差归因） (鞠牧言)
  P10-P11 05 VLM 方法（模型架构与零样本 + V1->V2 数据与 LoRA 消融） (吴泽全)
  P12-P13 06 效果评测（五组全量总对比与分类别召回 + 在线交互演示展示） (朱明亮)

Pure Python stdlib (zipfile + XML + Pillow); fully editable in PowerPoint, WPS, Keynote, and LibreOffice.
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

# Restrained minimalist academic palette
WHITE = "FFFFFF"
INK = "0F172A"
BODY = "334155"
MUTED = "64748B"
NAVY = "1E3A8A"
BLUE = "2563EB"
SOFT_BG = "F8FAFC"
LINE = "E2E8F0"
LINE_MID = "CBD5E1"
EMERALD = "059669"
EMERALD_BG = "ECFDF5"
RED = "DC2626"
RED_BG = "FEF2F2"


def in_emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _rpr(
    size_pt: float = 12.0,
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
    space_after_pt: float = 4.0,
    line_pct: int = 124000,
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
    size_pt: float = 11.2,
    dot_color: str = BLUE,
    space_after: float = 6.5,
    line_pct: int = 128000,
) -> str:
    paras = []
    for lead, rest in items:
        runs: List[Tuple[str, float, bool, str, str]] = [("•\u00A0\u00A0", size_pt, True, dot_color, FONT_MAIN)]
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
        line_pt: float = 0.75,
        rounded: bool = False,
        adj: int = 4500,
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

    def add_section_heading(self, x: float, y: float, w: float, title: str, color: str = NAVY) -> None:
        t_xml = _para([(title, 12.6, True, color, FONT_MAIN)], align="l", space_after_pt=0, line_pct=110000)
        self.add_textbox(x, y, w, 0.30, t_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")
        self.add_rect(x, y + 0.32, w, 0.015, fill=LINE)

    def add_soft_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        body_xml: str,
        fill: str = SOFT_BG,
        border: str = LINE,
        left_accent: Optional[str] = None,
        valign: str = "ctr",
        pad_lr: float = 0.16,
        pad_tb: float = 0.08,
    ) -> None:
        self.add_rect(
            x, y, w, h, fill=fill, line_color=border, line_pt=0.75, rounded=True, adj=2600,
            body_xml=body_xml, pad_lr=pad_lr, pad_tb=pad_tb, valign=valign,
        )
        if left_accent:
            self.add_rect(x + 0.01, y + 0.06, 0.045, h - 0.12, fill=left_accent, line_color=None)

    def add_image_fit(
        self,
        img_path: Path,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        frame_border: Optional[str] = LINE,
        frame_bg: Optional[str] = WHITE,
        pad: float = 0.04,
    ) -> None:
        if frame_bg or frame_border:
            self.add_rect(box_x, box_y, box_w, box_h, fill=frame_bg, line_color=frame_border, line_pt=0.75, rounded=True, adj=1800)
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
        font_size: float = 10.2,
        header_size: float = 10.4,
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
            border_h: str = LINE,
            font: str = FONT_MAIN,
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
                f'<a:tcPr marL="64000" marR="64000" marT="36000" marB="36000" anchor="ctr">'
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
            bg = highlight_bg if is_hi else (WHITE if r_idx % 2 == 0 else SOFT_BG)
            cells = []
            for c_idx, val in enumerate(row):
                al = aligns[c_idx] if aligns and c_idx < len(aligns) else "l"
                if is_hi:
                    fg = INK if c_idx == 0 else highlight_color
                else:
                    fg = INK if c_idx == 0 else BODY
                fnt = FONT_MONO if c_idx in mono_cols else FONT_MAIN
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

    def add_chrome(self, section: str, title: str) -> None:
        k_xml = _para([(section, 9.8, True, BLUE, FONT_MAIN)], align="l", space_after_pt=0, line_pct=105000)
        self.add_textbox(0.65, 0.24, 9.0, 0.24, k_xml, pad_lr=0.0, pad_tb=0.0)

        t_xml = _para([(title, 20.5, True, INK, FONT_MAIN)], align="l", space_after_pt=0, line_pct=108000)
        self.add_textbox(0.65, 0.50, 12.03, 0.42, t_xml, pad_lr=0.0, pad_tb=0.0, valign="ctr")

        self.add_rect(0.65, 0.99, 12.03, 0.015, fill=LINE)

        self.add_rect(0.65, 7.04, 12.03, 0.012, fill=LINE)
        f_left = _para(
            [("Check With Us · 面向老年人与家属的多模态诈骗信息识别", 8.6, False, MUTED, FONT_MAIN)],
            align="l", space_after_pt=0,
        )
        f_right = _para(
            [(f"{self.index:02d} / {self.total:02d}", 9.0, True, MUTED, FONT_MAIN)],
            align="r", space_after_pt=0,
        )
        self.add_textbox(0.65, 7.09, 9.0, 0.25, f_left, pad_lr=0, pad_tb=0)
        self.add_textbox(11.3, 7.09, 1.38, 0.25, f_right, pad_lr=0, pad_tb=0)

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
    total = 13
    slides: List[SlideBuilder] = []

    # =========================================================================
    # [成员 6（朱明亮）· 封面] P01
    # =========================================================================
    s1 = SlideBuilder(1, total, bg_color=WHITE)
    s1.add_rect(0.0, 0.0, 0.22, 7.5, fill=NAVY)

    kicker_xml = _para([("研究生《深度学习基础》课程大作业 · 选题一", 12.0, True, BLUE, FONT_MAIN)], space_after_pt=0)
    s1.add_textbox(1.05, 1.08, 10.5, 0.34, kicker_xml, pad_lr=0, pad_tb=0)

    cover_xml = (
        _para([("Check With Us", 46.0, True, INK, FONT_MAIN)], space_after_pt=8, line_pct=105000)
        + _para([("面向老年人与家属的多模态诈骗信息识别", 25.0, True, NAVY, FONT_MAIN)], space_after_pt=0, line_pct=118000)
    )
    s1.add_textbox(1.05, 1.56, 11.2, 1.80, cover_xml, pad_lr=0, pad_tb=0)

    s1.add_rect(1.05, 3.56, 1.80, 0.04, fill=BLUE)

    route_xml = _para(
        [
            ("研究主线：", 13.0, True, INK, FONT_MAIN),
            ("n-gram 逻辑回归   →   DistilBERT 文本与 EasyOCR 两阶段   →   Qwen2.5-VL-3B LoRA 端到端微调", 13.0, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=130000,
    )
    s1.add_textbox(1.05, 3.84, 11.3, 0.45, route_xml, pad_lr=0, pad_tb=0)

    meta_xml = (
        _para(
            [("小组成员：", 11.5, True, NAVY, FONT_MAIN), ("章力文、刘沛岩、李欣怡、鞠牧言、吴泽全、朱明亮（6 人小组 · 均分工作量）", 11.5, False, INK, FONT_MAIN)],
            space_after_pt=6, line_pct=125000,
        )
        + _para(
            [("代码仓库：", 10.8, True, MUTED, FONT_MAIN), ("github.com/primeszml/DL_group_homework", 10.8, False, BODY, FONT_MONO)],
            space_after_pt=4, line_pct=122000,
        )
        + _para(
            [("在线演示：", 10.8, True, MUTED, FONT_MAIN), ("huggingface.co/spaces/brightml/check-with-us", 10.8, False, BLUE, FONT_MONO)],
            space_after_pt=0, line_pct=122000,
        )
    )
    s1.add_soft_box(1.05, 4.92, 11.20, 1.62, meta_xml, fill=SOFT_BG, border=LINE, valign="ctr", pad_lr=0.28, pad_tb=0.14)
    slides.append(s1)

    # =========================================================================
    # [成员 1（章力文）· 第一章 1/2] P02: 选题背景与意义（需求调研）
    # =========================================================================
    s2 = SlideBuilder(2, total)
    s2.add_chrome("01 / 选题背景与意义（需求调研）", "老年群体防诈需求与总体技术路线")

    s2.add_section_heading(0.65, 1.24, 5.75, "老年诈骗现状与核心需求")
    s2_left_xml = _bullets(
        [
            ("常见诈骗场景：", "冒充银行异常扣款或冻结通知、虚假快递与关税缴费、冒充亲友或政府机构、中奖与投资诱骗等。"),
            ("较高召回率：", "漏报高危诈骗可能导致较大财产损失，模型需要尽可能捕捉各类诈骗信号。"),
            ("较低误报率：", "老年人日常同样接收银行验证码、账单和亲友聊天，误报过多会影响正常使用并导致关闭防护。"),
            ("截图直读与可读依据：", "老人更习惯直接截屏发给子女求助；除风险提示外，还需标出图中可疑链接、金额或威胁措辞以便核实。"),
        ],
        size_pt=11.4, dot_color=BLUE, space_after=9.0, line_pct=130000,
    )
    s2.add_textbox(0.65, 1.72, 5.75, 4.95, s2_left_xml, pad_lr=0, pad_tb=0)

    s2.add_section_heading(6.85, 1.24, 5.83, "总体三阶段技术路线")
    stages = [
        ("阶段一 · 传统轻量文本基线（n-gram + 逻辑回归）", "无需预先构建词表，通过特征哈希与线性层实现约 1.1 MB 超轻量纯文本检测，作为移动端基线对照。", NAVY),
        ("阶段二 · 专用深度模型与两阶段截图方案（DistilBERT + EasyOCR）", "微调 6 层 DistilBERT 并做温度缩放校准建立纯文本上界；再接 EasyOCR 处理手机截图，定量分析识字错误带来的性能损失。", BLUE),
        ("阶段三 · 端到端视觉语言模型微调（Qwen2.5-VL-3B + LoRA）", "跳过易出错的 OCR 中间环节直接读图，通过 LoRA 微调在低误报下大幅挽回漏报，并直接输出原图关键风险短语。", EMERALD),
    ]
    sy = 1.74
    for idx, (st_title, st_desc, accent) in enumerate(stages):
        body = (
            _para([(st_title, 11.4, True, accent, FONT_MAIN)], space_after_pt=4.0, line_pct=118000)
            + _para([(st_desc, 10.6, False, BODY, FONT_MAIN)], space_after_pt=0, line_pct=128000)
        )
        s2.add_soft_box(6.85, sy, 5.83, 1.38, body, fill=SOFT_BG, border=LINE, left_accent=accent, valign="ctr", pad_lr=0.22, pad_tb=0.10)
        if idx < 2:
            arr_xml = _para([("↓", 14.0, True, LINE_MID, FONT_MAIN)], align="ctr", space_after_pt=0, line_pct=100000)
            s2.add_textbox(6.85, sy + 1.39, 5.83, 0.30, arr_xml, pad_lr=0, pad_tb=0, valign="ctr")
        sy += 1.70
    slides.append(s2)

    # =========================================================================
    # [成员 1（章力文）· 第一章 2/2] P03: 数据集划分与手机截图基准
    # =========================================================================
    s3 = SlideBuilder(3, total)
    s3.add_chrome("01 / 选题背景与意义（需求调研）", "数据集划分与多风格手机截图评测基准")

    s3.add_section_heading(0.65, 1.22, 5.75, "9,346 条主数据集划分（验证与测试 100% 真实）")
    s3.add_table(
        0.65, 1.66, 5.75, 2.42,
        col_widths=[1.45, 0.85, 1.15, 2.30],
        headers=["数据划分", "样本数", "诈骗 / 正常", "来源与用途"],
        rows=[
            ["训练集 train", "7,608", "2,497 / 5,111", "公开短信 + 455 合成模板；模型训练"],
            ["验证集 val", "854", "219 / 635", "100% 真实短信；校准、阈值与早停"],
            ["测试集 test", "884", "248 / 636", "100% 真实短信；五组模型统一盲测"],
            ["探测集 probe", "85", "55 / 30", "人工边界样例；补充泛化探测"],
        ],
        font_size=9.6, header_size=9.9,
        aligns=["l", "ctr", "ctr", "l"],
        row_weights=[0.95, 1.05, 1.05, 1.05, 1.00],
    )

    s3.add_section_heading(0.65, 4.30, 5.75, "手机截图确定性渲染规范")
    s3_bullets = _bullets(
        [
            ("主键严格对齐：", "每条样本分配唯一 sample_id，确保原文、截图、OCR 文本与五组预测逐条一致。"),
            ("跨设备一致：", "基于 SHA-256(seed:sample_id) 派生随机状态，任何机器重跑生成像素完全相同的测试图。"),
            ("防标签泄漏：", "iOS 浅色/深色与 Android 浅色主题、发件号码及时间完全独立于真实标签随机分配。"),
        ],
        size_pt=10.4, dot_color=BLUE, space_after=6.5, line_pct=126000,
    )
    s3.add_textbox(0.65, 4.74, 5.75, 2.10, s3_bullets, pad_lr=0, pad_tb=0)

    s3.add_section_heading(6.68, 1.22, 6.00, "测试集真实渲染截图样例（三种手机主题）")
    shot_specs = [
        (EX_DIR / "scam_bank_test_00010.png", "test_00010 · 仿冒银行（诈骗）", RED),
        (EX_DIR / "scam_impostor_test_00005.png", "test_00005 · 冒充政府（诈骗）", RED),
        (EX_DIR / "scam_ocr_rescued_test_00105.png", "test_00105 · 深色 OCR 漏报（诈骗）", RED),
        (EX_DIR / "legit_chat_test_00001.png", "test_00001 · 日常聊天（正常）", EMERALD),
    ]
    cw, ch = 2.91, 2.15
    gx, gy = 0.18, 0.42
    for idx, (img_p, cap, col) in enumerate(shot_specs):
        r, c = divmod(idx, 2)
        bx = 6.68 + c * (cw + gx)
        by = 1.68 + r * (ch + gy)
        s3.add_image_fit(img_p, bx, by, cw, ch, frame_border=LINE, frame_bg=SOFT_BG, pad=0.05)
        c_xml = _para([(cap, 9.2, True, col, FONT_MAIN)], align="ctr", space_after_pt=0, line_pct=112000)
        s3.add_textbox(bx, by + ch + 0.06, cw, 0.28, c_xml, pad_lr=0, pad_tb=0, valign="ctr")
    slides.append(s3)

    # =========================================================================
    # [成员 2（刘沛岩）· 第二章 1/2] P04: 国内外主流防诈产品横向对比
    # =========================================================================
    s4 = SlideBuilder(4, total)
    s4.add_chrome("02 / 现有产品调研", "国内外代表性防诈产品横向对比")

    s4.add_section_heading(0.65, 1.22, 12.03, "主流防诈产品与开源方案核心能力对比")
    s4.add_table(
        0.65, 1.68, 12.03, 3.60,
        col_widths=[2.25, 1.75, 3.35, 4.68],
        headers=["产品 / 方案", "目标人群", "核心技术与机制", "优势与现存不足"],
        rows=[
            ["国家反诈中心 App", "国内全年龄段用户", "官方涉诈号码/网址黑名单库 + 多通道预警", "权威性高、覆盖面广；依赖已知黑名单，对新型聊天截图缺少逐词解释"],
            ["系统自带短信过滤\n(iOS / Android)", "普通智能手机用户", "端侧关键词规则 + 轻量统计分类器", "系统级集成、响应极快；仅处理原生纯短信，无法识别第三方应用截图"],
            ["Truecaller 等拦截工具", "海外手机用户", "全球众包标记 + 号码声誉数据库", "历史骚扰号段覆盖广；面对一次性虚拟号码或新注册短链容易漏报"],
            ["开源项目 Check With Us", "老年人及协助家属", "n-gram 逻辑回归与 DistilBERT + 家属核验", "聚焦老人与家属场景、重视低误报；仅支持纯文本，无截图模型与短语依据"],
        ],
        font_size=10.2, header_size=10.5,
        aligns=["l", "ctr", "l", "l"],
        row_weights=[0.95, 1.15, 1.15, 1.10, 1.20],
    )

    sum_xml = (
        _para([("现有方案的共性局限", 11.2, True, NAVY, FONT_MAIN)], space_after_pt=4.0, line_pct=118000)
        + _para([("1. 偏重已知号码黑名单或原生短信纯文本，难以覆盖老年人常用的社交软件与短信截屏求助场景；", 10.6, False, BODY, FONT_MAIN)], space_after_pt=3.0, line_pct=124000)
        + _para([("2. 多数产品仅输出黑盒拦截结论，缺少针对原图具体可疑短语的直观说明，对老人与家属的说服力有限。", 10.6, False, BODY, FONT_MAIN)], space_after_pt=0, line_pct=124000)
    )
    s4.add_soft_box(0.65, 5.56, 12.03, 1.18, sum_xml, fill=SOFT_BG, border=LINE, left_accent=NAVY, valign="ctr", pad_lr=0.22, pad_tb=0.10)
    slides.append(s4)

    # =========================================================================
    # [成员 2（刘沛岩）· 第二章 2/2] P05: Check With Us 剖析与本项目改进方向
    # =========================================================================
    s5 = SlideBuilder(5, total)
    s5.add_chrome("02 / 现有产品调研", "Check With Us 原方案剖析与本项目改进方向")

    s5.add_section_heading(0.65, 1.22, 4.45, "原开源项目的优势与三点局限")
    s5_left = _bullets(
        [
            ("既有优势：", "围绕老人与家属协同防诈设计，用轻量 n-gram 兼顾端侧内存限制，并用 DistilBERT 降低正常短信误报。"),
            ("局限一 · 无截图能力：", "仅处理纯文本短信，没有配套短信截图数据集与视觉识别模型，无法直接处理截屏求助。"),
            ("局限二 · 无风险依据：", "只输出二分类标签或概率分数，未标出具体可疑网址、金额或威胁话术。"),
            ("局限三 · 缺识图对照：", "未定量对比“OCR + 文本模型”与“端到端视觉语言模型”在同一批截图上的差异。"),
        ],
        size_pt=10.8, dot_color=BLUE, space_after=9.0, line_pct=128000,
    )
    s5.add_textbox(0.65, 1.70, 4.45, 5.05, s5_left, pad_lr=0, pad_tb=0)

    s5.add_section_heading(5.45, 1.22, 7.23, "原方案 vs 本项目四维度系统扩展")
    s5.add_table(
        5.45, 1.68, 7.23, 3.85,
        col_widths=[1.45, 2.30, 3.48],
        headers=["改进维度", "原开源项目 Check With Us", "本项目扩展方案"],
        rows=[
            ["输入形态", "仅支持纯文本短信输入", "构建 9,346 条三主题手机截图基准，同时支持纯文本与截图输入"],
            ["截图路线对比", "未实现截图识别与对比实验", "完整构建 EasyOCR + DistilBERT 两阶段基线与 Qwen2.5-VL-3B 端到端微调"],
            ["可解释依据", "仅返回二分类标签或概率分", "从原图逐字摘出可疑链接、异常金额与威胁短语并高亮标红"],
            ["交互与验证", "面向底层短信过滤扩展", "上线适老化网页，支持四模型同图对比、样例标答核验与原始输出透明展示"],
        ],
        font_size=10.0, header_size=10.3,
        aligns=["ctr", "l", "l"],
        row_weights=[0.95, 1.15, 1.20, 1.15, 1.20],
    )

    s5_note = _para(
        [
            ("研究定位：", 10.8, True, EMERALD, FONT_MAIN),
            ("在完整复现原项目 n-gram 与 DistilBERT 双文本基线的前提下，把防诈识别闭环延伸至手机截图端到端视觉理解与在线交互核验。", 10.6, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=126000,
    )
    s5.add_soft_box(5.45, 5.78, 7.23, 0.96, s5_note, fill=SOFT_BG, border=LINE, left_accent=EMERALD, valign="ctr")
    slides.append(s5)

    # =========================================================================
    # [成员 3（李欣怡）· 第三章 1/2] P06: n-gram 网络架构与原理
    # =========================================================================
    s6 = SlideBuilder(6, total)
    s6.add_chrome("03 / n-gram 方法", "Hashed n-gram + 逻辑回归：网络架构与原理")

    s6.add_image_fit(DOCS_FIG_DIR / "arch_ngram_pipeline.png", 0.65, 1.22, 7.70, 5.56, frame_border=LINE, frame_bg=WHITE, pad=0.05)

    s6.add_section_heading(8.62, 1.22, 4.06, "特征工程与线性模型设计")
    s6_bullets = _bullets(
        [
            ("文本规范化：", "统一转小写、数字全部替换为 0，折叠空白后并行提取字符 3/4/5-gram 与词 1/2-gram。"),
            ("FNV-1a 特征哈希：", "直接映射到固定 2¹⁸ = 262,144 维空间，单条短信去重并乘 1/√|F(x)| 长度归一化，无需维护词表。"),
            ("线性层本质：", "模型即输入 262,144 维、输出 1 维的线性层加 Sigmoid（wᵀx + b）；实现上用 EmbeddingBag 稀疏查表求和。"),
            ("训练与阈值：", "二元交叉熵 + Adam（lr = 0.05，12 轮）；权重约 1.1 MB、CPU 推理 < 1 ms；验证集 97% 召回阈值 0.6497。"),
        ],
        size_pt=10.5, dot_color=BLUE, space_after=8.5, line_pct=128000,
    )
    s6.add_textbox(8.62, 1.68, 4.06, 5.10, s6_bullets, pad_lr=0, pad_tb=0)
    slides.append(s6)

    # =========================================================================
    # [成员 3（李欣怡）· 第三章 2/2] P07: n-gram 纯文本评测效果与截图局限
    # =========================================================================
    s7 = SlideBuilder(7, total)
    s7.add_chrome("03 / n-gram 方法", "n-gram 纯文本评测效果与 OCR 特征失效分析")

    s7.add_section_heading(0.65, 1.22, 12.03, "验证集与测试集纯文本定量评测结果（阈值 = 0.6497）")
    s7.add_table(
        0.65, 1.66, 12.03, 1.72,
        col_widths=[2.15, 1.10, 1.35, 1.35, 1.30, 1.25, 1.30, 2.23],
        headers=["数据集", "样本数", "诈骗召回 ↑", "正常误报 ↓", "精确率 ↑", "F1 ↑", "准确率 ↑", "命中 / 误报 / 漏报"],
        rows=[
            ["验证集（val.csv）", "854", "97.26%", "2.20%", "93.83%", "95.52%", "97.66%", "213 / 14 / 6"],
            ["测试集（test.csv）", "884", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "238 / 15 / 10"],
        ],
        font_size=10.3, header_size=10.3,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=1,
        row_weights=[0.95, 1.05, 1.10],
    )

    # Bottom-left: Strengths & per-type highlights
    s7.add_section_heading(0.65, 3.68, 5.75, "端侧优势与纯文本局限")
    s7_left = _bullets(
        [
            ("高危子类召回强：", "冒充银行（34/34）、快递（35/35）、中奖（34/34）、投资（6/6）与礼品卡（2/2）均达 100% 召回。"),
            ("极低部署成本：", "仅 1.1 MB 参数即可在手机端侧毫秒级运行，适合后台初筛。"),
            ("语义理解不足：", "线性词袋特征无法区分上下文语境，含“账户 / 链接”等词的正常通知易触发误报（测试集误报 15 条，2.36%）。"),
        ],
        size_pt=10.7, dot_color=BLUE, space_after=8.0, line_pct=128000,
    )
    s7.add_textbox(0.65, 4.14, 5.75, 2.68, s7_left, pad_lr=0, pad_tb=0)

    # Bottom-right: Real test_00105 OCR breakdown for n-gram
    s7.add_section_heading(6.75, 3.68, 5.93, "截图场景局限：test_00105 实测对比")
    s7.add_table(
        6.75, 4.14, 5.93, 1.65,
        col_widths=[1.40, 1.05, 1.25, 2.23],
        headers=["输入来源", "激活特征", "logit / 概率", "关键特征变化与结论"],
        rows=[
            ["原始纯文本", "375 维", "+0.9771\n72.65%", "c: $0 (+0.231)、c:$00 (+0.184) 命中 → 准确判诈骗"],
            ["EasyOCR 文本", "449 维", "-0.9388\n28.12%", "$6000 错识为 S6000 致货币特征丢失 + 噪声稀释 → 漏报"],
        ],
        font_size=9.4, header_size=9.7,
        aligns=["ctr", "ctr", "ctr", "l"],
        row_weights=[0.85, 1.15, 1.25],
    )

    s7_note = _para(
        [
            ("启示：", 10.5, True, NAVY, FONT_MAIN),
            ("n-gram 高度依赖精确字符匹配，既需要更强的深层语义模型降低误报，也需面向截图进一步探索稳健方案。", 10.4, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=124000,
    )
    s7.add_soft_box(6.75, 5.96, 5.93, 0.84, s7_note, fill=SOFT_BG, border=LINE, left_accent=NAVY, valign="ctr")
    slides.append(s7)

    # =========================================================================
    # [成员 4（鞠牧言）· 第四章 1/2] P08: DistilBERT 网络结构与温度校准
    # =========================================================================
    s8 = SlideBuilder(8, total)
    s8.add_chrome("04 / DistilBERT 方法", "DistilBERT：知识蒸馏架构与概率温度校准")

    s8.add_image_fit(DOCS_FIG_DIR / "arch_distilbert_pipeline.png", 0.65, 1.22, 7.65, 4.65, frame_border=LINE, frame_bg=WHITE, pad=0.05)

    db_res = _para(
        [
            ("纯文本测试集（884 条）：", 10.0, True, NAVY, FONT_MAIN),
            ("召回率 ", 10.0, False, BODY, FONT_MAIN), ("93.15%", 10.2, True, INK, FONT_MAIN),
            (" ｜ 误报率 ", 10.0, False, BODY, FONT_MAIN), ("1.26% (8/636)", 10.2, True, EMERALD, FONT_MAIN),
            (" ｜ 精确率 ", 10.0, False, BODY, FONT_MAIN), ("96.65%", 10.2, True, INK, FONT_MAIN),
            (" ｜ F1 ", 10.0, False, BODY, FONT_MAIN), ("94.87%", 10.2, True, BLUE, FONT_MAIN),
        ],
        align="ctr", space_after_pt=0, line_pct=115000,
    )
    s8.add_soft_box(0.65, 6.06, 7.65, 0.72, db_res, fill=SOFT_BG, border=LINE, left_accent=EMERALD, valign="ctr")

    s8.add_section_heading(8.56, 1.22, 4.12, "蒸馏架构与概率校准")
    s8_bullets = _bullets(
        [
            ("知识蒸馏结构：", "由 12 层 BERT 压缩为 6 层编码器（66M 参数），保留约 97% 语义理解能力，取 [CLS] 向量做二分类。"),
            ("2 轮全量微调：", "在 7,608 条训练集上微调全部参数（AdamW，lr = 5e-5，最大长度 128），控制轮数避免过拟合短链模板。"),
            ("温度缩放校准：", "冻结参数后在 Softmax 前将原始打分 logits 除以 T = 1.4072 平滑概率分布（不改变排序），测试校准误差降至 0.0160，锁定阈值 0.8436。"),
            ("核心提升：", "凭借深层语义建模，正常短信误报相比 n-gram 由 15 条减半至 8 条。"),
        ],
        size_pt=10.6, dot_color=BLUE, space_after=8.0, line_pct=128000,
    )
    s8.add_textbox(8.56, 1.68, 4.12, 5.10, s8_bullets, pad_lr=0, pad_tb=0)
    slides.append(s8)

    # =========================================================================
    # [成员 4（鞠牧言）· 第四章 2/2] P09: EasyOCR + DistilBERT 两阶段方案与误差归因
    # =========================================================================
    s9 = SlideBuilder(9, total)
    s9.add_chrome("04 / DistilBERT 方法", "EasyOCR + DistilBERT：两阶段截图方案与误差归因")

    s9.add_section_heading(0.65, 1.22, 6.35, "两阶段流程与典型字符畸变漏报案例")
    pipe_xml = _para(
        [
            ("处理流程：", 10.6, True, NAVY, FONT_MAIN),
            ("手机截图 → EasyOCR 提取文字 → 正则过滤时间/电量/虚拟发件人 → 复用同一 DistilBERT 权重、T = 1.4072 与阈值 0.8436。", 10.5, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=126000,
    )
    s9.add_soft_box(0.65, 1.64, 6.35, 0.72, pipe_xml, fill=SOFT_BG, border=LINE, valign="ctr", pad_lr=0.14, pad_tb=0.06)

    s9.add_table(
        0.65, 2.52, 6.35, 3.16,
        col_widths=[1.25, 2.35, 2.75],
        headers=["样本编号", "原文 → OCR 后概率", "字符畸变原因"],
        rows=[
            ["test_00105", "95.38% → 12.38%\n（高危漏报）", "深色截图下 $→S、7→z、/→l，金额与域名同时损坏，状态栏错识绕过清洗"],
            ["test_00295", "98.78% → 27.91%\n（高危漏报）", "细体短链 haste123.me/2xr 中 /2 粘连错识为 lz，网址结构被破坏"],
            ["test_00474", "97.22% → 47.17%\n（高危漏报）", "仿冒银行链接中 // 错识为 Il、/ 错识为 I，高危网址特征丢失"],
        ],
        font_size=9.5, header_size=9.8,
        aligns=["ctr", "ctr", "l"],
        row_weights=[0.85, 1.25, 1.15, 1.15],
        mono_cols=(0,),
    )

    drop_xml = _para(
        [
            ("性能变化：", 10.6, True, RED, FONT_MAIN),
            ("同一分类器接入截图后，召回率由 ", 10.5, False, BODY, FONT_MAIN),
            ("93.15% 降至 85.89%（-7.26%）", 10.6, True, RED, FONT_MAIN),
            ("，漏报数由 17 条翻倍至 35 条，F1 降至 92.21%。", 10.5, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=125000,
    )
    s9.add_soft_box(0.65, 5.84, 6.35, 0.94, drop_xml, fill=RED_BG, border="FECACA", left_accent=RED, valign="ctr")

    s9.add_section_heading(7.28, 1.22, 5.40, "884 条测试集误差归因拆分")
    s9.add_image_fit(FIG_DIR / "error_attribution.png", 7.28, 1.64, 5.40, 4.04, frame_border=LINE, frame_bg=WHITE, pad=0.06)

    attr_xml = _para(
        [
            ("核心结论：", 10.6, True, NAVY, FONT_MAIN),
            ("全部 42 条错误中，20 条（47.62%）为分类器自身错误，", 10.4, False, BODY, FONT_MAIN),
            ("22 条（52.38%）完全由 OCR 识字畸变引入，且全部表现为诈骗漏报", 10.4, True, INK, FONT_MAIN),
            ("——需要端到端视觉模型直接读图解决。", 10.4, False, BODY, FONT_MAIN),
        ],
        space_after_pt=0, line_pct=126000,
    )
    s9.add_soft_box(7.28, 5.84, 5.40, 0.94, attr_xml, fill=SOFT_BG, border=LINE, left_accent=NAVY, valign="ctr")
    slides.append(s9)

    # =========================================================================
    # [成员 5（吴泽全）· 第五章 1/2] P10: VLM 选型、架构与零样本基线
    # =========================================================================
    s10 = SlideBuilder(10, total)
    s10.add_chrome("05 / VLM 方法", "Qwen2.5-VL-3B：端到端视觉语言架构与零样本基线")

    s10.add_image_fit(DOCS_FIG_DIR / "arch_qwen25vl_lora.png", 0.65, 1.22, 7.80, 5.56, frame_border=LINE, frame_bg=WHITE, pad=0.05)

    s10.add_section_heading(8.70, 1.22, 3.98, "模型选型与架构要点")
    s10_bullets = _bullets(
        [
            ("模型选型：", "采用开源 Qwen2.5-VL-3B-Instruct（约 3.79B 参数），原生动态分辨率避免细长截图缩放失真，适配单卡 16 GB 显存。"),
            ("三段串联：", "动态视觉编码器（64×28²～200×28² 像素）→ 2×2 空间合并层（序列压缩 4 倍）→ 语言解码器自回归输出 JSON。"),
            ("零样本基线：", "直接读图可输出原图文字，但判断过严，测试集正常误报率高达 25.63%（163/636），F1 仅 62.77%。"),
            ("微调动机：", "需结合领域监督数据微调，在保留读图能力的同时显著降低误报率。"),
        ],
        size_pt=10.6, dot_color=BLUE, space_after=9.0, line_pct=130000,
    )
    s10.add_textbox(8.70, 1.68, 3.98, 5.10, s10_bullets, pad_lr=0, pad_tb=0)
    slides.append(s10)

    # =========================================================================
    # [成员 5（吴泽全）· 第五章 2/2] P11: V1->V2 监督数据、LoRA 微调与消融曲线
    # =========================================================================
    s11 = SlideBuilder(11, total)
    s11.add_chrome("05 / VLM 方法", "监督数据构造（V1 → V2）、LoRA 微调与收敛消融")

    s11.add_section_heading(0.65, 1.20, 5.85, "两版监督目标格式对比（原文逐字截取）")
    s11.add_table(
        0.65, 1.62, 5.85, 1.98,
        col_widths=[1.15, 2.35, 1.15, 1.20],
        headers=["版本", "依据字段（evidence）构造方式", "平均长度", "验证集耗时"],
        rows=[
            ["V1 对照", "短短信整句引用，长短信挑 2 条子句", "约 115 字符", "18 分 15 秒"],
            ["V2 推荐", "按链接/金额/威胁/诱导/机构提取 2～4 条原词", "约 30 字符", "6 分 16 秒\n（提速约 3×）"],
        ],
        font_size=9.5, header_size=9.8,
        aligns=["ctr", "l", "ctr", "ctr"],
        highlight_row=1,
        row_weights=[0.90, 1.15, 1.35],
    )

    s11.add_section_heading(6.78, 1.20, 5.90, "LoRA 参数高效微调与损失计算")
    s11_bullets = _bullets(
        [
            ("低秩微调范围：", "冻结视觉编码器、空间合并层与语言主干，在语言解码器注意力与前馈线性层插入 LoRA（r = 16, α = 32），可训练参数约 0.98%（37.15M）。"),
            ("优化设置：", "AdamW（学习率 2e-4，权重衰减 0.01）+ 5% 预热余弦衰减，等效批大小 16，每轮在 854 张验证截图上评估早停。"),
            ("回复区损失计算：", "将系统提示、图像特征、用户问题与补齐位标签设为 -100，交叉熵损失仅作用于目标 JSON 回复及结束符。"),
        ],
        size_pt=10.0, dot_color=BLUE, space_after=5.0, line_pct=124000,
    )
    s11.add_textbox(6.78, 1.62, 5.90, 2.02, s11_bullets, pad_lr=0, pad_tb=0)

    s11.add_image_fit(FIG_DIR / "lora_training_curve.png", 0.65, 3.78, 8.65, 3.08, frame_border=LINE, frame_bg=WHITE, pad=0.05)

    ep_xml = (
        _para([("多轮验证消融结论", 11.4, True, NAVY, FONT_MAIN)], space_after_pt=5.0, line_pct=115000)
        + _para([("• V2（3 轮）验证 F1：", 10.2, True, INK, FONT_MAIN)], space_after_pt=1.5, line_pct=120000)
        + _para([("  94.58% → 95.91%（第 2 轮最优）→ 95.52%", 10.0, False, EMERALD, FONT_MAIN)], space_after_pt=5.0, line_pct=120000)
        + _para([("• V1（5 轮）验证 F1：", 10.2, True, INK, FONT_MAIN)], space_after_pt=1.5, line_pct=120000)
        + _para([("  91.79% → 96.00%（第 2 轮最优）→ 95.71%", 10.0, False, BODY, FONT_MAIN)], space_after_pt=5.5, line_pct=120000)
        + _para([("两版均在第 2 轮达到最优，继续训练出现轻度过拟合；V2 将测试集误报率进一步由 2.83% 降至 1.89%。", 10.0, False, BODY, FONT_MAIN)], space_after_pt=0, line_pct=126000)
    )
    s11.add_soft_box(9.52, 3.78, 3.16, 3.08, ep_xml, fill=SOFT_BG, border=LINE, left_accent=EMERALD, valign="ctr", pad_lr=0.16, pad_tb=0.10)
    slides.append(s11)

    # =========================================================================
    # [成员 6（朱明亮）· 第六章 1/2] P12: 五组方案全量对比与分类别召回
    # =========================================================================
    s12 = SlideBuilder(12, total)
    s12.add_chrome("06 / 效果评测", "五组方案全量测试对比（884 条）与分类别召回")

    s12.add_table(
        0.65, 1.16, 12.03, 2.38,
        col_widths=[3.15, 1.35, 1.25, 1.25, 1.20, 1.15, 1.18, 1.50],
        headers=["模型方法", "输入模态", "诈骗召回 ↑", "正常误报 ↓", "精确率 ↑", "F1 ↑", "准确率 ↑", "原图依据"],
        rows=[
            ["n-gram + 逻辑回归（轻量基线）", "原始文本", "95.97%", "2.36%", "94.07%", "95.01%", "97.17%", "否"],
            ["DistilBERT（专用深度基线）", "原始文本", "93.15%", "1.26%", "96.65%", "94.87%", "97.17%", "否"],
            ["EasyOCR + DistilBERT（两阶段）", "同一批截图", "85.89%", "0.16%", "99.53%", "92.21%", "95.93%", "否"],
            ["Zero-shot VLM（零样本基线）", "同一批截图", "75.81%", "25.63%", "53.56%", "62.77%", "74.77%", "是"],
            ["LoRA VLM v2（精简短语·推荐）", "同一批截图", "93.15%", "1.89%", "95.06%", "94.09%", "96.72%", "是（精简短语）"],
            ["LoRA VLM v1（整句引用·对照）", "同一批截图", "97.58%", "2.83%", "93.08%", "95.28%", "97.29%", "是（整句引用）"],
        ],
        font_size=9.5, header_size=9.8,
        aligns=["l", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr", "ctr"],
        highlight_row=4,
        row_weights=[0.95, 1.0, 1.0, 1.0, 1.0, 1.05, 1.0],
    )

    s12.add_image_fit(FIG_DIR / "metrics_comparison.png", 0.65, 3.68, 5.92, 2.58, frame_border=LINE, frame_bg=WHITE, pad=0.04)
    s12.add_image_fit(FIG_DIR / "per_type_recall.png", 6.76, 3.68, 5.92, 2.58, frame_border=LINE, frame_bg=WHITE, pad=0.04)

    p12_bar = _para(
        [
            ("核心结论：", 10.2, True, NAVY, FONT_MAIN),
            ("LoRA VLM v2 将零样本误报率由 25.63% 降至 ", 10.0, False, BODY, FONT_MAIN),
            ("1.89%", 10.2, True, EMERALD, FONT_MAIN),
            ("，在银行/中奖/投资/礼品卡 4 类实现 ", 10.0, False, BODY, FONT_MAIN),
            ("100% 召回", 10.2, True, EMERALD, FONT_MAIN),
            ("，并成功挽回 ", 10.0, False, BODY, FONT_MAIN),
            ("21 / 22（95.45%）", 10.2, True, BLUE, FONT_MAIN),
            (" 条纯 OCR 诱导高危漏报。", 10.0, False, BODY, FONT_MAIN),
        ],
        align="ctr", space_after_pt=0, line_pct=115000,
    )
    s12.add_soft_box(0.65, 6.38, 12.03, 0.50, p12_bar, fill=SOFT_BG, border=LINE, left_accent=EMERALD, valign="ctr", pad_lr=0.14, pad_tb=0.04)
    slides.append(s12)

    # =========================================================================
    # [成员 6（朱明亮）· 第六章 2/2] P13: 在线交互系统展示与项目资源
    # =========================================================================
    s13 = SlideBuilder(13, total)
    s13.add_chrome("06 / 效果评测", "交互式防诈识别网页展示与项目资源")

    s13.add_image_fit(FIG_DIR / "web_demo_compare.png", 0.65, 1.22, 7.80, 5.62, frame_border=LINE, frame_bg=WHITE, pad=0.05)

    s13.add_section_heading(8.70, 1.22, 3.98, "系统功能与展示要点")
    s13_bullets = _bullets(
        [
            ("三大交互页面：", "支持截图单测、四模型同图对比（OCR+n-gram / OCR+DistilBERT / 零样本 / LoRA v2）以及纯文本双模型并行检测。"),
            ("标答自动核验：", "内置测试集样例附带真实标答，推理后自动标出与标答一致、漏报或误报状态。"),
            ("原始输出展示：", "每张结果卡片直接展示未经修饰的线性得分、logits 或模型原始 JSON 回复，便于复核。"),
        ],
        size_pt=10.5, dot_color=BLUE, space_after=7.5, line_pct=128000,
    )
    s13.add_textbox(8.70, 1.66, 3.98, 3.05, s13_bullets, pad_lr=0, pad_tb=0)

    link_xml = (
        _para([("在线演示（Hugging Face Spaces）", 10.0, True, NAVY, FONT_MAIN)], space_after_pt=2.0, line_pct=115000)
        + _para([("huggingface.co/spaces/brightml/check-with-us", 8.9, True, BLUE, FONT_MONO)], space_after_pt=6.5, line_pct=115000)
        + _para([("开源代码与复现仓库（GitHub）", 10.0, True, NAVY, FONT_MAIN)], space_after_pt=2.0, line_pct=115000)
        + _para([("github.com/primeszml/DL_group_homework", 8.9, False, BODY, FONT_MONO)], space_after_pt=6.5, line_pct=115000)
        + _para([("小组成员（6 人 · 每人 2 页正文）", 10.0, True, NAVY, FONT_MAIN)], space_after_pt=2.0, line_pct=115000)
        + _para([("章力文 · 刘沛岩 · 李欣怡 · 鞠牧言 · 吴泽全 · 朱明亮", 9.0, False, INK, FONT_MAIN)], space_after_pt=0, line_pct=118000)
    )
    s13.add_soft_box(8.70, 4.86, 3.98, 1.98, link_xml, fill=SOFT_BG, border=LINE, left_accent=NAVY, valign="ctr", pad_lr=0.16, pad_tb=0.10)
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
