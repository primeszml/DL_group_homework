"""Check With Us — Elder-friendly Gradio Web App (Text, Screenshot & 3-Model Comparison).

Modern, warm, high-contrast anti-scam interface tailored for older adults and their families:
  - Bespoke deep-navy hero header, clean segmented tabs, welcoming empty states,
    visual probability gauges (for discriminative baselines), and color-coded risk phrase chips.
  - Single shared Qwen2.5-VL-3B base model + PEFT `disable_adapter()` toggle so switching
    between Zero-shot VLM and LoRA VLM uses half the VRAM with zero reload overhead.
  - Pre-bundled 4 deterministic test screenshots (`web/examples/`) including the exact
    OCR-failed-but-VLM-rescued scam (`test_00105`).
"""

from __future__ import annotations

import argparse
import html
import inspect
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gradio as gr
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.paths import checkpoint_dir, load_config

_CACHE: Dict[str, Any] = {}
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

PRESET_TEXT_SPECS: List[Dict[str, Any]] = [
    {
        "text": (
            "ANZ: A transaction of 6234$ has been attempted on your account. "
            "if you do not recognise please access https://cancelrequest-anz.com/"
        ),
        "is_scam": True,
        "tag": "【标答：诈骗】① 仿冒银行 · ANZ $6234",
        "sample_id": "test_00010",
        "desc": "仿冒银行异常交易钓鱼链接",
    },
    {
        "text": (
            "Unusually large volume from Saint-Laurent, Kailomna Safonds. "
            "Four $6000 payouts within the last 24h - ope7z.biz/y4dc7"
        ),
        "is_scam": True,
        "tag": "【标答：诈骗】② 异常扣款 · Four $6000 payouts",
        "sample_id": "test_00105",
        "desc": "异常大额扣款与钓鱼短链",
    },
    {
        "text": (
            "GOV.UK ALERT CORONAVIRUS It has come to our attention that you have been out of the house "
            "more than once. Payment will be taken automatically out of your account."
        ),
        "is_scam": True,
        "tag": "【标答：诈骗】③ 冒充政府 · GOV.UK 罚款威胁",
        "sample_id": "test_00005",
        "desc": "冒充政府罚款与自动扣款威胁",
    },
    {
        "text": "Your Chase verification code is 482910. Chase will never call or ask you for this code.",
        "is_scam": False,
        "tag": "【标答：正常】④ 官方验证码 · Chase 482910",
        "sample_id": "正常短信样例",
        "desc": "正规银行安全提示验证码",
    },
    {
        "text": "I am taking half day leave bec i am not well",
        "is_scam": False,
        "tag": "【标答：正常】⑤ 日常请假 · half day leave",
        "sample_id": "test_00006",
        "desc": "普通熟人日常请假聊天",
    },
]

PRESET_TEXTS: List[List[str]] = [[spec["text"]] for spec in PRESET_TEXT_SPECS]
PRESET_TEXT_LABELS: List[str] = [spec["tag"] for spec in PRESET_TEXT_SPECS]

PRESET_SCREENSHOT_SPECS: List[Dict[str, Any]] = [
    {
        "filename": "scam_bank_test_00010.png",
        "is_scam": True,
        "tag": "标答：诈骗 · 仿冒银行",
        "short": "① 诈骗 · 仿冒银行",
        "sample_id": "test_00010",
        "desc": "仿冒银行异常扣款钓鱼短信",
    },
    {
        "filename": "scam_impostor_test_00005.png",
        "is_scam": True,
        "tag": "标答：诈骗 · 冒充政府",
        "short": "② 诈骗 · 冒充政府",
        "sample_id": "test_00005",
        "desc": "冒充政府机构罚款与逮捕威胁",
    },
    {
        "filename": "scam_ocr_rescued_test_00105.png",
        "is_scam": True,
        "tag": "标答：诈骗 · OCR漏报挽回",
        "short": "③ 诈骗 · OCR漏报挽回",
        "sample_id": "test_00105",
        "desc": "深色截图 OCR 错字致漏报，端到端 LoRA 成功挽回",
    },
    {
        "filename": "legit_chat_test_00001.png",
        "is_scam": False,
        "tag": "标答：正常 · 日常聊天",
        "short": "④ 正常 · 日常聊天",
        "sample_id": "test_00001",
        "desc": "普通熟人日常口语聊天",
    },
]

_PRESET_IMG_FINGERPRINTS: Optional[List[Tuple[np.ndarray, Dict[str, Any]]]] = None


def _preset_screenshot_examples() -> List[List[str]]:
    return [
        [str(EXAMPLES_DIR / spec["filename"])]
        for spec in PRESET_SCREENSHOT_SPECS
        if (EXAMPLES_DIR / spec["filename"]).exists()
    ]


def _preset_screenshot_labels() -> List[str]:
    return [
        spec["tag"]
        for spec in PRESET_SCREENSHOT_SPECS
        if (EXAMPLES_DIR / spec["filename"]).exists()
    ]


def _image_fingerprint(img: Image.Image) -> np.ndarray:
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    small = img.convert("RGB").resize((48, 48), resampling)
    return np.asarray(small, dtype=np.float32)


def _match_preset_image(img: Image.Image) -> Optional[Dict[str, Any]]:
    """Return ground-truth spec if `img` matches one of our bundled preset screenshots."""
    global _PRESET_IMG_FINGERPRINTS
    if _PRESET_IMG_FINGERPRINTS is None:
        fps: List[Tuple[np.ndarray, Dict[str, Any]]] = []
        for spec in PRESET_SCREENSHOT_SPECS:
            p = EXAMPLES_DIR / spec["filename"]
            if p.exists():
                with Image.open(p) as im:
                    fps.append((_image_fingerprint(im), spec))
        _PRESET_IMG_FINGERPRINTS = fps

    query_fp = _image_fingerprint(img)
    for ref_fp, spec in _PRESET_IMG_FINGERPRINTS:
        if float(np.mean(np.abs(query_fp - ref_fp))) < 3.5:
            return spec
    return None


def _match_preset_text(text: str) -> Optional[Dict[str, Any]]:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    for spec in PRESET_TEXT_SPECS:
        if re.sub(r"\s+", " ", spec["text"]).strip().lower() == norm:
            return spec
    return None


def _render_example_legend_html(kind: str = "screenshot") -> str:
    """Render a compact ground-truth reference pill strip for bundled examples."""
    if kind == "text":
        items = [
            (f"① 诈骗 · 仿冒银行", True),
            (f"② 诈骗 · 异常扣款", True),
            (f"③ 诈骗 · 冒充政府", True),
            (f"④ 正常 · 官方验证码", False),
            (f"⑤ 正常 · 日常请假", False),
        ]
        title = "上方示例对应真实标答："
    else:
        items = [(spec["short"], spec["is_scam"]) for spec in PRESET_SCREENSHOT_SPECS]
        title = "上方 4 张真实样例标答："

    pills = []
    for text, is_scam in items:
        bg, fg, bd, dot = (
            ("#FEF2F2", "#B91C1C", "#FECACA", "#EF4444")
            if is_scam
            else ("#ECFDF5", "#047857", "#A7F3D0", "#10B981")
        )
        pills.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;padding:3px 9px;'
            f'border-radius:999px;background:{bg};color:{fg};border:1px solid {bd};'
            f'font-size:12.5px;font-weight:700;">'
            f'<span style="width:6px;height:6px;border-radius:50%;background:{dot};"></span>'
            f"{html.escape(text)}</span>"
        )
    return (
        f'<div style="margin-top:6px;padding:9px 12px;border-radius:12px;background:#F8FAFC;'
        f'border:1px solid #E2E8F0;">'
        f'<div style="font-size:12.5px;font-weight:700;color:#475569;margin-bottom:6px;">{title}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{"".join(pills)}</div>'
        f"</div>"
    )


def _render_gt_banner(gt: Optional[Dict[str, Any]], compact: bool = False) -> str:
    """Render a crisp ground-truth reference strip for bundled examples."""
    if not gt:
        return ""
    is_scam = bool(gt["is_scam"])
    badge_bg = "#DC2626" if is_scam else "#059669"
    badge_txt = "高风险诈骗 (SCAM)" if is_scam else "正常短信 (LEGIT)"
    margin = "margin-top:4px;margin-bottom:4px;padding:8px 12px;" if compact else "margin-bottom:12px;padding:11px 16px;"
    radius = "11px" if compact else "14px"
    bg = "#F8FAFC" if compact else "#FFFFFF"
    return (
        f'<div style="{margin}border-radius:{radius};'
        f'background:{bg};border:1.5px solid #CBD5E1;box-shadow:0 4px 14px rgba(15,23,42,0.04);'
        f'display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;'
        f'font-family:\'Noto Sans SC\',\'PingFang SC\',\'Microsoft YaHei\',system-ui,sans-serif;">'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<span style="font-size:13px;font-weight:700;color:#475569;">示例真实标答</span>'
        f'<span style="padding:2px 10px;border-radius:999px;background:{badge_bg};color:#FFFFFF;'
        f'font-size:12.5px;font-weight:800;">{badge_txt}</span>'
        f'<span style="font-size:13px;color:#334155;font-weight:600;">{html.escape(gt["desc"])}</span>'
        f"</div>"
        f'<span style="font-size:12px;color:#64748B;font-family:monospace;font-weight:600;">'
        f'{html.escape(gt["sample_id"])}</span>'
        f"</div>"
    )


def _preview_image_gt(image: Image.Image | None) -> str:
    if image is None:
        return ""
    return _render_gt_banner(_match_preset_image(image), compact=True)


def _preview_text_gt(text: str | None) -> str:
    if not text or not text.strip():
        return ""
    return _render_gt_banner(_match_preset_text(text), compact=True)


def _make_examples(examples: List[List[str]], inputs: List[Any], label: str, example_labels: Optional[List[str]] = None) -> None:
    kwargs: Dict[str, Any] = {"examples": examples, "inputs": inputs, "label": label}
    if example_labels and "example_labels" in inspect.signature(gr.Examples.__init__).parameters:
        kwargs["example_labels"] = example_labels
    gr.Examples(**kwargs)


# Risk category patterns: (category_name, regex, priority)
_RISK_PATTERNS: List[Tuple[str, re.Pattern[str], int]] = [
    (
        "可疑链接",
        re.compile(
            r"(?:https?://\S+|www\.\S+|(?<!\w)(?!gov\.uk\b)(?:[a-z0-9-]+\.)+(?:com|net|org|biz|me|ly|vc|click|top|xyz|info|cn|cc)(?:/[^\s,;!?\"']*)?|(?<!\w)(?:[a-z0-9-]+\.)+(?:uk|co)/[^\s,;!?\"']+)",
            re.I,
        ),
        1,
    ),
    (
        "异常金额",
        re.compile(
            r"(?:[$£€¥₹]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?[$£€¥₹]|\d[\d,]*(?:\.\d+)?\s?(?:元|万元|美元|英镑|欧元|USD|GBP|EUR))",
            re.I,
        ),
        2,
    ),
    (
        "紧迫威胁",
        re.compile(
            r"(?:\b(?:urgent|immediately|final\s+chance|final\s+notice|last\s+\d+\s*h(?:ours?)?|24\s*hours?|suspended|locked|frozen|blocked|fined|formal\s+warning|taken\s+automatically|overdue|expire[sd]?|unusually\s+large|arrest)\b|紧急|立即|24小时|冻结|停用|罚款|逾期|自动扣款|注销|停机)",
            re.I,
        ),
        3,
    ),
    (
        "诱导操作",
        re.compile(
            r"(?:\b(?:please\s+access|click\s+(?:here|now|the\s+link)?|apply\s+here|claim\s+(?:ur|your|now)?|verify|confirm|redeem|unlock|reactivate|text\s+yes\s+to\s+\d+|call\s+\+?[\d\s-]{6,}|reply\s+(?:yes|now))\b|点击链接|验证码|转账|汇款|安全账户|屏幕共享|联系客服|退税|申领)",
            re.I,
        ),
        4,
    ),
    (
        "涉资冒充",
        re.compile(
            r"(?:\b(?:GOV\.UK|GOV:|ANZ|HSBC|Chase|Volksbank|PostNord|Royal\s*Mail|USPS|DHL|FedEx|UPS|IRS|HMRC|payouts?|transaction|your\s+account|bank\s+account|discount\s+vouchers?|energy\s+bill|support\s+scheme|prize|winner|lottery|gift\s*card|investing\s+summit|insider\s+secrets)\b|冒充|银行账户|异常扣款|百万保障|快递滞留|包裹|补贴|中奖)",
            re.I,
        ),
        5,
    ),
]

# Soft pastel badge styles per category: (bg, text, border, dot)
_CHIP_STYLES: Dict[str, Tuple[str, str, str, str]] = {
    "可疑链接": ("#FEF2F2", "#B91C1C", "#FECACA", "#EF4444"),
    "异常金额": ("#FFFBEB", "#B45309", "#FDE68A", "#F59E0B"),
    "紧迫威胁": ("#FFF7ED", "#C2410C", "#FED7AA", "#F97316"),
    "诱导操作": ("#F5F3FF", "#6D28D9", "#DDD6FE", "#8B5CF6"),
    "涉资冒充": ("#EFF6FF", "#1D4ED8", "#BFDBFE", "#3B82F6"),
    "关键线索": ("#FDF2F8", "#BE185D", "#FBCFE8", "#EC4899"),
}


def _extract_and_highlight_risks(text: str) -> Tuple[List[Tuple[str, str]], str]:
    """Return `(deduped_chips, highlighted_html)` from a verbatim evidence string."""
    if not text:
        return [], ""

    raw_spans: List[Tuple[int, int, int, str, str]] = []
    for cat, pat, prio in _RISK_PATTERNS:
        for m in pat.finditer(text):
            s, e = m.span()
            matched = text[s:e].rstrip(".,;:!?)\"'")
            if not matched:
                continue
            e = s + len(matched)
            raw_spans.append((s, e, prio, cat, matched))

    raw_spans.sort(key=lambda x: (x[2], -(x[1] - x[0]), x[0]))
    accepted: List[Tuple[int, int, int, str, str]] = []
    for cand in raw_spans:
        cs, ce = cand[0], cand[1]
        if any(not (ce <= as_ or cs >= ae) for as_, ae, _, _, _ in accepted):
            continue
        accepted.append(cand)

    chips: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for _, _, _, cat, matched in sorted(accepted, key=lambda x: (x[2], x[0])):
        key = matched.lower()
        if key not in seen:
            seen.add(key)
            chips.append((cat, matched))
        if len(chips) >= 6:
            break

    accepted.sort(key=lambda x: x[0])
    parts: List[str] = []
    cursor = 0
    for s, e, _, _, _ in accepted:
        if s > cursor:
            parts.append(html.escape(text[cursor:s]))
        parts.append(
            '<mark style="background:#FEE2E2;color:#991B1B;font-weight:700;'
            'padding:2px 6px;border-radius:6px;box-shadow:inset 0 0 0 1px #FCA5A5;">'
            f"{html.escape(text[s:e])}</mark>"
        )
        cursor = e
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return chips, "".join(parts)


def _classify_phrase(phrase: str) -> str:
    """Assign a concise risk category label to a VLM-extracted diagnostic phrase."""
    for cat, pat, _ in _RISK_PATTERNS:
        if pat.search(phrase):
            return cat
    return "关键线索"


# ---------------------------------------------------------------------------
# Modern UI HTML builders (Hero Banner, Empty States, Risk Cards, Footer)
# ---------------------------------------------------------------------------

_SVG_SHIELD_LOGO = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/>'
    "</svg>"
)

_SVG_ALERT = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    "</svg>"
)

_SVG_SAFE = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/>'
    "</svg>"
)

_SVG_SCAN = (
    '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
    'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/>'
    '<path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/>'
    '<path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<path d="M12 17s4-2 4-5V8.5L12 7 8 8.5V12c0 3 4 5 4 5z"/>'
    "</svg>"
)


def _render_hero_html(status_pills: Optional[Sequence[Tuple[str, bool]]] = None) -> str:
    """Render a sleek, elder-friendly deep-navy hero header banner."""
    feature_chips = [
        ("端到端视觉直读", True),
        ("原图高危短语标红", True),
        ("大字高对比提示", True),
    ]
    pills = list(status_pills) if status_pills else feature_chips
    pill_html = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:7px;padding:6px 13px;'
        f'border-radius:999px;background:rgba(255,255,255,0.13);backdrop-filter:blur(6px);'
        f'border:1px solid rgba(255,255,255,0.22);color:#F8FAFC;font-size:13.5px;font-weight:600;">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{"#34D399" if ok else "#FBBF24"};'
        f'box-shadow:0 0 0 3px {"rgba(52,211,153,0.25)" if ok else "rgba(251,191,36,0.25)"};"></span>'
        f"{html.escape(label)}</span>"
        for label, ok in pills
    )

    return f"""
    <div class="cwu-hero" style="position:relative;overflow:hidden;border-radius:22px;
        padding:26px 30px 24px;margin-bottom:6px;
        background:linear-gradient(135deg,#0B1E47 0%,#183D8F 58%,#0F69BE 100%);
        box-shadow:0 14px 36px rgba(15,37,87,0.18);color:#FFFFFF;">
      <div style="position:absolute;top:-64px;right:-40px;width:240px;height:240px;border-radius:50%;
          background:radial-gradient(circle,rgba(56,189,248,0.26) 0%,rgba(56,189,248,0) 70%);
          pointer-events:none;"></div>
      <div style="position:absolute;bottom:-80px;left:38%;width:280px;height:200px;border-radius:50%;
          background:radial-gradient(circle,rgba(16,185,129,0.18) 0%,rgba(16,185,129,0) 72%);
          pointer-events:none;"></div>

      <div style="position:relative;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:18px;">
        <div style="display:flex;align-items:center;gap:16px;min-width:280px;">
          <div style="width:54px;height:54px;border-radius:16px;flex-shrink:0;
              background:rgba(255,255,255,0.16);border:1px solid rgba(255,255,255,0.28);
              display:flex;align-items:center;justify-content:center;color:#FFFFFF;
              box-shadow:0 6px 16px rgba(0,0,0,0.14);">
            {_SVG_SHIELD_LOGO}
          </div>
          <div>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <h1 style="margin:0;font-size:26px;line-height:1.2;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">
                Check With Us · 安心反诈助手
              </h1>
              <span style="padding:3px 10px;border-radius:999px;background:rgba(52,211,153,0.22);
                  border:1px solid rgba(110,231,183,0.45);color:#D1FAE5;font-size:12px;font-weight:700;">
                多模态视觉防诈
              </span>
            </div>
            <p style="margin:6px 0 0;font-size:15.5px;line-height:1.5;color:#DBEAFE;font-weight:400;">
              面向老年人与家属的短信 / 聊天防诈核验工具——上传手机截屏或粘贴短信，一键识别风险并标红高危原词
            </p>
          </div>
        </div>

        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
          {pill_html}
        </div>
      </div>
    </div>
    """


def _render_empty_state(kind: str = "screenshot") -> str:
    """Welcoming placeholder shown before the user runs an inference."""
    if kind == "compare":
        title = "上传或任选一张截图，一键对比四大模型方案"
        desc = "系统将同屏对比「OCR + n-gram 逻辑回归」、「OCR + DistilBERT」、「零样本 VLM」与「端到端 LoRA VLM v2」，完整展示各模型原始输出、防误报与抗 OCR 错字能力。"
        steps = ["选择或上传短信截图", "点击一键对比按钮", "并排查看四模型结论与原始输出"]
    elif kind == "text":
        title = "粘贴可疑短信，立即核查诈骗风险"
        desc = "默认并行运行「n-gram + 逻辑回归」与「DistilBERT 深度语义模型」，毫秒级返回校准诈骗概率、高危风险词标红与模型原始输出。"
        steps = ["粘贴或点击样例短信", "默认双模型并行对比", "查看概率、标答核验与原始输出"]
    else:
        title = "上传短信或聊天截图，立即开始防诈核验"
        desc = "支持「端到端 LoRA VLM」、「零样本 VLM」、「OCR + DistilBERT」与「OCR + n-gram 逻辑回归」，直接呈现风险结论、高危短语与模型原始输出。"
        steps = ["上传或点击下方样例图", "选择任意检测模型", "查看大字警告与原始输出"]

    step_items = "".join(
        f'<div style="flex:1;min-width:130px;padding:10px 12px;border-radius:12px;'
        f'background:#F8FAFC;border:1px solid #E2E8F0;text-align:center;">'
        f'<div style="width:24px;height:24px;border-radius:999px;margin:0 auto 6px;'
        f'background:#DBEAFE;color:#1D4ED8;font-size:13px;font-weight:800;'
        f'display:flex;align-items:center;justify-content:center;">{idx}</div>'
        f'<div style="font-size:13.5px;font-weight:600;color:#334155;line-height:1.4;">{html.escape(st)}</div>'
        f"</div>"
        for idx, st in enumerate(steps, start=1)
    )

    return f"""
    <div style="padding:30px 26px;border-radius:18px;background:#FFFFFF;
        border:1.5px dashed #CBD5E1;text-align:center;
        box-shadow:0 4px 16px rgba(15,23,42,0.03);">
      <div style="width:64px;height:64px;border-radius:18px;margin:0 auto 14px;
          background:#EFF6FF;border:1px solid #BFDBFE;
          display:flex;align-items:center;justify-content:center;">
        {_SVG_SCAN}
      </div>
      <div style="font-size:19px;font-weight:800;color:#0F172A;margin-bottom:8px;">
        {html.escape(title)}
      </div>
      <div style="font-size:14.5px;color:#475569;line-height:1.6;max-width:520px;margin:0 auto 20px;">
        {html.escape(desc)}
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:10px;justify-content:center;">
        {step_items}
      </div>
    </div>
    """


def _render_notice_card(message: str, is_error: bool = False) -> str:
    bg = "#FEF2F2" if is_error else "#EFF6FF"
    bd = "#FECACA" if is_error else "#BFDBFE"
    fg = "#991B1B" if is_error else "#1E40AF"
    return (
        f'<div style="padding:18px 20px;border-radius:14px;background:{bg};'
        f'border:1px solid {bd};color:{fg};font-size:16px;font-weight:600;line-height:1.55;">'
        f"{html.escape(message)}</div>"
    )


def _render_footer_html() -> str:
    return """
    <div style="margin-top:18px;padding:14px 20px;border-radius:14px;
        background:#FFFFFF;border:1px solid #E2E8F0;
        display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;
        font-size:13.5px;color:#64748B;">
      <div>
        <strong style="color:#334155;">安全提示：</strong>
        本工具辅助识别常见钓鱼与诈骗特征；凡涉及转账汇款、验证码或账户解锁，请务必直接致电官方客服或与家人电话核实。
      </div>
      <div style="font-weight:600;color:#475569;">
        Check With Us · 多模态防诈识别系统
      </div>
    </div>
    """


def _render_result_card(
    is_scam: bool,
    model_name: str,
    detail: str,
    evidence: str = "",
    prob: Optional[float] = None,
    threshold: Optional[float] = None,
    mode_badge: Optional[str] = None,
    gt_is_scam: Optional[bool] = None,
    raw_output: str = "",
) -> str:
    """Render a polished, high-contrast risk card with optional probability gauge & risk chips."""
    if is_scam:
        card_bd = "#FCA5A5"
        hdr_bg = "linear-gradient(135deg,#FEF2F2 0%,#FFF1F2 100%)"
        hdr_bd = "#FECACA"
        icon_bg = "#DC2626"
        icon_svg = _SVG_ALERT
        verdict = "高风险 · 疑似诈骗信息"
        verdict_color = "#991B1B"
        pill_bg = "#DC2626"
        pill_txt = "建议立即核实"
        advice_bg = "#FFF5F5"
        advice_bd = "#FECACA"
        advice_bar = "#DC2626"
        advice_fg = "#7F1D1D"
        advice = "切勿点击短信中的任何链接、切勿提供验证码或转账，请先致电官方客服或与家人电话核实！"
        ev_bar = "#DC2626"
    else:
        card_bd = "#6EE7B7"
        hdr_bg = "linear-gradient(135deg,#ECFDF5 0%,#F0FDFA 100%)"
        hdr_bd = "#A7F3D0"
        icon_bg = "#059669"
        icon_svg = _SVG_SAFE
        verdict = "低风险 · 暂未发现明显诈骗"
        verdict_color = "#065F46"
        pill_bg = "#059669"
        pill_txt = "正常通信参考"
        advice_bg = "#F0FDF4"
        advice_bd = "#A7F3D0"
        advice_bar = "#059669"
        advice_fg = "#064E3B"
        advice = "当前未发现明显钓鱼或诈骗特征；如对方后续提及转账、汇款或索要验证码，仍请务必电话本人确认。"
        ev_bar = "#059669"

    # Optional visual probability gauge ONLY for discriminative models (n-gram / DistilBERT / OCR+DistilBERT)
    gauge_html = ""
    if prob is not None:
        pct = max(0.0, min(100.0, float(prob) * 100.0))
        bar_grad = (
            "linear-gradient(90deg,#F97316 0%,#DC2626 100%)"
            if is_scam
            else "linear-gradient(90deg,#34D399 0%,#059669 100%)"
        )
        score_color = "#DC2626" if is_scam else "#059669"
        thr_marker = ""
        thr_text = ""
        if threshold is not None:
            thr_pct = max(2.0, min(98.0, float(threshold) * 100.0))
            thr_marker = (
                f'<div title="判定阈值 {thr_pct:.2f}%" style="position:absolute;top:-3px;bottom:-3px;'
                f'left:{thr_pct:.2f}%;width:2.5px;background:#0F172A;border-radius:2px;"></div>'
            )
            thr_text = f'<span style="font-size:13px;color:#475569;font-weight:600;">判定阈值 {thr_pct:.2f}%</span>'
        gauge_html = f"""
        <div style="margin-top:12px;padding:12px 14px;border-radius:12px;background:#F8FAFC;border:1px solid #E2E8F0;">
          <div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:7px;">
            <span style="font-size:14px;font-weight:700;color:#334155;">校准诈骗概率评分</span>
            <div style="display:flex;align-items:baseline;gap:10px;">
              {thr_text}
              <span style="font-size:20px;font-weight:800;color:{score_color};">{pct:.2f}%</span>
            </div>
          </div>
          <div style="position:relative;height:10px;border-radius:999px;background:#E2E8F0;">
            <div style="height:100%;width:{pct:.2f}%;border-radius:999px;background:{bar_grad};"></div>
            {thr_marker}
          </div>
        </div>
        """

    # Evidence section
    ev_block = ""
    clean_ev = evidence.strip()
    if clean_ev:
        if is_scam:
            raw_parts = [p.strip() for p in clean_ev.split(";") if p.strip()]
            is_native_concise = (len(raw_parts) >= 2 and all(len(p) <= 68 for p in raw_parts)) or (
                "VLM" in model_name and len(clean_ev) <= 85 and ";" in clean_ev
            )
            if is_native_concise:
                chips = [(_classify_phrase(p), p) for p in raw_parts[:6]]
                _, highlighted = _extract_and_highlight_risks(clean_ev)
                chips_title = "模型原生抽取的高危风险短语"
                box_title = "原图精简依据"
            else:
                chips, highlighted = _extract_and_highlight_risks(clean_ev)
                chips_title = "自动标出的高危关键词 / 短语"
                box_title = "识别原文依据（风险词已标红）"

            chips_html = ""
            if chips:
                chip_items = []
                for cat, kw in chips:
                    c_bg, c_fg, c_bd, c_dot = _CHIP_STYLES.get(cat, _CHIP_STYLES["关键线索"])
                    chip_items.append(
                        f'<span style="display:inline-flex;align-items:center;gap:6px;margin:4px 6px 2px 0;'
                        f'padding:5px 11px;background:{c_bg};color:{c_fg};border:1px solid {c_bd};'
                        f'border-radius:999px;font-size:14px;font-weight:700;line-height:1.3;">'
                        f'<span style="width:7px;height:7px;border-radius:50%;background:{c_dot};flex-shrink:0;"></span>'
                        f'{html.escape(cat)}：{html.escape(kw)}</span>'
                    )
                chips_html = (
                    f'<div style="margin-top:12px;">'
                    f'<div style="font-size:13.5px;font-weight:700;color:#64748B;margin-bottom:4px;">'
                    f"{chips_title}</div>"
                    f'<div style="display:flex;flex-wrap:wrap;">{"".join(chip_items)}</div></div>'
                )
            ev_block = (
                f"{chips_html}"
                f'<div style="margin-top:10px;padding:12px 15px;background:#F8FAFC;'
                f'border:1px solid #E2E8F0;border-left:4px solid {ev_bar};border-radius:10px;'
                f'font-size:15.5px;line-height:1.65;color:#1E293B;">'
                f'<div style="font-size:13px;font-weight:700;color:#64748B;margin-bottom:4px;">{box_title}</div>'
                f"<div>{highlighted}</div></div>"
            )
        else:
            ev_block = (
                f'<div style="margin-top:12px;padding:12px 15px;background:#F8FAFC;'
                f'border:1px solid #E2E8F0;border-left:4px solid {ev_bar};border-radius:10px;'
                f'font-size:15px;line-height:1.6;color:#334155;">'
                f'<div style="font-size:13px;font-weight:700;color:#64748B;margin-bottom:4px;">图中 / 文中识别片段（未命中高危特征）</div>'
                f"<div>{html.escape(clean_ev)}</div></div>"
            )

    badge_html = ""
    if mode_badge:
        badge_html = (
            f'<span style="padding:3px 9px;border-radius:6px;background:#EFF6FF;color:#1D4ED8;'
            f'border:1px solid #BFDBFE;font-size:12.5px;font-weight:700;">{html.escape(mode_badge)}</span>'
        )
    detail_span = (
        f'<span style="color:#475569;">{html.escape(detail)}</span>' if detail and detail.strip() else ""
    )

    match_pill_html = ""
    if gt_is_scam is not None:
        if bool(is_scam) == bool(gt_is_scam):
            match_pill_html = (
                '<span style="padding:5px 11px;border-radius:999px;background:#ECFDF5;color:#047857;'
                'border:1px solid #6EE7B7;font-size:12.5px;font-weight:800;">✓ 与标答一致</span>'
            )
        else:
            miss_txt = "✗ 漏报（与标答不符）" if gt_is_scam else "✗ 误报（与标答不符）"
            match_pill_html = (
                f'<span style="padding:5px 11px;border-radius:999px;background:#FFFBEB;color:#B45309;'
                f'border:1px solid #FCD34D;font-size:12.5px;font-weight:800;">{miss_txt}</span>'
            )

    raw_block = ""
    if raw_output and raw_output.strip():
        raw_block = (
            f'<div style="margin-top:11px;border-radius:10px;overflow:hidden;'
            f'border:1px solid #CBD5E1;background:#0F172A;">'
            f'<div style="padding:5px 12px;background:#1E293B;color:#CBD5E1;font-size:12px;font-weight:700;'
            f'display:flex;align-items:center;justify-content:space-between;gap:8px;">'
            f'<span>模型原始输出 (Raw Output)</span>'
            f'<span style="font-family:monospace;font-size:11px;color:#94A3B8;">未经修饰</span>'
            f"</div>"
            f'<pre style="margin:0;padding:10px 12px;color:#E2E8F0;'
            f"font-family:'JetBrains Mono','Fira Code',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
            f'font-size:12.5px;line-height:1.55;white-space:pre-wrap;word-break:break-word;">'
            f"{html.escape(raw_output.strip())}</pre>"
            f"</div>"
        )

    return f"""
    <div style="border-radius:18px;overflow:hidden;background:#FFFFFF;
        border:1.5px solid {card_bd};box-shadow:0 8px 26px rgba(15,23,42,0.06);
        font-family:'Noto Sans SC','PingFang SC','Microsoft YaHei',system-ui,sans-serif;color:#0F172A;">
      <div style="padding:15px 18px;background:{hdr_bg};border-bottom:1px solid {hdr_bd};
          display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
        <div style="display:flex;align-items:center;gap:12px;">
          <div style="width:40px;height:40px;border-radius:12px;background:{icon_bg};color:#FFFFFF;
              display:flex;align-items:center;justify-content:center;flex-shrink:0;
              box-shadow:0 4px 12px rgba(0,0,0,0.12);">
            {icon_svg}
          </div>
          <div style="font-size:20px;font-weight:800;color:{verdict_color};letter-spacing:-0.01em;">
            {verdict}
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          {match_pill_html}
          <span style="padding:5px 12px;border-radius:999px;background:{pill_bg};color:#FFFFFF;
              font-size:13px;font-weight:700;">{pill_txt}</span>
        </div>
      </div>

      <div style="padding:16px 18px 14px;">
        <div style="padding:10px 14px;border-radius:10px;background:{advice_bg};
            border:1px solid {advice_bd};border-left:4px solid {advice_bar};font-size:15.5px;font-weight:600;
            line-height:1.55;color:{advice_fg};">
          {advice}
        </div>
        {gauge_html}
        {ev_block}
        {raw_block}
        <div style="margin-top:13px;padding-top:10px;border-top:1px solid #F1F5F9;
            display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;
            font-size:13.5px;color:#64748B;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="color:#334155;">{html.escape(model_name)}</strong>
            {badge_html}
          </div>
          {detail_span}
        </div>
      </div>
    </div>
    """


def build_theme() -> Any:
    """Create a calm, modern, elder-friendly Soft theme (compatible with Gradio 4 & 5)."""
    try:
        return gr.themes.Soft(
            primary_hue=gr.themes.colors.blue,
            secondary_hue=gr.themes.colors.emerald,
            neutral_hue=gr.themes.colors.slate,
            radius_size=gr.themes.sizes.radius_lg,
            spacing_size=gr.themes.sizes.spacing_md,
            font=[
                gr.themes.GoogleFont("Noto Sans SC"),
                "PingFang SC",
                "Microsoft YaHei",
                "system-ui",
                "sans-serif",
            ],
        ).set(
            body_background_fill="#F3F6FB",
            block_background_fill="#FFFFFF",
            block_border_color="#E2E8F0",
            block_border_width="1px",
            block_radius="18px",
            block_shadow="0 6px 22px rgba(15, 23, 42, 0.045)",
            block_label_background_fill="transparent",
            block_label_text_color="#1E3A8A",
            block_label_text_weight="700",
            button_primary_background_fill="linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%)",
            button_primary_background_fill_hover="linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%)",
            button_primary_text_color="#FFFFFF",
            button_primary_shadow="0 8px 20px rgba(37, 99, 235, 0.24)",
            input_background_fill="#F8FAFC",
            input_border_color="#CBD5E1",
            input_radius="12px",
        )
    except Exception:
        try:
            return gr.themes.Soft()
        except Exception:
            return None


CUSTOM_CSS = """
body, .gradio-container {
    background:
        radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.065) 0%, transparent 42%),
        radial-gradient(circle at 88% 4%, rgba(16, 185, 129, 0.055) 0%, transparent 38%),
        #F3F6FB !important;
    font-family: "Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif !important;
}
.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    padding: 18px 22px 34px !important;
}

/* Segmented pill tabs */
.tabs > .tab-nav {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 6px !important;
    gap: 6px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
    margin: 12px 0 18px !important;
    border-bottom: 1px solid #E2E8F0 !important;
}
.tabs > .tab-nav > button {
    border-radius: 12px !important;
    padding: 11px 20px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    color: #475569 !important;
    border: none !important;
    transition: all 0.18s ease !important;
}
.tabs > .tab-nav > button:hover {
    background: #EFF6FF !important;
    color: #1D4ED8 !important;
}
.tabs > .tab-nav > button.selected {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.28) !important;
}

/* Clean panel card for left input column */
.cwu-panel {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 20px !important;
    padding: 18px !important;
    box-shadow: 0 8px 26px rgba(15, 23, 42, 0.05) !important;
}

/* Clickable card-style radio choices */
.cwu-radio .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
}
.cwu-radio .wrap label {
    background: #F8FAFC !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 11px 14px !important;
    font-size: 15.5px !important;
    font-weight: 600 !important;
    color: #1E293B !important;
    transition: all 0.15s ease !important;
    cursor: pointer !important;
}
.cwu-radio .wrap label:hover {
    border-color: #93C5FD !important;
    background: #EFF6FF !important;
}
.cwu-radio .wrap label.selected {
    background: #EFF6FF !important;
    border-color: #2563EB !important;
    color: #1E3A8A !important;
    box-shadow: 0 2px 10px rgba(37, 99, 235, 0.12) !important;
}

/* Primary action buttons */
button.primary, .cwu-primary-btn {
    min-height: 50px !important;
    font-size: 17.5px !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
    letter-spacing: 0.02em !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button.primary:hover, .cwu-primary-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 24px rgba(37, 99, 235, 0.30) !important;
}

/* Text inputs & labels */
label, .prose { font-size: 16px !important; }
textarea { font-size: 16px !important; line-height: 1.6 !important; }

/* Examples strip */
.gr-samples-gallery, .examples {
    margin-top: 12px !important;
}
.gr-sample-textbox, .gallery-item {
    border-radius: 12px !important;
    border: 1px solid #CBD5E1 !important;
    transition: border-color 0.15s ease, transform 0.15s ease !important;
}
.gallery-item:hover {
    border-color: #2563EB !important;
    transform: translateY(-2px) !important;
}

/* Accordion polish */
.cwu-accordion {
    margin-top: 12px !important;
    border-radius: 14px !important;
    border: 1px solid #E2E8F0 !important;
    background: #FFFFFF !important;
}

/* Hide noisy default Gradio bottom badge clutter gracefully */
footer { opacity: 0.55; margin-top: 10px !important; }
"""


# ---------------------------------------------------------------------------
# Lazy Model Loaders & Inference Handlers
# ---------------------------------------------------------------------------

def _get_ngram(storage_dir: str | None):
    if "ngram" not in _CACHE:
        from src.baselines.train_ngram import load_ngram_checkpoint

        try:
            _CACHE["ngram"] = load_ngram_checkpoint(storage_dir)
        except FileNotFoundError:
            _CACHE["ngram"] = load_ngram_checkpoint(str(REPO_ROOT))
    return _CACHE["ngram"]


def _get_distilbert(storage_dir: str | None):
    if "distilbert" not in _CACHE:
        from src.baselines.train_distilbert import load_distilbert_checkpoint

        _CACHE["distilbert"] = load_distilbert_checkpoint(storage_dir)
    return _CACHE["distilbert"]


def _get_ocr():
    if "easyocr" not in _CACHE:
        import easyocr
        import torch

        _CACHE["easyocr"] = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _CACHE["easyocr"]


def _get_shared_vlm(storage_dir: str | None, require_lora: bool = False):
    """Load ONE shared Qwen2.5-VL-3B base model (and wrap with LoRA if present)."""
    import torch
    from transformers import AutoProcessor
    from src.vlm.infer_vlm import _load_vlm_class

    cfg = load_config()
    base_model = str(cfg["vlm"]["base_model"])
    lora_dir = checkpoint_dir("vlm_lora", storage_dir)
    has_lora = (lora_dir / "adapter_config.json").exists()
    if require_lora and not has_lora:
        raise FileNotFoundError(
            f"未检测到 LoRA 权重目录：{lora_dir}\n"
            "请先运行 `python -m src.utils.download_release_artifacts` 一键从 GitHub Release 拉取最优权重，"
            "或运行 04_vlm_lora_finetune.ipynb。"
        )

    if "vlm_shared" in _CACHE:
        model, processor, cached_has_lora = _CACHE["vlm_shared"]
        if has_lora and not cached_has_lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(lora_dir))
            model.eval()
            _CACHE["vlm_shared"] = (model, processor, True)
            return model, processor, True
        return model, processor, cached_has_lora

    model_cls = _load_vlm_class()
    max_pixels = int(cfg["vlm"]["lora"]["max_pixels"])
    processor = AutoProcessor.from_pretrained(
        base_model, min_pixels=64 * 28 * 28, max_pixels=min(max_pixels, 200 * 28 * 28)
    )
    processor.tokenizer.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"

    model = model_cls.from_pretrained(base_model, **load_kwargs)
    if has_lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir))
    model.eval()
    _CACHE["vlm_shared"] = (model, processor, has_lora)
    return model, processor, has_lora


def _infer_vlm_mode(image: Image.Image, mode: str, storage_dir: str | None) -> Tuple[str, str, bool, str]:
    from src.vlm.infer_vlm import infer_single_image

    model, processor, has_lora = _get_shared_vlm(storage_dir, require_lora=(mode == "lora"))
    if mode == "zeroshot" and has_lora and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return infer_single_image(model, processor, image)
    return infer_single_image(model, processor, image)


def _inspect_ngram_prediction(
    model: Any,
    meta: Dict[str, Any],
    text: str,
    ocr_prefix: bool = False,
) -> Tuple[bool, float, float, str]:
    """Run HashedNGramLR and return `(is_scam, prob, threshold, raw_output_text)`."""
    import math
    from src.baselines.train_ngram import fnv1a

    bits = int(meta["bits"])
    char_ns = tuple(int(x) for x in meta["char_ns"])
    thr = float(meta["threshold"])

    s = re.sub(r"\s+", " ", re.sub(r"[0-9]", "0", str(text).lower())).strip()
    grams: List[str] = []
    padded = f" {s} "
    for n in char_ns:
        grams += ["c:" + padded[i : i + n] for i in range(max(0, len(padded) - n + 1))]
    words = s.split(" ") if s else []
    grams += ["w:" + w for w in words]
    grams += ["b:" + a + " " + b for a, b in zip(words, words[1:])]

    mask = (1 << bits) - 1
    bucket_to_gram: Dict[int, str] = {}
    for g in grams:
        bk = fnv1a(g) & mask
        bucket_to_gram.setdefault(bk, g)

    ids = sorted(bucket_to_gram.keys())
    w_vec = model.w.weight.detach().cpu().squeeze(1)
    bias = float(model.b.detach().cpu().item())
    scale = (1.0 / math.sqrt(len(ids))) if ids else 0.0
    contribs = [(float(w_vec[i].item()) * scale, bucket_to_gram[i]) for i in ids]
    logit = sum(v for v, _ in contribs) + bias
    prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
    is_scam = prob >= thr
    pred_str = "scam" if is_scam else "legit"
    top_pos = [item for item in sorted(contribs, reverse=True) if item[0] > 0][:5]
    top_str = ", ".join(f"{g} ({v:+.3f})" for v, g in top_pos) if top_pos else "无正向诈骗特征"

    lines: List[str] = []
    if ocr_prefix:
        lines.append(f"[EasyOCR 原始文本] {text}")
    lines.append(f"logit = {logit:+.4f}  (bias = {bias:+.4f}, 命中 {len(ids)} / {1 << bits} 个哈希 n-gram 特征)")
    lines.append(
        f'P(scam) = sigmoid({logit:+.4f}) = {prob:.4f}  {"≥" if is_scam else "<"}  threshold {thr:.4f}  →  pred = "{pred_str}"'
    )
    lines.append(f"Top 正向特征: {top_str}")
    return is_scam, prob, thr, "\n".join(lines)


def _format_distilbert_raw(
    logits_pair: Sequence[float],
    temperature: float,
    prob: float,
    threshold: float,
    ocr_text: Optional[str] = None,
) -> str:
    l0, l1 = float(logits_pair[0]), float(logits_pair[1])
    is_scam = prob >= threshold
    pred_str = "scam" if is_scam else "legit"
    lines: List[str] = []
    if ocr_text is not None:
        lines.append(f"[EasyOCR 原始文本] {ocr_text}")
    lines.append(f"logits = [legit: {l0:+.4f}, scam: {l1:+.4f}]  |  temperature T = {temperature:.4f}")
    lines.append(
        f'P(scam) = softmax(logits / T)[1] = {prob:.4f}  {"≥" if is_scam else "<"}  threshold {threshold:.4f}  →  pred = "{pred_str}"'
    )
    return "\n".join(lines)


def _run_ocr_text(image: Image.Image) -> str:
    from src.baselines.run_ocr_distilbert import _clean_ocr_lines

    reader = _get_ocr()
    raw_lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=False)
    return _clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=True)


def _run_distilbert_on_text(
    text: str,
    storage_dir: str | None,
    ocr_prefix: bool = False,
) -> Tuple[bool, float, float, str]:
    from src.baselines.train_distilbert import predict_logits

    model, tokenizer, meta, dev = _get_distilbert(storage_dir)
    logits = predict_logits(model, tokenizer, [text], max_len=int(meta["max_len"]), device=dev)
    temp = float(meta["temperature"])
    prob = float((logits / temp).softmax(dim=1)[0, 1].item())
    thr = float(meta["threshold"])
    logits_pair = [float(logits[0, 0].item()), float(logits[0, 1].item())]
    raw_out = _format_distilbert_raw(logits_pair, temp, prob, thr, ocr_text=(text if ocr_prefix else None))
    return prob >= thr, prob, thr, raw_out


def _run_ocr_distilbert(image: Image.Image, storage_dir: str | None) -> Tuple[bool, float, float, str, str]:
    ocr_text = _run_ocr_text(image)
    is_scam, prob, thr, raw_out = _run_distilbert_on_text(ocr_text, storage_dir, ocr_prefix=True)
    return is_scam, prob, thr, ocr_text, raw_out


def check_text(sms_text: str, model_choice: str, storage_dir: str | None) -> str:
    if not sms_text or not sms_text.strip():
        return _render_notice_card("请先输入或粘贴需要检查的短信内容。")

    gt = _match_preset_text(sms_text)
    gt_flag = bool(gt["is_scam"]) if gt else None
    banner = _render_gt_banner(gt)

    run_both = "并行" in model_choice
    run_ngram = run_both or ("n-gram" in model_choice)
    run_distil = run_both or ("DistilBERT" in model_choice)

    cards: List[str] = []
    if run_ngram:
        try:
            ng_model, ng_meta = _get_ngram(storage_dir)
            is_scam, prob, thr, raw_out = _inspect_ngram_prediction(ng_model, ng_meta, sms_text, ocr_prefix=False)
            cards.append(
                _render_result_card(
                    is_scam,
                    "① n-gram + 逻辑回归（轻量传统基线）" if run_both else "n-gram + 逻辑回归（轻量传统基线）",
                    "纯文本测试集 F1 = 95.01% · 权重约 1.1 MB · 毫秒级推理",
                    evidence=sms_text,
                    prob=prob,
                    threshold=thr,
                    mode_badge="端侧轻量模型",
                    gt_is_scam=gt_flag,
                    raw_output=raw_out,
                )
            )
        except Exception as exc:
            cards.append(_render_notice_card(f"n-gram 模型加载或推理失败：{exc}", is_error=True))

    if run_distil:
        try:
            is_scam, prob, thr, raw_out = _run_distilbert_on_text(sms_text, storage_dir, ocr_prefix=False)
            cards.append(
                _render_result_card(
                    is_scam,
                    "② DistilBERT 文本语义模型（专用深度学习）" if run_both else "DistilBERT 文本语义模型",
                    "纯文本测试集 F1 = 94.87% · 经验证集温度缩放校准",
                    evidence=sms_text,
                    prob=prob,
                    threshold=thr,
                    mode_badge="温度缩放校准",
                    gt_is_scam=gt_flag,
                    raw_output=raw_out,
                )
            )
        except Exception as exc:
            cards.append(_render_notice_card(f"DistilBERT 加载或推理失败：{exc}", is_error=True))

    grid_style = (
        "display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;align-items:start;"
        if len(cards) > 1
        else "display:flex;flex-direction:column;gap:14px;"
    )
    return banner + f'<div style="{grid_style}">' + "".join(cards) + "</div>"


def check_screenshot(image: Image.Image | None, model_choice: str, storage_dir: str | None) -> Tuple[str, str]:
    if image is None:
        return _render_notice_card("请先上传一张短信或聊天截图，或点击下方样例图快速体验。"), ""

    gt = _match_preset_image(image)
    gt_flag = bool(gt["is_scam"]) if gt else None
    banner = _render_gt_banner(gt)

    try:
        if "n-gram" in model_choice:
            ocr_text = _run_ocr_text(image)
            ng_model, ng_meta = _get_ngram(storage_dir)
            is_scam, prob, thr, raw_out = _inspect_ngram_prediction(ng_model, ng_meta, ocr_text, ocr_prefix=False)
            card = banner + _render_result_card(
                is_scam,
                "OCR + n-gram 逻辑回归（轻量两阶段对照）",
                "先经 EasyOCR 识字再用 1.1 MB n-gram 分类，易受字符畸变影响",
                evidence=ocr_text,
                prob=prob,
                threshold=thr,
                mode_badge="轻量两阶段",
                gt_is_scam=gt_flag,
                raw_output=raw_out,
            )
            return card, f"[EasyOCR 原始文本]\n{ocr_text}\n\n[n-gram 原始输出]\n{raw_out}"

        if "DistilBERT" in model_choice:
            ocr_text = _run_ocr_text(image)
            is_scam, prob, thr, raw_out = _run_distilbert_on_text(ocr_text, storage_dir, ocr_prefix=False)
            card = banner + _render_result_card(
                is_scam,
                "OCR + DistilBERT（深度两阶段基线）",
                "先识别文字再分类，易受截屏字符畸变影响",
                evidence=ocr_text,
                prob=prob,
                threshold=thr,
                mode_badge="两阶段流水线",
                gt_is_scam=gt_flag,
                raw_output=raw_out,
            )
            return card, f"[EasyOCR 原始文本]\n{ocr_text}\n\n[DistilBERT 原始输出]\n{raw_out}"

        mode = "lora" if "LoRA" in model_choice else "zeroshot"
        label, evidence, _is_valid, raw_reply = _infer_vlm_mode(image, mode, storage_dir)
        if mode == "lora":
            card = banner + _render_result_card(
                label == "scam",
                "端到端 LoRA VLM v2（Qwen2.5-VL-3B）",
                "测试集 F1 = 94.09% · 误报率 1.89%",
                evidence=evidence,
                mode_badge="端到端视觉直读",
                gt_is_scam=gt_flag,
                raw_output=raw_reply,
            )
        else:
            card = banner + _render_result_card(
                label == "scam",
                "零样本 VLM（Qwen2.5-VL-3B）",
                "未经领域微调，正常短信易偏严格预警",
                evidence=evidence,
                mode_badge="零样本基线",
                gt_is_scam=gt_flag,
                raw_output=raw_reply,
            )
        return card, raw_reply
    except Exception as exc:
        return _render_notice_card(f"推理失败：{exc}", is_error=True), str(exc)


def compare_four_models(image: Image.Image | None, storage_dir: str | None) -> str:
    """Side-by-side comparison of OCR+n-gram, OCR+DistilBERT, Zero-shot VLM, and LoRA VLM on the same screenshot."""
    if image is None:
        return _render_notice_card("请先上传或点击下方样例截图开始四模型对比。")

    gt = _match_preset_image(image)
    gt_flag = bool(gt["is_scam"]) if gt else None
    banner = _render_gt_banner(gt)

    cards: List[str] = []
    ocr_text: Optional[str] = None
    ocr_err: Optional[str] = None
    try:
        ocr_text = _run_ocr_text(image)
    except Exception as exc:
        ocr_err = str(exc)

    if ocr_text is not None:
        try:
            ng_model, ng_meta = _get_ngram(storage_dir)
            ng_scam, ng_prob, ng_thr, ng_raw = _inspect_ngram_prediction(ng_model, ng_meta, ocr_text, ocr_prefix=False)
            cards.append(
                _render_result_card(
                    ng_scam,
                    "① OCR + n-gram 逻辑回归（轻量两阶段对照）",
                    "权重仅 1.1 MB · OCR 字符畸变易破坏货币/域名 n-gram 特征",
                    evidence=ocr_text,
                    prob=ng_prob,
                    threshold=ng_thr,
                    mode_badge="轻量两阶段",
                    gt_is_scam=gt_flag,
                    raw_output=ng_raw,
                )
            )
        except Exception as exc:
            cards.append(_render_notice_card(f"① OCR + n-gram 失败：{exc}", is_error=True))

        try:
            db_scam, db_prob, db_thr, db_raw = _run_distilbert_on_text(ocr_text, storage_dir, ocr_prefix=False)
            cards.append(
                _render_result_card(
                    db_scam,
                    "② OCR + DistilBERT（深度两阶段基线）",
                    "字符畸变易导致诈骗漏报",
                    evidence=ocr_text,
                    prob=db_prob,
                    threshold=db_thr,
                    mode_badge="两阶段流水线",
                    gt_is_scam=gt_flag,
                    raw_output=db_raw,
                )
            )
        except Exception as exc:
            cards.append(_render_notice_card(f"② OCR + DistilBERT 失败：{exc}", is_error=True))
    else:
        cards.append(_render_notice_card(f"①/② EasyOCR 文本提取失败：{ocr_err}", is_error=True))

    try:
        lbl, ev, _ok, raw_reply = _infer_vlm_mode(image, "zeroshot", storage_dir)
        cards.append(
            _render_result_card(
                lbl == "scam",
                "③ Zero-shot VLM（Qwen2.5-VL-3B 零样本）",
                "全量测试集正常误报率 25.63%（偏敏感）",
                evidence=ev,
                mode_badge="零样本对照",
                gt_is_scam=gt_flag,
                raw_output=raw_reply,
            )
        )
    except Exception as exc:
        cards.append(_render_notice_card(f"③ Zero-shot VLM 失败：{exc}", is_error=True))

    try:
        lbl, ev, _ok, raw_reply = _infer_vlm_mode(image, "lora", storage_dir)
        cards.append(
            _render_result_card(
                lbl == "scam",
                "④ 端到端 LoRA VLM v2（推荐模型）",
                "测试集 F1 = 94.09% · 误报率 1.89% · 挽救 95.45% OCR 漏报",
                evidence=ev,
                mode_badge="端到端微调最优",
                gt_is_scam=gt_flag,
                raw_output=raw_reply,
            )
        )
    except Exception as exc:
        cards.append(_render_notice_card(f"④ LoRA VLM 失败：{exc}", is_error=True))

    grid_style = (
        "display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;align-items:start;"
        if len(cards) > 1
        else "display:flex;flex-direction:column;gap:14px;"
    )
    return banner + f'<div style="{grid_style}">' + "".join(cards) + "</div>"


compare_three_models = compare_four_models


def build_demo(storage_dir: str | None = None) -> gr.Blocks:
    init_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "Check With Us · 安心反诈助手"}
    if "css" in init_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    theme = build_theme()
    if theme is not None and "theme" in init_params:
        blocks_kwargs["theme"] = theme

    preset_imgs = _preset_screenshot_examples()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(_render_hero_html())

        with gr.Tab("截图防诈检测"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes=["cwu-panel"]):
                    img_input = gr.Image(type="pil", label="上传短信或聊天截图", height=320)
                    img_gt_preview = gr.HTML(value="")
                    vlm_choice = gr.Radio(
                        choices=[
                            "LoRA 微调 VLM (Qwen2.5-VL-3B)",
                            "零样本 VLM (Qwen2.5-VL-3B)",
                            "OCR + DistilBERT (深度两阶段基线)",
                            "OCR + n-gram 逻辑回归 (轻量两阶段对照)",
                        ],
                        value="LoRA 微调 VLM (Qwen2.5-VL-3B)",
                        label="选择识别模型",
                        elem_classes=["cwu-radio"],
                    )
                    btn_img = gr.Button("开始识别截图", variant="primary", elem_classes=["cwu-primary-btn"])
                    if preset_imgs:
                        _make_examples(
                            examples=preset_imgs,
                            inputs=[img_input],
                            label="点击下方 4 张测试集样例图一键体验（对应标答见下方色标）",
                        )
                        gr.HTML(_render_example_legend_html("screenshot"))

                with gr.Column(scale=7):
                    img_result_html = gr.HTML(value=_render_empty_state("screenshot"))
                    with gr.Accordion("复制纯文本原始输出（方便复制核验）", open=False, elem_classes=["cwu-accordion"]):
                        raw_out_box = gr.Textbox(show_label=False, lines=5, interactive=False)

            img_input.change(fn=_preview_image_gt, inputs=[img_input], outputs=[img_gt_preview])
            btn_img.click(
                fn=lambda im, mc: check_screenshot(im, mc, storage_dir),
                inputs=[img_input, vlm_choice],
                outputs=[img_result_html, raw_out_box],
            )

        with gr.Tab("四模型同图对比"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, elem_classes=["cwu-panel"]):
                    cmp_img = gr.Image(type="pil", label="上传或选择对比截图", height=320)
                    cmp_gt_preview = gr.HTML(value="")
                    btn_cmp = gr.Button("一键对比四大截图模型", variant="primary", elem_classes=["cwu-primary-btn"])
                    if preset_imgs:
                        _make_examples(
                            examples=preset_imgs,
                            inputs=[cmp_img],
                            label="推荐点击第 ③ 张（标答：诈骗），直观对比 OCR 漏报被 LoRA 挽回",
                        )
                        gr.HTML(_render_example_legend_html("screenshot"))
                with gr.Column(scale=8):
                    cmp_html = gr.HTML(value=_render_empty_state("compare"))

            cmp_img.change(fn=_preview_image_gt, inputs=[cmp_img], outputs=[cmp_gt_preview])
            btn_cmp.click(
                fn=lambda im: compare_four_models(im, storage_dir),
                inputs=[cmp_img],
                outputs=[cmp_html],
            )

        with gr.Tab("短信文本检测"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, elem_classes=["cwu-panel"]):
                    txt_input = gr.Textbox(
                        label="粘贴收到的短信内容",
                        placeholder="例如：ANZ: A transaction of 6234$ has been attempted on your account...",
                        lines=5,
                    )
                    txt_gt_preview = gr.HTML(value="")
                    txt_choice = gr.Radio(
                        choices=[
                            "双模型并行对比（n-gram + DistilBERT）",
                            "仅 DistilBERT（专用深度学习）",
                            "仅 n-gram + 逻辑回归（轻量传统基线）",
                        ],
                        value="双模型并行对比（n-gram + DistilBERT）",
                        label="选择文本检测模型",
                        elem_classes=["cwu-radio"],
                    )
                    btn_txt = gr.Button("开始检查短信", variant="primary", elem_classes=["cwu-primary-btn"])
                    _make_examples(
                        examples=PRESET_TEXTS,
                        inputs=[txt_input],
                        label="点击一键体验真实测试短信（已标注真实标答）",
                        example_labels=PRESET_TEXT_LABELS,
                    )
                with gr.Column(scale=8):
                    txt_result_html = gr.HTML(value=_render_empty_state("text"))

            txt_input.change(fn=_preview_text_gt, inputs=[txt_input], outputs=[txt_gt_preview])
            btn_txt.click(
                fn=lambda t, mc: check_text(t, mc, storage_dir),
                inputs=[txt_input, txt_choice],
                outputs=[txt_result_html],
            )

        gr.HTML(_render_footer_html())

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Check With Us Gradio Web App.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--share", action="store_true", help="Generate a public Gradio share link (ideal for Colab)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()

    demo = build_demo(storage_dir=args.storage_dir)
    launch_params = inspect.signature(demo.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_kwargs: Dict[str, Any] = {"server_name": "0.0.0.0", "server_port": args.port, "share": args.share}
    if "css" in launch_params and "css" not in blocks_params:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
