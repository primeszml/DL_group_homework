"""Check With Us — Elder-friendly Gradio Web App (Text, Screenshot & 3-Model Comparison).

Upgrades over v1:
  - Single shared Qwen2.5-VL-3B base model + PEFT `disable_adapter()` toggle so switching
    between Zero-shot VLM and LoRA VLM uses half the VRAM (zero OOM on 15GB T4) and 0ms latency!
  - Pre-bundled 4 deterministic test screenshots (`web/examples/`) including the exact
    OCR-failed-but-VLM-rescued scam (`test_00105`).
  - Tab 3: One-click side-by-side comparison (`OCR + DistilBERT` vs `Zero-shot VLM` vs `LoRA VLM`).
  - Safe Gradio 4/5/6 CSS launching + clear Release weight download hints.
"""

from __future__ import annotations

import argparse
import html
import inspect
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.paths import checkpoint_dir, load_config

_CACHE: Dict[str, Any] = {}
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

PRESET_TEXTS = [
    [
        "ANZ: A transaction of 6234$ has been attempted on your account. "
        "if you do not recognise please access https://cancelrequest-anz.com/"
    ],
    [
        "Unusually large volume from Saint-Laurent, Kailomna Safonds. "
        "Four $6000 payouts within the last 24h - ope7z.biz/y4dc7"
    ],
    [
        "GOV.UK ALERT CORONAVIRUS It has come to our attention that you have been out of the house "
        "more than once. Payment will be taken automatically out of your account."
    ],
    [
        "Your Chase verification code is 482910. Chase will never call or ask you for this code."
    ],
    [
        "I am taking half day leave bec i am not well"
    ],
]


def _preset_screenshot_examples() -> List[List[str]]:
    names = [
        "scam_bank_test_00010.png",
        "scam_impostor_test_00005.png",
        "scam_ocr_rescued_test_00105.png",
        "legit_chat_test_00001.png",
    ]
    return [[str(EXAMPLES_DIR / n)] for n in names if (EXAMPLES_DIR / n).exists()]


_RISK_PATTERNS: List[Tuple[str, re.Pattern[str], int]] = [
    (
        "🔗 可疑链接",
        re.compile(
            r"(?:https?://\S+|www\.\S+|(?<!\w)(?!gov\.uk\b)(?:[a-z0-9-]+\.)+(?:com|net|org|biz|me|ly|vc|click|top|xyz|info|cn|cc)(?:/[^\s,;!?\"']*)?|(?<!\w)(?:[a-z0-9-]+\.)+(?:uk|co)/[^\s,;!?\"']+)",
            re.I,
        ),
        1,
    ),
    (
        "💰 异常金额",
        re.compile(
            r"(?:[$£€¥₹]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?[$£€¥₹]|\d[\d,]*(?:\.\d+)?\s?(?:元|万元|美元|英镑|欧元|USD|GBP|EUR))",
            re.I,
        ),
        2,
    ),
    (
        "⏱️ 紧迫/威胁",
        re.compile(
            r"(?:\b(?:urgent|immediately|final\s+chance|final\s+notice|last\s+\d+\s*h(?:ours?)?|24\s*hours?|suspended|locked|frozen|blocked|fined|formal\s+warning|taken\s+automatically|overdue|expire[sd]?|unusually\s+large)\b|紧急|立即|24小时|冻结|停用|罚款|逾期|自动扣款|注销|停机)",
            re.I,
        ),
        3,
    ),
    (
        "🎯 诱导操作",
        re.compile(
            r"(?:\b(?:please\s+access|click\s+(?:here|now|the\s+link)?|apply\s+here|claim\s+(?:ur|your|now)?|verify|confirm|redeem|unlock|reactivate|text\s+yes\s+to\s+\d+|call\s+\+?[\d\s-]{6,}|reply\s+(?:yes|now))\b|点击链接|验证码|转账|汇款|安全账户|屏幕共享|联系客服|退税|申领)",
            re.I,
        ),
        4,
    ),
    (
        "🏛️ 涉资/冒充",
        re.compile(
            r"(?:\b(?:GOV\.UK|GOV:|ANZ|HSBC|Chase|Volksbank|PostNord|Royal\s*Mail|USPS|DHL|FedEx|UPS|IRS|HMRC|payouts?|transaction|your\s+account|bank\s+account|discount\s+vouchers?|energy\s+bill|support\s+scheme|prize|winner|lottery|gift\s*card|investing\s+summit|insider\s+secrets)\b|冒充|银行账户|异常扣款|百万保障|快递滞留|包裹|补贴|中奖)",
            re.I,
        ),
        5,
    ),
]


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

    # Keep non-overlapping spans, preferring higher-priority (lower prio) and longer matches
    raw_spans.sort(key=lambda x: (x[2], -(x[1] - x[0]), x[0]))
    accepted: List[Tuple[int, int, int, str, str]] = []
    for cand in raw_spans:
        cs, ce = cand[0], cand[1]
        if any(not (ce <= as_ or cs >= ae) for as_, ae, _, _, _ in accepted):
            continue
        accepted.append(cand)

    # Deduplicated chips ordered by priority then appearance
    chips: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for _, _, _, cat, matched in sorted(accepted, key=lambda x: (x[2], x[0])):
        key = matched.lower()
        if key not in seen:
            seen.add(key)
            chips.append((cat, matched))
        if len(chips) >= 6:
            break

    # Build inline-highlighted HTML sorted by character offset
    accepted.sort(key=lambda x: x[0])
    parts: List[str] = []
    cursor = 0
    for s, e, _, _, _ in accepted:
        if s > cursor:
            parts.append(html.escape(text[cursor:s]))
        parts.append(
            '<mark style="background:#FEE2E2;color:#991B1B;font-weight:700;'
            'padding:1px 5px;border-radius:4px;">'
            f"{html.escape(text[s:e])}</mark>"
        )
        cursor = e
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return chips, "".join(parts)


def _classify_phrase(phrase: str) -> str:
    """Assign a concise risk category badge to a VLM-extracted diagnostic phrase."""
    for cat, pat, _ in _RISK_PATTERNS:
        if pat.search(phrase):
            return cat
    return "⚠️ 关键线索"


def _render_result_card(is_scam: bool, model_name: str, detail: str, evidence: str = "") -> str:
    if is_scam:
        bg, border, badge_bg, title = "#FEF2F2", "#DC2626", "#DC2626", "高风险 · 疑似诈骗信息 (SCAM)"
        advice = "建议：切勿点击短信中的任何链接、切勿提供验证码或转账，请先致电官方客服或与家人核实！"
    else:
        bg, border, badge_bg, title = "#ECFDF5", "#059669", "#059669", "低风险 · 正常通知/聊天 (LEGIT)"
        advice = "提示：暂未发现明显诈骗特征，如涉及转账汇款仍请通过电话与本人确认。"

    ev_block = ""
    clean_ev = evidence.strip()
    if clean_ev:
        if is_scam:
            # If the VLM natively emitted concise `; `-separated diagnostic phrases, display them directly as chips!
            raw_parts = [p.strip() for p in clean_ev.split(";") if p.strip()]
            is_native_concise = (len(raw_parts) >= 2 and all(len(p) <= 68 for p in raw_parts)) or (
                "VLM" in model_name and len(clean_ev) <= 85 and ";" in clean_ev
            )
            if is_native_concise:
                chips = [(_classify_phrase(p), p) for p in raw_parts[:6]]
                _, highlighted = _extract_and_highlight_risks(clean_ev)
                chips_title = "🚨 VLM 模型原生抽取的高危诊断短语："
                box_title = "📄 模型输出的精简原文依据："
            else:
                chips, highlighted = _extract_and_highlight_risks(clean_ev)
                chips_title = "🚨 诊断定位到的高危关键词 / 短语："
                box_title = "📄 图中/文中原文证据（风险词已标红）："

            chips_html = ""
            if chips:
                chip_items = "".join(
                    '<span style="display:inline-block;margin:4px 6px 2px 0;padding:4px 10px;'
                    'background:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;border-radius:999px;'
                    'font-size:15px;font-weight:700;">'
                    f"{html.escape(cat)}：{html.escape(kw)}</span>"
                    for cat, kw in chips
                )
                chips_html = (
                    f'<div style="margin-top:12px;">'
                    f'<div style="font-size:15px;font-weight:700;color:#991B1B;margin-bottom:4px;">'
                    f"{chips_title}</div>"
                    f"<div>{chip_items}</div></div>"
                )
            ev_block = (
                f"{chips_html}"
                f'<div style="margin-top:10px;padding:12px 14px;background:#FFFFFF;'
                f'border-left:5px solid {border};border-radius:8px;font-size:16px;line-height:1.6;">'
                f"<strong>{box_title}</strong><br/>"
                f"<span>{highlighted}</span></div>"
            )
        else:
            ev_block = (
                f'<div style="margin-top:12px;padding:12px 14px;background:#FFFFFF;'
                f'border-left:5px solid {border};border-radius:8px;font-size:16px;line-height:1.6;">'
                f'<strong>📄 图中/文中识别片段（未命中高危钓鱼特征）：</strong><br/>'
                f"<span>{html.escape(clean_ev)}</span></div>"
            )

    return (
        f'<div style="padding:20px;border-radius:14px;background:{bg};border:2px solid {border};'
        f'font-family:system-ui,-apple-system,sans-serif;color:#111827;">'
        f'<div style="display:inline-block;padding:6px 14px;border-radius:999px;background:{badge_bg};'
        f'color:#FFFFFF;font-weight:700;font-size:19px;">{title}</div>'
        f'<div style="margin-top:12px;font-size:18px;font-weight:600;">{advice}</div>'
        f"{ev_block}"
        f'<div style="margin-top:12px;font-size:14px;color:#4B5563;">'
        f"检测模型：{html.escape(model_name)} ｜ {html.escape(detail)}</div>"
        f"</div>"
    )


def _get_ngram(storage_dir: str | None):
    if "ngram" not in _CACHE:
        from src.baselines.train_ngram import load_ngram_checkpoint

        # Prefer storage_dir, gracefully fall back to repo checkpoints/ngram/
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
    """Load Qwen2.5-VL-3B ONCE with LoRA adapter if available; toggle zero-shot via disable_adapter()."""
    if "vlm_shared" not in _CACHE:
        from src.vlm.infer_vlm import load_vlm_model
        import torch

        cfg = load_config()
        base_model = str(cfg["vlm"]["base_model"])
        lora_dir = checkpoint_dir("vlm_lora", storage_dir)
        has_lora = (lora_dir / "adapter_config.json").exists()
        if require_lora and not has_lora:
            raise FileNotFoundError(
                f"未找到 LoRA 权重：{lora_dir}。请先运行 `python -m src.utils.download_release_artifacts` "
                "或设置 DL_STORAGE_DIR 指向 Google Drive 权重目录。"
            )
        use_4bit = bool(cfg["vlm"]["load_in_4bit"]) and torch.cuda.is_available()
        model, processor = load_vlm_model(
            base_model=base_model,
            lora_path=lora_dir if has_lora else None,
            load_in_4bit=use_4bit,
            max_pixels=int(cfg["vlm"]["lora"]["max_pixels"]),
        )
        _CACHE["vlm_shared"] = (model, processor, has_lora)
    model, processor, has_lora = _CACHE["vlm_shared"]
    if require_lora and not has_lora:
        raise FileNotFoundError("当前仅加载了零样本底座，未检测到 LoRA 适配器权重。")
    return model, processor, has_lora


def _infer_vlm_mode(image: Image.Image, mode: str, storage_dir: str | None) -> Tuple[str, str, bool, str]:
    from src.vlm.infer_vlm import infer_single_image

    model, processor, has_lora = _get_shared_vlm(storage_dir, require_lora=(mode == "lora"))
    if mode == "zeroshot" and has_lora and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return infer_single_image(model, processor, image)
    return infer_single_image(model, processor, image)


def check_text(sms_text: str, model_choice: str, storage_dir: str | None) -> str:
    if not sms_text or not sms_text.strip():
        return '<div style="font-size:18px;padding:16px;">请先输入或粘贴需要检查的短信内容。</div>'

    try:
        if model_choice == "DistilBERT (专用深度学习)":
            from src.baselines.train_distilbert import predict_logits

            model, tokenizer, meta, device = _get_distilbert(storage_dir)
            logits = predict_logits(model, tokenizer, [sms_text], max_len=int(meta["max_len"]), device=device)
            prob = float((logits / float(meta["temperature"])).softmax(dim=1)[0, 1].item())
            thr = float(meta["threshold"])
            return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})", evidence=sms_text)

        from src.baselines.train_ngram import predict_probs

        model, meta = _get_ngram(storage_dir)
        prob = float(
            predict_probs(model, [sms_text], bits=int(meta["bits"]), char_ns=tuple(meta["char_ns"]))[0]
        )
        thr = float(meta["threshold"])
        return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})", evidence=sms_text)
    except Exception as exc:
        return f'<div style="color:#B91C1C;font-size:16px;padding:14px;">模型加载或推理失败：{html.escape(str(exc))}</div>'


def _run_ocr_distilbert(image: Image.Image, storage_dir: str | None) -> Tuple[bool, float, float, str]:
    import numpy as np
    from src.baselines.run_ocr_distilbert import _clean_ocr_lines
    from src.baselines.train_distilbert import predict_logits

    reader = _get_ocr()
    raw_lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=False)
    ocr_text = _clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=True)
    model, tokenizer, meta, device = _get_distilbert(storage_dir)
    logits = predict_logits(model, tokenizer, [ocr_text], max_len=int(meta["max_len"]), device=device)
    prob = float((logits / float(meta["temperature"])).softmax(dim=1)[0, 1].item())
    thr = float(meta["threshold"])
    return prob >= thr, prob, thr, ocr_text


def check_screenshot(image: Image.Image | None, model_choice: str, storage_dir: str | None) -> Tuple[str, str]:
    if image is None:
        return '<div style="font-size:18px;padding:16px;">请先上传一张短信或聊天截图。</div>', ""

    try:
        if model_choice == "OCR + DistilBERT (两阶段基线)":
            is_scam, prob, thr, ocr_text = _run_ocr_distilbert(image, storage_dir)
            card = _render_result_card(
                is_scam,
                model_choice,
                f"诈骗概率={prob:.2%} (阈值={thr:.2%})",
                evidence=ocr_text,
            )
            return card, f"[OCR 提取文本]\n{ocr_text}"

        mode = "lora" if "LoRA" in model_choice else "zeroshot"
        label, evidence, is_valid, raw_reply = _infer_vlm_mode(image, mode, storage_dir)
        card = _render_result_card(
            label == "scam",
            model_choice,
            f"JSON 格式合规={'是' if is_valid else '兜底解析'}",
            evidence=evidence,
        )
        return card, raw_reply
    except Exception as exc:
        err = f'<div style="color:#B91C1C;font-size:16px;padding:14px;">推理失败：{html.escape(str(exc))}</div>'
        return err, str(exc)


def compare_three_models(image: Image.Image | None, storage_dir: str | None) -> str:
    """Side-by-side comparison of OCR+DistilBERT vs Zero-shot VLM vs LoRA VLM on the same screenshot."""
    if image is None:
        return '<div style="font-size:18px;padding:16px;">请先上传或点击下方样例截图开始三模型对比。</div>'

    cards = []
    # 1. OCR + DistilBERT
    try:
        is_scam, prob, thr, ocr_text = _run_ocr_distilbert(image, storage_dir)
        cards.append(
            _render_result_card(
                is_scam,
                "① OCR + DistilBERT (两阶段基线)",
                f"诈骗概率={prob:.2%} (阈值={thr:.2%})",
                evidence=ocr_text,
            )
        )
    except Exception as exc:
        cards.append(f'<div style="color:#B91C1C;padding:12px;">① OCR+DistilBERT 失败：{html.escape(str(exc))}</div>')

    # 2. Zero-shot VLM
    try:
        lbl, ev, ok, _ = _infer_vlm_mode(image, "zeroshot", storage_dir)
        cards.append(
            _render_result_card(
                lbl == "scam",
                "② Zero-shot VLM (Qwen2.5-VL-3B 零样本)",
                f"JSON 合规={'是' if ok else '兜底'}",
                evidence=ev,
            )
        )
    except Exception as exc:
        cards.append(f'<div style="color:#B91C1C;padding:12px;">② Zero-shot VLM 失败：{html.escape(str(exc))}</div>')

    # 3. LoRA VLM
    try:
        lbl, ev, ok, _ = _infer_vlm_mode(image, "lora", storage_dir)
        cards.append(
            _render_result_card(
                lbl == "scam",
                "③ LoRA VLM (Qwen2.5-VL-3B 精简短语最优 Epoch 2)",
                f"JSON 合规={'是' if ok else '兜底'} ｜ Test F1=94.09% · FPR=1.89%",
                evidence=ev,
            )
        )
    except Exception as exc:
        cards.append(f'<div style="color:#B91C1C;padding:12px;">③ LoRA VLM 失败：{html.escape(str(exc))}</div>')

    return '<div style="display:flex;flex-direction:column;gap:14px;">' + "".join(cards) + "</div>"


CUSTOM_CSS = """
.gradio-container { max-width: 1020px !important; margin: auto; }
label, .prose { font-size: 17px !important; }
button.primary { font-size: 19px !important; padding: 12px 20px !important; }
"""


def build_demo(storage_dir: str | None = None) -> gr.Blocks:
    blocks_kwargs: Dict[str, Any] = {"title": "Check With Us — 老年人防诈信息识别助手"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    preset_imgs = _preset_screenshot_examples()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# 🛡️ Check With Us — 老年人短信/聊天防诈识别助手\n"
            "面向老年人及协助核实的家属，支持**上传短信/聊天截图**、**三模型同图横向对比**与**粘贴短信文本**，"
            "快速给出高对比度风险警示并高亮标出图中支持判断的关键依据文字。"
        )

        with gr.Tab("📸 短信/聊天截图检测（推荐）"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="上传短信或聊天截图")
                    vlm_choice = gr.Radio(
                        choices=[
                            "LoRA 微调 VLM (Qwen2.5-VL-3B)",
                            "零样本 VLM (Qwen2.5-VL-3B)",
                            "OCR + DistilBERT (两阶段基线)",
                        ],
                        value="LoRA 微调 VLM (Qwen2.5-VL-3B)",
                        label="选择截图检测模型",
                    )
                    btn_img = gr.Button("🔍 开始识别截图", variant="primary")
                with gr.Column(scale=1):
                    img_result_html = gr.HTML(label="风险判断结果")
                    raw_out_box = gr.Textbox(label="模型原始输出 / OCR 识别文字（供家属复核）", lines=5)

            if preset_imgs:
                gr.Examples(
                    examples=preset_imgs,
                    inputs=[img_input],
                    label="点击一键体验测试集真实截图（银行诈骗 / 冒充政府 / OCR漏报挽回案例 / 正常聊天）",
                )

            btn_img.click(
                fn=lambda im, mc: check_screenshot(im, mc, storage_dir),
                inputs=[img_input, vlm_choice],
                outputs=[img_result_html, raw_out_box],
            )

        with gr.Tab("⚖️ 三模型同图横向对比（OCR vs 零样本 vs LoRA）"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_img = gr.Image(type="pil", label="上传或选择对比截图")
                    btn_cmp = gr.Button("⚡ 一键对比三大截图方案", variant="primary")
                    if preset_imgs:
                        gr.Examples(examples=preset_imgs, inputs=[cmp_img], label="推荐点击第 3 张体验 OCR 漏报被 LoRA VLM 挽回")
                with gr.Column(scale=1):
                    cmp_html = gr.HTML(label="三模型横向对比结果")

            btn_cmp.click(
                fn=lambda im: compare_three_models(im, storage_dir),
                inputs=[cmp_img],
                outputs=[cmp_html],
            )

        with gr.Tab("💬 粘贴短信文本检测"):
            txt_input = gr.Textbox(
                label="粘贴收到的短信内容",
                placeholder="例如：ANZ: A transaction of 6234$ has been attempted on your account...",
                lines=4,
            )
            txt_choice = gr.Radio(
                choices=["DistilBERT (专用深度学习)", "n-gram + 逻辑回归 (传统对照)"],
                value="DistilBERT (专用深度学习)",
                label="选择文本检测模型",
            )
            btn_txt = gr.Button("🔍 开始检查短信", variant="primary")
            txt_result_html = gr.HTML(label="风险判断结果")

            gr.Examples(examples=PRESET_TEXTS, inputs=[txt_input], label="点击一键体验测试短信")
            btn_txt.click(
                fn=lambda t, mc: check_text(t, mc, storage_dir),
                inputs=[txt_input, txt_choice],
                outputs=[txt_result_html],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Check With Us Gradio Web App.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--share", action="store_true", help="Generate a public Gradio share link (ideal for Colab)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()

    demo = build_demo(storage_dir=args.storage_dir)
    launch_kwargs: Dict[str, Any] = {"server_name": "0.0.0.0", "server_port": args.port, "share": args.share}
    if "css" in inspect.signature(demo.launch).parameters and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
