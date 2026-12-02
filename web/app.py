"""Check With Us — Elder-friendly Gradio Web App (Text & Screenshot Scam Checker).

Supports:
  - Tab 1 (短信文本检测): Paste SMS text -> n-gram+LR or DistilBERT classification.
  - Tab 2 (短信/聊天截图检测): Upload screenshot -> OCR+DistilBERT, Zero-shot VLM, or LoRA VLM,
    returning both the scam judgment and the supporting text quote from the screenshot.

Designed with large fonts and high-contrast red/green alert cards for older adults & families.
Can run directly inside Google Colab (`python web/app.py --share`) or on Hugging Face Spaces.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import gradio as gr
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.paths import checkpoint_dir, load_config

_CACHE: Dict[str, Any] = {}

PRESET_TEXTS = [
    [
        "USPS: Your package #94001118 cannot be delivered due to an incomplete address. "
        "Update your info within 24 hours at https://usps-redelivery-fee.top to avoid return."
    ],
    [
        "URGENT Bank Alert: Unusual $680 charge detected on your debit card. "
        "Verify immediately at http://secure-bank-unlock.xyz or your account will be frozen."
    ],
    [
        "Hi Mom, my phone fell in water and I am texting from a friend's number. "
        "Can you send $450 via Zelle right now to pay my rent? I will pay you back tonight."
    ],
    [
        "Your Chase verification code is 482910. Chase will never call or ask you for this code."
    ],
    [
        "Hi Grandma, we are picking up groceries and will arrive at your place around 6pm for dinner!"
    ],
]


def _render_result_card(is_scam: bool, model_name: str, detail: str, evidence: str = "") -> str:
    if is_scam:
        bg, border, badge_bg, title = "#FEF2F2", "#DC2626", "#DC2626", "高风险 · 疑似诈骗信息 (SCAM)"
        advice = "建议：切勿点击短信中的任何链接、切勿提供验证码或转账，请先致电官方客服或与家人核实！"
    else:
        bg, border, badge_bg, title = "#ECFDF5", "#059669", "#059669", "低风险 · 正常通知/聊天 (LEGIT)"
        advice = "提示：暂未发现明显诈骗特征，如涉及转账汇款仍请通过电话与本人确认。"

    ev_block = ""
    if evidence.strip():
        ev_block = (
            f'<div style="margin-top:14px;padding:12px 14px;background:#FFFFFF;'
            f'border-left:5px solid {border};border-radius:8px;font-size:17px;line-height:1.55;">'
            f'<strong>图中/文中支持判断的关键文字：</strong><br/>'
            f'<span>{html.escape(evidence)}</span></div>'
        )

    return (
        f'<div style="padding:20px;border-radius:14px;background:{bg};border:2px solid {border};'
        f'font-family:system-ui,-apple-system,sans-serif;color:#111827;">'
        f'<div style="display:inline-block;padding:6px 14px;border-radius:999px;background:{badge_bg};'
        f'color:#FFFFFF;font-weight:700;font-size:19px;">{title}</div>'
        f'<div style="margin-top:12px;font-size:18px;font-weight:600;">{advice}</div>'
        f'{ev_block}'
        f'<div style="margin-top:12px;font-size:14px;color:#4B5563;">'
        f'检测模型：{html.escape(model_name)} ｜ {html.escape(detail)}</div>'
        f'</div>'
    )


def _get_ngram(storage_dir: str | None):
    if "ngram" not in _CACHE:
        from src.baselines.train_ngram import load_ngram_checkpoint

        _CACHE["ngram"] = load_ngram_checkpoint(storage_dir)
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


def _get_vlm(mode: str, storage_dir: str | None):
    key = f"vlm_{mode}"
    if key not in _CACHE:
        from src.vlm.infer_vlm import load_vlm_model

        cfg = load_config()
        base_model = str(cfg["vlm"]["base_model"])
        lora_path = checkpoint_dir("vlm_lora", storage_dir) if mode == "lora" else None
        if mode == "lora" and not (lora_path / "adapter_config.json").exists():
            raise FileNotFoundError(f"未找到 LoRA 权重：{lora_path}，请先运行 04_vlm_lora_finetune.ipynb。")
        _CACHE[key] = load_vlm_model(
            base_model=base_model,
            lora_path=lora_path,
            load_in_4bit=bool(cfg["vlm"]["load_in_4bit"]),
            max_pixels=int(cfg["vlm"]["lora"]["max_pixels"]),
        )
    return _CACHE[key]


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
            return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})")

        from src.baselines.train_ngram import predict_probs

        model, meta = _get_ngram(storage_dir)
        prob = float(
            predict_probs(model, [sms_text], bits=int(meta["bits"]), char_ns=tuple(meta["char_ns"]))[0]
        )
        thr = float(meta["threshold"])
        return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})")
    except Exception as exc:
        return f'<div style="color:#B91C1C;font-size:16px;padding:14px;">模型加载或推理失败：{html.escape(str(exc))}</div>'


def check_screenshot(image: Image.Image | None, model_choice: str, storage_dir: str | None) -> Tuple[str, str]:
    if image is None:
        return '<div style="font-size:18px;padding:16px;">请先上传一张短信或聊天截图。</div>', ""

    try:
        if model_choice == "OCR + DistilBERT (两阶段基线)":
            from src.baselines.run_ocr_distilbert import _clean_ocr_lines
            from src.baselines.train_distilbert import predict_logits
            import numpy as np

            reader = _get_ocr()
            raw_lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=False)
            ocr_text = _clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=True)
            model, tokenizer, meta, device = _get_distilbert(storage_dir)
            logits = predict_logits(model, tokenizer, [ocr_text], max_len=int(meta["max_len"]), device=device)
            prob = float((logits / float(meta["temperature"])).softmax(dim=1)[0, 1].item())
            thr = float(meta["threshold"])
            card = _render_result_card(
                prob >= thr,
                model_choice,
                f"诈骗概率={prob:.2%} (阈值={thr:.2%})",
                evidence=ocr_text,
            )
            return card, f"[OCR 提取文本]\n{ocr_text}"

        from src.vlm.infer_vlm import infer_single_image

        mode = "lora" if "LoRA" in model_choice else "zeroshot"
        model, processor = _get_vlm(mode, storage_dir)
        label, evidence, is_valid, raw_reply = infer_single_image(model, processor, image)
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


def build_demo(storage_dir: str | None = None) -> gr.Blocks:
    custom_css = """
    .gradio-container { max-width: 960px !important; margin: auto; }
    label, .prose { font-size: 17px !important; }
    button.primary { font-size: 19px !important; padding: 12px 20px !important; }
    """
    with gr.Blocks(title="Check With Us — 老年人防诈信息识别助手", css=custom_css) as demo:
        gr.Markdown(
            "# 🛡️ Check With Us — 老年人短信/聊天防诈识别助手\n"
            "面向老年人及协助核实的家属，支持**直接粘贴短信文本**或**上传短信/聊天截图**，快速判断是否疑似诈骗并标出关键依据文字。"
        )

        with gr.Tab("📸 上传短信/聊天截图检测（推荐）"):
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
                    raw_out_box = gr.Textbox(label="模型原始输出 / OCR 识别文字（供家属复核）", lines=4)

            btn_img.click(
                fn=lambda im, mc: check_screenshot(im, mc, storage_dir),
                inputs=[img_input, vlm_choice],
                outputs=[img_result_html, raw_out_box],
            )

        with gr.Tab("💬 粘贴短信文本检测"):
            txt_input = gr.Textbox(
                label="粘贴收到的短信内容",
                placeholder="例如：USPS: Your package cannot be delivered...",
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
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
