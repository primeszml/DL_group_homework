"""Hugging Face Spaces (ZeroGPU / GPU / CPU) entry point for Check With Us.

Features:
  1. ZeroGPU (`@spaces.GPU`) native compatibility: keeps CUDA untouched at import time,
     loads `Qwen2.5-VL-3B-Instruct` (+ LoRA adapter) cleanly on GPU inside the decorated
     inference path, and shares a single base model via `with model.disable_adapter():`.
  2. Dual-source automatic checkpoint bootstrap (no broken cold starts):
     - Priority 1: Hugging Face Model Hub (`HF_CHECKPOINT_REPO`, default `brightml/checkwithus-checkpoints`)
     - Priority 2: GitHub Release `v1.0-artifacts` (using optional `GITHUB_TOKEN` Space Secret)
  3. Graceful degradation: even if private checkpoints are still being synced, `Zero-shot VLM`
     works immediately and shows clear status badges for each checkpoint.
"""

from __future__ import annotations

import html
import inspect
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr
import requests
import torch
from PIL import Image

SPACE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SPACE_ROOT if (SPACE_ROOT / "src").exists() else SPACE_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STORAGE_DIR = REPO_ROOT / "hf_storage"
os.environ.setdefault("DL_STORAGE_DIR", str(STORAGE_DIR))

try:
    import spaces  # type: ignore

    HAS_ZEROGPU = True
except Exception:
    spaces = None
    HAS_ZEROGPU = False


def gpu_decorator(duration: int = 90):
    def _wrap(fn):
        if HAS_ZEROGPU and spaces is not None:
            return spaces.GPU(duration=duration)(fn)
        return fn

    return _wrap


HF_CHECKPOINT_REPO = os.environ.get("HF_CHECKPOINT_REPO", "brightml/checkwithus-checkpoints").strip()
RELEASE_API = "https://api.github.com/repos/primeszml/DL_group_homework/releases/tags/v1.0-artifacts"
ASSET_TARGETS: Dict[str, Path] = {
    "distilbert_checkpoint.zip": STORAGE_DIR / "checkpoints" / "distilbert",
    "vlm_lora_best_epoch2.zip": STORAGE_DIR / "checkpoints" / "vlm_lora",
}


def _has_file(directory: Path, filename: str) -> bool:
    return (directory / filename).exists()


def bootstrap_checkpoints(force: bool = False) -> Dict[str, bool]:
    """Fetch checkpoints from HF Hub (priority 1) or GitHub Release (priority 2)."""
    ckpt_root = STORAGE_DIR / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Priority 1: Hugging Face Model Hub (`brightml/checkwithus-checkpoints`)
    need_any = force or not (
        _has_file(ckpt_root / "vlm_lora", "adapter_config.json")
        and _has_file(ckpt_root / "distilbert", "config.json")
        and (_has_file(ckpt_root / "ngram", "ngram_model.pt") or _has_file(REPO_ROOT / "checkpoints" / "ngram", "ngram_model.pt"))
    )
    if need_any and HF_CHECKPOINT_REPO:
        try:
            from huggingface_hub import snapshot_download

            hf_token = os.environ.get("HF_TOKEN", "").strip() or None
            print(f"[HF Bootstrap] Syncing checkpoints from HF repo: {HF_CHECKPOINT_REPO} ...", flush=True)
            snapshot_download(
                repo_id=HF_CHECKPOINT_REPO,
                local_dir=str(ckpt_root),
                token=hf_token,
                allow_patterns=["ngram/*", "distilbert/*", "vlm_lora/*"],
            )
        except Exception as exc:
            print(f"[HF Bootstrap Note] HF Hub sync skipped/partial: {exc}", flush=True)

    # Priority 2: GitHub Release v1.0-artifacts fallback
    missing_gh = {k: v for k, v in ASSET_TARGETS.items() if not v.exists() or not any(v.iterdir())}
    if missing_gh:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        headers = {"Accept": "application/vnd.github+json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            resp = requests.get(RELEASE_API, headers=headers, timeout=25)
            resp.raise_for_status()
            assets = {a["name"]: a for a in resp.json().get("assets", [])}
            tmp_dir = STORAGE_DIR / "_downloads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dl_headers = {"Accept": "application/octet-stream"}
            if token:
                dl_headers["Authorization"] = f"Bearer {token}"
            for asset_name, target_dir in missing_gh.items():
                if asset_name not in assets:
                    continue
                url = assets[asset_name]["url"] if token else assets[asset_name]["browser_download_url"]
                zip_path = tmp_dir / asset_name
                print(f"[HF Bootstrap] Downloading {asset_name} from GitHub Release ...", flush=True)
                with requests.get(url, headers=dl_headers if token else {}, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with zip_path.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(target_dir)
                zip_path.unlink(missing_ok=True)
                print(f"[HF Bootstrap] Extracted {asset_name} -> {target_dir}", flush=True)
        except Exception as exc:
            print(f"[HF Bootstrap Note] GitHub Release fallback skipped: {exc}", flush=True)

    return {
        "ngram": _has_file(ckpt_root / "ngram", "ngram_model.pt")
        or _has_file(REPO_ROOT / "checkpoints" / "ngram", "ngram_model.pt"),
        "distilbert": _has_file(ckpt_root / "distilbert", "config.json"),
        "vlm_lora": _has_file(ckpt_root / "vlm_lora", "adapter_config.json"),
    }


CKPT_STATUS = bootstrap_checkpoints()

from src.utils.paths import checkpoint_dir, load_config  # noqa: E402
from web.app import CUSTOM_CSS, PRESET_TEXTS, _render_result_card  # noqa: E402


def _precache_vlm_in_background() -> None:
    try:
        from huggingface_hub import snapshot_download

        cfg = load_config()
        base_model = str(cfg["vlm"]["base_model"])
        print(f"[HF Precache] Background caching {base_model} ...", flush=True)
        snapshot_download(repo_id=base_model)
        print(f"[HF Precache] Cached {base_model} ready.", flush=True)
    except Exception as exc:
        print(f"[HF Precache Note] {exc}", flush=True)


import threading  # noqa: E402

threading.Thread(target=_precache_vlm_in_background, daemon=True).start()

EXAMPLES_DIR = REPO_ROOT / "web" / "examples"
_CACHE: Dict[str, Any] = {}


def _preset_screenshot_examples() -> List[List[str]]:
    names = [
        "scam_bank_test_00010.png",
        "scam_impostor_test_00005.png",
        "scam_ocr_rescued_test_00105.png",
        "legit_chat_test_00001.png",
    ]
    return [[str(EXAMPLES_DIR / n)] for n in names if (EXAMPLES_DIR / n).exists()]


def _ensure_ckpt(kind: str) -> None:
    if not CKPT_STATUS.get(kind, False):
        CKPT_STATUS.update(bootstrap_checkpoints(force=True))


def _get_ngram():
    _ensure_ckpt("ngram")
    if "ngram" not in _CACHE:
        from src.baselines.train_ngram import load_ngram_checkpoint

        try:
            _CACHE["ngram"] = load_ngram_checkpoint(str(STORAGE_DIR))
        except FileNotFoundError:
            _CACHE["ngram"] = load_ngram_checkpoint(str(REPO_ROOT))
    return _CACHE["ngram"]


def _get_distilbert():
    _ensure_ckpt("distilbert")
    if "distilbert" not in _CACHE:
        from src.baselines.train_distilbert import load_distilbert_checkpoint

        _CACHE["distilbert"] = load_distilbert_checkpoint(str(STORAGE_DIR), device="cpu")
    return _CACHE["distilbert"]


def _get_ocr():
    if "easyocr" not in _CACHE:
        import easyocr

        # Keep EasyOCR on CPU so it never touches CUDA outside @spaces.GPU and stays fast on single SMS images
        _CACHE["easyocr"] = easyocr.Reader(["en"], gpu=False)
    return _CACHE["easyocr"]


def _load_shared_vlm_on_device(require_lora: bool = False):
    """ZeroGPU-safe lazy loader: uses native bf16 on GPU (H200/A10G/T4), no bitsandbytes."""
    _ensure_ckpt("vlm_lora")
    cfg = load_config()
    base_model = str(cfg["vlm"]["base_model"])
    lora_dir = checkpoint_dir("vlm_lora", str(STORAGE_DIR))
    has_lora = (lora_dir / "adapter_config.json").exists()
    if require_lora and not has_lora:
        raise FileNotFoundError(
            f"尚未检测到 LoRA 权重（{HF_CHECKPOINT_REPO} 中的 vlm_lora/ 尚未同步完成）。"
            "您可以先选择「零样本 VLM (Qwen2.5-VL-3B)」立即体验截图识别！"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.bfloat16)

    cached = _CACHE.get("vlm_shared")
    if cached is not None:
        model, processor, cached_has_lora = cached
        if has_lora and not cached_has_lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(lora_dir))
            model.eval()
            cached_has_lora = True
            _CACHE["vlm_shared"] = (model, processor, cached_has_lora)
        model.to(device)
        return model, processor, cached_has_lora

    from transformers import AutoProcessor
    from src.vlm.infer_vlm import _load_vlm_class

    model_cls = _load_vlm_class()
    max_pixels = int(cfg["vlm"]["lora"]["max_pixels"])
    processor = AutoProcessor.from_pretrained(
        base_model,
        min_pixels=64 * 28 * 28,
        max_pixels=min(max_pixels, 200 * 28 * 28),
    )
    processor.tokenizer.padding_side = "left"
    model = model_cls.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
    if has_lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir))
    model.eval()
    model.to(device)
    _CACHE["vlm_shared"] = (model, processor, has_lora)
    return model, processor, has_lora


def _infer_vlm_inner(image: Image.Image, mode: str) -> Tuple[str, str, bool, str]:
    from src.vlm.infer_vlm import infer_single_image

    model, processor, has_lora = _load_shared_vlm_on_device(require_lora=(mode == "lora"))
    if mode == "zeroshot" and has_lora and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return infer_single_image(model, processor, image)
    return infer_single_image(model, processor, image)


def _run_ocr_distilbert_cpu(image: Image.Image) -> Tuple[bool, float, float, str]:
    import numpy as np
    from src.baselines.run_ocr_distilbert import _clean_ocr_lines
    from src.baselines.train_distilbert import predict_logits

    reader = _get_ocr()
    raw_lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=False)
    ocr_text = _clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=True)
    model, tokenizer, meta, _ = _get_distilbert()
    device = torch.device("cpu")
    model.to(device)
    logits = predict_logits(model, tokenizer, [ocr_text], max_len=int(meta["max_len"]), device=device)
    prob = float((logits / float(meta["temperature"])).softmax(dim=1)[0, 1].item())
    thr = float(meta["threshold"])
    return prob >= thr, prob, thr, ocr_text


def check_text_hf(sms_text: str, model_choice: str) -> str:
    if not sms_text or not sms_text.strip():
        return '<div style="font-size:18px;padding:16px;">请先输入或粘贴需要检查的短信内容。</div>'
    try:
        if model_choice == "DistilBERT (专用深度学习)":
            from src.baselines.train_distilbert import predict_logits

            model, tokenizer, meta, _ = _get_distilbert()
            device = torch.device("cpu")
            model.to(device)
            logits = predict_logits(model, tokenizer, [sms_text], max_len=int(meta["max_len"]), device=device)
            prob = float((logits / float(meta["temperature"])).softmax(dim=1)[0, 1].item())
            thr = float(meta["threshold"])
            return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})")

        from src.baselines.train_ngram import predict_probs

        model, meta = _get_ngram()
        prob = float(predict_probs(model, [sms_text], bits=int(meta["bits"]), char_ns=tuple(meta["char_ns"]))[0])
        thr = float(meta["threshold"])
        return _render_result_card(prob >= thr, model_choice, f"诈骗概率={prob:.2%} (阈值={thr:.2%})")
    except Exception as exc:
        return f'<div style="color:#B91C1C;font-size:16px;padding:14px;">模型加载或推理失败：{html.escape(str(exc))}</div>'


@gpu_decorator(duration=45)
def _infer_vlm_gpu(image: Image.Image, mode: str) -> Tuple[str, str, bool, str]:
    return _infer_vlm_inner(image, mode)


@gpu_decorator(duration=60)
def _infer_both_vlms_gpu(image: Image.Image) -> Tuple[Tuple[str, str, bool, str], Tuple[str, str, bool, str]]:
    """Run Zero-shot and LoRA VLM in a single short ZeroGPU slice sharing one base model."""
    zs = _infer_vlm_inner(image, "zeroshot")
    lora = _infer_vlm_inner(image, "lora")
    return zs, lora


def check_screenshot_hf(image: Image.Image | None, model_choice: str) -> Tuple[str, str]:
    if image is None:
        return '<div style="font-size:18px;padding:16px;">请先上传一张短信或聊天截图。</div>', ""
    try:
        # OCR + DistilBERT runs on CPU and consumes ZERO ZeroGPU quota!
        if model_choice == "OCR + DistilBERT (两阶段基线)":
            is_scam, prob, thr, ocr_text = _run_ocr_distilbert_cpu(image)
            card = _render_result_card(
                is_scam,
                model_choice,
                f"诈骗概率={prob:.2%} (阈值={thr:.2%})",
                evidence=ocr_text,
            )
            return card, f"[OCR 提取文本]\n{ocr_text}"

        mode = "lora" if "LoRA" in model_choice else "zeroshot"
        label, evidence, is_valid, raw_reply = _infer_vlm_gpu(image, mode)
        card = _render_result_card(
            label == "scam",
            model_choice,
            f"JSON 格式合规={'是' if is_valid else '兜底解析'}",
            evidence=evidence,
        )
        return card, raw_reply
    except Exception as exc:
        err = f'<div style="color:#B91C1C;font-size:16px;padding:14px;">推理提示：{html.escape(str(exc))}</div>'
        return err, str(exc)


def compare_three_models_hf(image: Image.Image | None) -> str:
    if image is None:
        return '<div style="font-size:18px;padding:16px;">请先上传或点击下方样例截图开始三模型对比。</div>'

    cards = []
    # 1. Run OCR + DistilBERT on CPU outside ZeroGPU (0s GPU quota!)
    try:
        is_scam, prob, thr, ocr_text = _run_ocr_distilbert_cpu(image)
        cards.append(
            _render_result_card(
                is_scam,
                "① OCR + DistilBERT (两阶段基线)",
                f"诈骗概率={prob:.2%} (阈值={thr:.2%})",
                evidence=ocr_text,
            )
        )
    except Exception as exc:
        cards.append(f'<div style="color:#B91C1C;padding:12px;">① OCR+DistilBERT 提示：{html.escape(str(exc))}</div>')

    # 2 & 3. Run both Zero-shot and LoRA VLM in ONE 60s ZeroGPU slice (shared base + disable_adapter)
    try:
        (zs_lbl, zs_ev, zs_ok, _), (lora_lbl, lora_ev, lora_ok, _) = _infer_both_vlms_gpu(image)
        cards.append(
            _render_result_card(
                zs_lbl == "scam",
                "② Zero-shot VLM (Qwen2.5-VL-3B 零样本)",
                f"JSON 合规={'是' if zs_ok else '兜底'}",
                evidence=zs_ev,
            )
        )
        cards.append(
            _render_result_card(
                lora_lbl == "scam",
                "③ LoRA VLM (Qwen2.5-VL-3B 微调最优 Epoch 2)",
                f"JSON 合规={'是' if lora_ok else '兜底'} ｜ Test F1=95.28%",
                evidence=lora_ev,
            )
        )
    except Exception as exc:
        cards.append(f'<div style="color:#B91C1C;padding:12px;">②/③ VLM 对比提示：{html.escape(str(exc))}</div>')

    return '<div style="display:flex;flex-direction:column;gap:14px;">' + "".join(cards) + "</div>"


def build_space_demo() -> gr.Blocks:
    blocks_kwargs: Dict[str, Any] = {"title": "Check With Us — 老年人防诈信息识别助手"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    preset_imgs = _preset_screenshot_examples()
    hw_badge = "ZeroGPU 按需加速 (A10G / H200)" if HAS_ZEROGPU else ("CUDA GPU" if torch.cuda.is_available() else "CPU 运行模式")
    default_vlm = "LoRA 微调 VLM (Qwen2.5-VL-3B)" if CKPT_STATUS.get("vlm_lora") else "零样本 VLM (Qwen2.5-VL-3B)"

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            f"# 🛡️ Check With Us — 老年人短信/聊天防诈识别助手\n"
            f"面向老年人及协助核实的家属，支持**上传短信/聊天截图**、**三模型同图横向对比**与**粘贴短信文本**，"
            f"快速给出高对比度风险警示并高亮标出图中支持判断的关键依据文字。\n\n"
            f"> **运行环境**：`{hw_badge}` ｜ **最优权重状态**："
            f"`LoRA VLM: {'已就绪' if CKPT_STATUS.get('vlm_lora') else '等待同步'}` · "
            f"`DistilBERT: {'已就绪' if CKPT_STATUS.get('distilbert') else '等待同步'}` · "
            f"`n-gram: {'已就绪' if CKPT_STATUS.get('ngram') else '等待同步'}`"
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
                        value=default_vlm,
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

            btn_img.click(fn=check_screenshot_hf, inputs=[img_input, vlm_choice], outputs=[img_result_html, raw_out_box])

        with gr.Tab("⚖️ 三模型同图横向对比（OCR vs 零样本 vs LoRA）"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_img = gr.Image(type="pil", label="上传或选择对比截图")
                    btn_cmp = gr.Button("⚡ 一键对比三大截图方案", variant="primary")
                    if preset_imgs:
                        gr.Examples(examples=preset_imgs, inputs=[cmp_img], label="推荐点击第 3 张体验 OCR 漏报被 LoRA VLM 挽回")
                with gr.Column(scale=1):
                    cmp_html = gr.HTML(label="三模型横向对比结果")

            btn_cmp.click(fn=compare_three_models_hf, inputs=[cmp_img], outputs=[cmp_html])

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
            btn_txt.click(fn=check_text_hf, inputs=[txt_input, txt_choice], outputs=[txt_result_html])

    return demo


demo = build_space_demo()

if __name__ == "__main__":
    launch_kwargs: Dict[str, Any] = {}
    if "css" in inspect.signature(demo.launch).parameters and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)
