"""Hugging Face Spaces (ZeroGPU / GPU / CPU) entry point for Check With Us.

Features:
  1. Modern, elder-friendly high-contrast UI shared with `web/app.py`.
  2. ZeroGPU (`@spaces.GPU`) native compatibility: keeps CUDA untouched at import time,
     loads `Qwen2.5-VL-3B-Instruct` (+ LoRA adapter) cleanly on GPU inside the decorated
     inference path, and shares a single base model via `with model.disable_adapter():`.
  3. Dual-source automatic checkpoint bootstrap:
     - Priority 1: Hugging Face Model Hub (`HF_CHECKPOINT_REPO`, default `brightml/checkwithus-checkpoints`)
     - Priority 2: GitHub Release `v1.0-artifacts`
"""

from __future__ import annotations

import inspect
import os
import sys
import threading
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

    need_any = force or not (
        _has_file(ckpt_root / "vlm_lora", "adapter_config.json")
        and _has_file(ckpt_root / "distilbert", "config.json")
        and (
            _has_file(ckpt_root / "ngram", "ngram_model.pt")
            or _has_file(REPO_ROOT / "checkpoints" / "ngram", "ngram_model.pt")
        )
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
from web.app import (  # noqa: E402
    CUSTOM_CSS,
    PRESET_TEXTS,
    PRESET_TEXT_LABELS,
    _format_distilbert_raw,
    _inspect_ngram_prediction,
    _make_examples,
    _match_preset_image,
    _match_preset_text,
    _preset_screenshot_examples,
    _preview_image_gt,
    _preview_text_gt,
    _render_empty_state,
    _render_example_legend_html,
    _render_footer_html,
    _render_gt_banner,
    _render_hero_html,
    _render_notice_card,
    _render_result_card,
    build_theme,
)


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


threading.Thread(target=_precache_vlm_in_background, daemon=True).start()

EXAMPLES_DIR = REPO_ROOT / "web" / "examples"
_CACHE: Dict[str, Any] = {}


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

        _CACHE["easyocr"] = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _CACHE["easyocr"]


def _load_shared_vlm_on_device(require_lora: bool = False):
    """ZeroGPU-safe lazy loader: uses native bf16 on GPU, no bitsandbytes."""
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
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.bfloat16)
    )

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


def _run_ocr_text_hf(image: Image.Image) -> str:
    import numpy as np
    from src.baselines.run_ocr_distilbert import _clean_ocr_lines

    reader = _get_ocr()
    raw_lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=False)
    return _clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=True)


def _run_distilbert_hf(text: str, device: str = "cpu", ocr_prefix: bool = False) -> Tuple[bool, float, float, str]:
    from src.baselines.train_distilbert import predict_logits

    model, tokenizer, meta, _ = _get_distilbert()
    model.to(device)
    logits = predict_logits(model, tokenizer, [text], max_len=int(meta["max_len"]), device=device)
    temp = float(meta["temperature"])
    prob = float((logits / temp).softmax(dim=1)[0, 1].item())
    thr = float(meta["threshold"])
    logits_pair = [float(logits[0, 0].item()), float(logits[0, 1].item())]
    raw_out = _format_distilbert_raw(logits_pair, temp, prob, thr, ocr_text=(text if ocr_prefix else None))
    return prob >= thr, prob, thr, raw_out


def check_text_hf(sms_text: str, model_choice: str) -> str:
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
            ng_model, ng_meta = _get_ngram()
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
            cards.append(_render_notice_card(f"n-gram 加载或推理失败：{exc}", is_error=True))

    if run_distil:
        try:
            is_scam, prob, thr, raw_out = _run_distilbert_hf(sms_text, device="cpu", ocr_prefix=False)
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


@gpu_decorator(duration=45)
def check_screenshot_hf(image: Image.Image | None, model_choice: str) -> Tuple[str, str]:
    if image is None:
        return _render_notice_card("请先上传一张短信或聊天截图，或点击下方样例图快速体验。"), ""
    gt = _match_preset_image(image)
    gt_flag = bool(gt["is_scam"]) if gt else None
    banner = _render_gt_banner(gt)
    try:
        if "n-gram" in model_choice:
            ocr_text = _run_ocr_text_hf(image)
            ng_model, ng_meta = _get_ngram()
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
            ocr_text = _run_ocr_text_hf(image)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            is_scam, prob, thr, raw_out = _run_distilbert_hf(ocr_text, device=dev, ocr_prefix=False)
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
        label, evidence, _is_valid, raw_reply = _infer_vlm_inner(image, mode)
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
        return _render_notice_card(f"推理提示：{exc}", is_error=True), str(exc)


@gpu_decorator(duration=75)
def compare_four_models_hf(image: Image.Image | None) -> str:
    if image is None:
        return _render_notice_card("请先上传或点击下方样例截图开始四模型对比。")

    gt = _match_preset_image(image)
    gt_flag = bool(gt["is_scam"]) if gt else None
    banner = _render_gt_banner(gt)

    cards: List[str] = []
    ocr_text: str | None = None
    ocr_err: str | None = None
    try:
        ocr_text = _run_ocr_text_hf(image)
    except Exception as exc:
        ocr_err = str(exc)

    if ocr_text is not None:
        try:
            ng_model, ng_meta = _get_ngram()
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
            cards.append(_render_notice_card(f"① OCR + n-gram 提示：{exc}", is_error=True))

        try:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            db_scam, db_prob, db_thr, db_raw = _run_distilbert_hf(ocr_text, device=dev, ocr_prefix=False)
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
            cards.append(_render_notice_card(f"② OCR + DistilBERT 提示：{exc}", is_error=True))
    else:
        cards.append(_render_notice_card(f"①/② EasyOCR 文本提取提示：{ocr_err}", is_error=True))

    try:
        zs_lbl, zs_ev, _zs_ok, zs_raw = _infer_vlm_inner(image, "zeroshot")
        cards.append(
            _render_result_card(
                zs_lbl == "scam",
                "③ Zero-shot VLM（Qwen2.5-VL-3B 零样本）",
                "全量测试集正常误报率 25.63%（偏敏感）",
                evidence=zs_ev,
                mode_badge="零样本对照",
                gt_is_scam=gt_flag,
                raw_output=zs_raw,
            )
        )
    except Exception as exc:
        cards.append(_render_notice_card(f"③ Zero-shot VLM 提示：{exc}", is_error=True))

    try:
        lora_lbl, lora_ev, _lora_ok, lora_raw = _infer_vlm_inner(image, "lora")
        cards.append(
            _render_result_card(
                lora_lbl == "scam",
                "④ 端到端 LoRA VLM v2（推荐模型）",
                "测试集 F1 = 94.09% · 误报率 1.89% · 挽救 94.74% OCR 漏报",
                evidence=lora_ev,
                mode_badge="端到端微调最优",
                gt_is_scam=gt_flag,
                raw_output=lora_raw,
            )
        )
    except Exception as exc:
        cards.append(_render_notice_card(f"④ LoRA VLM 提示：{exc}", is_error=True))

    grid_style = (
        "display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;align-items:start;"
        if len(cards) > 1
        else "display:flex;flex-direction:column;gap:14px;"
    )
    return banner + f'<div style="{grid_style}">' + "".join(cards) + "</div>"


def build_space_demo() -> gr.Blocks:
    init_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "Check With Us · 安心反诈助手"}
    if "css" in init_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    theme = build_theme()
    if theme is not None and "theme" in init_params:
        blocks_kwargs["theme"] = theme

    preset_imgs = _preset_screenshot_examples()
    hw_label = "ZeroGPU 云端加速" if HAS_ZEROGPU else ("GPU 加速" if torch.cuda.is_available() else "CPU 运行")
    status_pills = [
        (hw_label, True),
        ("n-gram 已就绪" if CKPT_STATUS.get("ngram") else "n-gram 同步中", bool(CKPT_STATUS.get("ngram"))),
        ("DistilBERT 已就绪" if CKPT_STATUS.get("distilbert") else "DistilBERT 同步中", bool(CKPT_STATUS.get("distilbert"))),
        ("LoRA VLM 已就绪" if CKPT_STATUS.get("vlm_lora") else "LoRA 同步中", bool(CKPT_STATUS.get("vlm_lora"))),
    ]
    default_vlm = "LoRA 微调 VLM (Qwen2.5-VL-3B)" if CKPT_STATUS.get("vlm_lora") else "零样本 VLM (Qwen2.5-VL-3B)"

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(_render_hero_html(status_pills=status_pills))

        with gr.Tab("截图防诈检测（图片）"):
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
                        value=default_vlm,
                        label="选择识别模型",
                        elem_classes=["cwu-radio"],
                    )
                    btn_img = gr.Button("开始识别截图", variant="primary", elem_classes=["cwu-primary-btn"])
                    if preset_imgs:
                        _make_examples(
                            examples=preset_imgs,
                            inputs=[img_input],
                            label=f"点击下方 {len(preset_imgs)} 张代表性测试截图一键体验（6 类诈骗 + 3 类正常）",
                        )
                        gr.HTML(_render_example_legend_html("screenshot"))

                with gr.Column(scale=7):
                    img_result_html = gr.HTML(value=_render_empty_state("screenshot"))
                    with gr.Accordion("复制纯文本原始输出（方便复制核验）", open=False, elem_classes=["cwu-accordion"]):
                        raw_out_box = gr.Textbox(show_label=False, lines=5, interactive=False)

            img_input.change(fn=_preview_image_gt, inputs=[img_input], outputs=[img_gt_preview])
            btn_img.click(fn=check_screenshot_hf, inputs=[img_input, vlm_choice], outputs=[img_result_html, raw_out_box])

        with gr.Tab("四模型同图对比（图片）"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, elem_classes=["cwu-panel"]):
                    cmp_img = gr.Image(type="pil", label="上传或选择对比截图", height=320)
                    cmp_gt_preview = gr.HTML(value="")
                    btn_cmp = gr.Button("一键对比四大截图模型", variant="primary", elem_classes=["cwu-primary-btn"])
                    if preset_imgs:
                        _make_examples(
                            examples=preset_imgs,
                            inputs=[cmp_img],
                            label="推荐点击 ②/④（OCR 漏报被 LoRA 挽回）或 ⑦（银行防诈提醒检验低误报）",
                        )
                        gr.HTML(_render_example_legend_html("screenshot"))
                with gr.Column(scale=8):
                    cmp_html = gr.HTML(value=_render_empty_state("compare"))

            cmp_img.change(fn=_preview_image_gt, inputs=[cmp_img], outputs=[cmp_gt_preview])
            btn_cmp.click(fn=compare_four_models_hf, inputs=[cmp_img], outputs=[cmp_html])

        with gr.Tab("短信文字判断（纯文本）"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, elem_classes=["cwu-panel"]):
                    txt_input = gr.Textbox(
                        label="粘贴收到的短信文字内容",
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
                        label="选择文本判断模型",
                        elem_classes=["cwu-radio"],
                    )
                    btn_txt = gr.Button("开始判断短信文字", variant="primary", elem_classes=["cwu-primary-btn"])
                    _make_examples(
                        examples=PRESET_TEXTS,
                        inputs=[txt_input],
                        label=f"点击一键体验 {len(PRESET_TEXTS)} 条代表性短信（6 类诈骗 + 3 类正常，已标标答）",
                        example_labels=PRESET_TEXT_LABELS,
                    )
                    gr.HTML(_render_example_legend_html("text"))
                with gr.Column(scale=8):
                    txt_result_html = gr.HTML(value=_render_empty_state("text"))

            txt_input.change(fn=_preview_text_gt, inputs=[txt_input], outputs=[txt_gt_preview])
            btn_txt.click(fn=check_text_hf, inputs=[txt_input, txt_choice], outputs=[txt_result_html])

        gr.HTML(_render_footer_html())

    return demo


demo = build_space_demo()

if __name__ == "__main__":
    launch_params = inspect.signature(demo.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_kwargs: Dict[str, Any] = {}
    if "css" in launch_params and "css" not in blocks_params:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)
