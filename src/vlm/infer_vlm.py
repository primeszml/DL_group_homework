"""Zero-shot and LoRA fine-tuned Qwen2.5-VL inference on SMS screenshots.

Key Colab-friendly features:
- Supports both `--mode zeroshot` and `--mode lora` (attaching adapter from `checkpoints/vlm_lora`).
- Supports batched left-padded GPU inference (`--batch-size 8` on L4/G4/A100 for 4-6x speedup).
- Automatic 4-bit quantization on 16GB T4 GPUs (disable with `--no-4bit` on L4/G4/A100).
- Line-by-line JSONL resume: if Colab disconnects partway through 884 screenshots, re-running
  automatically skips already-completed `sample_id` rows!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig

from src.utils.metrics import compute_binary_metrics, format_metrics_summary, save_json
from src.utils.paths import (
    checkpoint_dir,
    images_dir,
    load_config,
    predictions_dir,
    raw_data_dir,
    results_metrics_dir,
)
from src.vlm.prompts import build_chat_messages, parse_vlm_output


def _load_vlm_class():
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText


def load_vlm_model(
    base_model: str,
    lora_path: Path | str | None = None,
    load_in_4bit: bool = True,
    max_pixels: int = 401408,
):
    model_cls = _load_vlm_class()
    has_hw_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    kwargs = {"device_map": "auto"}
    if load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kwargs["torch_dtype"] = compute_dtype if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(
        base_model,
        min_pixels=64 * 28 * 28,
        max_pixels=min(max_pixels, 200 * 28 * 28),
    )
    processor.tokenizer.padding_side = "left"
    model = model_cls.from_pretrained(base_model, **kwargs)

    if lora_path is not None:
        from peft import PeftModel

        print(f"Attaching LoRA adapter from {lora_path} ...")
        model = PeftModel.from_pretrained(model, str(lora_path))

    model.eval()
    return model, processor


@torch.no_grad()
def infer_image_batch(
    model,
    processor,
    images: List[Image.Image],
    max_new_tokens: int = 160,
) -> List[Tuple[str, str, bool, str]]:
    processor.tokenizer.padding_side = "left"
    rgb_images = [im.convert("RGB") for im in images]
    prompt_texts = [
        processor.apply_chat_template(build_chat_messages(rgb), tokenize=False, add_generation_prompt=True)
        for rgb in rgb_images
    ]
    inputs = processor(text=prompt_texts, images=rgb_images, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
    raw_replies = processor.batch_decode(gen_ids, skip_special_tokens=True)

    results: List[Tuple[str, str, bool, str]] = []
    for reply in raw_replies:
        raw_clean = reply.strip()
        label, evidence, is_valid = parse_vlm_output(raw_clean)
        results.append((label, evidence, is_valid, raw_clean))
    return results


@torch.no_grad()
def infer_single_image(
    model,
    processor,
    image: Image.Image,
    max_new_tokens: int = 160,
) -> Tuple[str, str, bool, str]:
    return infer_image_batch(model, processor, [image], max_new_tokens=max_new_tokens)[0]


def run_vlm_inference(
    mode: str = "zeroshot",
    split: str = "test",
    storage_dir: str | None = None,
    lora_path: str | None = None,
    load_in_4bit: bool | None = None,
    batch_size: int = 1,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict:
    cfg = load_config()
    vcfg = cfg["vlm"]
    base_model = str(vcfg["base_model"])
    use_4bit = bool(vcfg["load_in_4bit"]) if load_in_4bit is None else load_in_4bit
    max_new_tokens = int(vcfg["max_new_tokens"])
    max_pixels = int(vcfg["lora"]["max_pixels"])

    resolved_lora: Path | None = None
    if mode == "lora":
        resolved_lora = Path(lora_path) if lora_path else checkpoint_dir("vlm_lora", storage_dir)
        if not resolved_lora.exists():
            raise FileNotFoundError(f"LoRA checkpoint not found: {resolved_lora}")

    df = pd.read_csv(raw_data_dir(storage_dir) / f"{split}.csv")
    if limit is not None:
        df = df.head(limit)

    img_root = images_dir(split, storage_dir)
    pred_root = predictions_dir(storage_dir)
    jsonl_cache = pred_root / f"pred_vlm_{mode}_{split}.jsonl"

    completed: Dict[str, dict] = {}
    if jsonl_cache.exists() and not overwrite:
        with jsonl_cache.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                completed[rec["sample_id"]] = rec
        print(f"Resuming VLM ({mode}, {split}): {len(completed)}/{len(df)} already done.")

    todo_rows = [r for r in df.itertuples(index=False) if str(r.sample_id) not in completed]
    if todo_rows:
        model, processor = load_vlm_model(
            base_model=base_model,
            lora_path=resolved_lora,
            load_in_4bit=use_4bit,
            max_pixels=max_pixels,
        )
        file_mode = "w" if overwrite else "a"
        chunks = [todo_rows[i : i + batch_size] for i in range(0, len(todo_rows), batch_size)]
        with jsonl_cache.open(file_mode, encoding="utf-8") as fout:
            pbar = tqdm(total=len(todo_rows), desc=f"VLM {mode} ({split}, bs={batch_size})")
            for chunk in chunks:
                imgs: List[Image.Image] = []
                for row in chunk:
                    with Image.open(img_root / f"{row.sample_id}.png") as im:
                        imgs.append(im.convert("RGB"))
                outputs = infer_image_batch(model, processor, imgs, max_new_tokens=max_new_tokens)
                for row, (pred_lbl, evidence, is_valid, raw_reply) in zip(chunk, outputs):
                    rec = {
                        "sample_id": str(row.sample_id),
                        "y_true": str(row.label),
                        "scam_type": str(row.scam_type),
                        "y_pred": pred_lbl,
                        "evidence": evidence,
                        "valid_json": is_valid,
                        "raw_response": raw_reply,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed[rec["sample_id"]] = rec
                fout.flush()
                pbar.update(len(chunk))
            pbar.close()

    ordered_records = [completed[str(sid)] for sid in df["sample_id"].tolist()]
    pred_df = pd.DataFrame(ordered_records)
    csv_out = pred_root / f"pred_vlm_{mode}_{split}.csv"
    pred_df.to_csv(csv_out, index=False)

    m = compute_binary_metrics(pred_df["y_true"], pred_df["y_pred"], pred_df["scam_type"])
    valid_rate = float(pred_df["valid_json"].mean()) if len(pred_df) else 0.0
    m["valid_json_rate"] = round(valid_rate, 4)

    display_name = "Zero-shot VLM (Qwen2.5-VL-3B)" if mode == "zeroshot" else "LoRA VLM (Qwen2.5-VL-3B)"
    result = {
        "model": display_name,
        "base_model": base_model,
        "mode": mode,
        "modality": "screenshot",
        "split": split,
        "test" if split == "test" else split: m,
    }

    if limit is None:
        fname = f"vlm_{mode}_eval.json" if split == "test" else f"vlm_{mode}_{split}_eval.json"
        metrics_path = save_json(result, results_metrics_dir() / fname)
        print(f"Saved metrics -> {metrics_path}")
        if split == "test":
            # Save a lightweight curated sample set (6 scam + 6 legit) for the report & PPT.
            ex_scam = pred_df[pred_df["y_true"] == "scam"].head(6)
            ex_legit = pred_df[pred_df["y_true"] == "legit"].head(6)
            ex_df = pd.concat([ex_scam, ex_legit], ignore_index=True)
            ex_list = ex_df[["sample_id", "y_true", "scam_type", "y_pred", "valid_json", "evidence"]].to_dict(
                orient="records"
            )
            save_json({"mode": mode, "examples": ex_list}, results_metrics_dir() / f"vlm_{mode}_examples.json")

    print(format_metrics_summary(f"{display_name} ({split})", m) + f" | ValidJSON={valid_rate:.4f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot or LoRA VLM inference on screenshots.")
    parser.add_argument("--mode", type=str, default="zeroshot", choices=["zeroshot", "lora"])
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--lora-path", type=str, default=None, help="Path to LoRA adapter directory")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization (for L4/G4/A100)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for GPU inference (e.g. 8 on L4/A100)")
    parser.add_argument("--limit", type=int, default=None, help="Infer only first N samples (smoke test)")
    parser.add_argument("--overwrite", action="store_true", help="Ignore resume cache and re-run")
    args = parser.parse_args()

    run_vlm_inference(
        mode=args.mode,
        split=args.split,
        storage_dir=args.storage_dir,
        lora_path=args.lora_path,
        load_in_4bit=False if args.no_4bit else None,
        batch_size=args.batch_size,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
