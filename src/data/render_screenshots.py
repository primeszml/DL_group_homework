"""Batch-render SMS text rows into realistic smartphone messaging screenshots.

Design principles:
1. 100% deterministic per `sample_id` so every teammate generates identical screenshots.
2. Sender header, clock time, and UI theme are sampled INDEPENDENTLY of `label` to
   guarantee zero spurious label leakage through visual metadata.
3. Dynamic canvas height + character-level URL wrapping ensures ZERO text truncation.
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.utils.paths import images_dir, load_config, raw_data_dir

THEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "ios_light": {
        "bg": (255, 255, 255),
        "header_bg": (246, 246, 248),
        "header_border": (224, 224, 228),
        "header_text": (28, 28, 30),
        "sub_text": (132, 132, 140),
        "bubble_bg": (233, 233, 235),
        "bubble_text": (20, 20, 22),
        "input_bg": (248, 248, 250),
        "input_border": (212, 212, 218),
        "avatar_bg": (160, 168, 180),
    },
    "ios_dark": {
        "bg": (18, 18, 20),
        "header_bg": (28, 28, 32),
        "header_border": (48, 48, 54),
        "header_text": (244, 244, 248),
        "sub_text": (152, 152, 160),
        "bubble_bg": (44, 44, 48),
        "bubble_text": (242, 242, 246),
        "input_bg": (32, 32, 36),
        "input_border": (62, 62, 68),
        "avatar_bg": (96, 102, 114),
    },
    "android_light": {
        "bg": (250, 251, 254),
        "header_bg": (238, 243, 252),
        "header_border": (215, 224, 240),
        "header_text": (26, 30, 38),
        "sub_text": (108, 118, 134),
        "bubble_bg": (228, 237, 250),
        "bubble_text": (24, 28, 34),
        "input_bg": (242, 245, 250),
        "input_border": (208, 216, 230),
        "avatar_bg": (118, 146, 198),
    },
}

FONT_CANDIDATES_REGULAR = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def _load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _deterministic_rng(sample_id: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _fake_sender(rng: random.Random) -> str:
    """Sample a neutral SMS sender display label independently of ground-truth class."""
    kind = rng.choice(["us_number", "short_code", "uk_number"])
    if kind == "short_code":
        return str(rng.randint(22000, 98999))
    if kind == "uk_number":
        return f"+44 7{rng.randint(100, 999)} {rng.randint(100000, 999999)}"
    return f"+1 ({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    """Word-wrap text to fit max_width, splitting overlong tokens like URLs cleanly."""
    clean_text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not clean_text:
        return ["(empty message)"]

    lines: List[str] = []
    for paragraph in clean_text.split("\n"):
        words = paragraph.split(" ")
        current = ""
        for word in words:
            if not word:
                continue
            candidate = f"{current} {word}".strip() if current else word
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
                continue

            if current:
                lines.append(current)
                current = ""

            # Handle long tokens (e.g., phishing URLs) that exceed max_width on their own.
            if draw.textlength(word, font=font) <= max_width:
                current = word
            else:
                chunk = ""
                for ch in word:
                    if draw.textlength(chunk + ch, font=font) <= max_width:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                current = chunk

        if current:
            lines.append(current)
    return lines or ["(empty message)"]


def render_sms_screenshot(
    text: str,
    sample_id: str,
    width: int = 440,
    min_height: int = 260,
    font_size: int = 18,
    themes: List[str] | None = None,
    seed: int = 42,
) -> Image.Image:
    rng = _deterministic_rng(sample_id, seed)
    theme_names = themes or list(THEMES.keys())
    palette = THEMES[rng.choice(theme_names)]

    font_body = _load_font(FONT_CANDIDATES_REGULAR, font_size)
    font_header = _load_font(FONT_CANDIDATES_BOLD, max(14, font_size - 2))
    font_small = _load_font(FONT_CANDIDATES_REGULAR, max(12, font_size - 5))

    # Measure wrapped lines on a scratch canvas.
    scratch = Image.new("RGB", (width, 100), palette["bg"])
    scratch_draw = ImageDraw.Draw(scratch)

    bubble_margin_left = 18
    bubble_margin_right = 52
    bubble_pad_x = 16
    bubble_pad_y = 14
    max_bubble_w = width - bubble_margin_left - bubble_margin_right
    max_text_w = max_bubble_w - 2 * bubble_pad_x

    lines = _wrap_text(scratch_draw, text, font_body, max_text_w)
    line_height = int(font_size * 1.42)
    text_block_h = len(lines) * line_height

    actual_text_w = max((scratch_draw.textlength(line, font=font_body) for line in lines), default=80.0)
    bubble_w = min(max_bubble_w, max(110, int(actual_text_w) + 2 * bubble_pad_x))
    bubble_h = text_block_h + 2 * bubble_pad_y

    status_h = 28
    header_h = 56
    top_area_h = status_h + header_h
    timestamp_h = 26
    bottom_bar_h = 54
    canvas_h = max(min_height, top_area_h + timestamp_h + bubble_h + 28 + bottom_bar_h)

    img = Image.new("RGB", (width, canvas_h), palette["bg"])
    draw = ImageDraw.Draw(img)

    # Top status + sender header bar
    draw.rectangle([(0, 0), (width, top_area_h)], fill=palette["header_bg"])
    draw.line([(0, top_area_h), (width, top_area_h)], fill=palette["header_border"], width=1)

    clock_str = f"{rng.randint(8, 21)}:{rng.randint(0, 59):02d}"
    draw.text((16, 7), clock_str, fill=palette["header_text"], font=font_small)
    draw.text((width - 62, 7), "5G  92%", fill=palette["sub_text"], font=font_small)

    # Avatar circle + neutral sender number
    avatar_r = 16
    avatar_cx, avatar_cy = 34, status_h + header_h // 2
    draw.ellipse(
        [(avatar_cx - avatar_r, avatar_cy - avatar_r), (avatar_cx + avatar_r, avatar_cy + avatar_r)],
        fill=palette["avatar_bg"],
    )
    sender = _fake_sender(rng)
    draw.text((62, status_h + 11), sender, fill=palette["header_text"], font=font_header)
    draw.text((62, status_h + 32), "Text Message · SMS", fill=palette["sub_text"], font=font_small)

    # Centered timestamp above bubble
    ts_label = f"Today {clock_str}"
    ts_w = draw.textlength(ts_label, font=font_small)
    draw.text(((width - ts_w) / 2, top_area_h + 8), ts_label, fill=palette["sub_text"], font=font_small)

    # Received SMS bubble
    bx0 = bubble_margin_left
    by0 = top_area_h + timestamp_h + 6
    bx1 = bx0 + bubble_w
    by1 = by0 + bubble_h
    draw.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=18, fill=palette["bubble_bg"])

    curr_y = by0 + bubble_pad_y
    for line in lines:
        draw.text((bx0 + bubble_pad_x, curr_y), line, fill=palette["bubble_text"], font=font_body)
        curr_y += line_height

    # Bottom message input bar
    bar_y0 = canvas_h - bottom_bar_h
    draw.line([(0, bar_y0), (width, bar_y0)], fill=palette["header_border"], width=1)
    draw.rounded_rectangle(
        [(16, bar_y0 + 10), (width - 16, canvas_h - 10)],
        radius=16,
        fill=palette["input_bg"],
        outline=palette["input_border"],
        width=1,
    )
    draw.text((30, bar_y0 + 17), "Text Message", fill=palette["sub_text"], font=font_small)

    return img


def render_split(
    split: str,
    storage_dir: str | None = None,
    limit: int | None = None,
    overwrite: bool = False,
) -> Path:
    cfg = load_config()
    sc_cfg = cfg["data"]["screenshot"]
    seed = int(cfg["project"]["seed"])

    csv_path = raw_data_dir(storage_dir) / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run `python -m src.data.download_data` first.")

    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    out_dir = images_dir(split, storage_dir)
    created, skipped = 0, 0
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"Rendering {split}"):
        out_file = out_dir / f"{row.sample_id}.png"
        if out_file.exists() and not overwrite:
            skipped += 1
            continue
        img = render_sms_screenshot(
            text=str(row.text),
            sample_id=str(row.sample_id),
            width=int(sc_cfg["width"]),
            min_height=int(sc_cfg["min_height"]),
            font_size=int(sc_cfg["font_size"]),
            themes=list(sc_cfg["themes"]),
            seed=seed,
        )
        img.save(out_file, format="PNG", optimize=True)
        created += 1

    print(f"[{split}] Rendered {created} images (skipped {skipped}) -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-render SMS CSV rows into smartphone screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to render")
    parser.add_argument("--limit", type=int, default=None, help="Render only first N rows per split (for testing)")
    parser.add_argument("--overwrite", action="store_true", help="Re-render existing screenshots")
    args = parser.parse_args()

    for sp in args.splits:
        render_split(sp, storage_dir=args.storage_dir, limit=args.limit, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
