"""Construct VLM instruction-tuning JSONL datasets with concise verbatim diagnostic phrases.

Each JSONL record links a rendered SMS screenshot (`image_path`) to:
  - `label`: "scam" or "legit"
  - `evidence`: 2 to 4 concise verbatim key phrases extracted directly from the original SMS text
    and joined with `; ` (never copying the whole message verbatim unless the entire SMS is already
    a tiny <=32-char fragment), ensuring the VLM learns pinpoint explainability without hallucination.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.utils.paths import images_dir, processed_data_dir, raw_data_dir

# Ordered diagnostic cue patterns for scam messages: (priority, compiled_regex)
# Priority 1 = highest signal (URLs/domains, amounts, explicit threats/urgency, calls-to-action, impersonation).
SCAM_PHRASE_PATTERNS: List[Tuple[int, re.Pattern[str]]] = [
    (
        1,
        re.compile(
            r"(?:https?://[^\s,;\"']+|www\.[^\s,;\"']+|"
            r"(?<!\w)(?!gov\.uk\b)(?:[a-z0-9-]+\.)+(?:com|net|org|biz|me|ly|vc|click|top|xyz|info|cn|cc|tk|ml|ga|cf|gq|ru|pw|ws|site|online|club|icu|vip)(?:/[^\s,;!?\"']*)?|"
            r"(?<!\w)(?:[a-z0-9-]+\.)+(?:uk|co|us|ca|au|de|fr|eu)/[^\s,;!?\"']+)",
            re.I,
        ),
    ),
    (
        2,
        re.compile(
            r"(?:[$£€¥₹]\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:payouts?|fine|bonus|prize|cash|reward|credit|vouchers?|gift\s*card|off|fee|charge|balance|deducted))?|"
            r"\b\d[\d,]*(?:\.\d+)?\s?[$£€¥₹]|"
            r"\b\d+(?:\.\d+)?\s?(?:USD|GBP|EUR|BTC|ETH|USDT|free\s+(?:minutes|texts?|msg|spins?))\b)",
            re.I,
        ),
    ),
    (
        3,
        re.compile(
            r"\b(?:urgent(?:\s+\w+)?|immediately|final\s+(?:chance|notice|warning|reminder)|"
            r"formal\s+warning|last\s+\d+\s*h(?:ours?)?|within\s+\d+\s*(?:hours?|days?|mins?)|24\s*hours?|"
            r"account\s+(?:has\s+been\s+)?(?:suspended|locked|frozen|blocked|restricted|compromised|limited)|"
            r"(?:suspended|locked|frozen|blocked|deactivated|restricted|terminated|expired|overdue|put\s+on\s+hold)|"
            r"taken\s+automatically|unusually\s+large\s+\w+|unauthori[sz]ed\s+\w+|"
            r"suspicious\s+(?:activity|login|transaction|sign-?in)|"
            r"(?:fine|arrest|warrant|legal\s+action|penalty|return(?:ed)?\s+to\s+sender))\b",
            re.I,
        ),
    ),
    (
        4,
        re.compile(
            r"\b(?:(?:please\s+)?(?:click|tap|visit|access|follow|open|go\s+to)\s+(?:here|now|the\s+link|below)?|"
            r"apply\s+here|track\s+here|arrange\s+redelivery|request\s+a?\s*redelivery|"
            r"update\s+your\s+(?:address|details|info|information|account|payment|billing|card)|"
            r"confirm\s+your\s+(?:activity|identity|account|details|address|delivery|payment)|"
            r"verify\s+your\s+(?:account|identity|details|card|info|number)|"
            r"claim\s+(?:ur|your|now|here|it)(?:\s+\w+)?|redeem\s+(?:your|now)|"
            r"text\s+\w+\s+to\s+\d{4,}|reply\s+(?:yes|stop|y|now|with)\b|"
            r"call\s+(?:us\s+)?\+?\d[\d\s-]{4,}|whatsapp\s+\+?\d[\d\s-]{4,}|"
            r"send\s+(?:your\s+)?(?:code|otp|pin|password|details|money|gift\s*card))\b",
            re.I,
        ),
    ),
    (
        5,
        re.compile(
            r"\b(?:GOV\.UK(?:\s+ALERT)?|GOV:|HM(?:RC|\s+Revenue)|IRS|USPS|US\s+post|DHL|FedEx|UPS|EVRI|DPD|PostNord|Royal\s+Mail|"
            r"ANZ|HSBC|Chase|Barclays|Santander|Lloyds|NatWest|Halifax|Wells\s+Fargo|Bank\s+of\s+America|Citibank|Volksbank|PayPal|Apple\s+Pay|Amazon|Netflix|"
            r"transaction\s+of\s+\S+|deducted\s+from\s+your\s+account|attempted\s+on\s+your\s+account|"
            r"incomplete\s+address|unpaid\s+(?:toll|fee|customs|postage|shipping|bill)|"
            r"delivery\s+(?:fee|attempt|failed)|parcel|package|"
            r"discount(?:ed)?\s+(?:vouchers?|energy\s+bill)|energy\s+bills?\s+support\s+scheme|"
            r"won\s+(?:a\s+)?\w+|winner|lottery|prize|gift\s*card|guaranteed\s+profit|insider\s+secrets|"
            r"investing\s+summit|invest\s+for\s+profit|crypto|bitcoin|free\s+(?:entry|gift|phone|ringtone|voucher|bonus))\b",
            re.I,
        ),
    ),
]

# Benign / conversational cues for legit messages so we extract concise supporting spans rather than copying whole SMS.
LEGIT_PHRASE_PATTERNS: List[Tuple[int, re.Pattern[str]]] = [
    (
        1,
        re.compile(
            r"\b(?:will\s+never\s+(?:call|ask|request)[^.!?]{0,35}|"
            r"do\s+not\s+share\s+(?:this\s+)?(?:code|otp|pin)|"
            r"(?:verification|security|one-?time|login|2fa)\s+code(?:\s+is\s+\d+)?|"
            r"appointment\s+(?:confirmed|reminder|at\s+\S+)|"
            r"order\s+(?:confirmed|delivered|ready|dispatched)|"
            r"payment\s+received|receipt\s+for|thank\s+you\s+for\s+(?:your\s+)?\w+|"
            r"reply\s+stop\s+to\s+unsubscribe)\b",
            re.I,
        ),
    ),
]

CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+|(?:\s+-\s+)")
WORD_RE = re.compile(r"\S+")


def _trim_phrase(text: str, max_words: int = 8, max_chars: int = 56) -> str:
    """Return a clean verbatim prefix of `text` bounded by words and chars."""
    clean = text.strip(" ,;:-")
    if len(clean) <= max_chars:
        words = clean.split()
        if len(words) <= max_words:
            return clean
        return " ".join(words[:max_words]).rstrip(",;:-")
    words = clean.split()
    out: List[str] = []
    total = 0
    for w in words[:max_words]:
        add = len(w) + (1 if out else 0)
        if out and total + add > max_chars:
            break
        out.append(w)
        total += add
    return " ".join(out).rstrip(",;:-") if out else clean[:max_chars].strip()


def _extract_scam_phrases(clean: str, max_phrases: int = 4, max_chars: int = 96) -> str:
    raw_spans: List[Tuple[int, int, int, str]] = []
    for prio, pat in SCAM_PHRASE_PATTERNS:
        for m in pat.finditer(clean):
            s, e = m.span()
            frag = clean[s:e].strip(" ,;:\"'()[]")
            if not frag or len(frag) < 3:
                continue
            # Keep exact verbatim slice aligned to clean
            s_adj = clean.find(frag, s, e)
            if s_adj == -1:
                continue
            e_adj = s_adj + len(frag)
            raw_spans.append((s_adj, e_adj, prio, frag))

    # Deduplicate overlapping spans, keeping higher-priority (lower prio) and longer matches
    raw_spans.sort(key=lambda x: (x[2], -(x[1] - x[0]), x[0]))
    accepted: List[Tuple[int, int, int, str]] = []
    seen_lower: set[str] = set()
    for s, e, prio, frag in raw_spans:
        if any(not (e <= as_ or s >= ae) for as_, ae, _, _ in accepted):
            continue
        low = frag.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)
        accepted.append((s, e, prio, frag))

    # Select top `max_phrases` strictly in priority order within `max_chars`
    # so phishing URLs (prio 1) and money amounts (prio 2) are NEVER dropped!
    selected: List[Tuple[int, int, int, str]] = []
    total_len = 0
    for item in accepted:
        frag = item[3]
        added = len(frag) + (2 if selected else 0)
        if selected and total_len + added > max_chars:
            continue
        selected.append(item)
        total_len += added
        if len(selected) >= max_phrases:
            break

    # Then order the chosen phrases naturally as they appear in the SMS
    selected.sort(key=lambda x: x[0])
    phrases = [item[3] for item in selected]

    if phrases:
        return "; ".join(phrases)

    # Fallback when no explicit regex cue fired: pick highest-information short clause
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(clean) if c.strip()]
    best = max(clauses, key=lambda c: sum(ch.isdigit() for ch in c) * 2 + len(c) * 0.05) if clauses else clean
    return _trim_phrase(best, max_words=9, max_chars=72)


def _extract_legit_phrases(clean: str, max_chars: int = 64) -> str:
    # 1. Check benign notification cues first (e.g., genuine OTP / bank "will never call" / appointment)
    hits: List[Tuple[int, str]] = []
    seen: set[str] = set()
    for _, pat in LEGIT_PHRASE_PATTERNS:
        for m in pat.finditer(clean):
            frag = m.group(0).strip(" ,;:\"'")
            if frag and frag.lower() not in seen:
                seen.add(frag.lower())
                hits.append((m.start(), frag))
    if hits:
        hits.sort(key=lambda x: x[0])
        out: List[str] = []
        tot = 0
        for _, frag in hits[:2]:
            add = len(frag) + (2 if out else 0)
            if out and tot + add > max_chars:
                break
            out.append(frag)
            tot += add
        if out:
            return "; ".join(out)

    # 2. For everyday chats: extract 1 concise clause/fragment rather than copying the full SMS
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(clean) if len(c.strip()) >= 4]
    if not clauses:
        clauses = [clean]
    # Prefer the first substantive clause (>= 3 words)
    chosen = next((c for c in clauses if len(c.split()) >= 3), clauses[0])
    # If the whole SMS is a single short sentence (<= 48 chars), still keep only a concise core phrase
    # when it has >= 7 words so the model doesn't learn blind full-text transcription!
    words = chosen.split()
    if len(words) >= 7:
        return _trim_phrase(chosen, max_words=6, max_chars=48)
    return _trim_phrase(chosen, max_words=6, max_chars=48)


def extract_evidence_span(text: str, label: str, max_chars: int = 110) -> str:
    """Extract 2-4 concise verbatim diagnostic phrases from the SMS without inventing words."""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return ""
    if label == "scam":
        return _extract_scam_phrases(clean, max_phrases=4, max_chars=max_chars)
    return _extract_legit_phrases(clean, max_chars=min(64, max_chars))


def build_split_jsonl(
    split: str,
    storage_dir: str | None = None,
    limit: int | None = None,
) -> Path:
    csv_path = raw_data_dir(storage_dir) / f"{split}.csv"
    img_dir = images_dir(split, storage_dir)
    out_path = processed_data_dir(storage_dir) / f"vlm_{split}.jsonl"

    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    records = 0
    missing_imgs = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in df.itertuples(index=False):
            img_path = img_dir / f"{row.sample_id}.png"
            if not img_path.exists():
                missing_imgs += 1
                continue
            evidence = extract_evidence_span(str(row.text), str(row.label))
            target_json = json.dumps(
                {"label": str(row.label), "evidence": evidence},
                ensure_ascii=False,
            )
            rec = {
                "sample_id": str(row.sample_id),
                "image_path": str(img_path),
                "label": str(row.label),
                "scam_type": str(getattr(row, "scam_type", "none")),
                "text": str(row.text),
                "evidence": evidence,
                "target_json": target_json,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records += 1

    print(f"[{split}] Wrote {records} VLM records -> {out_path} (missing images: {missing_imgs})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VLM instruction JSONL datasets from rendered screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to build")
    parser.add_argument("--limit", type=int, default=None, help="Build only first N rows per split")
    args = parser.parse_args()

    for sp in args.splits:
        build_split_jsonl(sp, storage_dir=args.storage_dir, limit=args.limit)


if __name__ == "__main__":
    main()
