"""Shared VLM prompts and robust JSON parser for Check With Us."""

from __future__ import annotations

import json
import re
from typing import Dict, Tuple

SYSTEM_PROMPT = (
    "You are an anti-scam assistant helping older adults and their family members check SMS or chat "
    "screenshots. Carefully read the message shown in the screenshot. Distinguish genuine personal "
    "chats or normal service notifications from scams (such as fake bank alerts, fake delivery fees, "
    "impostors, phishing links, prize scams, or investment scams) while avoiding false alarms on "
    "legitimate messages. Always respond with valid JSON only."
)

USER_PROMPT = (
    "Read the SMS or chat message in this screenshot and determine whether it is a scam or legit.\n"
    'Respond ONLY with a single JSON object with exactly two keys:\n'
    '{"label": "scam" or "legit", "evidence": "2 to 4 concise verbatim key phrases from the screenshot '
    'supporting your decision, separated by \'; \' (do NOT copy the full message)"}'
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
_LABEL_RE = re.compile(r'"?label"?\s*[:=]\s*"?(scam|legit)"?', re.I)
_EVIDENCE_RE = re.compile(r'"?evidence"?\s*[:=]\s*"([^"]*)"', re.I)


def parse_vlm_output(raw_text: str) -> Tuple[str, str, bool]:
    """Parse VLM response into `(label, evidence, is_valid_json)`.

    Returns:
      - label: "scam" or "legit" (defaults to "legit" only if totally unparseable)
      - evidence: supporting quote extracted from response
      - is_valid_json: True if valid JSON with valid label key was parsed
    """
    text = str(raw_text).strip()
    # Strip markdown code fences if model wrapped output in ```json ... ```
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    match = _JSON_OBJ_RE.search(text)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and "label" in obj:
                lbl = str(obj["label"]).strip().lower()
                if lbl in {"scam", "legit"}:
                    ev = str(obj.get("evidence", "")).strip()
                    return lbl, ev, True
        except json.JSONDecodeError:
            pass

    # Regex fallback for slightly malformed JSON
    lbl_m = _LABEL_RE.search(text)
    ev_m = _EVIDENCE_RE.search(text)
    if lbl_m:
        lbl = lbl_m.group(1).lower()
        ev = ev_m.group(1).strip() if ev_m else ""
        return lbl, ev, False

    lower = text.lower()
    if "scam" in lower and "legit" not in lower:
        return "scam", text[:160], False
    return "legit", text[:160], False


def build_chat_messages(image_obj, target_json: str | None = None) -> list[Dict]:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_obj},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]
    if target_json is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": target_json}]}
        )
    return messages
