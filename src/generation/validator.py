"""Post-generation grounding validator to catch hallucinated prices, hours, contacts, or invented menu items."""

from __future__ import annotations

import re
from typing import Any

FORBIDDEN_INVENTED_ITEMS = {
    "gudeg", "roti gudeg", "cokelat hitam", "jus jeruk", "nasi goreng", "mie goreng",
    "ayam goreng", "martabak", "croissant", "donut", "boba", "matcha", "latte",
    "espresso", "cappuccino", "americano", "air mineral", "teh botol", "kopi luwak",
    "soto", "bakmi", "bubur ayam", "seblak", "cilok", "cireng", "kentang goreng",
    "thai tea", "taro", "red velvet", "milkshake", "brownies", "burger", "sosis",
    "nugget", "bakwan", "tempe", "teh hijau", "green tea", "kopi tubruk", "v60",
}


def _extract_prices(text: str) -> set[str]:
    matches = re.findall(r"rp\s*([\d\.,]+)", text.lower())
    return {re.sub(r"[^\d]", "", m) for m in matches if re.sub(r"[^\d]", "", m)}


def _extract_percentages(text: str) -> set[str]:
    return set(re.findall(r"(\d+)\s*%", text.lower()))


def _extract_times(text: str) -> set[str]:
    matches = re.findall(r"\b(\d{2}[\.:]\d{2})\b", text)
    return {m.replace(":", ".") for m in matches}


def validate_grounded_response(
    generated_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate that generated response contains no ungrounded prices, times, contacts, or invented menu items."""
    if not generated_text or len(generated_text.strip()) < 5:
        return {"valid": False, "reason": "empty_generation"}

    low = generated_text.lower()
    leak_markers = ["konteks resmi:", "aturan wajib", "pertanyaan pelanggan:", "system:"]
    if any(m in low for m in leak_markers):
        return {"valid": False, "reason": "prompt_leakage"}

    context_text = " ".join(
        f"{c.get('text', '')} {c.get('answer', '')}" for c in retrieved_chunks
    )
    ctx_low = context_text.lower()

    gen_prices = _extract_prices(generated_text)
    ctx_prices = _extract_prices(context_text)
    ungrounded_prices = gen_prices - ctx_prices
    if ungrounded_prices:
        return {"valid": False, "reason": f"ungrounded_price:{sorted(ungrounded_prices)}"}

    gen_pct = _extract_percentages(generated_text)
    ctx_pct = _extract_percentages(context_text)
    if gen_pct - ctx_pct:
        return {"valid": False, "reason": f"ungrounded_percentage:{sorted(gen_pct - ctx_pct)}"}

    gen_times = _extract_times(generated_text)
    ctx_times = _extract_times(context_text)
    if gen_times - ctx_times:
        return {"valid": False, "reason": f"ungrounded_time:{sorted(gen_times - ctx_times)}"}

    for item in FORBIDDEN_INVENTED_ITEMS:
        if re.search(rf"\b{re.escape(item)}\b", low) and item not in ctx_low:
            return {"valid": False, "reason": f"invented_menu_item:{item}"}

    if re.search(r"(?:\+?62|08\d{2,}|@gmail\.com|https?://|www\.)", low) and not re.search(
        r"(?:\+?62|08\d{2,}|@gmail\.com|https?://|www\.)", ctx_low
    ):
        return {"valid": False, "reason": "invented_contact_or_url"}

    forbidden_claims = ["gofood tersedia", "grabfood tersedia", "24 jam"]
    if any(f in low for f in forbidden_claims) and not any(f in ctx_low for f in forbidden_claims):
        return {"valid": False, "reason": "forbidden_unverified_claim"}

    return {"valid": True, "reason": "grounded_ok"}
