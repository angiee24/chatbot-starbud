"""Text preprocessing, normalization, slang/alias expansion, and safe typo correction."""

from __future__ import annotations

import difflib
import re
from typing import Iterable

FILLER_PARTICLES = {
    "sih", "ya", "yah", "kak", "bang", "mas", "mba", "mbak", "min",
    "dong", "deh", "nih", "lah", "tuh", "gan", "bro", "sis",
}

SLANG_AND_SYNONYM_MAP = {
    "dmn": "di mana",
    "dimana": "di mana",
    "dmana": "di mana",
    "dimn": "di mana",
    "brp": "berapa",
    "brpa": "berapa",
    "berpa": "berapa",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "kagak": "tidak",
    "tdk": "tidak",
    "sm": "sama",
    "ama": "sama",
    "sampe": "sampai",
    "smpai": "sampai",
    "skrg": "sekarang",
    "skg": "sekarang",
    "utk": "untuk",
    "yg": "yang",
    "dgn": "dengan",
    "kpn": "kapan",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "bgmn": "bagaimana",
    "hrg": "harga",
    "hrga": "harga",
    "almt": "alamat",
    "almat": "alamat",
    "loksi": "lokasi",
    "mkn": "makan",
    "mknan": "makanan",
    "mnm": "minum",
    "mnman": "minuman",
    "pesen": "pesan",
    "psn": "pesan",
    "anter": "antar",
    "deliv": "delivery",
    "gofud": "gofood",
    "grabfud": "grabfood",
    "wi-fi": "wifi",
    "wifie": "wifi",
    "waifi": "wifi",
    "stopkontak": "colokan",
    "cas": "colokan",
    "ngecas": "colokan",
    "charger": "colokan",
    "wc": "toilet",
    "parkiran": "parkir",
    "disc": "diskon",
    "discount": "diskon",
    "srikya": "srikaya",
    "syomay": "siomay",
    "siomai": "siomay",
    "pempk": "pempek",
    "kopii": "kopi",
    "kpoi": "kopi",
    "tehh": "teh",
    "starbudd": "starbud",
    "starbadd": "starbud",
    "samarida": "samarinda",
    "smr": "samarinda",
    "wfc": "kerja laptop",
    "nugas": "kerja tugas laptop",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "ori": "original",
    "½": "1/2",
    "setengah": "1/2",
}

PHRASE_MAP = [
    (r"\bwi[\s\-]?fi\b", "wifi"),
    (r"\bfree\s+wifi\b", "wifi gratis"),
    (r"\bkamar\s+mandi\b", "toilet"),
    (r"\btake[\s\-]?away\b", "takeaway"),
    (r"\bbawa\s+pulang\b", "takeaway"),
    (r"\bpesan\s+antar\b", "pesan antar"),
    (r"\bcolokan\s+listrik\b", "colokan"),
]

# Safe domain lexicon for high-precision fuzzy typo correction (len >= 5 only)
DOMAIN_FUZZY_LEXICON = {
    "starbud", "samarinda", "pelabuhan", "niaga", "utara", "citra",
    "alamat", "lokasi", "operasional", "fasilitas", "colokan",
    "toilet", "parkir", "reservasi", "takeaway", "delivery",
    "pembayaran", "transfer", "diskon", "promo", "katalog",
    "rekomendasi", "ketersediaan", "perbandingan",
    "original", "srikaya", "siomay", "pisang", "singkong", "pempek",
    "telur", "bakso", "goreng", "rebus", "hangat", "dingin",
    "panas", "lemon", "melon", "jeruk", "komplain", "keluhan",
}


def _safe_typo_correct(token: str) -> str:
    if len(token) < 5 or token in DOMAIN_FUZZY_LEXICON or not token.isalpha():
        return token
    matches = difflib.get_close_matches(token, DOMAIN_FUZZY_LEXICON, n=1, cutoff=0.85)
    return matches[0] if matches else token


def normalize_text(
    text: str,
    remove_fillers: bool = True,
    apply_typo_correction: bool = True,
    keep_short_single: bool = True,
) -> str:
    """Normalize Indonesian text while preserving product names, numbers, and short tokens."""
    if text is None:
        return ""
    s = str(text).strip().lower()
    if not s:
        return ""

    s = s.replace("½", " 1/2 ")
    # Keep alphanumeric, spaces, slash (for 1/2), and percent (for 10%)
    s = re.sub(r"[^a-z0-9\s/%]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    for pattern, replacement in PHRASE_MAP:
        s = re.sub(pattern, replacement, s)

    raw_tokens = s.split()
    normalized_tokens: list[str] = []
    for tok in raw_tokens:
        mapped = SLANG_AND_SYNONYM_MAP.get(tok, tok)
        for sub_tok in mapped.split():
            if apply_typo_correction:
                sub_tok = _safe_typo_correct(sub_tok)
            normalized_tokens.append(sub_tok)

    if remove_fillers and (len(normalized_tokens) > 1 or not keep_short_single):
        filtered = [t for t in normalized_tokens if t not in FILLER_PARTICLES]
        if filtered:
            normalized_tokens = filtered

    return " ".join(normalized_tokens)


def normalize_corpus(texts: Iterable[str], **kwargs) -> list[str]:
    return [normalize_text(t, **kwargs) for t in texts]
