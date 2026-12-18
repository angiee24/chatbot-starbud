"""Strict Starbud-allowlist Out-of-Domain (OOD) protection."""

from __future__ import annotations

import re
from typing import Any

from src.preprocessing.text_normalizer import normalize_text

POLITE_OOD_MESSAGE = (
    "Mohon maaf, saya adalah asisten virtual Kedai Kopi Starbud Samarinda. "
    "Saya hanya dapat membantu menjawab pertanyaan seputar profil kedai, daftar menu, "
    "harga, lokasi, jam operasional, fasilitas (Wi-Fi, colokan, toilet, parkir), "
    "pemesanan, pembayaran, promo, serta masukan/keluhan pelanggan Starbud."
)

EXPLICIT_OOD_KEYWORDS = {
    "prabowo", "jokowi", "presiden", "menteri", "pemilu", "politik", "partai", "dpr",
    "python", "javascript", "java", "coding", "program", "html", "css", "sql", "algoritma",
    "integral", "turunan", "matematika", "persamaan", "fisika", "kimia", "biologi",
    "bitcoin", "crypto", "saham", "bbca", "kaya", "forex", "kurs", "dolar", "ihsg", "emas",
    "cuaca", "gempa", "berita", "sepak", "bola", "piala", "dunia",
    "rendang", "ibu", "kota", "sejarah", "planet", "galaksi",
    "obat", "sakit", "dokter", "medis", "apotek", "demam", "pusing", "perut", "penyakit", "diagnosa",
    "kucing", "kucin", "anjing", "hewan", "peliharaan", "baju", "sepatu", "kolam", "renang", "hotel",
    "judol", "slot", "togel", "avanza", "handphone", "skincare",
    "starbucks", "janji", "jiwa", "kenangan", "fore", "mixue", "mcd", "kfc",
}

# Root prefixes caught even with Indonesian suffixes (-nya, -mu, -ku)
EXPLICIT_OOD_ROOTS = (
    "prabowo", "jokowi", "presiden", "menteri", "politik", "saham", "bitcoin", "crypto",
    "obat", "sakit", "dokter", "medis", "kucing", "kucin", "anjing", "hewan",
    "python", "javascript", "coding", "matematika", "cuaca", "gempa", "berita", "emas",
)

EXPLICIT_OOD_PATTERNS = [
    r"\b\d+\s*[\+\-\*\/\^]\s*\d+\b",
    r"\b(?:buatkan|tuliskan|jelaskan)\s+(?:kode|script|program|puisi|cerpen|esai|makalah)\b",
    r"\b(?:siapa|kapan|kenapa|mengapa)\s+(?:presiden|gubernur|menteri|penemu|artis)\b",
    r"\b(?:harga|lokasi|alamat)\s+(?:emas|bitcoin|saham|monas|istana|bali|jakarta|mobil|motor)\b",
    r"\b(?:sakit|obat)\s+(?:perut|kepala|gigi|demam|batuk|flu)\b",
]

STRICT_TOPIC_VOCAB = {
    "profil", "owner", "pemilik", "pendiri", "budy", "rustan", "sejarah", "konsep",
    "berdiri", "berdirinya", "didirikan",
    "instagram", "rating", "ulasan", "review", "bintang", "kayu", "bakar", "sangrai",
    "panggang", "seduh", "diseduh", "racik", "peracik", "racikan",
    "menu", "minum", "minuman", "makan", "makanan", "camilan", "cemilan", "sarapan", "brunch",
    "lapar", "laper", "haus", "aus", "ngantuk", "nongkrong",
    "kopi", "hitam", "original", "ori", "susu", "telur", "teh", "lemon", "ci", "wa", "cing",
    "jeruk", "milo", "melon", "you", "roti", "srikaya", "siomay", "rebus", "goreng",
    "pisang", "keju", "tahu", "bakso", "pempek", "singkong", "sambal", "cuko",
    "panas", "hangat", "dingin", "es", "kecil", "besar", "varian", "manis", "pahit", "gula", "cabai",
    "harga", "harganya", "kisaran", "budget", "murah", "mahal", "terjangkau", "best", "seller", "favorit", "rekomendasi",
    "lokasi", "alamat", "niaga", "utara", "citra", "pelabuhan", "samarinda", "kalimantan", "timur", "maps",
    "buka", "tutup", "jam", "operasional", "wita", "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu",
    "ramai", "sepi", "santai",
    "fasilitas", "wifi", "internet", "gratis", "free", "colokan", "stopkontak", "toilet", "wc", "parkir", "parkiran",
    "laptop", "kerja", "tugas", "suasana", "nyaman", "tenang",
    "pesan", "memesan", "order", "antar", "delivery", "takeaway", "dibungkus", "dine", "reservasi", "booking",
    "bayar", "pembayaran", "qris", "debit", "transfer", "tunai", "cash", "promo", "diskon",
    "catatan", "stok", "habis", "tersedia", "gofood", "grabfood", "air", "mineral",
    "keluhan", "komplain", "kecewa", "lambat", "lama", "tumpah", "gosong", "bocor", "kotor", "error", "salah",
    "halo", "hai", "hi", "hey", "hello", "p", "pagi", "siang", "sore", "malam", "terima", "kasih", "bantuan", "bot", "chatbot",
}

ALLOWED_GENERAL_WORDS = {
    "starbud", "warkop", "kedai", "kafe", "warung", "umkm", "toko", "tempat",
    "apa", "apakah", "siapa", "dimana", "di", "mana", "kapan", "bagaimana", "kenapa", "mengapa",
    "ada", "punya", "memiliki", "jual", "sediakan", "menyediakan", "bisa", "boleh", "mau", "ingin",
    "tidak", "bukan", "belum", "sudah", "masih", "lagi", "yang", "dan", "atau", "dengan", "untuk",
    "dari", "ke", "pada", "ini", "itu", "saya", "aku", "kamu", "anda", "nya", "aja", "saja",
    "kalau", "jika", "berapa", "banyak", "semua", "setiap", "hari", "sekarang", "tolong",
    "info", "informasi", "tentang", "seputar", "jelaskan", "sebutkan", "ceritakan", "tahu", "tau",
    "cari", "lihat", "cek", "minta", "saran", "cocok", "enak", "terbaik", "andalan", "populer",
    "terbaru", "lengkap", "resmi", "asli", "khas", "tradisional", "beda", "perbedaan", "dibanding",
    "lebih", "sama", "mirip", "ya", "g", "kah", "dong", "sih", "nih", "kak", "bang", "min", "1/2", "10%",
    "daftar", "pilihan", "kategori", "macam", "jenis", "sampaikan", "layanan",
}

GREETING_SHORT_SET = {"p", "halo", "hai", "hi", "hey", "hello", "pagi", "siang", "sore", "malam"}


def check_out_of_domain(
    raw_query: str,
    normalized_query: str | None = None,
    top_retrieval_score: float | None = None,
    top_dense_score: float | None = None,
    intent_conf: float | None = None,
) -> dict[str, Any]:
    """Strict allowlist OOD guard: reject anything outside Starbud's official business scope."""
    q_low = str(raw_query).strip().lower()
    norm = normalized_query if normalized_query is not None else normalize_text(raw_query)
    tokens = set(norm.split())

    if not norm:
        return {"is_ood": True, "reason": "empty_after_normalization"}

    if norm in GREETING_SHORT_SET:
        return {"is_ood": False, "reason": "greeting_in_scope"}

    # 1. Explicit OOD keywords, root prefixes, and patterns (never bypassed by 'starbud')
    ood_hits = tokens.intersection(EXPLICIT_OOD_KEYWORDS)
    if ood_hits:
        return {"is_ood": True, "reason": f"explicit_ood_keyword:{sorted(ood_hits)}"}

    if any(t.startswith(EXPLICIT_OOD_ROOTS) for t in tokens):
        return {"is_ood": True, "reason": "explicit_ood_root"}

    for pat in EXPLICIT_OOD_PATTERNS:
        if "1/2" in q_low and "telur" in q_low:
            continue
        if re.search(pat, q_low):
            return {"is_ood": True, "reason": "explicit_ood_pattern"}

    # Contextual 'motor'/'mobil' allowed only with parking context
    ctx_topic = set(STRICT_TOPIC_VOCAB)
    if "parkir" in tokens or "parkiran" in tokens:
        ctx_topic.update({"motor", "mobil"})

    topic_hits = tokens.intersection(ctx_topic)
    unknown_tokens = tokens - ctx_topic - ALLOWED_GENERAL_WORDS

    weak_only = topic_hits.issubset({"rekomendasi", "harga", "harganya", "murah", "mahal", "terjangkau", "budget"})
    if not topic_hits or weak_only:
        if unknown_tokens:
            return {"is_ood": True, "reason": f"unknown_out_of_scope_terms:{sorted(unknown_tokens)}"}
        if "starbud" not in tokens and "warkop" not in tokens:
            return {"is_ood": True, "reason": "no_starbud_topic"}

    # Reject if unknown nouns outnumber or equal Starbud topic tokens (unless high semantic match)
    if unknown_tokens and len(unknown_tokens) >= len(topic_hits):
        if top_retrieval_score is None or top_retrieval_score < 0.72:
            return {"is_ood": True, "reason": f"unknown_dominant:{sorted(unknown_tokens)}"}

    if top_retrieval_score is not None and top_retrieval_score < 0.56:
        return {"is_ood": True, "reason": f"low_retrieval_score:{top_retrieval_score}"}

    return {"is_ood": False, "reason": "in_domain"}
