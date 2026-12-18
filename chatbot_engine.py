import os
import re
import json
import time
import pickle
import difflib
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

os.environ.setdefault("HF_HOME", os.path.abspath("models/hf_cache"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.abspath("models/hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OFFICIAL_ADDRESS = (
    "Jl. Niaga Utara, Pelabuhan, Kec. Samarinda Kota, "
    "Kota Samarinda, Kalimantan Timur 75242 (kawasan Citra Niaga)"
)

POLITE_OOD_MESSAGE = (
    "Mohon maaf, saya adalah asisten virtual Kedai Kopi Starbud Samarinda. "
    "Saya hanya dapat membantu menjawab pertanyaan seputar profil kedai, daftar menu, "
    "harga, lokasi, jam operasional, fasilitas (Wi-Fi, colokan, toilet, parkir), "
    "pemesanan, pembayaran, promo, serta masukan/keluhan pelanggan Starbud."
)

FILLER_PARTICLES = {"sih", "ya", "yah", "kak", "bang", "mas", "mba", "mbak", "min", "dong", "deh", "nih", "lah", "tuh", "gan", "bro", "sis"}

SLANG_MAP = {
    "dmn": "di mana", "dimana": "di mana", "brp": "berapa", "gak": "tidak", "ga": "tidak",
    "nggak": "tidak", "sm": "sama", "sampe": "sampai", "skrg": "sekarang", "utk": "untuk",
    "yg": "yang", "dgn": "dengan", "gmn": "bagaimana", "gimana": "bagaimana", "hrg": "harga",
    "almt": "alamat", "almat": "alamat", "pesen": "pesan", "wi-fi": "wifi", "stopkontak": "colokan",
    "cas": "colokan", "charger": "colokan", "wc": "toilet", "parkiran": "parkir",
    "disc": "diskon", "srikya": "srikaya", "siomai": "siomay", "pempk": "pempek",
    "starbudd": "starbud", "wfc": "kerja laptop", "nugas": "kerja tugas laptop",
    "mksh": "terima kasih", "makasih": "terima kasih", "ori": "original", "½": "1/2",
}

STRICT_TOPIC_VOCAB = {
    "profil", "owner", "pemilik", "pendiri", "budy", "rustan", "sejarah", "konsep", "berdiri", "berdirinya", "didirikan",
    "instagram", "rating", "ulasan", "review", "bintang", "kayu", "bakar", "sangrai", "panggang", "seduh", "racik",
    "menu", "minum", "minuman", "makan", "makanan", "camilan", "cemilan", "sarapan", "lapar", "laper", "haus", "aus", "nongkrong",
    "kopi", "hitam", "original", "ori", "susu", "telur", "teh", "lemon", "ci", "wa", "cing", "jeruk", "milo", "melon", "you",
    "roti", "srikaya", "siomay", "rebus", "goreng", "pisang", "keju", "tahu", "bakso", "pempek", "singkong", "sambal",
    "panas", "hangat", "dingin", "es", "kecil", "besar", "varian", "manis", "pahit", "gula", "cabai",
    "harga", "harganya", "kisaran", "budget", "murah", "mahal", "terjangkau", "best", "seller", "favorit", "rekomendasi",
    "lokasi", "alamat", "niaga", "utara", "citra", "pelabuhan", "samarinda", "maps", "buka", "tutup", "jam", "wita",
    "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu", "ramai", "sepi", "santai",
    "fasilitas", "wifi", "internet", "colokan", "stopkontak", "toilet", "wc", "parkir", "parkiran", "laptop", "kerja",
    "pesan", "order", "antar", "delivery", "takeaway", "dibungkus", "reservasi", "bayar", "pembayaran", "qris", "debit", "transfer", "tunai",
    "promo", "diskon", "catatan", "stok", "habis", "tersedia", "gofood", "grabfood", "air", "mineral", "keluhan", "komplain", "kecewa", "lambat", "tumpah", "gosong", "kotor",
    "halo", "hai", "hi", "hey", "hello", "p", "pagi", "siang", "sore", "malam", "terima", "kasih", "bantuan", "bot",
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

EXPLICIT_OOD = {
    "prabowo", "jokowi", "presiden", "menteri", "pemilu", "politik", "python", "javascript", "coding",
    "integral", "matematika", "bitcoin", "crypto", "saham", "bbca", "kaya", "cuaca", "gempa", "berita", "rendang", "emas",
    "obat", "sakit", "dokter", "medis", "perut", "pusing", "apotek", "demam", "penyakit",
    "kucing", "kucin", "anjing", "hewan", "peliharaan", "baju", "sepatu", "kolam", "renang", "hotel", "avanza", "skincare",
}

EXPLICIT_OOD_ROOTS = (
    "prabowo", "jokowi", "presiden", "menteri", "politik", "saham", "bitcoin", "crypto",
    "obat", "sakit", "dokter", "medis", "kucing", "kucin", "anjing", "hewan",
    "python", "javascript", "coding", "matematika", "cuaca", "gempa", "berita", "emas",
)

FORBIDDEN_INVENTED_ITEMS = {
    "gudeg", "roti gudeg", "cokelat hitam", "jus jeruk", "nasi goreng", "mie goreng",
    "ayam goreng", "martabak", "croissant", "donut", "boba", "matcha", "latte",
    "espresso", "cappuccino", "americano", "air mineral", "teh botol", "kopi luwak",
    "soto", "bakmi", "bubur ayam", "seblak", "cilok", "cireng", "kentang goreng",
    "thai tea", "taro", "red velvet", "milkshake", "brownies", "burger", "sosis",
    "nugget", "bakwan", "tempe", "teh hijau", "green tea", "kopi tubruk", "v60",
}

FAQ_STARTER_TEMPLATES = [
    {"id": "tpl_menu", "label": "Menu & Harga", "query": "menu", "kategori": "Daftar dan Kategori Menu"},
    {"id": "tpl_best", "label": "Menu Best Seller", "query": "Apa menu best seller di Starbud?", "kategori": "Rekomendasi Menu"},
    {"id": "tpl_lokasi", "label": "Alamat & Jam Buka", "query": "lokasi", "kategori": "Lokasi dan Jam Operasional"},
    {"id": "tpl_fasilitas", "label": "Wi-Fi & Fasilitas", "query": "fasilitas", "kategori": "Fasilitas dan Kenyamanan"},
    {"id": "tpl_bayar", "label": "Pembayaran QRIS / Debit", "query": "qris", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_delivery", "label": "Pesan Antar & Takeaway", "query": "pesan antar", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_promo", "label": "Promo Diskon 10%", "query": "promo", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_keluhan", "label": "Sampaikan Keluhan", "query": "Saya ingin menyampaikan keluhan layanan", "kategori": "Keluhan dan Masukan"},
]

FOLLOW_UP_BY_INTENT = {
    "produk_menu": ["Apa menu best seller di Starbud?", "Berapa harga Kopi Susu Es?", "Ada menu makanan apa saja?"],
    "informasi_bisnis": ["Jam berapa Starbud buka dan tutup?", "Apakah tersedia Free Wi-Fi dan colokan?", "Kapan waktu paling santai di Starbud?"],
    "pemesanan_layanan": ["Pembayaran apa saja yang tersedia?", "Apakah ada promo diskon 10%?", "Bisa pesan tanpa gula atau es sedikit?"],
    "sapaan_bantuan": ["Menu & harga Starbud apa saja?", "Di mana alamat lengkap Starbud?", "Apakah bisa bayar pakai QRIS?"],
    "keluhan": ["Di mana alamat kedai Starbud?", "Pembayaran apa saja yang tersedia?"],
    "out_of_domain": ["Menu & harga Starbud apa saja?", "Di mana alamat Starbud?", "Fasilitas apa yang tersedia?"],
}

SINGLE_ROUTES = {
    "p": ("sapaan_bantuan", "Percakapan dan Bantuan Chatbot", "Halo! Selamat datang di Kedai Kopi Starbud. Ada yang bisa saya bantu seputar menu, harga, alamat, jam buka, fasilitas, promo, atau pemesanan?"),
    "halo": ("sapaan_bantuan", "Percakapan dan Bantuan Chatbot", "Halo! Selamat datang di Kedai Kopi Starbud Samarinda. Mau tanya soal menu, harga, lokasi, fasilitas, atau layanan apa hari ini?"),
    "hai": ("sapaan_bantuan", "Percakapan dan Bantuan Chatbot", "Hai! Selamat datang di Kedai Kopi Starbud. Silakan tanyakan seputar menu, harga, alamat, jam operasional, promo, atau fasilitas kedai."),
    "hi": ("sapaan_bantuan", "Percakapan dan Bantuan Chatbot", "Hi! Selamat datang di Kedai Kopi Starbud. Ada informasi menu, harga, lokasi, atau layanan yang ingin kamu ketahui?"),
    "hey": ("sapaan_bantuan", "Percakapan dan Bantuan Chatbot", "Hey! Selamat datang di Kedai Kopi Starbud. Ada yang bisa saya bantu hari ini?"),
    "lapar": ("produk_menu", "Rekomendasi Menu", "Kalau lagi lapar, di Starbud tersedia pilihan makanan seperti Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), Telur 1/2 Matang (Rp10.000), Siomay Rebus/Goreng (Rp20.000), Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."),
    "laper": ("produk_menu", "Rekomendasi Menu", "Kalau lagi laper, di Starbud tersedia pilihan makanan seperti Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), Telur 1/2 Matang (Rp10.000), Siomay Rebus/Goreng (Rp20.000), Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."),
    "haus": ("produk_menu", "Rekomendasi Menu", "Kalau lagi haus, Starbud punya minuman segar seperti Kopi Susu Es (Rp25.000), Kopi Hitam Ori Es (Rp22.000), Teh Es (Rp12.000), Lemon Tea Es (Rp15.000), Es Jeruk (Rp15.000), Milo Es (Rp17.000), dan Es Melon You C (Rp17.000)."),
    "aus": ("produk_menu", "Rekomendasi Menu", "Kalau lagi haus, Starbud punya minuman segar seperti Kopi Susu Es (Rp25.000), Kopi Hitam Ori Es (Rp22.000), Teh Es (Rp12.000), Lemon Tea Es (Rp15.000), Es Jeruk (Rp15.000), Milo Es (Rp17.000), dan Es Melon You C (Rp17.000)."),
    "rekomendasi menu": ("produk_menu", "Rekomendasi Menu", "Menu favorit dan best seller di Starbud antara lain: Kopi Hitam Ori (Rp20.000-Rp22.000), Kopi Susu (Rp23.000-Rp25.000), Kopi Telur (Rp30.000-Rp36.000), Roti Bakar Srikaya (Rp18.000), Pisang Goreng (Rp22.000), dan Pisang Keju (Rp25.000)."),
    "menu best seller": ("produk_menu", "Rekomendasi Menu", "Menu best seller Starbud adalah Kopi Hitam Ori (Kecil/Besar/Es), Kopi Susu (Kecil/Besar/Es), Roti Bakar Srikaya (Rp18.000), dan Pisang Goreng (Rp22.000). Favorit lainnya termasuk Kopi Telur, Teh Es, Es Jeruk, dan Pisang Keju."),
    "apa menu best seller di starbud": ("produk_menu", "Rekomendasi Menu", "Menu best seller Starbud adalah Kopi Hitam Ori (Kecil/Besar/Es), Kopi Susu (Kecil/Besar/Es), Roti Bakar Srikaya (Rp18.000), dan Pisang Goreng (Rp22.000). Favorit lainnya termasuk Kopi Telur, Teh Es, Es Jeruk, dan Pisang Keju."),
    "makanan apa aja yang ada": ("produk_menu", "Informasi Menu Makanan", "Menu makanan Starbud: Telur 1/2 Matang (Rp10.000), Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), Siomay Rebus/Goreng (Rp20.000), Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."),
    "minuman dingin apa saja": ("produk_menu", "Daftar dan Kategori Menu", "Pilihan minuman dingin (Es) di Starbud: Kopi Hitam Ori Es (Rp22.000), Kopi Susu Es (Rp25.000), Teh Es (Rp12.000), Teh Susu Es (Rp19.000), Lemon Tea Es (Rp15.000), Milo Es (Rp17.000), Es Melon You C (Rp17.000), dan Es Jeruk (Rp15.000)."),
    "lokasi": ("informasi_bisnis", "Lokasi dan Jam Operasional", f"Kedai Kopi Starbud berlokasi di {OFFICIAL_ADDRESS}. Buka setiap hari pukul 06.00 - 17.00 WITA."),
    "alamat": ("informasi_bisnis", "Lokasi dan Jam Operasional", f"Alamat resmi Starbud: {OFFICIAL_ADDRESS}. Jam operasional setiap hari pukul 06.00 - 17.00 WITA."),
    "wifi": ("informasi_bisnis", "Fasilitas dan Kenyamanan", "Ya, Starbud menyediakan Free Wi-Fi gratis, colokan listrik, toilet bersih, dan parkiran luas."),
    "promo": ("pemesanan_layanan", "Pemesanan dan Layanan", "Starbud memiliki promo diskon 10% pada periode atau transaksi tertentu. Untuk syarat lengkap, silakan konfirmasi di kedai."),
    "diskon": ("pemesanan_layanan", "Pemesanan dan Layanan", "Tersedia promo diskon 10% pada periode atau transaksi tertentu di Starbud."),
    "qris": ("pemesanan_layanan", "Pemesanan dan Layanan", "Ya, Starbud menerima pembayaran melalui QRIS, Debit, Transfer, dan Tunai."),
    "pembayaran": ("pemesanan_layanan", "Pemesanan dan Layanan", "Metode pembayaran yang tersedia di Starbud adalah Debit, QRIS, Transfer, dan Tunai."),
    "delivery": ("pemesanan_layanan", "Pemesanan dan Layanan", "Ya, Starbud melayani pesan antar (delivery), makan di tempat (dine-in), dan bawa pulang (takeaway)."),
    "pesan antar": ("pemesanan_layanan", "Pemesanan dan Layanan", "Ya, Starbud melayani pesan antar (delivery), selain dine-in dan takeaway."),
}

def normalize_text(text: str) -> str:
    s = str(text or "").strip().lower().replace("½", " 1/2 ")
    s = re.sub(r"[^a-z0-9\s/%]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\bwi[\s\-]?fi\b", "wifi", s)
    tokens = [sub for tok in s.split() for sub in SLANG_MAP.get(tok, tok).split()]
    if len(tokens) > 1:
        f = [t for t in tokens if t not in FILLER_PARTICLES]
        if f: tokens = f
    return " ".join(tokens)

class StarbudChatbotEngine:
    def __init__(self, models_dir: str = "models", use_llm: bool = True, preload_llm: bool = False):
        self.models_dir = Path(models_dir)
        with open(self.models_dir / "intent_pipeline.pkl", "rb") as f:
            self.intent_pipe = pickle.load(f)
        with open(self.models_dir / "sentiment_pipeline.pkl", "rb") as f:
            self.sentiment_pipe = pickle.load(f)
        with open(self.models_dir / "rag_tfidf.pkl", "rb") as f:
            t_data = pickle.load(f)
            self.rag_tfidf, self.rag_tfidf_matrix = t_data["vectorizer"], t_data["matrix"]
        self.faiss_index = faiss.read_index(str(self.models_dir / "faiss_index.bin"))
        self.chunks = json.loads((self.models_dir / "rag_chunks.json").read_text(encoding="utf-8"))

        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
        self.use_llm = use_llm
        self.llm_model_name = os.getenv("STARBUD_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        if preload_llm and use_llm:
            self._load_llm()

    def _load_llm(self):
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.llm_model_name, torch_dtype=dtype, low_cpu_mem_usage=True)
        if self.device == "cuda":
            self.model = self.model.to("cuda")
        self.model.eval()

    def predict_intent(self, text: str) -> dict[str, Any]:
        norm = normalize_text(text)
        probs = self.intent_pipe.predict_proba([norm])[0]
        classes = [str(c) for c in self.intent_pipe.classes_]
        idx = int(np.argmax(probs))
        return {"intent": classes[idx], "confidence": round(float(probs[idx]), 4), "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)}}

    def predict_sentiment(self, text: str) -> dict[str, Any]:
        norm = normalize_text(text)
        probs = self.sentiment_pipe.predict_proba([norm])[0]
        classes = [str(c) for c in self.sentiment_pipe.classes_]
        lbl_map = {"positive": "Positif", "negative": "Negatif", "neutral": "Netral"}
        idx = int(np.argmax(probs))
        return {"sentiment": lbl_map.get(classes[idx], classes[idx]), "confidence": round(float(probs[idx]), 4), "probabilities": {lbl_map.get(c, c): round(float(p), 4) for c, p in zip(classes, probs)}}

    def _retrieve(self, query: str, top_k: int = 4, intent_hint: str | None = None) -> list[dict[str, Any]]:
        cq = normalize_text(query)
        q_toks = set(cq.split())
        qv = np.asarray(self.encoder.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False), dtype="float32")
        sc, idx = self.faiss_index.search(qv, len(self.chunks))
        d_scores = np.zeros(len(self.chunks), dtype="float32")
        for i, s in zip(idx[0], sc[0]):
            if i >= 0: d_scores[int(i)] = float(s)
        l_scores = cosine_similarity(self.rag_tfidf.transform([cq]), self.rag_tfidf_matrix)[0]
        out = []
        for i, ch in enumerate(self.chunks):
            score = 0.62 * float(d_scores[i]) + 0.38 * float(l_scores[i])
            score += min(0.08, 0.03 * len(q_toks.intersection(set(ch.get("keywords", [])))))
            if ch["doc_type"] in {"canonical_kb", "catalog_product"}: score += 0.04
            if intent_hint and ch.get("intent_scope") == intent_hint: score += 0.04
            out.append({**ch, "score": round(score, 4)})
        out.sort(key=lambda r: r["score"], reverse=True)
        return out[:top_k]

    def get_response(self, pertanyaan_user: str, use_llm_override: bool | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_q = str(pertanyaan_user).strip()
        norm_q = normalize_text(raw_q)
        if not norm_q:
            return {"status": "error", "jawaban": "Pertanyaan tidak boleh kosong."}

        if norm_q in SINGLE_ROUTES:
            intent_r, kat_r, ans_r = SINGLE_ROUTES[norm_q]
            return {"status": "success", "route": "deterministic", "intent": intent_r, "kategori": kat_r, "skor_kemiripan": 1.0, "jawaban": ans_r, "suggested_questions": FOLLOW_UP_BY_INTENT.get(intent_r, []), "generation_mode": "deterministic_kb", "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

        # Tangani pertanyaan menu non-katalog secara jujur tanpa salah cocok ke item lain
        non_catalog_ask = any(re.search(rf"\b{re.escape(it)}\b", norm_q) for it in FORBIDDEN_INVENTED_ITEMS)
        if non_catalog_ask:
            return {
                "status": "success",
                "route": "non_catalog_guard",
                "intent": "produk_menu",
                "kategori": "Daftar dan Kategori Menu",
                "skor_kemiripan": 1.0,
                "jawaban": "Menu tersebut tidak tercantum dalam katalog resmi Kedai Kopi Starbud (33 varian produk). Untuk menu yang tersedia, Anda dapat menanyakan daftar menu Kopi, Teh, Milo, Jeruk, atau Makanan Starbud.",
                "suggested_questions": FOLLOW_UP_BY_INTENT["produk_menu"],
                "generation_mode": "deterministic_kb",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        toks = set(norm_q.split())
        topic_hits = toks.intersection(STRICT_TOPIC_VOCAB)
        unknown_toks = toks - STRICT_TOPIC_VOCAB - ALLOWED_GENERAL_WORDS
        weak_only = topic_hits.issubset({"rekomendasi", "harga", "harganya", "murah", "mahal", "terjangkau", "budget"})
        if toks.intersection(EXPLICIT_OOD) or ((not topic_hits or weak_only) and (unknown_toks or ("starbud" not in toks and "warkop" not in toks))):
            return {"status": "out_of_domain", "route": "ood_guardrail", "intent": "out_of_domain", "kategori": None, "skor_kemiripan": 0.0, "jawaban": POLITE_OOD_MESSAGE, "suggested_questions": FOLLOW_UP_BY_INTENT["out_of_domain"], "generation_mode": "guardrail_refusal", "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

        int_res = self.predict_intent(raw_q)
        if int_res["intent"] == "keluhan" or any(k in raw_q.lower() for k in ["komplain", "keluhan", "kecewa", "tumpah", "gosong", "lambat", "kotor"]):
            sent = self.predict_sentiment(raw_q)
            hits = self._retrieve(raw_q, top_k=2, intent_hint="keluhan")
            ans = hits[0]["answer"] if hits and hits[0]["intent_scope"] == "keluhan" else "Mohon maaf atas ketidaknyamanan Anda. Keluhan ini kami teruskan kepada pemilik Kedai Kopi Starbud."
            return {"status": "success", "route": "complaint_escalation", "intent": "keluhan", "kategori": "Keluhan dan Masukan", "sentiment": sent, "skor_kemiripan": hits[0]["score"] if hits else 0.0, "jawaban": ans, "generation_mode": "complaint_handler", "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

        hits = self._retrieve(raw_q, top_k=4, intent_hint=int_res["intent"])
        top = hits[0]
        if top["score"] < 0.56 or (unknown_toks and top["score"] < 0.62):
            return {"status": "out_of_domain", "route": "ood_guardrail", "intent": "out_of_domain", "kategori": None, "skor_kemiripan": top["score"], "jawaban": POLITE_OOD_MESSAGE, "suggested_questions": FOLLOW_UP_BY_INTENT["out_of_domain"], "generation_mode": "guardrail_refusal", "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        final_ans = top["answer"]
        gen_mode = "retrieval_grounded_fallback"

        should_llm = self.use_llm if use_llm_override is None else use_llm_override
        if should_llm and top["score"] >= 0.68:
            gen_mode = "retrieval_high_confidence_direct"
        elif should_llm and self.device == "cpu":
            gen_mode = "retrieval_fast_cpu_mode"
        elif should_llm:
            try:
                ctx = "\n".join(f"[{i+1}] {h['text']}" for i, h in enumerate(hits))
                self._load_llm()
                msgs = [
                    {"role": "system", "content": "Kamu asisten virtual resmi Kedai Kopi Starbud. Jawab HANYA berdasarkan KONTEKS RESMI. Dilarang mengarang harga, menu, alamat, atau syarat promo. Jawab ringkas dan ramah dalam Bahasa Indonesia."},
                    {"role": "user", "content": f"KONTEKS RESMI:\n{ctx}\n\nPERTANYAAN: {raw_q}"},
                ]
                prompt_txt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = self.tokenizer([prompt_txt], return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out_ids = self.model.generate(**inp, max_new_tokens=80, max_time=12.0, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
                gen_txt = self.tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                mode_lbl = f"local_llm_rag ({self.llm_model_name})"

                gen_prices = {re.sub(r"[^\d]", "", m) for m in re.findall(r"rp\s*([\d\.,]+)", gen_txt.lower())}
                ctx_prices = {re.sub(r"[^\d]", "", m) for m in re.findall(r"rp\s*([\d\.,]+)", ctx.lower())}
                gen_pct = set(re.findall(r"(\d+)\s*%", gen_txt.lower()))
                ctx_pct = set(re.findall(r"(\d+)\s*%", ctx.lower()))
                gen_times = {m.replace(":", ".") for m in re.findall(r"\b(\d{2}[\.:]\d{2})\b", gen_txt)}
                ctx_times = {m.replace(":", ".") for m in re.findall(r"\b(\d{2}[\.:]\d{2})\b", ctx)}
                invented_menu = any(re.search(rf"\b{re.escape(it)}\b", gen_txt.lower()) and it not in ctx.lower() for it in FORBIDDEN_INVENTED_ITEMS)
                invented_contact = bool(re.search(r"(?:\+?62|08\d{2,}|@gmail\.com|https?://|www\.)", gen_txt.lower())) and not bool(re.search(r"(?:\+?62|08\d{2,}|@gmail\.com|https?://|www\.)", ctx.lower()))
                if gen_txt and not (gen_prices - ctx_prices) and not (gen_pct - ctx_pct) and not (gen_times - ctx_times) and not invented_menu and not invented_contact:
                    final_ans = gen_txt
                    gen_mode = mode_lbl
            except Exception:
                pass

        return {"status": "success", "route": f"rag_{int_res['intent']}", "intent": int_res["intent"], "kategori": top["kategori"], "skor_kemiripan": top["score"], "jawaban": final_ans, "suggested_questions": FOLLOW_UP_BY_INTENT.get(int_res["intent"], []), "generation_mode": gen_mode, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
