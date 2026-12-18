"""Knowledge base document preparation and semantic chunking for Starbud RAG."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.preprocessing.text_normalizer import normalize_text


def build_rag_chunks(
    kb_path: Path = PROCESSED_DATA_DIR / "knowledge_base.json",
    dataset_path: Path = PROCESSED_DATA_DIR / "dataset_chatbot_synced.csv",
) -> list[dict[str, Any]]:
    """Build atomic KB chunks and deduplicated FAQ chunks for vector indexing."""
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    df = pd.read_csv(dataset_path)

    chunks: list[dict[str, Any]] = []

    # 1. Canonical Profile Chunk
    chunks.append(
        {
            "chunk_id": "kb_profile",
            "doc_type": "canonical_kb",
            "intent_scope": "informasi_bisnis",
            "kategori": "Profil dan Informasi Starbud",
            "title": "Profil Resmi Kedai Kopi Starbud",
            "text": (
                f"Nama Usaha: {kb['business_name']}. Pemilik/Pendiri: {kb['owner']}. "
                f"Instagram: {kb['instagram']}. Rating: {kb['rating']}. "
                f"Konsep: {kb['concept']} "
                f"Keunggulan: {kb['official_profile'].get('Keunggulan', '')}. "
                f"Suasana: {kb['official_profile'].get('Suasana', '')}. "
                f"Populer untuk: {kb['official_profile'].get('Populer Untuk', '')}."
            ),
            "answer": (
                f"Starbud adalah UMKM kedai kopi tradisional milik {kb['owner']} di Samarinda "
                f"dengan ciri khas pemanggangan biji kopi menggunakan kayu bakar dan diseduh setelah dipesan. "
                f"Instagram: {kb['instagram']}, rating: {kb['rating']}."
            ),
            "keywords": ["starbud", "profil", "owner", "pemilik", "budy", "rustan", "instagram", "rating", "kayu bakar"],
        }
    )

    # 2. Canonical Address, Hours & Crowd Chunk
    chunks.append(
        {
            "chunk_id": "kb_location_hours",
            "doc_type": "canonical_kb",
            "intent_scope": "informasi_bisnis",
            "kategori": "Lokasi dan Jam Operasional",
            "title": "Alamat Resmi, Jam Buka, dan Waktu Ramai Starbud",
            "text": (
                f"Alamat resmi Starbud: {kb['official_address']}. "
                f"Jam operasional resmi: {kb['operating_hours']}. "
                f"Panduan keramaian: {kb['transaction_summary'].get('Panduan Keramaian', '')}."
            ),
            "answer": (
                f"Starbud berlokasi di {kb['official_address']}. "
                f"Buka setiap hari pukul 06.00 - 17.00 WITA."
            ),
            "keywords": ["alamat", "lokasi", "dimana", "di mana", "niaga utara", "citra niaga", "pelabuhan", "samarinda", "jam", "buka", "tutup", "wita", "ramai", "sepi"],
        }
    )

    # 3. Canonical Facilities Chunk
    chunks.append(
        {
            "chunk_id": "kb_facilities",
            "doc_type": "canonical_kb",
            "intent_scope": "informasi_bisnis",
            "kategori": "Fasilitas dan Kenyamanan",
            "title": "Fasilitas Kedai Kopi Starbud",
            "text": (
                f"Fasilitas resmi Starbud: {', '.join(kb['facilities'])}. "
                f"Parkir: {kb['official_profile'].get('Parkir', '')}. "
                f"Cocok untuk bekerja menggunakan laptop (WFC), nugas, nongkrong santai, sarapan, dan makan siang."
            ),
            "answer": (
                "Fasilitas di Starbud meliputi Free Wi-Fi gratis, colokan listrik (stopkontak), "
                "toilet bersih, serta area parkiran luas untuk motor dan mobil."
            ),
            "keywords": ["fasilitas", "wifi", "internet", "colokan", "stopkontak", "toilet", "wc", "parkir", "wfc", "laptop"],
        }
    )

    # 4. Canonical Services, Payment, Promo & Custom Order Notes
    chunks.append(
        {
            "chunk_id": "kb_services_payment_promo",
            "doc_type": "canonical_kb",
            "intent_scope": "pemesanan_layanan",
            "kategori": "Pemesanan dan Layanan",
            "title": "Layanan Pesanan, Pembayaran, Promo, dan Catatan Pesanan",
            "text": (
                f"Opsi layanan Starbud: {', '.join(kb['service_options'])}. "
                f"Metode pembayaran resmi: {', '.join(kb['payment_methods'])}. "
                f"Info promo: {kb['promo_info']} "
                f"Opsi catatan pesanan: {', '.join(kb['order_notes'])}."
            ),
            "answer": (
                "Starbud melayani makan di tempat (dine-in), bawa pulang (takeaway/dibungkus), "
                "pesan antar (delivery), dan menerima reservasi. "
                "Pembayaran tersedia melalui QRIS, Debit, Transfer, dan Tunai. "
                "Tersedia juga promo diskon 10% pada periode atau transaksi tertentu."
            ),
            "keywords": ["pesan", "order", "antar", "delivery", "takeaway", "bungkus", "bayar", "qris", "debit", "transfer", "tunai", "promo", "diskon", "reservasi", "catatan", "gula"],
        }
    )

    # 5. Canonical Menu Overview & Best Sellers
    sim = kb["transaction_summary"]
    chunks.append(
        {
            "chunk_id": "kb_menu_overview",
            "doc_type": "canonical_kb",
            "intent_scope": "produk_menu",
            "kategori": "Daftar dan Kategori Menu",
            "title": "Ringkasan Katalog Menu & Best Seller Starbud",
            "text": (
                f"Jumlah menu resmi: {sim.get('Jumlah Menu Resmi', '33 menu')}. "
                f"Kategori: {sim.get('Kategori Menu', 'Jeruk, Kopi, Makanan, Milo, Teh')}. "
                f"Rentang harga: {sim.get('Rentang Harga Rp', 'Rp10.000 - Rp36.000')}. "
                f"Menu Best Seller: {sim.get('Menu Best Seller', '')}."
            ),
            "answer": (
                "Starbud memiliki 33 varian produk dalam 5 kategori (Kopi, Teh, Milo, Jeruk, dan Makanan) "
                "dengan kisaran harga Rp10.000 hingga Rp36.000. Menu best seller antara lain Kopi Hitam Ori, "
                "Kopi Susu, Roti Bakar Srikaya, dan Pisang Goreng."
            ),
            "keywords": ["menu", "daftar", "kategori", "harga", "best seller", "favorit", "rekomendasi", "termurah", "termahal"],
        }
    )

    # 6. Per-Product Grouped Chunks from Katalog_Menu_Starbud
    grouped_products: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in kb["catalog"]:
        base_name = item["nama_produk"].split("(")[0].strip()
        if base_name.endswith(" Es") and base_name not in {"Es Jeruk", "Es Melon You C", "Lemon Tea Es"}:
            base_name = base_name[:-3].strip()
        if base_name in {"Teh Panas", "Teh"}:
            base_name = "Teh"
        elif base_name in {"Milo Panas", "Milo"}:
            base_name = "Milo"
        elif base_name.startswith("Siomay"):
            base_name = "Siomay"
        grouped_products[base_name].append(item)

    for idx, (base_name, variants) in enumerate(grouped_products.items(), start=1):
        kat = variants[0]["kategori"]
        kelompok = variants[0]["kelompok"]
        var_texts = [
            f"{v['nama_produk']} ({v['varian_suhu']}) Rp{v['harga_rp']:,}".replace(",", ".")
            for v in variants
        ]
        pairing = variants[0]["saran_pasangan"]
        pop_labels = sorted({v["label_popularitas"] for v in variants})
        text_body = (
            f"Menu {base_name} | Kategori: {kat} ({kelompok}) | "
            f"Varian & Harga: {'; '.join(var_texts)} | "
            f"Popularitas: {', '.join(pop_labels)} | {pairing}."
        )
        ans_body = f"{base_name} (kategori {kat}) tersedia dalam varian: {', '.join(var_texts)}. {pairing}."
        kws = [w for w in normalize_text(base_name, remove_fillers=False).split() if len(w) >= 2]
        kws.append(kat.lower())
        chunks.append(
            {
                "chunk_id": f"kb_prod_{idx:02d}",
                "doc_type": "catalog_product",
                "intent_scope": "produk_menu",
                "kategori": f"Informasi Menu {kat}",
                "title": f"Menu {base_name}",
                "text": text_body,
                "answer": ans_body,
                "keywords": sorted(set(kws)),
            }
        )

    # 7. Deduplicated Verified FAQ Chunks from Synced Dataset
    # Group by (Kategori, Jawaban) so 4-tuple duplicates become 1 representative chunk
    seen_answers: set[str] = set()
    faq_groups = df.groupby(["Kategori", "Jawaban", "Intent_Operasional"], sort=False)
    for g_idx, ((kat, ans, intent_op), grp) in enumerate(faq_groups, start=1):
        ans_str = str(ans).strip()
        if ans_str in seen_answers:
            continue
        seen_answers.add(ans_str)
        questions = grp["Pertanyaan"].astype(str).tolist()
        rep_q = questions[0]
        alt_qs = " | ".join(questions[:3])
        chunks.append(
            {
                "chunk_id": f"faq_{g_idx:04d}",
                "doc_type": "faq_qa",
                "intent_scope": str(intent_op),
                "kategori": str(kat),
                "title": rep_q,
                "text": f"Pertanyaan: {alt_qs}\nKategori: {kat}\nJawaban: {ans_str}",
                "answer": ans_str,
                "keywords": [
                    w for w in normalize_text(rep_q).split() if len(w) >= 3
                ],
            }
        )

    return chunks
