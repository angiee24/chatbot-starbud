"""Synchronize and audit Starbud dataset against official business profile & catalog."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_EXCEL_PATH
from src.preprocessing.text_normalizer import normalize_text

OFFICIAL_ADDRESS = (
    "Jl. Niaga Utara, Pelabuhan, Kec. Samarinda Kota, "
    "Kota Samarinda, Kalimantan Timur 75242 (kawasan Citra Niaga)"
)

CATEGORY_TO_INTENT = {
    "Informasi Menu Kopi": "produk_menu",
    "Informasi Menu Teh": "produk_menu",
    "Informasi Menu Milo": "produk_menu",
    "Informasi Menu Jeruk": "produk_menu",
    "Informasi Menu Makanan": "produk_menu",
    "Daftar dan Kategori Menu": "produk_menu",
    "Perbandingan Menu": "produk_menu",
    "Rekomendasi Menu": "produk_menu",
    "Ketersediaan Menu": "produk_menu",
    "Rating dan Kisaran Harga": "produk_menu",
    "Pemesanan dan Layanan": "pemesanan_layanan",
    "Profil dan Informasi Starbud": "informasi_bisnis",
    "Lokasi dan Jam Operasional": "informasi_bisnis",
    "Fasilitas dan Kenyamanan": "informasi_bisnis",
    "Proses dan Keunikan Kopi": "informasi_bisnis",
    "Percakapan dan Bantuan Chatbot": "sapaan_bantuan",
    "Keluhan dan Masukan": "keluhan",
}


def build_canonical_knowledge_base(excel_path: Path = RAW_EXCEL_PATH) -> dict[str, Any]:
    """Build canonical structured Knowledge Base from official sheets."""
    df_profil = pd.read_excel(excel_path, sheet_name="Profil_dan_FAQ_Starbud")
    df_katalog = pd.read_excel(excel_path, sheet_name="Katalog_Menu_Starbud")

    profil_dict: dict[str, str] = {}
    simulasi_dict: dict[str, str] = {}
    faq_list: list[dict[str, str]] = []

    for _, row in df_profil.iterrows():
        bagian = str(row["Bagian"]).strip()
        attr = str(row["Atribut / Pertanyaan"]).strip()
        val = str(row["Informasi / Jawaban"]).strip()
        if bagian == "Profil Resmi Toko":
            profil_dict[attr] = val
        elif bagian == "Ringkasan Transaksi Simulasi":
            simulasi_dict[attr] = val
        elif bagian.startswith("FAQ Pembeli"):
            faq_list.append({"pertanyaan": attr, "jawaban": val})

    katalog_items = []
    for _, row in df_katalog.iterrows():
        katalog_items.append(
            {
                "id_produk": str(row["ID_Produk"]).strip(),
                "nama_produk": str(row["Nama_Produk"]).strip(),
                "kategori": str(row["Kategori"]).strip(),
                "varian": str(row["Varian"]).strip(),
                "kelompok": str(row["Kelompok"]).strip(),
                "harga_rp": int(row["Harga_Satuan_Rp"]),
                "varian_suhu": str(row["Varian_Suhu"]).strip(),
                "is_best_seller": bool(row["Is_Best_Seller"]),
                "label_popularitas": str(row["Label_Popularitas"]).strip(),
                "rentang_harga": str(row["Rentang_Harga"]).strip(),
                "saran_pasangan": str(row["Saran_Pasangan"]).strip(),
                "deskripsi": str(row["Deskripsi_Menu"]).strip(),
            }
        )

    kb = {
        "business_name": "Kedai Kopi Starbud (Warkop Starbud)",
        "owner": "Budy Rustan",
        "instagram": "@star.budcoffe",
        "rating": "4,7 dari 5 berdasarkan 100 ulasan",
        "concept": (
            "UMKM kedai kopi tradisional di Samarinda yang mempertahankan proses "
            "pemanggangan biji kopi menggunakan kayu bakar dan diseduh setelah dipesan."
        ),
        "official_profile": profil_dict,
        "transaction_summary": simulasi_dict,
        "faq": faq_list,
        "catalog": katalog_items,
        "official_address": OFFICIAL_ADDRESS,
        "operating_hours": "Setiap hari (Senin-Minggu), pukul 06.00 - 17.00 WITA",
        "payment_methods": ["Debit", "QRIS", "Transfer", "Tunai"],
        "service_options": [
            "Makan di tempat (Dine-in)",
            "Layanan pesan di meja",
            "Bawa pulang (Takeaway / Dibungkus)",
            "Pesan Antar (Delivery)",
            "Menerima reservasi",
        ],
        "promo_info": "Tersedia promo diskon 10% pada periode atau transaksi tertentu.",
        "facilities": [
            "Free Wi-Fi",
            "Colokan listrik (stopkontak)",
            "Toilet bersih",
            "Parkiran luas (motor dan mobil di kawasan Citra Niaga)",
        ],
        "order_notes": [
            "Dibungkus",
            "Es sedikit",
            "Extra panas",
            "Gula dipisah",
            "Kurang manis",
            "Matang banget",
            "Sambal dipisah",
            "Tanpa cabai",
            "Tanpa gula",
        ],
    }
    return kb


def _compute_template_group(question: str, answer: str) -> str:
    """Group 4-tuple synthetic variants and identical-answer clusters to prevent leakage."""
    ql = str(question).strip().lower()
    m = re.match(
        r"^(?:apa informasi tentang|boleh jelaskan|saya ingin tahu soal|info)\s+(.+?)(?:\s+di starbud|\s+dong)?[\?\.]*$",
        ql,
    )
    if m:
        topic = re.sub(r"\s+", "_", m.group(1).strip())
        return f"tpl_{topic}"
    ans_key = re.sub(r"[^a-z0-9]+", "_", str(answer).lower()[:48]).strip("_")
    return f"ans_{ans_key}"


def sync_and_audit_dataset(
    excel_path: Path = RAW_EXCEL_PATH,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Audit Dataset_Chatbot_Updated, resolve all conflicts, add missing verified QA, and save."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kb = build_canonical_knowledge_base(excel_path)
    df = pd.read_excel(excel_path, sheet_name="Dataset_Chatbot_Updated").copy()

    changelog: list[dict[str, Any]] = []

    def record_fix(row_id: int, field: str, old_val: str, new_val: str, reason: str):
        if old_val != new_val:
            changelog.append(
                {
                    "id": int(row_id),
                    "action": "updated",
                    "field": field,
                    "old": old_val,
                    "new": new_val,
                    "reason": reason,
                }
            )

    address_full_answer = (
        f"Starbud berlokasi di {OFFICIAL_ADDRESS}. "
        "Buka setiap hari pukul 06.00 - 17.00 WITA."
    )

    menu_lengkap_answer = (
        "Katalog resmi Starbud terdiri dari 33 varian produk dalam 5 kategori (kisaran harga Rp10.000-Rp36.000). "
        "1) Kopi: Kopi Hitam Ori (Kecil Rp20.000, Besar/Es Rp22.000), Kopi Susu (Kecil Rp23.000, Besar/Es Rp25.000), "
        "dan Kopi Telur (1 Telur Rp30.000, 2 Telur Rp33.000, 3 Telur Rp36.000). "
        "2) Teh: Teh Panas (Kecil Rp10.000, Besar Rp12.000), Teh Es (Rp12.000), Teh Susu (Kecil Rp17.000, Besar/Es Rp19.000), "
        "Lemon Tea Es (Rp15.000), dan Ci Wa Cing (Rp15.000). "
        "3) Milo: Milo Panas (Kecil Rp15.000, Besar Rp17.000), Milo Es (Rp17.000), dan Es Melon You C (Rp17.000). "
        "4) Jeruk: Es Jeruk (Rp15.000) dan Jeruk Hangat (Rp13.000). "
        "5) Makanan: Telur 1/2 Matang (Rp10.000), Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), "
        "Siomay Rebus/Goreng (Rp20.000), Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), "
        "Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."
    )

    makanan_list_answer = (
        "Menu makanan Starbud terdiri dari 10 varian (9 jenis makanan): "
        "Telur 1/2 Matang (Rp10.000), Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), "
        "Siomay Rebus (Rp20.000), Siomay Goreng (Rp20.000), Tahu Bakso (Rp20.000), "
        "Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."
    )

    for idx, row in df.iterrows():
        rid = int(row["ID"])
        q = str(row["Pertanyaan"]).strip()
        a = str(row["Jawaban"]).strip()
        new_a = a
        reason = None

        # 1. Address contradictions (redirecting to official channels / missing street address)
        if rid in {
            23, 29, 30, 46, 48, 51, 58, 59, 61, 63,
            785, 786, 787, 788, 789, 790, 791, 792,
            813, 814, 815, 816, 929, 930, 931, 932,
        }:
            if rid == 48:
                new_a = (
                    f"Untuk menemukan Starbud di Google Maps, gunakan alamat resmi: {OFFICIAL_ADDRESS}."
                )
            else:
                new_a = address_full_answer
            reason = "Sinkronisasi alamat resmi dari Profil_dan_FAQ_Starbud"

        # 2. Pempek contradictions (old rows claiming Pempek unavailable)
        elif rid in {248, 262}:
            new_a = (
                "Ya, Pempek tersedia di katalog resmi Starbud dalam kategori Makanan "
                "dengan varian Standar seharga Rp25.000."
            )
            reason = "Sinkronisasi ketersediaan Pempek (P032) dari Katalog_Menu_Starbud"
        elif rid == 270:
            new_a = (
                "Pempek tersedia di Starbud seharga Rp25.000. Untuk permintaan khusus penyajian "
                "(seperti penyesuaian sambal atau cuko), silakan sampaikan langsung kepada staf Starbud saat memesan."
            )
            reason = "Sinkronisasi Pempek (P032) & opsi catatan pesanan"
        elif rid == 275:
            new_a = (
                "Keduanya tersedia di menu Makanan Starbud: Siomay (Rebus atau Goreng) seharga Rp20.000 "
                "dan Pempek seharga Rp25.000."
            )
            reason = "Sinkronisasi Pempek (P032) dan Siomay (P027-P028)"

        # 3. Outdated 21-menu / 8-makanan counts and missing Pempek in lists
        elif rid in {7, 15}:
            new_a = (
                f"Tidak hanya kopi, Starbud juga menyediakan teh, jeruk, Milo, serta pilihan makanan. "
                f"{makanan_list_answer}"
            )
            reason = "Pembaruan daftar makanan termasuk Pempek sesuai Katalog_Menu_Starbud"
        elif rid in {20, 279, 282, 283, 336, 473, 633, 634, 635, 636, 1151}:
            new_a = menu_lengkap_answer
            reason = "Pembaruan jumlah menu (33 varian produk resmi) & penambahan Pempek"

        # 4. Air mineral kemasan hallucination in old synthetic rows (not in official 33-item catalog)
        elif rid in {597, 598, 599, 600}:
            new_a = (
                "Starbud menyediakan 23 varian minuman dalam 4 kategori: Kopi, Teh, Milo, dan Jeruk "
                "(harga Rp10.000-Rp36.000). Air mineral kemasan tidak tercantum dalam katalog menu resmi."
            )
            reason = "Menghapus klaim air mineral kemasan yang tidak ada di Katalog_Menu_Starbud"
        elif rid in {629, 630, 631, 632}:
            new_a = (
                "Air mineral kemasan tidak tercantum dalam katalog menu resmi Starbud (33 varian produk). "
                "Untuk ketersediaan di luar daftar menu resmi, silakan tanyakan langsung kepada staf di kedai."
            )
            reason = "Menghapus klaim air mineral kemasan yang tidak ada di katalog resmi"

        # 5. Delivery / Pesan Antar contradictions
        elif rid == 539:
            new_a = (
                "Ya, Starbud melayani pesan antar (delivery), selain makan di tempat (dine-in) "
                "dan bawa pulang (takeaway)."
            )
            reason = "Sinkronisasi layanan pesan antar dari Profil_dan_FAQ_Starbud"
        elif rid == 1173:
            new_a = (
                "Starbud menyediakan layanan pesan antar (delivery), dine-in, dan takeaway. "
                "Namun ketersediaan spesifik di aplikasi GoFood atau GrabFood belum tercatat di data kami."
            )
            reason = "Menyelaraskan layanan pesan antar sambil jujur soal GoFood/GrabFood"

        # 6. Takeaway / Bawa pulang contradictions
        elif rid in {540, 1089, 1090, 1091, 1092}:
            new_a = (
                "Bisa. Starbud melayani pesanan untuk dibawa pulang (takeaway / dibungkus) "
                "maupun makan di tempat (dine-in) dan pesan antar."
            )
            reason = "Sinkronisasi layanan takeaway/dibungkus dari Profil_dan_FAQ_Starbud"

        # 7. Payment / QRIS contradictions
        elif rid in {1093, 1094, 1095, 1096, 1172}:
            new_a = (
                "Bisa. Starbud menerima pembayaran melalui QRIS, Debit, Transfer, dan Tunai."
            )
            reason = "Sinkronisasi metode pembayaran (QRIS, Debit, Transfer, Tunai)"

        # 8. Reservation contradictions
        elif rid in {1085, 1086, 1087, 1088}:
            new_a = (
                "Ya, Starbud menerima reservasi. Untuk pemesanan tempat atau reservasi, "
                "silakan hubungi atau konfirmasi langsung ke pihak Starbud."
            )
            reason = "Sinkronisasi kebijakan reservasi dari Profil_dan_FAQ_Starbud"
        elif rid == 538:
            new_a = (
                "Starbud menerima reservasi, namun chatbot ini belum dapat memproses booking meja secara otomatis. "
                "Silakan lakukan reservasi langsung kepada pihak Starbud."
            )
            reason = "Menyelaraskan kebijakan reservasi dan keterbatasan chatbot"

        # 9. Sugar / Custom order notes contradictions
        elif rid == 88:
            new_a = (
                "Bisa. Starbud menyediakan opsi catatan pesanan termasuk Tanpa gula, "
                "Gula dipisah, dan Kurang manis yang dapat disampaikan saat memesan."
            )
            reason = "Sinkronisasi opsi catatan pesanan Tanpa gula dari Profil_dan_FAQ_Starbud"
        elif rid == 178:
            new_a = (
                "Bisa. Kamu dapat memesan teh dengan catatan pesanan 'Tanpa gula' atau 'Gula dipisah' "
                "saat melakukan pemesanan di Starbud."
            )
            reason = "Sinkronisasi opsi catatan pesanan Tanpa gula"
        elif rid == 163:
            new_a = (
                "Saat hujan, pilihan minuman hangat yang tersedia adalah Teh Panas (Kecil Rp10.000 / Besar Rp12.000) "
                "dan Teh Susu Panas/Hangat (Kecil Rp17.000 / Besar Rp19.000)."
            )
            reason = "Sinkronisasi varian suhu Teh Susu dari Katalog_Menu_Starbud"

        if reason and new_a != a:
            record_fix(rid, "Jawaban", a, new_a, reason)
            df.at[idx, "Jawaban"] = new_a

    # Add missing verified QA pairs (Promo/Diskon 10%, Pembayaran lengkap, Pesan Antar,
    # Catatan Pesanan, Keramaian, Single Keyword / Informal, serta Keluhan pelanggan)
    next_id = int(df["ID"].max()) + 1
    new_rows = [
        # Promo & Diskon 10%
        ("Pemesanan dan Layanan", "Apakah ada promo di Starbud?", "Tersedia promo diskon 10% pada periode atau transaksi tertentu. Untuk syarat dan ketentuan berlaku, silakan konfirmasi langsung di kedai Starbud."),
        ("Pemesanan dan Layanan", "Ada promo atau diskon nggak sekarang?", "Starbud memiliki promo diskon 10% pada periode atau transaksi tertentu. Informasi syarat lengkapnya dapat ditanyakan langsung ke staf kedai."),
        ("Pemesanan dan Layanan", "Diskonnya berapa persen?", "Promo yang tercatat di Starbud adalah diskon 10% pada periode atau transaksi tertentu."),
        ("Pemesanan dan Layanan", "promo", "Tersedia promo diskon 10% pada periode atau transaksi tertentu di Kedai Kopi Starbud."),
        ("Pemesanan dan Layanan", "diskon", "Tersedia promo diskon 10% pada periode atau transaksi tertentu di Kedai Kopi Starbud."),
        # Pesan Antar & Pembayaran
        ("Pemesanan dan Layanan", "Bisa pesan antar?", "Ya, Starbud melayani pesan antar (delivery), makan di tempat (dine-in), dan bawa pulang (takeaway)."),
        ("Pemesanan dan Layanan", "Apakah Starbud menerima delivery?", "Ya, layanan pesan antar (delivery) tersedia di Starbud."),
        ("Pemesanan dan Layanan", "delivery", "Ya, Starbud melayani pesan antar (delivery), selain dine-in dan takeaway."),
        ("Pemesanan dan Layanan", "pesan antar", "Ya, Starbud melayani pesan antar (delivery), selain dine-in dan takeaway."),
        ("Pemesanan dan Layanan", "Bisa bayar pakai QRIS?", "Bisa, Starbud menerima pembayaran melalui QRIS, Debit, Transfer, dan Tunai."),
        ("Pemesanan dan Layanan", "Bisa menggunakan debit?", "Bisa, Starbud menerima pembayaran menggunakan kartu Debit, selain QRIS, Transfer, dan Tunai."),
        ("Pemesanan dan Layanan", "Pembayaran apa saja yang tersedia?", "Metode pembayaran yang tersedia di Starbud adalah Debit, QRIS, Transfer, dan Tunai."),
        ("Pemesanan dan Layanan", "qris", "Ya, Starbud menerima pembayaran dengan QRIS, selain Debit, Transfer, dan Tunai."),
        ("Pemesanan dan Layanan", "pembayaran", "Starbud menerima pembayaran melalui Debit, QRIS, Transfer, dan Tunai."),
        # Single-keyword / short queries for Lokasi, Menu, Wi-Fi
        ("Lokasi dan Jam Operasional", "lokasi", address_full_answer),
        ("Lokasi dan Jam Operasional", "alamat", address_full_answer),
        ("Fasilitas dan Kenyamanan", "wifi", "Ya, Starbud menyediakan fasilitas Free Wi-Fi gratis serta colokan listrik, toilet bersih, dan parkiran luas."),
        ("Fasilitas dan Kenyamanan", "internet", "Ya, tersedia akses Free Wi-Fi gratis di Starbud untuk browsing, kerja (WFC), atau nugas."),
        ("Daftar dan Kategori Menu", "menu", menu_lengkap_answer),
        ("Informasi Menu Makanan", "makanan", makanan_list_answer),
        ("Daftar dan Kategori Menu", "minuman", "Starbud menyediakan minuman dalam 4 kategori: Kopi, Teh, Milo, dan Jeruk (harga Rp10.000-Rp36.000)."),
        # Sapaan singkat & informal
        ("Percakapan dan Bantuan Chatbot", "hai", "Hai! Selamat datang di Kedai Kopi Starbud. Ada yang bisa dibantu soal menu, harga, lokasi, promo, atau fasilitas?"),
        ("Percakapan dan Bantuan Chatbot", "hi", "Hi! Selamat datang di Starbud. Silakan tanyakan seputar menu, harga, alamat, jam buka, atau layanan kami."),
        ("Percakapan dan Bantuan Chatbot", "hey", "Hey! Selamat datang di Kedai Kopi Starbud. Mau tanya tentang menu, lokasi, atau layanan apa hari ini?"),
        ("Percakapan dan Bantuan Chatbot", "p", "Halo! Selamat datang di Kedai Kopi Starbud. Ada yang bisa saya bantu seputar menu, harga, lokasi, atau layanan Starbud?"),
        # Crowded hours & custom notes
        ("Lokasi dan Jam Operasional", "Kapan waktu paling ramai dan waktu santai di Starbud?", "Hari kerja ramai pada pukul 07.00-08.00 dan sekitar pukul 12.00 WITA; akhir pekan ramai pukul 10.00-13.00 WITA. Waktu yang lebih santai biasanya sore hari kerja pukul 15.00-17.00 WITA."),
        ("Pemesanan dan Layanan", "Catatan pesanan apa saja yang bisa diminta?", "Kamu bisa menambahkan catatan pesanan seperti: Dibungkus, Es sedikit, Extra panas, Gula dipisah, Kurang manis, Matang banget, Sambal dipisah, Tanpa cabai, atau Tanpa gula."),
        # Keluhan & Masukan (for 5-intent routing & complaint escalation)
        ("Keluhan dan Masukan", "Pesanan kopi saya datangnya lama banget", "Mohon maaf atas ketidaknyamanannya. Keluhan terkait waktu tunggu pesanan akan kami teruskan ke tim/pemilik Starbud agar segera ditindaklanjuti."),
        ("Keluhan dan Masukan", "Kopi susu yang saya pesan terlalu manis dan kurang panas", "Mohon maaf atas ketidaksesuaian rasa pesananmu. Silakan sampaikan langsung ke staf di kedai agar bisa dibantu penyesuaiannya, dan masukan ini kami catat untuk pemilik Starbud."),
        ("Keluhan dan Masukan", "Wi-Fi di kedai hari ini lambat dan putus-putus", "Mohon maaf atas kendala koneksi Wi-Fi yang kamu alami. Laporan ini akan diteruskan kepada pengelola kedai Starbud untuk segera diperiksa."),
        ("Keluhan dan Masukan", "Meja di sebelah kotor dan belum dibersihkan", "Mohon maaf atas ketidaknyamanan kebersihan meja. Kamu bisa memberitahu staf di lokasi untuk pembersihan segera, dan masukan ini juga kami catat untuk evaluasi layanan Starbud."),
        ("Keluhan dan Masukan", "Saya salah dapat pesanan, pesan Kopi Susu Es tapi dikasih panas", "Mohon maaf atas kekeliruan pesanan tersebut. Silakan langsung tunjukkan ke kasir/peracik Starbud agar segera diganti sesuai pesananmu."),
        ("Keluhan dan Masukan", "Pelayanannya kurang ramah dan antreannya membingungkan", "Terima kasih atas masukannya dan mohon maaf atas pengalaman yang kurang berkenan. Keluhan ini akan diteruskan kepada pemilik Kedai Kopi Starbud sebagai bahan perbaikan layanan."),
        ("Keluhan dan Masukan", "Colokan di dekat meja saya tidak berfungsi", "Mohon maaf atas kendala colokan listriknya. Kamu dapat meminta bantuan staf kedai untuk pindah ke titik stopkontak lain yang aktif, dan laporan ini kami teruskan ke pengelola."),
        ("Keluhan dan Masukan", "Pisang gorengnya sudah dingin waktu disajikan", "Mohon maaf atas penyajian makanan yang kurang hangat. Masukanmu sangat berarti dan akan kami sampaikan ke pihak dapur/pemilik Starbud."),
        ("Keluhan dan Masukan", "Harga di struk terasa beda dengan perkiraan saya", "Mohon maaf atas kebingungannya. Kamu bisa mengonfirmasi rincian harga langsung dengan kasir Starbud sesuai daftar harga resmi (Rp10.000-Rp36.000) atau menyampaikan keluhan ini ke pengelola."),
        ("Keluhan dan Masukan", "Saya kecewa pesanan takeaway saya tumpah di jalan", "Mohon maaf atas kejadian kurang menyenangkan tersebut. Masukan mengenai pengemasan pesanan takeaway/pesan antar ini akan kami teruskan ke tim Starbud untuk perbaikan kemasan."),
        ("Keluhan dan Masukan", "Kopi hitam yang saya pesan rasanya terlalu pahit dan agak gosong", "Mohon maaf atas pengalaman rasa yang kurang sesuai. Kamu bisa meminta bantuan staf kedai, dan masukan terkait racikan ini kami teruskan kepada pengelola Starbud."),
        ("Keluhan dan Masukan", "Minuman teh es saya kurang dingin karena es batunya sedikit sekali", "Mohon maaf atas ketidaknyamanannya. Silakan sampaikan ke peracik di kedai untuk penambahan es, dan masukan ini kami catat untuk tim Starbud."),
        ("Keluhan dan Masukan", "Roti bakar srikaya yang saya terima agak gosong pinggirannya", "Mohon maaf atas kualitas penyajian Roti Bakar Srikaya tersebut. Silakan informasikan langsung ke staf kedai agar segera ditangani."),
        ("Keluhan dan Masukan", "Siomay gorengnya terasa masih agak dingin di bagian dalam", "Mohon maaf atas penyajian Siomay Goreng yang kurang maksimal. Masukan ini kami teruskan kepada tim dapur dan pemilik Starbud."),
        ("Keluhan dan Masukan", "Saya sudah menunggu hampir setengah jam tapi pesanan belum keluar", "Mohon maaf sekali atas waktu tunggu yang terlalu lama. Keluhan ini akan kami teruskan ke pengelola Starbud agar pelayanan lebih cepat."),
        ("Keluhan dan Masukan", "Pesanan pesan antar saya datang terlambat dari perkiraan", "Mohon maaf atas keterlambatan pengantaran pesanan Anda. Laporan ini kami teruskan kepada tim Starbud untuk evaluasi layanan pesan antar."),
        ("Keluhan dan Masukan", "Meja dan kursi di area dalam terasa lengket dan kurang rapi", "Mohon maaf atas kondisi kebersihan meja. Kamu dapat memberitahu staf di lokasi untuk segera dibersihkan, dan masukan ini kami catat."),
        ("Keluhan dan Masukan", "Toilet di kedai tadi airnya sempat habis dan lantainya basah", "Mohon maaf atas ketidaknyamanan fasilitas toilet tersebut. Keluhan ini kami teruskan segera ke tim kebersihan/pemilik Starbud."),
        ("Keluhan dan Masukan", "Tempat parkir agak semrawut saat jam ramai pagi tadi", "Terima kasih atas masukannya dan mohon maaf atas kendala parkir saat jam padat. Masukan ini kami teruskan kepada pengelola Starbud."),
        ("Keluhan dan Masukan", "Mesin QRIS sempat error waktu saya mau bayar tadi", "Mohon maaf atas kendala pembayaran QRIS yang sempat terjadi. Masukan teknis ini kami teruskan ke pemilik Starbud, dan alternatif pembayaran lain (Debit/Transfer/Tunai) juga tersedia."),
        ("Keluhan dan Masukan", "Saya mau komplain tentang pelayanan kasir yang kurang responsif", "Mohon maaf atas pengalaman pelayanan yang kurang berkenan. Komplain Anda kami catat dan diteruskan kepada pemilik Kedai Kopi Starbud."),
        ("Keluhan dan Masukan", "Milo es yang dibungkus rasanya terlalu encer", "Mohon maaf atas rasa Milo Es yang kurang pas. Masukan mengenai takaran racikan ini kami sampaikan ke tim peracik Starbud."),
        ("Keluhan dan Masukan", "Suasana di dekat meja kasir agak bising sehingga susah fokus kerja", "Terima kasih atas masukannya, mohon maaf jika kenyamanan bekerja sempat terganggu. Keluhan ini kami sampaikan ke pengelola Starbud."),
        ("Keluhan dan Masukan", "Saya pesan tanpa gula tapi minuman yang datang masih manis sekali", "Mohon maaf atas kesalahan catatan pesanan tersebut. Silakan konfirmasi ke staf Starbud untuk penggantian sesuai catatan tanpa gula."),
        ("Keluhan dan Masukan", "Kemasan tahu bakso bocor dan sambalnya berantakan", "Mohon maaf atas kondisi kemasan pesanan yang kurang rapi. Masukan ini kami teruskan kepada tim Starbud."),
        ("Keluhan dan Masukan", "Aplikasi atau website susah dibuka saat mau lihat menu", "Mohon maaf atas kendala akses informasi tersebut. Masukan teknis ini akan kami teruskan kepada tim pengelola Starbud."),
        ("Keluhan dan Masukan", "Kopi telur yang disajikan baunya masih agak amis", "Mohon maaf atas ketidaknyamanan rasa Kopi Telur yang Anda terima. Keluhan ini sangat penting dan akan kami sampaikan ke peracik/pemilik Starbud."),
        ("Keluhan dan Masukan", "Pesan sambal dipisah tapi malah dicampur langsung ke singkong goreng", "Mohon maaf atas ketidaksesuaian catatan pesanan 'Sambal dipisah'. Silakan laporkan ke staf kedai atau kasir agar segera dibantu."),
        ("Keluhan dan Masukan", "Ada kendala saat saya melakukan reservasi tempat kemarin", "Mohon maaf atas kendala reservasi yang Anda alami. Keluhan ini kami teruskan kepada pemilik Starbud agar proses reservasi lebih baik."),
        ("Keluhan dan Masukan", "Minuman jeruk hangatnya terlalu asam bagi saya", "Mohon maaf atas rasa Jeruk Hangat yang kurang cocok di lidah Anda. Masukan ini kami catat untuk tim peracik Starbud."),
        ("Keluhan dan Masukan", "Saya kecewa karena menu favorit saya sudah habis padahal baru siang", "Mohon maaf atas kekecewaannya karena stok menu habis lebih awal. Masukan mengenai ketersediaan stok ini kami teruskan ke pemilik Starbud."),
        ("Keluhan dan Masukan", "Wifi putus nyambung terus waktu saya lagi meeting online", "Mohon maaf atas gangguan koneksi Wi-Fi saat Anda bekerja. Laporan ini kami teruskan kepada pengelola Starbud untuk pengecekan jaringan."),
        ("Keluhan dan Masukan", "Lapor kak, pempek yang saya pesan porsinya terasa kurang hangat", "Mohon maaf atas penyajian Pempek yang kurang hangat. Masukan Anda akan segera kami sampaikan kepada tim dapur Starbud."),
        ("Keluhan dan Masukan", "Ada keluhan nih, staf lupa kasih sedotan untuk pesanan bawa pulang", "Mohon maaf atas kelalaian kelengkapan pesanan takeaway Anda. Masukan ini kami catat untuk tim Starbud."),
    ]

    existing_norm_qs = set(df["Pertanyaan"].astype(str).apply(lambda x: normalize_text(x, remove_fillers=False)))
    added_rows = []
    for kat, q_new, a_new in new_rows:
        q_norm = normalize_text(q_new, remove_fillers=False)
        if q_norm in existing_norm_qs:
            continue
        existing_norm_qs.add(q_norm)
        added_rows.append(
            {
                "ID": next_id,
                "Kategori": kat,
                "Pertanyaan": q_new,
                "Jawaban": a_new,
            }
        )
        changelog.append(
            {
                "id": next_id,
                "action": "added",
                "kategori": kat,
                "pertanyaan": q_new,
                "reason": "Penambahan data terverifikasi (promo/pembayaran/delivery/keyword/keluhan)",
            }
        )
        next_id += 1

    if added_rows:
        df = pd.concat([df, pd.DataFrame(added_rows)], ignore_index=True)

    # Deduplicate exact normalized questions (keeping first/most authoritative occurrence)
    df["clean_text"] = df["Pertanyaan"].astype(str).apply(normalize_text)
    df["norm_exact"] = df["Pertanyaan"].astype(str).str.lower().str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["norm_exact"], keep="first").reset_index(drop=True)
    removed_dups = before_dedup - len(df)

    df["Intent_Operasional"] = df["Kategori"].map(CATEGORY_TO_INTENT).fillna("informasi_bisnis")
    # Refine intent mapping for cross-cutting questions (rating/reviews -> informasi_bisnis; menu counts -> produk_menu)
    for idx, row in df.iterrows():
        ql = str(row["Pertanyaan"]).lower()
        kat = str(row["Kategori"])
        if kat == "Rating dan Kisaran Harga" and any(
            kw in ql for kw in ["rating", "bintang", "ulasan", "review", "penilaian"]
        ):
            df.at[idx, "Intent_Operasional"] = "informasi_bisnis"
        elif kat == "Profil dan Informasi Starbud" and any(
            kw in ql for kw in ["menu", "makanan", "minuman", "non-kopi"]
        ) and "konsep" not in ql and "garis besar" not in ql and "jualnya apa" not in ql:
            df.at[idx, "Intent_Operasional"] = "produk_menu"

    df["template_group"] = [
        _compute_template_group(q, a) for q, a in zip(df["Pertanyaan"], df["Jawaban"])
    ]
    df = df.drop(columns=["norm_exact"])

    # Save processed outputs
    kb_path = output_dir / "knowledge_base.json"
    kb_path.write_text(json.dumps(kb, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / "dataset_chatbot_synced.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    changelog_summary = {
        "source_file": str(excel_path.name),
        "total_rows_final": int(len(df)),
        "updated_rows_count": sum(1 for c in changelog if c["action"] == "updated"),
        "added_rows_count": sum(1 for c in changelog if c["action"] == "added"),
        "removed_exact_duplicates": int(removed_dups),
        "changes": changelog,
    }
    (output_dir / "dataset_audit_changelog.json").write_text(
        json.dumps(changelog_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, kb, changelog


if __name__ == "__main__":
    df_out, kb_out, log_out = sync_and_audit_dataset()
    print(f"Synced dataset: {len(df_out)} rows | Changes logged: {len(log_out)}")
    print("Operational Intent distribution:\n", df_out["Intent_Operasional"].value_counts())
