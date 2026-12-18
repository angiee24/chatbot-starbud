"""Deterministic fast routing for greetings, single keywords, and short canonical intents."""

from __future__ import annotations

from typing import Any

from src.preprocessing.dataset_sync import OFFICIAL_ADDRESS

SINGLE_KEYWORD_ROUTES: dict[str, dict[str, Any]] = {
    # Greetings & Acknowledgements
    "p": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Halo! Selamat datang di Kedai Kopi Starbud. Ada yang bisa saya bantu seputar "
            "menu, harga, alamat, jam buka, fasilitas, promo, atau pemesanan?"
        ),
    },
    "halo": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Halo! Selamat datang di Kedai Kopi Starbud Samarinda. Mau tanya soal menu, "
            "harga, lokasi, fasilitas, atau layanan apa hari ini?"
        ),
    },
    "hai": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Hai! Selamat datang di Kedai Kopi Starbud. Silakan tanyakan seputar menu, "
            "harga, alamat, jam operasional, promo, atau fasilitas kedai."
        ),
    },
    "hi": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Hi! Selamat datang di Kedai Kopi Starbud. Ada informasi menu, harga, lokasi, "
            "atau layanan yang ingin kamu ketahui?"
        ),
    },
    "hey": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Hey! Selamat datang di Kedai Kopi Starbud. Ada yang bisa saya bantu hari ini?"
        ),
    },
    "hello": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": (
            "Hello! Selamat datang di Kedai Kopi Starbud. Silakan tanyakan menu, harga, "
            "lokasi, atau jam buka kami."
        ),
    },
    "terima kasih": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": "Sama-sama! Senang bisa membantu memberikan informasi seputar Kedai Kopi Starbud.",
    },
    "oke": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": "Siap! Jika ada pertanyaan lain seputar Starbud, silakan beri tahu ya.",
    },
    "sip": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": "Siap! Kabari saja jika kamu butuh info menu, harga, atau lokasi Starbud.",
    },
    "mantap": {
        "intent": "sapaan_bantuan",
        "kategori": "Percakapan dan Bantuan Chatbot",
        "answer": "Terima kasih! Semoga harimu menyenangkan bersama Kedai Kopi Starbud.",
    },
    # Single-keyword business & menu shortcuts
    "lokasi": {
        "intent": "informasi_bisnis",
        "kategori": "Lokasi dan Jam Operasional",
        "answer": (
            f"Kedai Kopi Starbud berlokasi di {OFFICIAL_ADDRESS}. "
            "Buka setiap hari pukul 06.00 - 17.00 WITA."
        ),
    },
    "alamat": {
        "intent": "informasi_bisnis",
        "kategori": "Lokasi dan Jam Operasional",
        "answer": (
            f"Alamat resmi Starbud: {OFFICIAL_ADDRESS}. "
            "Jam operasional setiap hari pukul 06.00 - 17.00 WITA."
        ),
    },
    "wifi": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": (
            "Ya, Starbud menyediakan Free Wi-Fi gratis, colokan listrik (stopkontak), "
            "toilet bersih, dan parkiran luas sehingga nyaman untuk nongkrong maupun kerja (WFC)."
        ),
    },
    "internet": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": (
            "Ya, tersedia fasilitas Free Wi-Fi gratis di Kedai Kopi Starbud untuk mendukung "
            "aktivitas internetan, kuliah online, maupun kerja (WFC)."
        ),
    },
    "fasilitas": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": (
            "Fasilitas resmi Kedai Kopi Starbud meliputi: Free Wi-Fi, colokan listrik (stopkontak), "
            "toilet bersih, dan parkiran luas untuk motor maupun mobil."
        ),
    },
    "colokan": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": (
            "Ya, tersedia banyak colokan listrik (stopkontak) di area kedai Starbud "
            "untuk mengisi daya HP atau laptop pengunjung."
        ),
    },
    "toilet": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": "Ya, Starbud menyediakan fasilitas toilet yang bersih untuk pengunjung.",
    },
    "parkir": {
        "intent": "informasi_bisnis",
        "kategori": "Fasilitas dan Kenyamanan",
        "answer": (
            "Starbud menyediakan area parkiran luas dan memadai untuk kendaraan roda dua (motor) "
            "maupun roda empat (mobil) di kawasan Citra Niaga."
        ),
    },
    "promo": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": (
            "Starbud memiliki promo diskon 10% pada periode atau transaksi tertentu. "
            "Untuk syarat dan ketentuan yang berlaku, silakan konfirmasi langsung di kedai."
        ),
    },
    "diskon": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": (
            "Tersedia promo diskon 10% pada periode atau transaksi tertentu di Starbud. "
            "Silakan tanyakan detail ketentuannya langsung kepada staf kedai."
        ),
    },
    "qris": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": "Ya, Starbud menerima pembayaran melalui QRIS, Debit, Transfer, dan Tunai.",
    },
    "pembayaran": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": "Metode pembayaran yang tersedia di Starbud adalah Debit, QRIS, Transfer, dan Tunai.",
    },
    "debit": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": "Ya, pembayaran menggunakan kartu Debit tersedia di Starbud (selain QRIS, Transfer, dan Tunai).",
    },
    "delivery": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": (
            "Ya, Starbud melayani pesan antar (delivery), makan di tempat (dine-in), "
            "dan bawa pulang (takeaway)."
        ),
    },
    "pesan antar": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": (
            "Ya, Starbud melayani pesan antar (delivery), selain dine-in dan takeaway."
        ),
    },
    "takeaway": {
        "intent": "pemesanan_layanan",
        "kategori": "Pemesanan dan Layanan",
        "answer": "Ya, Starbud melayani pesanan dibawa pulang (takeaway / dibungkus).",
    },
    "menu": {
        "intent": "produk_menu",
        "kategori": "Daftar dan Kategori Menu",
        "answer": (
            "Starbud memiliki 33 varian produk dalam 5 kategori (Rp10.000-Rp36.000): "
            "Kopi (Kopi Hitam Ori, Kopi Susu, Kopi Telur), Teh (Teh Panas/Es, Teh Susu, Lemon Tea Es, Ci Wa Cing), "
            "Milo (Milo Panas/Es, Es Melon You C), Jeruk (Es Jeruk, Jeruk Hangat), serta Makanan "
            "(Roti Bakar Srikaya, Roti Telur, Telur 1/2 Matang, Siomay Rebus/Goreng, Pisang Goreng, "
            "Pisang Keju, Tahu Bakso, Pempek, dan Singkong Goreng)."
        ),
    },
    "makanan": {
        "intent": "produk_menu",
        "kategori": "Informasi Menu Makanan",
        "answer": (
            "Menu makanan Starbud (Rp10.000-Rp25.000): Telur 1/2 Matang (Rp10.000), "
            "Roti Bakar Srikaya (Rp18.000), Roti Telur (Rp18.000), Siomay Rebus/Goreng (Rp20.000), "
            "Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), "
            "Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."
        ),
    },
    "minuman": {
        "intent": "produk_menu",
        "kategori": "Daftar dan Kategori Menu",
        "answer": (
            "Starbud menyediakan minuman dalam 4 kategori (Rp10.000-Rp36.000): "
            "Kopi (Kopi Hitam Ori, Kopi Susu, Kopi Telur), Teh (Teh Panas/Es, Teh Susu, Lemon Tea Es, Ci Wa Cing), "
            "Milo (Milo Panas/Es, Es Melon You C), dan Jeruk (Es Jeruk, Jeruk Hangat)."
        ),
    },
    "jam buka": {
        "intent": "informasi_bisnis",
        "kategori": "Lokasi dan Jam Operasional",
        "answer": "Starbud buka setiap hari (Senin-Minggu) pukul 06.00 - 17.00 WITA.",
    },
    "lapar": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Kalau lagi lapar, di Starbud tersedia pilihan makanan seperti Roti Bakar Srikaya (Rp18.000), "
            "Roti Telur (Rp18.000), Telur 1/2 Matang (Rp10.000), Siomay Rebus/Goreng (Rp20.000), "
            "Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), "
            "Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."
        ),
    },
    "laper": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Kalau lagi laper, di Starbud tersedia pilihan makanan seperti Roti Bakar Srikaya (Rp18.000), "
            "Roti Telur (Rp18.000), Telur 1/2 Matang (Rp10.000), Siomay Rebus/Goreng (Rp20.000), "
            "Tahu Bakso (Rp20.000), Pisang Goreng (Rp22.000), Singkong Goreng (Rp22.000), "
            "Pisang Keju (Rp25.000), dan Pempek (Rp25.000)."
        ),
    },
    "haus": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Kalau lagi haus, Starbud punya minuman segar seperti Kopi Susu Es (Rp25.000), "
            "Kopi Hitam Ori Es (Rp22.000), Teh Es (Rp12.000), Lemon Tea Es (Rp15.000), "
            "Es Jeruk (Rp15.000), Milo Es (Rp17.000), dan Es Melon You C (Rp17.000)."
        ),
    },
    "aus": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Kalau lagi haus, Starbud punya minuman segar seperti Kopi Susu Es (Rp25.000), "
            "Kopi Hitam Ori Es (Rp22.000), Teh Es (Rp12.000), Lemon Tea Es (Rp15.000), "
            "Es Jeruk (Rp15.000), Milo Es (Rp17.000), dan Es Melon You C (Rp17.000)."
        ),
    },
    "rekomendasi menu": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Menu favorit dan best seller di Starbud antara lain: Kopi Hitam Ori (Rp20.000-Rp22.000), "
            "Kopi Susu (Rp23.000-Rp25.000), Kopi Telur (Rp30.000-Rp36.000), Roti Bakar Srikaya (Rp18.000), "
            "Pisang Goreng (Rp22.000), dan Pisang Keju (Rp25.000)."
        ),
    },
    "menu best seller": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Menu best seller Starbud adalah Kopi Hitam Ori (Kecil/Besar/Es), Kopi Susu (Kecil/Besar/Es), "
            "Roti Bakar Srikaya (Rp18.000), dan Pisang Goreng (Rp22.000). Favorit lainnya termasuk Kopi Telur, Teh Es, Es Jeruk, dan Pisang Keju."
        ),
    },
    "apa menu best seller di starbud": {
        "intent": "produk_menu",
        "kategori": "Rekomendasi Menu",
        "answer": (
            "Menu best seller Starbud adalah Kopi Hitam Ori (Kecil/Besar/Es), Kopi Susu (Kecil/Besar/Es), "
            "Roti Bakar Srikaya (Rp18.000), dan Pisang Goreng (Rp22.000). Favorit lainnya termasuk Kopi Telur, Teh Es, Es Jeruk, dan Pisang Keju."
        ),
    },
}


def try_deterministic_route(normalized_query: str) -> dict[str, Any] | None:
    """Return a deterministic route match for greetings and single-keyword queries."""
    if not normalized_query:
        return None
    if normalized_query in SINGLE_KEYWORD_ROUTES:
        return SINGLE_KEYWORD_ROUTES[normalized_query]
    if normalized_query in {"selamat pagi", "selamat siang", "selamat sore", "selamat malam", "pagi", "siang", "sore", "malam"}:
        return SINGLE_KEYWORD_ROUTES["halo"]
    return None
