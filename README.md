# Starbud AI

Sistem AI untuk UMKM **Kedai Kopi Starbud** (Samarinda, Kalimantan Timur) yang terdiri dari dua layanan REST API berbasis FastAPI:

1. **Chatbot, Intent, Sentiment & RAG API** (`src/api/app.py`, `api_chatbot.py`) — menggunakan **Local Open-Source LLM (`Qwen/Qwen2.5-1.5B-Instruct`)**, **Hybrid RAG (FAISS + `intfloat/multilingual-e5-small` + TF-IDF)**, **Intent Classification**, dan **Sentiment Analysis**.
2. **AI Generate Ide Konten API** (`ai-generate-ide-konten/app/main.py`) — menggunakan **Gemini Multimodal (`gemini-3.5-flash-lite`)** untuk menghasilkan caption dan ide konten promosi dari foto produk.

> **Google Colab Notebooks:**
> - Chatbot, Intent, Sentiment & RAG: [Colab Chatbot Starbud](https://colab.research.google.com/drive/1CczcE4s3q78Td5ACDCa6jSDeZRcUXhc1#scrollTo=jZL-uY51CrFe) (file lokal: [Chatbot_Starbud (4).ipynb](Chatbot_Starbud%20(4).ipynb))
> - AI Generate Ide Konten: [Colab Generate Ide Konten](https://colab.research.google.com/drive/1z2aAYrFvZEPln98IKlA8pk5DT01o3M5d#scrollTo=WqlvsL3RSnGT)

---

## Ringkasan Masalah & Solusi

- **Masalah UMKM**: Pertanyaan pelanggan yang berulang (menu, harga, varian, alamat, jam buka, Wi-Fi/colokan, metode pembayaran, pesan antar, promo diskon 10%), inkonsistensi data QA lama dengan profil resmi kedai, serta kebutuhan membuat konten promosi secara cepat.
- **Ruang Lingkup Data**: Profil resmi kedai (pemilik Budy Rustan, IG `@star.budcoffe`, rating 4,7/5), alamat (`Jl. Niaga Utara, Pelabuhan, Kec. Samarinda Kota, Kota Samarinda, Kalimantan Timur 75242`), jam buka (`06.00 - 17.00 WITA`), 33 varian produk (`Rp10.000 - Rp36.000`), fasilitas, layanan, pembayaran (`QRIS`, `Debit`, `Transfer`, `Tunai`), pesan antar/takeaway, dan promo diskon 10%.
- **Batasan**: Chatbot tidak memproses transaksi pembayaran/reservasi otomatis, tidak mengecek stok harian real-time, dan tidak mengarang syarat promo atau layanan yang tidak ada di data resmi.

---

## Arsitektur Sistem

```text
User / Web / Telegram / WhatsApp
        │
        ▼
  FastAPI REST API (Swagger: /docs)
        │
        ├──► /api/v1/chat ──► Preprocessing & Guardrail (OOD Check)
        │                          │
        │                          ├──► Deterministic Routing (sapaan, keyword tunggal)
        │                          ├──► Intent Classifier (5 kelas)
        │                          │       └── keluhan -> eskalasi pemilik
        │                          └──► Hybrid RAG (FAISS + TF-IDF)
        │                                  └── Qwen2.5-1.5B-Instruct (jika perlu)
        │                                  └── Grounding Validator
        │
        ├──► /api/v1/intent ────► LinearSVC (TF-IDF char+word)
        ├──► /api/v1/sentiment ─► LinearSVC (IndoNLU SmSA)
        └──► /api/v1/content-ideas/generate (ai-generate-ide-konten)
                                 └── Gemini Multimodal (gemini-3.5-flash-lite)
```

---

## Dataset & Preprocessing

| Sumber | Jenis | Keterangan |
|---|---|---|
| `Dataset_Chatbot_Starbud_Final_v2.xlsx` | Data Internal | `Profil_dan_FAQ_Starbud` & `Katalog_Menu_Starbud` (33 produk `P001–P033`). |
| `data/processed/dataset_chatbot_synced.csv` | Data Terproses | 1.321 baris QA hasil audit & sinkronisasi fakta (132 perbaikan/penambahan dari data awal). |
| **IndoNLU SmSA** (`smsa_doc-sentiment-prosa`) | Data Publik | Wilie et al. (2020), MIT License (`train`: 11.000, `val`: 1.260, `test`: 500) untuk sentiment analysis. |

**Tahapan Preprocessing**:
- Normalisasi huruf kecil, pembersihan karakter berlebih, dan normalisasi slang/typo umum (`dmn`, `brp`, `wi-fi`, `ga`, `gak`, `p`).
- Deduplikasi berbasis teks terbersihkan dan *stratified train-test split* agar distribusi kelas tetap terjaga tanpa *data leakage*.

---

## Evaluasi & Perbandingan Model

### 1. Intent Classification (5 Kelas)
Kelas: `informasi_bisnis`, `produk_menu`, `pemesanan_layanan`, `keluhan_masukan`, `sapaan_bantuan`.
- Penanganan *imbalance*: `class_weight='balanced'` + *stratified split* (oversampling tidak dilakukan sebelum split).
- Model terbaik: **LinearSVC (TF-IDF word+char n-gram, `C=1.0`)** — dipilih karena F1-score tertinggi dan latensi inferensi sangat rendah dibanding Logistic Regression / MultinomialNB.

### 2. Sentiment Analysis
- Dilatih pada **IndoNLU SmSA** dengan label `positif` dan `negatif` (serta dukungan `netral`/skoring probabilitas).
- Model: **LinearSVC (TF-IDF)** disimpan di `models/sentiment_pipeline.pkl`.
- Keterbatasan: Data latih berasal dari domain ulasan umum Indonesia (bukan ulasan spesifik pelanggan Starbud), sehingga berpotensi mengalami *domain shift*.

### 3. Hybrid RAG & Out-of-Domain (OOD)
- **Retrieval**: Gabungan FAISS (`intfloat/multilingual-e5-small`) + TF-IDF *reranking*.
- **Generation**: `Qwen/Qwen2.5-1.5B-Instruct` lokal dengan *structured prompt* dan *Grounding Validator* (memastikan harga/nama menu tidak dikarang di luar konteks).
- **OOD Protection**: Diuji pada **15 pertanyaan di luar domain** (politik, saham, coding, medis/obat, resep umum, cuaca, dll.) dan **100% (15/15) ditolak sopan** oleh guardrail.

---

## Daftar Endpoint API

### A. Chatbot, Intent & Sentiment API (`d:\chatbot-starbud`)
| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | Status server & kesiapan model |
| `GET` | `/api/v1/faq-templates` | Daftar tombol topik cepat FAQ |
| `GET` | `/api/v1/menu` | Data menu & profil resmi Starbud |
| `POST` | `/api/v1/chat` | Chat utama (`{"pertanyaan": "..."}`) |
| `POST` | `/api/v1/intent` | Prediksi intent teks |
| `POST` | `/api/v1/sentiment` | Analisis sentimen 1 ulasan |
| `POST` | `/api/v1/sentiment/batch` | Analisis sentimen banyak ulasan |
| `POST` | `/api/v1/webhook/telegram` | Webhook integrasi Bot Telegram |
| `GET`/`POST` | `/api/v1/webhook/whatsapp` | Verifikasi & webhook WhatsApp Cloud API |

### B. AI Generate Ide Konten API (`d:\chatbot-starbud\ai-generate-ide-konten`)
| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | Status layanan & konfigurasi `GEMINI_API_KEY` |
| `POST` | `/api/v1/content-ideas/generate` | Upload gambar produk (`multipart/form-data`, field `image`) untuk generate caption/ide konten via `gemini-3.5-flash-lite` |

---

## Cara Menjalankan

### 1. Chatbot & NLP API
```powershell
cd d:\chatbot-starbud
pip install -r requirements.txt

# Jalankan unit & API tests
python -m pytest -v

# Jalankan server FastAPI
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Dokumentasi Swagger UI: `http://127.0.0.1:8000/docs`

### 2. AI Generate Ide Konten API
```powershell
cd d:\chatbot-starbud\ai-generate-ide-konten
pip install -r requirements.txt
# Pastikan GEMINI_API_KEY sudah diisi di file .env
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```
Dokumentasi Swagger UI: `http://127.0.0.1:8001/docs`

---

## Resource & Keterbatasan

- **Hardware Uji**: NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), RAM 20 GB, Windows, Python 3.10.
- **Konsumsi Memori**: `multilingual-e5-small` (~470 MB RAM, CPU); `Qwen2.5-1.5B-Instruct` FP16 (~3,1 GB VRAM). Untuk mode ringan tanpa GPU, set `STARBUD_USE_LLM=false`.
- **Keterbatasan**: Belum terhubung ke sistem kasir/stok real-time; integrasi live WhatsApp/Telegram membutuhkan token/webhook aktif (seperti `TELEGRAM_BOT_TOKEN` + `ngrok` untuk testing lokal).

## Referensi & Lisensi
- **IndoNLU SmSA** — Wilie et al. (2020), MIT License.
- **Multilingual E5** — Wang et al. (2024), MIT License.
- **Qwen2.5-1.5B-Instruct** — Qwen Team (2024), Apache 2.0 License.
- **FAISS** — Meta AI, MIT License.
