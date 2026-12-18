"""Tests verifying dataset synchronization and zero contradiction with business profile."""

import json
import pandas as pd

from src.config import PROCESSED_DATA_DIR


def test_knowledge_base_official_facts():
    kb = json.loads((PROCESSED_DATA_DIR / "knowledge_base.json").read_text(encoding="utf-8"))
    assert "Jl. Niaga Utara" in kb["official_address"]
    assert "Samarinda Kota" in kb["official_address"]
    assert kb["owner"] == "Budy Rustan"
    assert set(kb["payment_methods"]) == {"Debit", "QRIS", "Transfer", "Tunai"}
    assert "10%" in kb["promo_info"]
    assert len(kb["catalog"]) == 33
    names = {item["nama_produk"] for item in kb["catalog"]}
    assert "Pempek" in names


def test_synced_dataset_no_stale_contradictions():
    df = pd.read_csv(PROCESSED_DATA_DIR / "dataset_chatbot_synced.csv")
    answers = df["Jawaban"].astype(str)
    assert answers.str.contains("cek kanal resmi", case=False).sum() == 0
    assert answers.str.contains("Pempek tidak", case=False).sum() == 0
    assert answers.str.contains("pesan antar belum", case=False).sum() == 0
    assert answers.str.contains("QRIS belum", case=False).sum() == 0
    assert answers.str.contains("21 menu", case=False).sum() == 0
    assert set(["produk_menu", "pemesanan_layanan", "informasi_bisnis", "keluhan", "sapaan_bantuan"]).issubset(
        set(df["Intent_Operasional"].unique())
    )
