"""Tests for Intent Classification (including OOD non-forcing) and Sentiment Analysis."""

from src.intent.classifier import IntentClassifier
from src.pipeline.ood_detector import check_out_of_domain
from src.sentiment.analyzer import SentimentAnalyzer


def test_intent_classification_in_domain():
    clf = IntentClassifier()
    res_prod = clf.predict("Berapa harga Kopi Telur 2 Telur?")
    assert res_prod["raw_intent"] == "produk_menu"

    res_loc = clf.predict("Di mana alamat lengkap kedai Starbud?")
    assert res_loc["raw_intent"] == "informasi_bisnis"

    res_ord = clf.predict("Apakah bisa bayar pakai QRIS dan pesan antar?")
    assert res_ord["raw_intent"] == "pemesanan_layanan"

    res_comp = clf.predict("Pesanan kopi saya lama banget dan tumpah di jalan")
    assert res_comp["raw_intent"] == "keluhan"


def test_ood_queries_are_detected_not_forced():
    for q in ["siapa presiden indonesia sekarang", "tuliskan kode python sorting", "berapa hasil 45 * 12"]:
        ood = check_out_of_domain(q)
        assert ood["is_ood"] is True


def test_sentiment_analyzer_outputs_valid_classes():
    sa = SentimentAnalyzer()
    pos = sa.predict("Kopinya enak banget, pelayanannya ramah dan tempatnya nyaman!")
    assert pos["sentiment"] == "Positif"
    assert pos["confidence"] > 0.5

    neg = sa.predict("Kecewa banget, kopi dingin, pelayanannya lambat dan kotor.")
    assert neg["sentiment"] == "Negatif"
    assert neg["confidence"] > 0.5
