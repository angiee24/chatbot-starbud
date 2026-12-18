"""Tests for Hybrid FAISS Retrieval, Grounding Validator, OOD Protection (>=10), and Regression."""

from src.evaluation.benchmark import OOD_TEST_QUERIES
from src.generation.validator import validate_grounded_response
from src.pipeline.chatbot_service import StarbudChatbotService


def test_grounding_validator_catches_hallucinated_prices():
    ctx = [{"text": "Pempek Rp25.000", "answer": "Harga Pempek Rp25.000."}]
    ok = validate_grounded_response("Harga Pempek adalah Rp25.000.", ctx)
    assert ok["valid"] is True

    bad = validate_grounded_response("Harga Pempek adalah Rp99.000.", ctx)
    assert bad["valid"] is False
    assert "ungrounded_price" in bad["reason"]


def test_ood_protection_minimum_10_queries():
    svc = StarbudChatbotService(use_llm=False)
    assert len(OOD_TEST_QUERIES) >= 10
    for q in OOD_TEST_QUERIES + [
        "aku sakit perut, rekomendasi obat",
        "rekomendasi",
        "apakah starbud memiliki saham",
        "starbud pilih presiden siapa",
        "starbud ada kucing g",
        "starbud ada kucing?",
        "apakah starbud memiliki kucin",
        "starbud memiliki kucing gak",
        "starbud punya kolam renang?",
        "siapa itu angi",
        "harga mobil avanza berapa?",
    ]:
        res = svc.answer(q, use_llm_override=False)
        assert res["status"] == "out_of_domain", f"Failed OOD check for: {q}"
        assert res["intent"] == "out_of_domain"


def test_business_regression_and_single_keywords():
    svc = StarbudChatbotService(use_llm=False)

    checks = [
        ("halo", ["halo", "starbud"]),
        ("p", ["halo", "starbud"]),
        ("lapar", ["roti bakar", "pisang goreng", "pempek"]),
        ("haus", ["kopi", "teh", "es jeruk"]),
        ("apa itu starbud?", ["starbud", "kayu bakar"]),
        ("siapa itu budy?", ["budy rustan"]),
        ("lokasi", ["niaga utara"]),
        ("starbud dimana", ["niaga utara"]),
        ("apakah ada free wifi", ["wi-fi", "wifi"]),
        ("fasilitas starbud apa aja", ["wi-fi", "colokan", "toilet", "parkir"]),
        ("bisa pesan antar?", ["pesan antar", "delivery"]),
        ("bisa bayar pakai qris dan debit?", ["qris", "debit"]),
        ("ada diskon berapa?", ["10%"]),
        ("pempek ada?", ["pempek", "25.000"]),
    ]
    for query, expected_kws in checks:
        res = svc.answer(query, use_llm_override=False)
        assert res["status"] == "success", f"Query failed: {query} -> {res}"
        ans_low = res["answer"].lower()
        assert any(k in ans_low for k in expected_kws), f"Query '{query}' answer '{res['answer']}' missing {expected_kws}"
