"""API contract and reliability tests using FastAPI TestClient."""

from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


def test_health_and_menu_endpoints():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "healthy"
    assert body["knowledge_chunks"] > 0

    r_menu = client.get("/api/v1/menu")
    assert r_menu.status_code == 200
    assert r_menu.json()["catalog_count"] == 33

    r_tpl = client.get("/api/v1/faq-templates")
    assert r_tpl.status_code == 200
    assert len(r_tpl.json()["templates"]) >= 6


def test_chat_valid_ood_and_invalid_inputs():
    # Valid business query (fast retrieval check)
    r_ok = client.post("/api/v1/chat", json={"pertanyaan": "Alamat Starbud di mana?", "use_llm": False})
    assert r_ok.status_code == 200
    assert "Niaga Utara" in r_ok.json()["answer"]

    # Out-of-domain query
    r_ood = client.post("/api/v1/chat", json={"pertanyaan": "Siapa presiden Indonesia sekarang?", "use_llm": False})
    assert r_ood.status_code == 200
    assert r_ood.json()["status"] == "out_of_domain"

    # Empty / whitespace input -> 422
    r_empty = client.post("/api/v1/chat", json={"pertanyaan": "   "})
    assert r_empty.status_code == 422

    # Too long input (>300 chars) -> 422
    r_long = client.post("/api/v1/chat", json={"pertanyaan": "a" * 305})
    assert r_long.status_code == 422


def test_intent_and_sentiment_endpoints():
    r_int = client.post("/api/v1/intent", json={"text": "Bisa bayar pakai QRIS?"})
    assert r_int.status_code == 200
    assert r_int.json()["intent"] == "pemesanan_layanan"

    r_sent = client.post("/api/v1/sentiment", json={"text": "Kopinya mantap dan tempatnya nyaman!"})
    assert r_sent.status_code == 200
    assert r_sent.json()["sentiment"] == "Positif"

    r_batch = client.post(
        "/api/v1/sentiment/batch",
        json={"reviews": ["Enak banget!", "Lambat dan kecewa."]},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["total"] == 2
