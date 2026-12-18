import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from chatbot_engine import FAQ_STARTER_TEMPLATES, StarbudChatbotEngine

app = FastAPI(
    title="Starbud AI - Local Gen-AI Chatbot, Intent & Sentiment API",
    description="REST API UMKM Kedai Kopi Starbud Samarinda berbasis Hybrid FAISS RAG + Local Open-Source LLM",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500").split(","),
    allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"],
)

try:
    engine = StarbudChatbotEngine(models_dir="models", use_llm=True, preload_llm=False)
    STARTUP_ERR = None
except Exception as exc:
    engine = None
    STARTUP_ERR = type(exc).__name__

class ChatRequest(BaseModel):
    pertanyaan: str = Field(..., min_length=1, max_length=300)
    use_llm: bool | None = None

class TextReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)

@app.get("/health", tags=["Monitoring"])
def health():
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Model belum siap: {STARTUP_ERR}")
    return {"status": "healthy", "version": "2.0.0", "device": engine.device, "chunks": len(engine.chunks)}

@app.get("/api/v1/faq-templates", tags=["Knowledge Base"])
def faq_templates():
    return {
        "welcome_message": "Halo! Selamat datang di Kedai Kopi Starbud Samarinda. Pilih topik di bawah atau ketik langsung pertanyaanmu:",
        "templates": FAQ_STARTER_TEMPLATES,
    }


@app.get("/api/v1/menu", tags=["Knowledge Base"])
def menu():
    import json
    from pathlib import Path
    kb_p = Path("data/processed/knowledge_base.json")
    if not kb_p.exists():
        raise HTTPException(status_code=503, detail="Knowledge base belum tersedia.")
    kb = json.loads(kb_p.read_text(encoding="utf-8"))
    return {"business_name": kb["business_name"], "official_address": kb["official_address"], "catalog_count": len(kb["catalog"]), "catalog": kb["catalog"]}

@app.post("/api/v1/chat", tags=["Chatbot"])
@app.post("/api/v1/chatbot", tags=["Chatbot"])
def chat(payload: ChatRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Model belum siap: {STARTUP_ERR}")
    if not payload.pertanyaan.strip():
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")
    return engine.get_response(payload.pertanyaan, use_llm_override=payload.use_llm)

@app.post("/api/v1/intent", tags=["NLP"])
def intent(payload: TextReq):
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Model belum siap: {STARTUP_ERR}")
    return engine.predict_intent(payload.text)

@app.post("/api/v1/sentiment", tags=["NLP"])
def sentiment(payload: TextReq):
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Model belum siap: {STARTUP_ERR}")
    return engine.predict_sentiment(payload.text)

@app.post("/api/v1/sentiment/batch", tags=["NLP"])
def sentiment_batch(reviews: list[str]):
    if engine is None:
        raise HTTPException(status_code=503, detail=f"Model belum siap: {STARTUP_ERR}")
    items = [{"text": r, **engine.predict_sentiment(r)} for r in reviews if str(r).strip()]
    return {"total": len(items), "results": items}
