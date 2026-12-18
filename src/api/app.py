"""FastAPI REST API for Starbud Gen-AI Chatbot, Intent, Sentiment, and Menu endpoints."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.channel_integration import parse_telegram_update, parse_whatsapp_webhook
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    IntentResponse,
    SentimentBatchRequest,
    SentimentResponse,
    TextInputRequest,
)
from src.config import API_VERSION, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, MODELS_DIR, PROCESSED_DATA_DIR, USE_LOCAL_LLM
from src.pipeline.chatbot_service import FAQ_STARTER_TEMPLATES, StarbudChatbotService

logger = logging.getLogger("starbud_api")
logging.basicConfig(level=logging.INFO)

_service: StarbudChatbotService | None = None
_startup_error: str | None = None


def get_service() -> StarbudChatbotService:
    global _service, _startup_error
    if _service is None:
        try:
            _service = StarbudChatbotService(models_dir=MODELS_DIR, use_llm=USE_LOCAL_LLM, preload_llm=False)
            _startup_error = None
        except Exception as exc:
            _startup_error = f"Model gagal dimuat: {type(exc).__name__}"
            raise HTTPException(status_code=503, detail=_startup_error) from exc
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service, _startup_error
    try:
        preload = os.getenv("STARBUD_PRELOAD_LLM", "false").lower() in {"1", "true", "yes"}
        _service = StarbudChatbotService(models_dir=MODELS_DIR, use_llm=USE_LOCAL_LLM, preload_llm=preload)
        _startup_error = None
    except Exception as exc:
        _service = None
        _startup_error = f"Model gagal dimuat saat startup: {type(exc).__name__}"
        logger.warning(_startup_error)
    yield


app = FastAPI(
    title="Starbud AI - Local Gen-AI Chatbot, Intent & Sentiment API",
    description=(
        "REST API resmi UMKM Kedai Kopi Starbud Samarinda berbasis Hybrid FAISS RAG, "
        "Local Open-Source LLM (Qwen2.5-1.5B-Instruct), Intent Classifier, dan Sentiment Analyzer."
    ),
    version=API_VERSION,
    lifespan=lifespan,
    responses={
        400: {"model": ErrorResponse, "description": "Input tidak valid"},
        422: {"model": ErrorResponse, "description": "Validasi skema request gagal"},
        503: {"model": ErrorResponse, "description": "Layanan atau model belum siap"},
        500: {"model": ErrorResponse, "description": "Kesalahan internal server"},
    },
)

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    first_err = exc.errors()[0] if exc.errors() else {}
    msg = first_err.get("msg", "Format input tidak valid.")
    return JSONResponse(
        status_code=422,
        content={"error": "ValidationError", "detail": str(msg)},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "detail": "Terjadi kendala internal pada server AI. Silakan coba beberapa saat lagi.",
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    svc = get_service()
    llm_ready = bool(svc.llm and svc.llm.is_ready)
    device = svc.llm.device if svc.llm else "cpu"
    return HealthResponse(
        status="healthy",
        version=API_VERSION,
        intent_model=svc.intent_classifier.metadata.get("selected_model"),
        sentiment_model=svc.sentiment_analyzer.metadata.get("selected_model"),
        embedding_model=EMBEDDING_MODEL_NAME,
        llm_model=LLM_MODEL_NAME if svc.use_llm else None,
        llm_ready=llm_ready,
        device=device,
        knowledge_chunks=len(svc.retriever.vector_store.chunks),
    )


@app.get("/api/v1/faq-templates", tags=["Knowledge Base"])
def get_faq_templates():
    """Template pertanyaan cepat (model Shopee FAQ) untuk ditampilkan saat chat dibuka."""
    return {
        "welcome_message": (
            "Halo! Selamat datang di Kedai Kopi Starbud Samarinda. "
            "Pilih topik di bawah atau ketik langsung pertanyaanmu:"
        ),
        "templates": FAQ_STARTER_TEMPLATES,
    }


@app.get("/api/v1/menu", tags=["Knowledge Base"])
def get_menu_and_profile():
    kb_path = PROCESSED_DATA_DIR / "knowledge_base.json"
    if not kb_path.exists():
        raise HTTPException(status_code=503, detail="Knowledge base belum tersedia.")
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    return {
        "business_name": kb["business_name"],
        "official_address": kb["official_address"],
        "operating_hours": kb["operating_hours"],
        "payment_methods": kb["payment_methods"],
        "service_options": kb["service_options"],
        "promo_info": kb["promo_info"],
        "facilities": kb["facilities"],
        "catalog_count": len(kb["catalog"]),
        "catalog": kb["catalog"],
    }


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Chatbot Starbud"])
def chat_v1(payload: ChatRequest):
    svc = get_service()
    result = svc.answer(
        payload.pertanyaan,
        use_llm_override=payload.use_llm,
        top_k=payload.top_k,
    )
    return result


@app.post("/api/v1/chatbot", response_model=ChatResponse, tags=["Chatbot Starbud"])
def chat_legacy_alias(payload: ChatRequest):
    """Backward-compatible endpoint alias for legacy frontend integrations."""
    svc = get_service()
    return svc.answer(
        payload.pertanyaan,
        use_llm_override=payload.use_llm,
        top_k=payload.top_k,
    )


@app.post("/api/v1/intent", response_model=IntentResponse, tags=["NLP Models"])
def predict_intent_endpoint(payload: TextInputRequest):
    svc = get_service()
    return svc.predict_intent(payload.text)


@app.post("/api/v1/sentiment", response_model=SentimentResponse, tags=["NLP Models"])
def predict_sentiment_endpoint(payload: TextInputRequest):
    svc = get_service()
    return svc.predict_sentiment(payload.text)


@app.post("/api/v1/sentiment/batch", tags=["NLP Models"])
def predict_sentiment_batch(payload: SentimentBatchRequest):
    svc = get_service()
    items = []
    counts = {"Positif": 0, "Netral": 0, "Negatif": 0}
    for rev in payload.reviews:
        cleaned = rev.strip()
        if not cleaned:
            continue
        res = svc.predict_sentiment(cleaned)
        counts[res["sentiment"]] = counts.get(res["sentiment"], 0) + 1
        items.append({"text": cleaned, **res})
    return {"total": len(items), "summary": counts, "results": items}


@app.post("/api/v1/webhook/telegram", tags=["Channel Integration"])
def telegram_webhook(payload: dict[str, Any]):
    """Webhook adapter for Telegram Bot API (auto-replies when TELEGRAM_BOT_TOKEN env var is set)."""
    chat_id, text = parse_telegram_update(payload)
    if not text:
        return {"status": "ignored", "reason": "no_text_message"}
    svc = get_service()
    res = svc.answer(text[:300])
    reply_payload = {"chat_id": chat_id, "text": res["answer"]}

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    sent_to_telegram = False
    if bot_token and chat_id:
        import httpx

        try:
            r = httpx.post(
                f"https://api.telegram.org/bot{bot_token}/sendMessage",
                json=reply_payload,
                timeout=10.0,
            )
            sent_to_telegram = r.status_code == 200
        except Exception as exc:
            logger.warning("Gagal mengirim balasan ke Telegram: %s", type(exc).__name__)

    return {
        "status": "processed",
        "channel": "telegram",
        "chat_id": chat_id,
        "sent_to_telegram": sent_to_telegram,
        "reply_payload": reply_payload,
        "metadata": {"intent": res["intent"], "route": res["route"]},
    }


@app.get("/api/v1/webhook/whatsapp", tags=["Channel Integration"])
def whatsapp_verify(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    verify_token = os.getenv("WHATSAPP_VERIFY_TOKEN", "starbud-verify-token")
    if hub_mode == "subscribe" and hub_verify_token == verify_token and hub_challenge:
        return int(hub_challenge) if hub_challenge.isdigit() else hub_challenge
    raise HTTPException(status_code=403, detail="Verifikasi webhook WhatsApp gagal.")


@app.post("/api/v1/webhook/whatsapp", tags=["Channel Integration"])
def whatsapp_webhook(payload: dict[str, Any]):
    """Webhook adapter design for Meta WhatsApp Cloud API."""
    sender, text = parse_whatsapp_webhook(payload)
    if not text:
        return {"status": "ignored", "reason": "no_text_message"}
    svc = get_service()
    res = svc.answer(text[:300])
    return {
        "status": "processed",
        "channel": "whatsapp",
        "to": sender,
        "reply_payload": {
            "messaging_product": "whatsapp",
            "to": sender,
            "type": "text",
            "text": {"body": res["answer"]},
        },
        "metadata": {"intent": res["intent"], "route": res["route"]},
    }
