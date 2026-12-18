"""End-to-end Starbud AI Chatbot orchestrating Routing, Intent, Sentiment, RAG, Local LLM, Validator, and OOD Protection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.config import (
    MODELS_DIR,
    RETRIEVAL_CONFIDENCE_THRESHOLD,
    USE_LOCAL_LLM,
)
from src.generation.local_llm import LocalLLMGenerator
from src.generation.prompts import build_rag_messages
from src.generation.validator import validate_grounded_response
from src.intent.classifier import IntentClassifier
from src.pipeline.ood_detector import POLITE_OOD_MESSAGE, check_out_of_domain
from src.pipeline.router import try_deterministic_route
from src.preprocessing.text_normalizer import normalize_text
from src.retrieval.hybrid_retriever import HybridRetriever
from src.sentiment.analyzer import SentimentAnalyzer

FALLBACK_LOW_CONFIDENCE_MESSAGE = (
    "Mohon maaf, saya belum menemukan informasi yang cukup pasti mengenai hal tersebut di "
    "knowledge base Kedai Kopi Starbud. Silakan perjelas pertanyaan Anda seputar menu, harga, "
    "alamat, jam buka, fasilitas, atau layanan kami, atau konfirmasi langsung ke staf Starbud."
)

FAQ_STARTER_TEMPLATES = [
    {"id": "tpl_menu", "label": "Menu & Harga", "query": "menu", "kategori": "Daftar dan Kategori Menu"},
    {"id": "tpl_best", "label": "Menu Best Seller", "query": "Apa menu best seller di Starbud?", "kategori": "Rekomendasi Menu"},
    {"id": "tpl_lokasi", "label": "Alamat & Jam Buka", "query": "lokasi", "kategori": "Lokasi dan Jam Operasional"},
    {"id": "tpl_fasilitas", "label": "Wi-Fi & Fasilitas", "query": "fasilitas", "kategori": "Fasilitas dan Kenyamanan"},
    {"id": "tpl_bayar", "label": "Pembayaran QRIS / Debit", "query": "qris", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_delivery", "label": "Pesan Antar & Takeaway", "query": "pesan antar", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_promo", "label": "Promo Diskon 10%", "query": "promo", "kategori": "Pemesanan dan Layanan"},
    {"id": "tpl_keluhan", "label": "Sampaikan Keluhan", "query": "Saya ingin menyampaikan keluhan layanan", "kategori": "Keluhan dan Masukan"},
]

FOLLOW_UP_BY_INTENT = {
    "produk_menu": ["Apa menu best seller di Starbud?", "Berapa harga Kopi Susu Es?", "Ada menu makanan apa saja?"],
    "informasi_bisnis": ["Jam berapa Starbud buka dan tutup?", "Apakah tersedia Free Wi-Fi dan colokan?", "Kapan waktu paling santai di Starbud?"],
    "pemesanan_layanan": ["Pembayaran apa saja yang tersedia?", "Apakah ada promo diskon 10%?", "Bisa pesan tanpa gula atau es sedikit?"],
    "sapaan_bantuan": ["Menu & harga Starbud apa saja?", "Di mana alamat lengkap Starbud?", "Apakah bisa bayar pakai QRIS?"],
    "keluhan": ["Di mana alamat kedai Starbud?", "Pembayaran apa saja yang tersedia?"],
    "out_of_domain": ["Menu & harga Starbud apa saja?", "Di mana alamat Starbud?", "Fasilitas apa yang tersedia?"],
}


class StarbudChatbotService:
    """Integrated Starbud Gen-AI pipeline with deterministic routing, Intent+Sentiment, FAISS RAG & Local LLM."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        use_llm: bool = USE_LOCAL_LLM,
        preload_llm: bool = False,
    ):
        self.models_dir = Path(models_dir)
        self.intent_classifier = IntentClassifier(models_dir=self.models_dir)
        self.sentiment_analyzer = SentimentAnalyzer(models_dir=self.models_dir)
        self.retriever = HybridRetriever(models_dir=self.models_dir)
        self.retriever.load()

        self.use_llm = use_llm
        self.llm: LocalLLMGenerator | None = LocalLLMGenerator() if use_llm else None
        if preload_llm and self.llm is not None:
            self.llm.load()

    def predict_intent(self, text: str) -> dict[str, Any]:
        ood = check_out_of_domain(text)
        res = self.intent_classifier.predict(text)
        if ood["is_ood"] and res["intent"] != "sapaan_bantuan":
            res["intent"] = "out_of_domain"
            res["is_uncertain"] = True
            res["ood_reason"] = ood["reason"]
        return res

    def predict_sentiment(self, text: str) -> dict[str, Any]:
        return self.sentiment_analyzer.predict(text)

    def answer(
        self,
        query: str,
        use_llm_override: bool | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        raw_q = str(query).strip()
        norm_q = normalize_text(raw_q)

        # 1. Deterministic fast route (greetings & single-keyword exact queries)
        det = try_deterministic_route(norm_q)
        if det is not None:
            return {
                "status": "success",
                "route": "deterministic",
                "intent": det["intent"],
                "intent_confidence": 1.0,
                "kategori": det["kategori"],
                "answer": det["answer"],
                "retrieval_score": 1.0,
                "generation_mode": "deterministic_kb",
                "validation": {"valid": True, "reason": "deterministic_canonical"},
                "sources": [],
                "suggested_questions": FOLLOW_UP_BY_INTENT.get(det["intent"], []),
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        # 2. Early OOD gate for clear out-of-domain queries
        pre_ood = check_out_of_domain(raw_q, normalized_query=norm_q)
        if pre_ood["is_ood"]:
            return {
                "status": "out_of_domain",
                "route": "ood_guardrail",
                "intent": "out_of_domain",
                "intent_confidence": 0.0,
                "kategori": None,
                "answer": POLITE_OOD_MESSAGE,
                "retrieval_score": 0.0,
                "generation_mode": "guardrail_refusal",
                "validation": {"valid": True, "reason": pre_ood["reason"]},
                "sources": [],
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        # 3. Intent classification
        intent_res = self.intent_classifier.predict(raw_q)
        detected_intent = intent_res["intent"]
        raw_intent = intent_res.get("raw_intent", detected_intent)
        intent_conf = intent_res["confidence"]

        # 4. Complaint routing (keluhan) + Sentiment analysis
        complaint_markers = {
            "komplain", "keluhan", "kecewa", "tumpah", "gosong", "lambat",
            "kotor", "amis", "bocor", "salah pesanan", "error",
        }
        has_complaint_kw = any(m in raw_q.lower() for m in complaint_markers)
        if raw_intent == "keluhan" or has_complaint_kw:
            sent = self.sentiment_analyzer.predict(raw_q)
            retrieved = self.retriever.retrieve(
                raw_q, top_k=2, intent_hint="keluhan"
            )
            escalation_note = (
                "Mohon maaf atas ketidaknyamanan yang Anda alami di Kedai Kopi Starbud. "
                "Masukan/keluhan Anda telah kami catat dan akan diteruskan kepada pemilik "
                "serta pengelola Kedai Kopi Starbud untuk ditindaklanjuti."
            )
            if retrieved and retrieved[0]["score"] >= 0.55 and retrieved[0]["intent_scope"] == "keluhan":
                escalation_note = retrieved[0]["answer"]

            return {
                "status": "success",
                "route": "complaint_escalation",
                "intent": "keluhan",
                "intent_confidence": intent_conf,
                "kategori": "Keluhan dan Masukan",
                "sentiment": sent,
                "escalation_required": True,
                "answer": escalation_note,
                "retrieval_score": retrieved[0]["score"] if retrieved else 0.0,
                "generation_mode": "complaint_handler",
                "validation": {"valid": True, "reason": "complaint_escalation"},
                "sources": [
                    {"chunk_id": r["chunk_id"], "title": r["title"], "score": r["score"]}
                    for r in retrieved
                ],
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        # 5. Hybrid RAG Retrieval (FAISS + TF-IDF + Entity/Intent alignment)
        intent_hint = None if detected_intent == "unknown" else detected_intent
        retrieved = self.retriever.retrieve(raw_q, top_k=top_k, intent_hint=intent_hint)
        top_chunk = retrieved[0]
        top_score = top_chunk["score"]
        top_dense = top_chunk["dense_score"]

        # Post-retrieval OOD & low-confidence check
        post_ood = check_out_of_domain(
            raw_q,
            normalized_query=norm_q,
            top_retrieval_score=top_score,
            top_dense_score=top_dense,
            intent_conf=intent_conf,
        )
        if post_ood["is_ood"]:
            return {
                "status": "out_of_domain",
                "route": "ood_guardrail",
                "intent": "out_of_domain",
                "intent_confidence": intent_conf,
                "kategori": None,
                "answer": POLITE_OOD_MESSAGE,
                "retrieval_score": top_score,
                "generation_mode": "guardrail_refusal",
                "validation": {"valid": True, "reason": post_ood["reason"]},
                "sources": [],
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        if top_score < RETRIEVAL_CONFIDENCE_THRESHOLD:
            return {
                "status": "low_confidence",
                "route": "confidence_fallback",
                "intent": detected_intent,
                "intent_confidence": intent_conf,
                "kategori": top_chunk["kategori"],
                "answer": FALLBACK_LOW_CONFIDENCE_MESSAGE,
                "retrieval_score": top_score,
                "generation_mode": "confidence_fallback",
                "validation": {"valid": True, "reason": "below_retrieval_threshold"},
                "sources": [
                    {"chunk_id": r["chunk_id"], "title": r["title"], "score": r["score"]}
                    for r in retrieved
                ],
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        # Fast path for sapaan_bantuan intent
        if raw_intent == "sapaan_bantuan" and intent_conf >= 0.60:
            return {
                "status": "success",
                "route": "intent_sapaan",
                "intent": "sapaan_bantuan",
                "intent_confidence": intent_conf,
                "kategori": top_chunk["kategori"],
                "answer": top_chunk["answer"],
                "retrieval_score": top_score,
                "generation_mode": "retrieval_direct",
                "validation": {"valid": True, "reason": "sapaan_intent"},
                "sources": [
                    {"chunk_id": r["chunk_id"], "title": r["title"], "score": r["score"]}
                    for r in retrieved[:2]
                ],
                "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
            }

        # 6. Local Open-Source LLM Generation + Grounding Validation
        should_use_llm = self.use_llm if use_llm_override is None else use_llm_override
        final_answer = top_chunk["answer"]
        gen_mode = "retrieval_grounded_fallback"
        val_result = {"valid": True, "reason": "retrieval_only_mode"}
        llm_latency_s = None

        if should_use_llm and top_score >= 0.68:
            final_answer = top_chunk["answer"]
            gen_mode = "retrieval_high_confidence_direct"
            val_result = {"valid": True, "reason": "high_confidence_kb_match"}
        elif should_use_llm and (self.llm is None or self.llm.device == "cpu"):
            # On CPU-only environments, skip slow 1.5B LLM generation and use fast grounded retrieval
            final_answer = top_chunk["answer"]
            gen_mode = "retrieval_fast_cpu_mode"
            val_result = {"valid": True, "reason": "cpu_fast_grounded_fallback"}
        elif should_use_llm:
            try:
                if self.llm is None:
                    self.llm = LocalLLMGenerator()
                messages = build_rag_messages(
                    user_query=raw_q,
                    retrieved_chunks=retrieved,
                    intent=detected_intent,
                )
                gen_out = self.llm.generate(messages)
                llm_latency_s = gen_out["latency_s"]
                val_result = validate_grounded_response(gen_out["text"], retrieved)
                if val_result["valid"]:
                    final_answer = gen_out["text"]
                    gen_mode = f"local_llm_rag ({self.llm.model_name})"
                else:
                    gen_mode = "retrieval_fallback_after_validation"
            except Exception as exc:
                val_result = {"valid": False, "reason": f"llm_error:{type(exc).__name__}"}
                gen_mode = "retrieval_fallback_after_error"

        return {
            "status": "success",
            "route": f"rag_{raw_intent}",
            "intent": detected_intent,
            "intent_confidence": intent_conf,
            "kategori": top_chunk["kategori"],
            "answer": final_answer,
            "retrieval_score": top_score,
            "dense_score": top_dense,
            "lexical_score": top_chunk["lexical_score"],
            "generation_mode": gen_mode,
            "llm_latency_s": llm_latency_s,
            "validation": val_result,
            "sources": [
                {
                    "chunk_id": r["chunk_id"],
                    "title": r["title"],
                    "kategori": r["kategori"],
                    "score": r["score"],
                }
                for r in retrieved
            ],
            "suggested_questions": FOLLOW_UP_BY_INTENT.get(raw_intent, FOLLOW_UP_BY_INTENT["sapaan_bantuan"]),
            "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
        }
