"""Strict Pydantic schemas for the Starbud AI REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Ringkasan tipe error")
    detail: str = Field(..., description="Pesan error yang aman untuk pengguna")


class ChatRequest(BaseModel):
    pertanyaan: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Pertanyaan pelanggan (1 hingga 300 karakter)",
        examples=["Alamat Starbud di mana dan apakah bisa bayar pakai QRIS?"],
    )
    use_llm: bool | None = Field(
        default=None,
        description="Opsional: override penggunaan local LLM (true/false). Default mengikuti konfigurasi server.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Jumlah dokumen konteks RAG yang diambil (1-8).",
    )

    @field_validator("pertanyaan")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Pertanyaan tidak boleh kosong atau hanya spasi.")
        return stripped


class SourceRef(BaseModel):
    chunk_id: str
    title: str
    kategori: str | None = None
    score: float


class ChatResponse(BaseModel):
    status: str = Field(..., examples=["success", "out_of_domain", "low_confidence"])
    route: str
    intent: str
    intent_confidence: float
    kategori: str | None = None
    answer: str
    retrieval_score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    generation_mode: str
    llm_latency_s: float | None = None
    validation: dict[str, Any]
    sources: list[SourceRef] = []
    sentiment: dict[str, Any] | None = None
    escalation_required: bool = False
    suggested_questions: list[str] = []
    latency_ms: float


class TextInputRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Teks masukan atau ulasan pelanggan",
        examples=["Kopinya enak banget, aroma kayu bakarnya kerasa dan wifinya kencang!"],
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Teks tidak boleh kosong.")
        return stripped


class SentimentBatchRequest(BaseModel):
    reviews: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Daftar ulasan pelanggan (1 hingga 100 ulasan)",
    )


class IntentResponse(BaseModel):
    intent: str
    raw_intent: str | None = None
    confidence: float
    is_uncertain: bool
    probabilities: dict[str, float]
    fine_category: str | None = None
    fine_category_confidence: float | None = None
    normalized_text: str
    ood_reason: str | None = None


class SentimentResponse(BaseModel):
    sentiment: str
    raw_label: str
    confidence: float
    probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    version: str
    intent_model: str | None = None
    sentiment_model: str | None = None
    embedding_model: str | None = None
    llm_model: str | None = None
    llm_ready: bool = False
    device: str = "cpu"
    knowledge_chunks: int = 0
