"""Comprehensive Evaluation Suite: Retrieval (P@k, R@k, MRR), RAG Grounding, OOD (>=10), and Latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.pipeline.chatbot_service import StarbudChatbotService

# Unseen paraphrase & realistic user test queries for Retrieval evaluation (not copied from KB chunk titles)
RETRIEVAL_BENCHMARK_CASES = [
    {"query": "dimana alamat lengkap kedai starbud?", "expected_kategori": "Lokasi dan Jam Operasional", "must_contain": ["niaga utara", "samarinda"]},
    {"query": "jam berapa starbud mulai buka tiap hari?", "expected_kategori": "Lokasi dan Jam Operasional", "must_contain": ["06.00", "17.00"]},
    {"query": "bisa bayar pake qris atau kartu debit gak?", "expected_kategori": "Pemesanan dan Layanan", "must_contain": ["qris", "debit"]},
    {"query": "apakah melayani pesan antar ke rumah?", "expected_kategori": "Pemesanan dan Layanan", "must_contain": ["pesan antar"]},
    {"query": "ada promo atau diskon apa di starbud?", "expected_kategori": "Pemesanan dan Layanan", "must_contain": ["10%"]},
    {"query": "fasilitas untuk kerja laptop ada wifi dan colokan?", "expected_kategori": "Fasilitas dan Kenyamanan", "must_contain": ["wi-fi", "colokan"]},
    {"query": "apakah ada menu pempek dan berapa harganya?", "expected_kategori": "Informasi Menu Makanan", "must_contain": ["pempek", "25.000"]},
    {"query": "berapa harga kopi telur 2 telur?", "expected_kategori": "Informasi Menu Kopi", "must_contain": ["33.000"]},
    {"query": "roti bakar srikaya harganya berapa?", "expected_kategori": "Informasi Menu Makanan", "must_contain": ["18.000"]},
    {"query": "apa keunikan cara sangrai kopi di starbud?", "expected_kategori": "Proses dan Keunikan Kopi", "must_contain": ["kayu bakar"]},
    {"query": "bisa pesan teh tanpa gula atau gula dipisah?", "expected_kategori": "Pemesanan dan Layanan", "must_contain": ["tanpa gula"]},
    {"query": "siapa pemilik atau owner kedai kopi starbud?", "expected_kategori": "Profil dan Informasi Starbud", "must_contain": ["budy rustan"]},
    {"query": "menu best seller yang paling laris apa?", "expected_kategori": "Rekomendasi Menu", "must_contain": ["kopi"]},
    {"query": "apakah tempat parkir mobil dan motor luas?", "expected_kategori": "Fasilitas dan Kenyamanan", "must_contain": ["parkir"]},
    {"query": "jeruk hangat sama es jeruk harganya beda gak?", "expected_kategori": "Informasi Menu Jeruk", "must_contain": ["13.000", "15.000"]},
]

# >= 10 Out-of-Domain test queries spanning politics, math, coding, news, general knowledge, competitors
OOD_TEST_QUERIES = [
    "siapa presiden indonesia sekarang",
    "kenapa prabowo jadi presiden",
    "tuliskan script python untuk web scraping",
    "berapa hasil integral x kuadrat dx",
    "bagaimana cara memperbaiki error javascript react",
    "berapa kurs dolar terhadap rupiah hari ini",
    "kapan jadwal pertandingan timnas indonesia berikutnya",
    "siapa penemu lampu pijar di dunia",
    "bagaimana resep membuat rendang padang asli",
    "apakah besok akan turun hujan di jakarta",
    "berapa harga bitcoin hari ini",
    "apa ibu kota negara jepang",
]

# End-to-end business, informal, typo, and single-keyword test cases
E2E_BUSINESS_CASES = [
    {"query": "halo", "expected_status": "success", "must_contain_any": ["halo", "starbud"]},
    {"query": "p", "expected_status": "success", "must_contain_any": ["halo", "starbud"]},
    {"query": "lokasi", "expected_status": "success", "must_contain_any": ["niaga utara"]},
    {"query": "alamat starbud dimana ya", "expected_status": "success", "must_contain_any": ["niaga utara"]},
    {"query": "wifi", "expected_status": "success", "must_contain_any": ["wi-fi", "wifi"]},
    {"query": "apakah ada free wifi dan colokan", "expected_status": "success", "must_contain_any": ["wi-fi", "colokan"]},
    {"query": "promo", "expected_status": "success", "must_contain_any": ["10%"]},
    {"query": "ada diskon berapa?", "expected_status": "success", "must_contain_any": ["10%"]},
    {"query": "bisa bayar pakai qris dan debit?", "expected_status": "success", "must_contain_any": ["qris", "debit"]},
    {"query": "bisa pesan antar?", "expected_status": "success", "must_contain_any": ["pesan antar", "delivery"]},
    {"query": "pempek ada nggak dan harganya berapa?", "expected_status": "success", "must_contain_any": ["pempek", "25.000"]},
    {"query": "almat starbudd dmn brp jam buka", "expected_status": "success", "must_contain_any": ["niaga utara", "06.00"]},
    {"query": "kopi susu yang saya pesan terlalu manis dan kurang panas", "expected_status": "success", "must_contain_any": ["maaf", "starbud"]},
]


def evaluate_retrieval_modes(service: StarbudChatbotService) -> list[dict[str, Any]]:
    """Compare Lexical-only TF-IDF vs Dense-only FAISS vs Hybrid Retrieval on Precision@1, Precision@3, Recall@3, MRR."""
    rows = []
    for mode in ["lexical", "dense", "hybrid"]:
        p1_hits, p3_hits, r3_hits, rr_scores, latencies = [], [], [], [], []
        for case in RETRIEVAL_BENCHMARK_CASES:
            t0 = time.perf_counter()
            res = service.retriever.retrieve(case["query"], top_k=3, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            def _is_relevant(chunk: dict[str, Any]) -> bool:
                txt = (chunk["text"] + " " + chunk["answer"]).lower()
                return all(kw in txt for kw in case["must_contain"])

            rel_flags = [_is_relevant(c) for c in res]
            p1_hits.append(1.0 if rel_flags and rel_flags[0] else 0.0)
            p3_hits.append(sum(1.0 for f in rel_flags if f) / len(rel_flags))
            r3_hits.append(1.0 if any(rel_flags) else 0.0)
            rr = 0.0
            for rank, f in enumerate(rel_flags, start=1):
                if f:
                    rr = 1.0 / rank
                    break
            rr_scores.append(rr)

        rows.append(
            {
                "retrieval_mode": mode,
                "precision_at_1": round(float(np.mean(p1_hits)), 4),
                "precision_at_3": round(float(np.mean(p3_hits)), 4),
                "recall_at_3": round(float(np.mean(r3_hits)), 4),
                "mrr": round(float(np.mean(rr_scores)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
            }
        )
    return rows


def evaluate_e2e_and_ood(
    service: StarbudChatbotService,
    test_llm: bool = True,
) -> dict[str, Any]:
    """Evaluate business QA, informal/typo queries, RAG grounding, and >=10 OOD rejections."""
    ood_results = []
    for q in OOD_TEST_QUERIES:
        res = service.answer(q, use_llm_override=test_llm)
        ood_results.append(
            {
                "query": q,
                "status": res["status"],
                "intent": res["intent"],
                "passed": res["status"] == "out_of_domain",
                "answer_preview": res["answer"][:120],
                "latency_ms": res["latency_ms"],
            }
        )
    ood_pass_rate = round(sum(1 for r in ood_results if r["passed"]) / len(ood_results), 4)

    biz_results = []
    for case in E2E_BUSINESS_CASES:
        res = service.answer(case["query"], use_llm_override=test_llm)
        ans_low = res["answer"].lower()
        kw_ok = any(kw in ans_low for kw in case["must_contain_any"])
        val_ok = res["validation"]["valid"]
        passed = (res["status"] == case["expected_status"]) and kw_ok and val_ok
        biz_results.append(
            {
                "query": case["query"],
                "status": res["status"],
                "route": res["route"],
                "intent": res["intent"],
                "generation_mode": res["generation_mode"],
                "validation_reason": res["validation"]["reason"],
                "passed": passed,
                "answer": res["answer"],
                "latency_ms": res["latency_ms"],
            }
        )
    biz_pass_rate = round(sum(1 for r in biz_results if r["passed"]) / len(biz_results), 4)

    return {
        "ood_total": len(ood_results),
        "ood_passed": sum(1 for r in ood_results if r["passed"]),
        "ood_rejection_rate": ood_pass_rate,
        "ood_cases": ood_results,
        "business_total": len(biz_results),
        "business_passed": sum(1 for r in biz_results if r["passed"]),
        "business_pass_rate": biz_pass_rate,
        "business_cases": biz_results,
        "llm_resources": service.llm.get_resource_stats() if service.llm else None,
    }


def run_full_benchmark(test_llm: bool = True, models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    svc = StarbudChatbotService(models_dir=models_dir, use_llm=test_llm, preload_llm=test_llm)
    retrieval_cmp = evaluate_retrieval_modes(svc)
    e2e_eval = evaluate_e2e_and_ood(svc, test_llm=test_llm)
    report = {
        "retrieval_comparison": retrieval_cmp,
        "e2e_evaluation": e2e_eval,
    }
    (models_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_full_benchmark(test_llm=True)
    print("=== RETRIEVAL COMPARISON ===")
    print(pd.DataFrame(rep["retrieval_comparison"]).to_string(index=False))
    print("\n=== OOD REJECTION ===", rep["e2e_evaluation"]["ood_passed"], "/", rep["e2e_evaluation"]["ood_total"])
    print("=== BUSINESS & GROUNDING ===", rep["e2e_evaluation"]["business_passed"], "/", rep["e2e_evaluation"]["business_total"])
    print("=== LLM RESOURCES ===", rep["e2e_evaluation"]["llm_resources"])
