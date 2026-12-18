"""Sentiment analysis inference wrapper for Starbud customer reviews."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from src.config import MODELS_DIR
from src.preprocessing.text_normalizer import normalize_text

LABEL_DISPLAY_MAP = {
    "positive": "Positif",
    "negative": "Negatif",
    "neutral": "Netral",
}


class SentimentAnalyzer:
    """Predicts sentiment polarity (Positif, Netral, Negatif) for customer reviews."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        model_path = self.models_dir / "sentiment_pipeline.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Sentiment model artifact not found at {model_path}. Run sentiment training first."
            )
        with open(model_path, "rb") as f:
            self.pipeline = pickle.load(f)

        meta_path = self.models_dir / "sentiment_metadata.json"
        self.metadata: dict[str, Any] = {}
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    def predict(self, text: str) -> dict[str, Any]:
        cleaned = normalize_text(text, remove_fillers=False, apply_typo_correction=False)
        if not cleaned:
            return {
                "sentiment": "Netral",
                "raw_label": "neutral",
                "confidence": 0.0,
                "probabilities": {"Positif": 0.0, "Netral": 1.0, "Negatif": 0.0},
            }

        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = [str(c) for c in self.pipeline.classes_]
        best_idx = int(np.argmax(probs))
        raw_lbl = classes[best_idx]
        conf = float(probs[best_idx])

        prob_display = {
            LABEL_DISPLAY_MAP.get(c, c): round(float(p), 4)
            for c, p in zip(classes, probs)
        }

        return {
            "sentiment": LABEL_DISPLAY_MAP.get(raw_lbl, raw_lbl),
            "raw_label": raw_lbl,
            "confidence": round(conf, 4),
            "probabilities": prob_display,
        }
