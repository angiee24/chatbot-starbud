"""Intent classification inference wrapper with confidence gating."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from src.config import INTENT_CONFIDENCE_THRESHOLD, MODELS_DIR
from src.preprocessing.text_normalizer import normalize_text


class IntentClassifier:
    """Loads trained operational intent classifier (and optional 16-category classifier)."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        confidence_threshold: float = INTENT_CONFIDENCE_THRESHOLD,
    ):
        self.models_dir = Path(models_dir)
        self.confidence_threshold = confidence_threshold

        intent_path = self.models_dir / "intent_pipeline.pkl"
        if not intent_path.exists():
            raise FileNotFoundError(
                f"Intent model artifact not found at {intent_path}. Run training first."
            )

        with open(intent_path, "rb") as f:
            self.pipeline = pickle.load(f)

        cat_path = self.models_dir / "category_pipeline.pkl"
        self.category_pipeline = None
        if cat_path.exists():
            with open(cat_path, "rb") as f:
                self.category_pipeline = pickle.load(f)

        meta_path = self.models_dir / "intent_metadata.json"
        self.metadata: dict[str, Any] = {}
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    def predict(self, text: str) -> dict[str, Any]:
        """Predict operational intent with probabilities and uncertainty flag."""
        cleaned = normalize_text(text)
        if not cleaned:
            return {
                "intent": "unknown",
                "confidence": 0.0,
                "is_uncertain": True,
                "probabilities": {},
                "fine_category": None,
                "normalized_text": "",
            }

        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(np.argmax(probs))
        best_intent = str(classes[best_idx])
        best_conf = float(probs[best_idx])

        prob_dict = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
        is_uncertain = best_conf < self.confidence_threshold

        fine_cat = None
        fine_conf = None
        if self.category_pipeline is not None:
            cat_probs = self.category_pipeline.predict_proba([cleaned])[0]
            cat_idx = int(np.argmax(cat_probs))
            fine_cat = str(self.category_pipeline.classes_[cat_idx])
            fine_conf = round(float(cat_probs[cat_idx]), 4)

        return {
            "intent": "unknown" if is_uncertain else best_intent,
            "raw_intent": best_intent,
            "confidence": round(best_conf, 4),
            "is_uncertain": is_uncertain,
            "probabilities": prob_dict,
            "fine_category": fine_cat,
            "fine_category_confidence": fine_conf,
            "normalized_text": cleaned,
        }
