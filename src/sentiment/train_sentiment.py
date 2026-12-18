"""Train and evaluate Indonesian customer review sentiment analysis model (IndoNLU SmSA)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import EXTERNAL_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.preprocessing.text_normalizer import normalize_text


def _load_smsa_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "label"], quoting=3)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["clean_text"] = df["text"].astype(str).apply(
        lambda x: normalize_text(x, remove_fillers=False, apply_typo_correction=False)
    )
    return df


def _eval_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
    }


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def train_and_evaluate_sentiment(
    smsa_dir: Path = EXTERNAL_DATA_DIR / "indonlu_smsa",
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Train & benchmark Indonesian sentiment classifiers on official IndoNLU SmSA splits."""
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = _load_smsa_split(smsa_dir / "train_preprocess.tsv")
    val_df = _load_smsa_split(smsa_dir / "valid_preprocess.tsv")
    test_df = _load_smsa_split(smsa_dir / "test_preprocess.tsv")

    # Save unified processed reference CSV with source split tag
    combined = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    combined.to_csv(processed_dir / "sentiment_dataset.csv", index=False, encoding="utf-8")

    # Imbalance analysis on train split
    train_counts = train_df["label"].value_counts().to_dict()
    imb_ratio = round(max(train_counts.values()) / min(train_counts.values()), 2)

    X_train, y_train = train_df["clean_text"].tolist(), train_df["label"].values
    X_val, y_val = val_df["clean_text"].tolist(), val_df["label"].values
    X_test, y_test = test_df["clean_text"].tolist(), test_df["label"].values

    candidates = {
        "MultinomialNB (TF-IDF)": Pipeline(
            [("vec", _build_vectorizer()), ("clf", MultinomialNB(alpha=0.5))]
        ),
        "ComplementNB (TF-IDF)": Pipeline(
            [("vec", _build_vectorizer()), ("clf", ComplementNB(alpha=0.5))]
        ),
        "LogisticRegression Unweighted (TF-IDF)": Pipeline(
            [
                ("vec", _build_vectorizer()),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
            ]
        ),
        "LogisticRegression Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0, class_weight="balanced", max_iter=1000, random_state=42
                    ),
                ),
            ]
        ),
        "LinearSVC Unweighted (TF-IDF)": Pipeline(
            [
                ("vec", _build_vectorizer()),
                (
                    "clf",
                    CalibratedClassifierCV(LinearSVC(C=0.5, random_state=42), cv=3),
                ),
            ]
        ),
        "LinearSVC Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_vectorizer()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=42), cv=3
                    ),
                ),
            ]
        ),
        "SGDClassifier Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_vectorizer()),
                (
                    "clf",
                    SGDClassifier(
                        loss="modified_huber",
                        alpha=1e-4,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    val_results = []
    fitted_models = {}
    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_preds = pipe.predict(X_val)
        lat_ms = ((time.perf_counter() - t1) / len(X_val)) * 1000.0

        metrics = _eval_metrics(y_val, val_preds)
        val_results.append(
            {
                "model": name,
                **metrics,
                "train_time_s": round(fit_s, 3),
                "val_latency_ms": round(lat_ms, 3),
            }
        )
        fitted_models[name] = pipe

    # Hyperparameter optimization on Train -> select strictly on Val Macro F1
    best_base = max(val_results, key=lambda r: r["macro_f1"])
    tuning_results = []
    best_tuned_name = None
    best_tuned_val_f1 = -1.0
    best_tuned_pipe = None
    best_tuned_params: dict[str, Any] = {}

    for c_val in [0.5, 1.0, 2.0, 4.0]:
        for cw in [None, "balanced"]:
            pipe = Pipeline(
                [
                    ("vec", _build_vectorizer()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val, class_weight=cw, max_iter=1500, random_state=42
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            vp = pipe.predict(X_val)
            m = _eval_metrics(y_val, vp)
            tuning_results.append({"model": f"LogReg(C={c_val}, cw={cw})", **m})
            if m["macro_f1"] > best_tuned_val_f1:
                best_tuned_val_f1 = m["macro_f1"]
                best_tuned_name = f"Tuned LogisticRegression (C={c_val}, class_weight={cw})"
                best_tuned_pipe = pipe
                best_tuned_params = {"C": c_val, "class_weight": str(cw)}

    for c_val in [0.25, 0.5, 1.0]:
        for cw in [None, "balanced"]:
            pipe = Pipeline(
                [
                    ("vec", _build_vectorizer()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=c_val, class_weight=cw, random_state=42), cv=3
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            vp = pipe.predict(X_val)
            m = _eval_metrics(y_val, vp)
            tuning_results.append({"model": f"LinearSVC(C={c_val}, cw={cw})", **m})
            if m["macro_f1"] > best_tuned_val_f1:
                best_tuned_val_f1 = m["macro_f1"]
                best_tuned_name = f"Tuned LinearSVC (C={c_val}, class_weight={cw})"
                best_tuned_pipe = pipe
                best_tuned_params = {"C": c_val, "class_weight": str(cw)}

    for alpha_val in [1e-5, 5e-5, 1e-4, 3e-4]:
        for loss_fn in ["modified_huber", "log_loss"]:
            pipe = Pipeline(
                [
                    ("vec", _build_vectorizer()),
                    (
                        "clf",
                        SGDClassifier(
                            loss=loss_fn,
                            alpha=alpha_val,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            vp = pipe.predict(X_val)
            m = _eval_metrics(y_val, vp)
            tuning_results.append({"model": f"SGD(loss={loss_fn}, alpha={alpha_val})", **m})
            if m["macro_f1"] > best_tuned_val_f1:
                best_tuned_val_f1 = m["macro_f1"]
                best_tuned_name = f"Tuned SGDClassifier (loss={loss_fn}, alpha={alpha_val}, balanced)"
                best_tuned_pipe = pipe
                best_tuned_params = {
                    "loss": loss_fn,
                    "alpha": alpha_val,
                    "class_weight": "balanced",
                }

    # Evaluate all baseline candidates + tuned winner on untouched official test_df
    test_comparison = []
    for name, pipe in fitted_models.items():
        t0 = time.perf_counter()
        preds = pipe.predict(X_test)
        lat_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
        test_comparison.append(
            {
                "model": name,
                **_eval_metrics(y_test, preds),
                "test_latency_ms": round(lat_ms, 3),
            }
        )

    # Refit selected model on Train+Val before final hold-out Test evaluation
    X_trainval = X_train + X_val
    y_trainval = list(y_train) + list(y_val)
    best_tuned_pipe.fit(X_trainval, y_trainval)

    t0 = time.perf_counter()
    final_test_preds = best_tuned_pipe.predict(X_test)
    final_lat_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
    final_test_metrics = _eval_metrics(y_test, final_test_preds)

    test_comparison.append(
        {
            "model": f"{best_tuned_name} [Train+Val]",
            **final_test_metrics,
            "test_latency_ms": round(final_lat_ms, 3),
        }
    )

    classes = [str(c) for c in best_tuned_pipe.classes_]
    cm = confusion_matrix(y_test, final_test_preds, labels=classes).tolist()
    cls_rep = classification_report(
        y_test, final_test_preds, output_dict=True, zero_division=0
    )

    # Save artifact (trained on Train+Val; test set remains strictly evaluation-only)
    pkl_path = models_dir / "sentiment_pipeline.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(best_tuned_pipe, f)

    metadata = {
        "dataset_source": "IndoNLU SmSA (smsa_doc-sentiment-prosa, Wilie et al., 2020, MIT License)",
        "domain_notes": (
            "Dataset publik ulasan & teks berbahasa Indonesia umum (termasuk ulasan F&B/layanan). "
            "Tidak berasal langsung dari pelanggan Kedai Kopi Starbud Samarinda sehingga berpotensi "
            "mengalami domain shift pada istilah lokal/slang Samarinda dan nama menu khusus."
        ),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "train_class_distribution": train_counts,
        "train_imbalance_ratio": imb_ratio,
        "selected_model": best_tuned_name,
        "best_params": best_tuned_params,
        "selected_val_macro_f1": round(best_tuned_val_f1, 4),
        "test_metrics": final_test_metrics,
        "confusion_matrix": {"labels": classes, "matrix": cm},
        "classification_report": cls_rep,
        "validation_comparison": sorted(val_results, key=lambda r: r["macro_f1"], reverse=True),
        "test_comparison": sorted(test_comparison, key=lambda r: r["macro_f1"], reverse=True),
        "artifact_size_kb": round(pkl_path.stat().st_size / 1024, 2),
    }
    (models_dir / "sentiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate_sentiment()
    print("Selected Sentiment Model:", meta["selected_model"])
    print("Test Metrics:", meta["test_metrics"])
    print("\n=== SENTIMENT TEST COMPARISON ===")
    print(pd.DataFrame(meta["test_comparison"]).to_string(index=False))
