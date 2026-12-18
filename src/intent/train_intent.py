"""Train, benchmark, and optimize Starbud Intent & FAQ Category classifiers without leakage."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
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
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC, SVC

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.preprocessing.text_normalizer import normalize_text


def _build_tfidf_union(
    word_ngram=(1, 2),
    word_min_df=1,
    char_ngram=(3, 5),
    char_min_df=2,
) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=word_ngram,
                    min_df=word_min_df,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram,
                    min_df=char_min_df,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _eval_predictions(y_true, y_pred) -> dict[str, float]:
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


def _grouped_holdout_split(
    df: pd.DataFrame, target_col: str, group_col: str, n_splits: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ~80/20 stratified by target while keeping template groups strictly disjoint."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(df, df[target_col], groups=df[group_col]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def run_preprocessing_ablation(
    train_df: pd.DataFrame, target_col: str = "Intent_Operasional"
) -> list[dict[str, Any]]:
    """Compare 3 preprocessing variants via 4-fold StratifiedGroupKFold on train_df only."""
    stemmer = StemmerFactory().create_stemmer()

    variants = {
        "1. Minimal Lowercase": train_df["Pertanyaan"].astype(str).str.lower().tolist(),
        "2. Normalized (Slang+Typo+SafeFiller)": [
            normalize_text(t) for t in train_df["Pertanyaan"]
        ],
        "3. Normalized + Sastrawi Stemming": [
            stemmer.stem(normalize_text(t)) for t in train_df["Pertanyaan"]
        ],
    }

    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    y = train_df[target_col].values
    groups = train_df["template_group"].values

    results = []
    for name, texts in variants.items():
        X = np.array(texts, dtype=object)
        fold_f1s = []
        fold_accs = []
        t0 = time.perf_counter()
        for tr, va in sgkf.split(X, y, groups=groups):
            pipe = Pipeline(
                [
                    ("vec", _build_tfidf_union()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.5, class_weight="balanced", random_state=42),
                            cv=3,
                        ),
                    ),
                ]
            )
            pipe.fit(X[tr], y[tr])
            preds = pipe.predict(X[va])
            fold_f1s.append(f1_score(y[va], preds, average="macro", zero_division=0))
            fold_accs.append(accuracy_score(y[va], preds))
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "preprocessing": name,
                "cv_macro_f1": round(float(np.mean(fold_f1s)), 4),
                "cv_accuracy": round(float(np.mean(fold_accs)), 4),
                "cv_time_s": round(elapsed, 2),
            }
        )
    return results


def train_and_evaluate_intent_models(
    dataset_path: Path = PROCESSED_DATA_DIR / "dataset_chatbot_synced.csv",
    models_dir: Path = MODELS_DIR,
    include_embedding_model: bool = True,
) -> dict[str, Any]:
    """Train, benchmark, optimize, and save operational intent & 16-category classifiers."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_path)

    # 1. Imbalance analysis
    intent_counts = df["Intent_Operasional"].value_counts().to_dict()
    max_c, min_c = max(intent_counts.values()), min(intent_counts.values())
    imbalance_ratio = round(max_c / min_c, 2)

    cat_counts = df["Kategori"].value_counts().to_dict()
    cat_ratio = round(max(cat_counts.values()) / min(cat_counts.values()), 2)

    # 2. Leakage-free grouped split on operational intent
    train_df, test_df = _grouped_holdout_split(
        df, target_col="Intent_Operasional", group_col="template_group", n_splits=5
    )

    overlap_groups = set(train_df["template_group"]).intersection(set(test_df["template_group"]))
    assert len(overlap_groups) == 0, f"Template group leakage detected: {overlap_groups}"

    # 3. Preprocessing ablation (CV on train_df only)
    prep_ablation = run_preprocessing_ablation(train_df, target_col="Intent_Operasional")

    # 4. Benchmark candidate models on the SAME hold-out test set
    # Note: model selection / hyperparams are tuned via CV on train_df ONLY.
    X_train = train_df["clean_text"].fillna("").tolist()
    y_train = train_df["Intent_Operasional"].values
    X_test = test_df["clean_text"].fillna("").tolist()
    y_test = test_df["Intent_Operasional"].values

    candidates = {
        "MultinomialNB (TF-IDF)": Pipeline(
            [("vec", _build_tfidf_union()), ("clf", MultinomialNB(alpha=0.5))]
        ),
        "ComplementNB (TF-IDF)": Pipeline(
            [("vec", _build_tfidf_union()), ("clf", ComplementNB(alpha=0.5))]
        ),
        "LogisticRegression Unweighted (TF-IDF)": Pipeline(
            [
                ("vec", _build_tfidf_union()),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
            ]
        ),
        "LogisticRegression Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_tfidf_union()),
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
                ("vec", _build_tfidf_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, random_state=42), cv=3
                    ),
                ),
            ]
        ),
        "LinearSVC Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_tfidf_union()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.5, class_weight="balanced", random_state=42), cv=3
                    ),
                ),
            ]
        ),
        "SGDClassifier Balanced (TF-IDF)": Pipeline(
            [
                ("vec", _build_tfidf_union()),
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

    comparison_rows = []
    for name, pipe in candidates.items():
        t_fit0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t_fit0

        t_pred0 = time.perf_counter()
        preds = pipe.predict(X_test)
        pred_ms = ((time.perf_counter() - t_pred0) / len(X_test)) * 1000.0

        metrics = _eval_predictions(y_test, preds)
        comparison_rows.append(
            {
                "model": name,
                **metrics,
                "train_time_s": round(fit_time, 3),
                "latency_ms_per_query": round(pred_ms, 3),
            }
        )

    # Optional Dense Embedding + LogisticRegression comparison
    if include_embedding_model:
        try:
            from sentence_transformers import SentenceTransformer
            from src.config import EMBEDDING_MODEL_NAME

            emb_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
            t_fit0 = time.perf_counter()
            E_train = emb_model.encode(
                [f"query: {t}" for t in train_df["Pertanyaan"]],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            emb_clf = LogisticRegression(
                C=4.0, class_weight="balanced", max_iter=1000, random_state=42
            )
            emb_clf.fit(E_train, y_train)
            fit_time = time.perf_counter() - t_fit0

            t_pred0 = time.perf_counter()
            E_test = emb_model.encode(
                [f"query: {t}" for t in test_df["Pertanyaan"]],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            emb_preds = emb_clf.predict(E_test)
            pred_ms = ((time.perf_counter() - t_pred0) / len(X_test)) * 1000.0

            emb_metrics = _eval_predictions(y_test, emb_preds)
            comparison_rows.append(
                {
                    "model": f"Dense Embedding ({EMBEDDING_MODEL_NAME}) + LogReg Balanced",
                    **emb_metrics,
                    "train_time_s": round(fit_time, 3),
                    "latency_ms_per_query": round(pred_ms, 3),
                }
            )
        except Exception as exc:
            print(f"[WARN] Embedding intent benchmark skipped: {exc}")

    # 5. Hyperparameter Optimization (CV on train_df ONLY!)
    tuning_pipe = Pipeline(
        [
            (
                "vec",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(analyzer="word", sublinear_tf=True, max_df=0.95)),
                        ("char", TfidfVectorizer(analyzer="char_wb", sublinear_tf=True, max_df=0.95)),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1500, random_state=42),
            ),
        ]
    )
    param_grid = {
        "vec__word__ngram_range": [(1, 2), (1, 3)],
        "vec__char__ngram_range": [(3, 4), (3, 5)],
        "vec__char__min_df": [1, 2],
        "clf__C": [1.0, 2.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    cv_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=tuning_pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv_splitter,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train, groups=train_df["template_group"].values)
    best_intent_pipe = grid.best_estimator_

    # Evaluate tuned model on hold-out test
    t_pred0 = time.perf_counter()
    best_preds = best_intent_pipe.predict(X_test)
    best_latency_ms = ((time.perf_counter() - t_pred0) / len(X_test)) * 1000.0
    best_metrics = _eval_predictions(y_test, best_preds)

    comparison_rows.append(
        {
            "model": "Tuned LogisticRegression (GridSearchCV on Train CV)",
            **best_metrics,
            "train_time_s": round(float(grid.refit_time_), 3),
            "latency_ms_per_query": round(best_latency_ms, 3),
        }
    )

    # Also tune LinearSVC balanced for comparison and pick winner on CV Macro F1
    svc_pipe = Pipeline(
        [
            (
                "vec",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(analyzer="word", sublinear_tf=True, max_df=0.95)),
                        ("char", TfidfVectorizer(analyzer="char_wb", sublinear_tf=True, max_df=0.95)),
                    ]
                ),
            ),
            ("clf", SVC(kernel="linear", probability=True, random_state=42)),
        ]
    )
    svc_grid = GridSearchCV(
        estimator=svc_pipe,
        param_grid={
            "vec__word__ngram_range": [(1, 2), (1, 3)],
            "vec__char__ngram_range": [(3, 5)],
            "clf__C": [0.5, 1.0, 2.0, 5.0],
            "clf__class_weight": [None, "balanced"],
        },
        scoring="f1_macro",
        cv=cv_splitter,
        n_jobs=-1,
        verbose=0,
    )
    svc_grid.fit(X_train, y_train, groups=train_df["template_group"].values)
    t_pred0 = time.perf_counter()
    svc_preds = svc_grid.best_estimator_.predict(X_test)
    svc_latency_ms = ((time.perf_counter() - t_pred0) / len(X_test)) * 1000.0
    svc_metrics = _eval_predictions(y_test, svc_preds)

    comparison_rows.append(
        {
            "model": "Tuned LinearSVC (GridSearchCV on Train CV)",
            **svc_metrics,
            "train_time_s": round(float(svc_grid.refit_time_), 3),
            "latency_ms_per_query": round(svc_latency_ms, 3),
        }
    )

    # Pick final model strictly by CV score (never by test score!)
    if svc_grid.best_score_ >= grid.best_score_:
        selected_name = "Tuned LinearSVC (GridSearchCV on Train CV)"
        selected_pipe = svc_grid.best_estimator_
        selected_cv_f1 = float(svc_grid.best_score_)
        selected_best_params = {k: str(v) for k, v in svc_grid.best_params_.items()}
        selected_test_preds = svc_preds
        selected_test_metrics = svc_metrics
    else:
        selected_name = "Tuned LogisticRegression (GridSearchCV on Train CV)"
        selected_pipe = best_intent_pipe
        selected_cv_f1 = float(grid.best_score_)
        selected_best_params = {k: str(v) for k, v in grid.best_params_.items()}
        selected_test_preds = best_preds
        selected_test_metrics = best_metrics

    # Error analysis on hold-out test
    errors = []
    for idx_row, pred in enumerate(selected_test_preds):
        true_lbl = y_test[idx_row]
        if pred != true_lbl:
            errors.append(
                {
                    "id": int(test_df.iloc[idx_row]["ID"]),
                    "pertanyaan": str(test_df.iloc[idx_row]["Pertanyaan"]),
                    "true_intent": str(true_lbl),
                    "pred_intent": str(pred),
                }
            )

    classes = [str(c) for c in selected_pipe.classes_]
    cm = confusion_matrix(y_test, selected_test_preds, labels=classes).tolist()
    cls_report = classification_report(
        y_test, selected_test_preds, output_dict=True, zero_division=0
    )

    # Refit final operational intent pipeline on full synced dataset for production serving
    selected_pipe.fit(df["clean_text"].fillna("").tolist(), df["Intent_Operasional"].values)
    intent_pkl_path = models_dir / "intent_pipeline.pkl"
    with open(intent_pkl_path, "wb") as f:
        pickle.dump(selected_pipe, f)

    # 6. Train & Evaluate 16-Category FAQ Classifier (same leakage-free grouped split)
    cat_train, cat_test = _grouped_holdout_split(
        df, target_col="Kategori", group_col="template_group", n_splits=5
    )
    cat_pipe = Pipeline(
        [
            ("vec", _build_tfidf_union(word_ngram=(1, 2), char_ngram=(3, 5), char_min_df=1)),
            (
                "clf",
                SVC(kernel="linear", C=2.0, class_weight="balanced", probability=True, random_state=42),
            ),
        ]
    )
    cat_pipe.fit(cat_train["clean_text"].fillna("").tolist(), cat_train["Kategori"].values)
    cat_test_preds = cat_pipe.predict(cat_test["clean_text"].fillna("").tolist())
    cat_test_metrics = _eval_predictions(cat_test["Kategori"].values, cat_test_preds)

    # Refit 16-category classifier on full synced dataset for serving
    cat_pipe.fit(df["clean_text"].fillna("").tolist(), df["Kategori"].values)
    cat_pkl_path = models_dir / "category_pipeline.pkl"
    with open(cat_pkl_path, "wb") as f:
        pickle.dump(cat_pipe, f)

    metadata = {
        "selected_model": selected_name,
        "selected_cv_macro_f1": round(selected_cv_f1, 4),
        "best_params": selected_best_params,
        "operational_intents": classes,
        "intent_distribution": intent_counts,
        "intent_imbalance_ratio": imbalance_ratio,
        "category_distribution": cat_counts,
        "category_imbalance_ratio": cat_ratio,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "template_group_overlap": 0,
        "test_metrics": selected_test_metrics,
        "confusion_matrix": {"labels": classes, "matrix": cm},
        "classification_report": cls_report,
        "test_errors_count": len(errors),
        "test_errors_sample": errors[:25],
        "category_17_test_metrics": cat_test_metrics,
        "preprocessing_ablation": prep_ablation,
        "model_comparison": sorted(
            comparison_rows, key=lambda r: r["macro_f1"], reverse=True
        ),
        "artifact_size_kb": round(intent_pkl_path.stat().st_size / 1024, 2),
    }

    (models_dir / "intent_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate_intent_models(include_embedding_model=False)
    print("Selected Intent Model:", meta["selected_model"])
    print("CV Macro F1:", meta["selected_cv_macro_f1"])
    print("Hold-out Test Metrics:", meta["test_metrics"])
    print("\n=== MODEL COMPARISON ===")
    print(pd.DataFrame(meta["model_comparison"]).to_string(index=False))
    print("\n=== PREPROCESSING ABLATION ===")
    print(pd.DataFrame(meta["preprocessing_ablation"]).to_string(index=False))
    print("\n=== 17-CATEGORY TEST METRICS ===")
    print(meta["category_17_test_metrics"])
