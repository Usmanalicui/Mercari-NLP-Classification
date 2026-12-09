"""Reusable text and hierarchical classification helpers for the Mercari project."""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Normalize noisy listing text while keeping informative words and numbers."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" URL ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip().lower()


def make_document(name: Any, brand: Any, description: Any) -> str:
    """Create one model input from title, brand and description."""
    name_text = clean_text(name)
    brand_text = clean_text(brand) or "unknown brand"
    description_text = clean_text(description)
    if description_text == "no description yet":
        description_text = ""
    return f"{name_text} {brand_text} {description_text}".strip()


def make_vectorizer() -> TfidfVectorizer:
    """Word TF-IDF with unigrams and bigrams for product vocabulary and phrases."""
    return TfidfVectorizer(
        lowercase=False,  # make_document already lowercases and normalizes text
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.98,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def _fit_classifier(family: str, X, y: np.ndarray, seed: int):
    if family == "Multinomial Naive Bayes":
        model = MultinomialNB(alpha=0.2)
        counts = Counter(y.tolist())
        n_classes = len(counts)
        sample_weight = np.asarray(
            [len(y) / (n_classes * counts[label]) for label in y], dtype=np.float64
        )
        model.fit(X, y, sample_weight=sample_weight)
        return model
    if family == "Linear SVM":
        model = LinearSVC(
            class_weight="balanced",
            random_state=seed,
            dual="auto",
            max_iter=3000,
        )
        model.fit(X, y)
        return model
    raise ValueError(f"Unsupported model family: {family}")


def fit_hierarchical_system(
    X,
    main_labels: np.ndarray,
    target_labels: np.ndarray,
    family: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit main-category and one child/fallback classifier per main category."""
    main_model = _fit_classifier(family, X, main_labels, seed)
    child_models: dict[str, Any | None] = {}
    for main in sorted(set(main_labels.tolist())):
        indices = np.flatnonzero(main_labels == main)
        child_targets = target_labels[indices]
        if len(np.unique(child_targets)) < 2:
            child_models[main] = None
        else:
            child_models[main] = _fit_classifier(
                family, X[indices], child_targets, seed
            )
    return {
        "family": family,
        "main_model": main_model,
        "child_models": child_models,
    }


def predict_hierarchical(system: dict[str, Any], X) -> tuple[np.ndarray, np.ndarray]:
    """Predict a main category, then a supported child or its parent fallback."""
    main_predictions = system["main_model"].predict(X)
    final_predictions = np.empty(len(main_predictions), dtype=object)
    for main in np.unique(main_predictions):
        mask = main_predictions == main
        child_model = system["child_models"].get(str(main))
        if child_model is None:
            final_predictions[mask] = main
        else:
            final_predictions[mask] = child_model.predict(X[mask])
    return main_predictions, final_predictions


def score_for_class(estimator, X, label: str) -> tuple[str, float]:
    """Return a supported class probability or an explicitly uncalibrated SVM margin."""
    if hasattr(estimator, "predict_proba"):
        classes = estimator.classes_.tolist()
        if label in classes:
            probability = estimator.predict_proba(X)[0, classes.index(label)]
            return "probability", float(probability)
    if hasattr(estimator, "decision_function"):
        classes = estimator.classes_.tolist()
        scores = np.asarray(estimator.decision_function(X))[0]
        if scores.ndim == 0 or scores.size == 1:
            return "decision margin (not a probability)", float(scores.reshape(-1)[0])
        if label in classes:
            return "decision margin (not a probability)", float(scores[classes.index(label)])
    return "score unavailable", float("nan")


def predict_one(system: dict[str, Any], vectorizer, name: str, brand: str, description: str):
    """Return the final path, stage predictions and stage-specific confidence values."""
    document = make_document(name, brand, description)
    X = vectorizer.transform([document])
    main = str(system["main_model"].predict(X)[0])
    child_model = system["child_models"].get(main)
    if child_model is None:
        final = main
        child_score = None
    else:
        final = str(child_model.predict(X)[0])
        child_score = score_for_class(child_model, X, final)
    main_score = score_for_class(system["main_model"], X, main)
    return {
        "main_category": main,
        "predicted_category": final,
        "prediction_level": "main category" if final == main else "subcategory",
        "main_score": main_score,
        "subcategory_score": child_score,
    }
