"""Audit the Mercari TSV, compare two hierarchical NLP systems, and save the winner."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from mercari_nlp import fit_hierarchical_system, make_document, make_vectorizer, predict_hierarchical


REQUIRED_COLUMNS = [
    "train_id",
    "name",
    "item_condition_id",
    "category_name",
    "brand_name",
    "price",
    "shipping",
    "item_description",
]
TEXT_COLUMNS = ["name", "brand_name", "item_description"]
DUPLICATE_KEY_COLUMNS = ["name", "brand_name", "item_description", "category_name"]
MODEL_FAMILIES = ["Multinomial Naive Bayes", "Linear SVM"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Price Suggestion Challange.tsv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--sample-size", type=int, default=300_000)
    parser.add_argument("--min-child-count", type=int, default=5_000)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    return parser.parse_args()


def clean_category_columns(categories: pd.Series) -> tuple[pd.Series, pd.Series]:
    category = categories.astype(str).str.strip()
    main = category.str.split("/", n=1).str[0]
    child = category.str.extract(r"^([^/]+/[^/]+)", expand=False)
    child = child.fillna(main)
    return main, child


def collect_full_audit(data_path: Path, chunk_size: int) -> dict:
    """Read the whole TSV in chunks and calculate source-data facts."""
    row_count = 0
    blank_counts = Counter({column: 0 for column in REQUIRED_COLUMNS})
    main_counts: Counter = Counter()
    child_counts: Counter = Counter()
    text_char_stats = {
        column: {"total": 0, "sum": 0, "min": None, "max": 0}
        for column in TEXT_COLUMNS
    }
    description_placeholder_count = 0
    seen_content_hashes: set[int] = set()
    duplicate_content_count = 0

    for chunk in pd.read_csv(
        data_path,
        sep="\t",
        usecols=REQUIRED_COLUMNS,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
    ):
        row_count += len(chunk)
        for column in REQUIRED_COLUMNS:
            blank_counts[column] += int(chunk[column].astype(str).str.strip().eq("").sum())

        category = chunk["category_name"].astype(str).str.strip()
        valid = category.ne("")
        if valid.any():
            main, child = clean_category_columns(category[valid])
            main_counts.update(main.value_counts().to_dict())
            child_counts.update(child.value_counts().to_dict())

        description_placeholder_count += int(
            chunk["item_description"].str.strip().str.lower().eq("no description yet").sum()
        )
        for column in TEXT_COLUMNS:
            lengths = chunk[column].astype(str).str.len()
            stats = text_char_stats[column]
            stats["total"] += len(lengths)
            stats["sum"] += int(lengths.sum())
            if len(lengths):
                current_min = int(lengths.min())
                stats["min"] = current_min if stats["min"] is None else min(stats["min"], current_min)
                stats["max"] = max(stats["max"], int(lengths.max()))

        # A content key excludes the unique train_id and checks for repeated
        # name/brand/description/category combinations across chunk boundaries.
        hashes = pd.util.hash_pandas_object(
            chunk[DUPLICATE_KEY_COLUMNS], index=False
        )
        duplicate_content_count += int(hashes.duplicated().sum())
        unique_hashes = hashes[~hashes.duplicated()]
        duplicate_content_count += int(unique_hashes.isin(seen_content_hashes).sum())
        seen_content_hashes.update(unique_hashes.astype("uint64").tolist())

    for column, stats in text_char_stats.items():
        stats["mean"] = round(stats["sum"] / stats["total"], 2) if stats["total"] else 0
        del stats["sum"]
        del stats["total"]

    return {
        "dataset_name": "Mercari Price Suggestion Challenge training data",
        "source_url": "https://www.kaggle.com/competitions/mercari-price-suggestion-challenge",
        "input_file": data_path.name,
        "file_size_bytes": data_path.stat().st_size,
        "record_count": row_count,
        "columns": REQUIRED_COLUMNS,
        "input_text_columns": TEXT_COLUMNS,
        "original_target_column": "category_name",
        "missing_or_blank_values_by_column": dict(blank_counts),
        "main_category_count": len(main_counts),
        "main_category_distribution": {label: int(count) for label, count in main_counts.most_common()},
        "two_level_category_count": len(child_counts),
        "two_level_category_distribution": {label: int(count) for label, count in child_counts.most_common()},
        "duplicate_content_records": duplicate_content_count,
        "duplicate_definition": "Repeated name + brand_name + item_description + category_name; train_id excluded.",
        "description_placeholder_count": description_placeholder_count,
        "text_character_lengths": text_char_stats,
    }


def build_mapped_counts(child_counts: Counter, minimum_count: int) -> Counter:
    mapped = Counter()
    for child, count in child_counts.items():
        main = child.split("/", 1)[0]
        mapped[child if count >= minimum_count else main] += count
    return mapped


def allocate_quotas(counts: Counter, requested: int) -> dict[str, int]:
    total = sum(counts.values())
    n = min(requested, total)
    exact = {label: n * count / total for label, count in counts.items()}
    quotas = {label: min(counts[label], math.floor(value)) for label, value in exact.items()}
    left = n - sum(quotas.values())
    order = sorted(counts, key=lambda label: exact[label] - math.floor(exact[label]), reverse=True)
    while left:
        changed = False
        for label in order:
            if quotas[label] < counts[label]:
                quotas[label] += 1
                left -= 1
                changed = True
                if left == 0:
                    break
        if not changed:
            break
    return quotas


def stratified_reservoir_sample(
    data_path: Path,
    child_counts: Counter,
    mapped_counts: Counter,
    min_child_count: int,
    sample_size: int,
    chunk_size: int,
    seed: int,
) -> pd.DataFrame:
    """Keep a uniform random sample with exact class quotas using chunked reads."""
    quotas = allocate_quotas(mapped_counts, sample_size)
    reservoirs: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(seed)
    for chunk in pd.read_csv(
        data_path,
        sep="\t",
        usecols=REQUIRED_COLUMNS,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
    ):
        category = chunk["category_name"].astype(str).str.strip()
        valid = category.ne("")
        if not valid.any():
            continue
        main, child = clean_category_columns(category)
        counts = child.map(child_counts).fillna(0)
        chunk["main_cat"] = main
        chunk["child_cat"] = child
        chunk["target_label"] = child.where(counts >= min_child_count, main)
        chunk["__random_key"] = rng.random(len(chunk))
        valid_chunk = chunk.loc[valid]
        for label, group in valid_chunk.groupby("target_label", sort=False):
            quota = quotas.get(str(label), 0)
            if quota == 0:
                continue
            previous = reservoirs.get(str(label))
            candidates = group.nsmallest(quota, "__random_key")
            if previous is not None:
                candidates = pd.concat([previous, candidates], ignore_index=True)
            reservoirs[str(label)] = candidates.nsmallest(quota, "__random_key")

    sample = pd.concat(reservoirs.values(), ignore_index=True)
    before = len(sample)
    sample = sample.drop_duplicates(subset=DUPLICATE_KEY_COLUMNS, keep="first").reset_index(drop=True)
    sample.attrs["duplicate_rows_removed_from_sample"] = before - len(sample)
    if sample["target_label"].value_counts().min() < 2:
        raise ValueError("The sampled data has a class with fewer than two records. Increase --sample-size.")
    return sample


def metric_summary(y_true, y_pred, labels=None) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
    }


def save_confusion_outputs(output_dir: Path, scope: str, y_true, y_pred, labels: list[str], top_n: int = 25):
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(output_dir / f"confusion_matrix_{scope}.csv")
    support = Counter(y_true)
    shown = sorted(labels, key=lambda label: support.get(label, 0), reverse=True)[:top_n]
    shown_matrix = confusion_matrix(y_true, y_pred, labels=shown)
    fig_size = max(8, min(16, 0.42 * len(shown)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(shown_matrix, cmap="Blues", interpolation="nearest")
    ax.set_title(f"{scope.replace('_', ' ').title()} confusion matrix — top {len(shown)} classes")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(range(len(shown)), labels=shown, rotation=90, fontsize=7)
    ax.set_yticks(range(len(shown)), labels=shown, fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{scope}_top{len(shown)}.png", dpi=170)
    plt.close(fig)


def save_distribution_chart(output_dir: Path, counts: Counter, filename: str, title: str, top_n: int = 20):
    selected = counts.most_common(top_n)
    labels, values = zip(*selected)
    fig, ax = plt.subplots(figsize=(11, max(5, 0.32 * len(selected))))
    ax.barh(list(reversed(labels)), list(reversed(values)), color="#4969A8")
    ax.set_title(title)
    ax.set_xlabel("Records")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=170)
    plt.close(fig)


def main():
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.data.resolve()}")
    if args.sample_size < 1000:
        raise ValueError("--sample-size must be at least 1000 for a useful comparison.")
    if args.min_child_count < 1:
        raise ValueError("--min-child-count must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Auditing {args.data} in chunks of {args.chunk_size:,} rows...", flush=True)
    audit = collect_full_audit(args.data, args.chunk_size)
    child_counts = Counter(audit["two_level_category_distribution"])
    main_counts = Counter(audit["main_category_distribution"])
    mapped_counts = build_mapped_counts(child_counts, args.min_child_count)
    audit["rare_child_threshold"] = args.min_child_count
    audit["retained_child_category_count"] = sum(
        count >= args.min_child_count for count in child_counts.values()
    )
    audit["variable_depth_target_class_count"] = len(mapped_counts)
    audit["variable_depth_target_distribution"] = dict(mapped_counts.most_common())
    audit_path = args.output / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    pd.DataFrame(main_counts.most_common(), columns=["main_category", "records"]).to_csv(
        args.output / "main_category_counts.csv", index=False
    )
    pd.DataFrame(child_counts.most_common(), columns=["two_level_category", "records"]).to_csv(
        args.output / "two_level_category_counts.csv", index=False
    )
    pd.DataFrame(mapped_counts.most_common(), columns=["mapped_target", "records"]).to_csv(
        args.output / "variable_depth_target_counts.csv", index=False
    )
    save_distribution_chart(
        args.output,
        mapped_counts,
        "class_distribution_top20.png",
        "Variable-depth target distribution (top 20)",
    )

    print(
        f"Audited {audit['record_count']:,} rows, {audit['main_category_count']} main classes, "
        f"{audit['two_level_category_count']} two-level paths; repeated content keys: "
        f"{audit['duplicate_content_records']:,}.",
        flush=True,
    )
    print(f"Selecting up to {args.sample_size:,} rows with stratified class quotas...", flush=True)
    sample = stratified_reservoir_sample(
        args.data,
        child_counts,
        mapped_counts,
        args.min_child_count,
        args.sample_size,
        args.chunk_size,
        args.seed,
    )
    sample_duplicates_removed = int(sample.attrs.get("duplicate_rows_removed_from_sample", 0))
    sample["document"] = [
        make_document(name, brand, description)
        for name, brand, description in zip(
            sample["name"], sample["brand_name"], sample["item_description"]
        )
    ]
    sample = sample.loc[sample["document"].str.len().gt(0)].reset_index(drop=True)
    labels = sample["target_label"].to_numpy()
    main_labels = sample["main_cat"].to_numpy()
    documents = sample["document"].to_numpy()
    train_idx, validation_idx = train_test_split(
        np.arange(len(sample)),
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=labels,
    )
    print(
        f"Sample ready: {len(sample):,} unique-content rows; "
        f"train {len(train_idx):,}, validation {len(validation_idx):,}.",
        flush=True,
    )

    print("Fitting the shared TF-IDF vocabulary...", flush=True)
    evaluation_vectorizer = make_vectorizer()
    X_train = evaluation_vectorizer.fit_transform(documents[train_idx])
    X_validation = evaluation_vectorizer.transform(documents[validation_idx])
    print(
        f"TF-IDF matrix: {X_train.shape[0]:,} x {X_train.shape[1]:,}, "
        f"{X_train.nnz:,} nonzero training values.",
        flush=True,
    )

    evaluations = {}
    systems = {}
    for family in MODEL_FAMILIES:
        print(f"Training {family} hierarchical system...", flush=True)
        system = fit_hierarchical_system(
            X_train,
            main_labels[train_idx],
            labels[train_idx],
            family,
            args.seed,
        )
        predicted_main, predicted_hierarchical = predict_hierarchical(system, X_validation)
        main_metrics = metric_summary(main_labels[validation_idx], predicted_main)
        all_hierarchical_labels = sorted(set(labels.tolist()) | set(predicted_hierarchical.tolist()))
        hierarchical_metrics = metric_summary(
            labels[validation_idx], predicted_hierarchical, labels=all_hierarchical_labels
        )
        evaluations[family] = {
            "main_category": main_metrics,
            "variable_depth_category": hierarchical_metrics,
            "main_classification_report": classification_report(
                main_labels[validation_idx], predicted_main, output_dict=True, zero_division=0
            ),
            "variable_depth_classification_report": classification_report(
                labels[validation_idx],
                predicted_hierarchical,
                labels=all_hierarchical_labels,
                output_dict=True,
                zero_division=0,
            ),
        }
        systems[family] = system
        print(
            f"{family}: hierarchical accuracy {hierarchical_metrics['accuracy']:.4f}, "
            f"weighted F1 {hierarchical_metrics['f1_weighted']:.4f}, "
            f"macro F1 {hierarchical_metrics['f1_macro']:.4f}.",
            flush=True,
        )

    winner = max(
        MODEL_FAMILIES,
        key=lambda family: (
            evaluations[family]["variable_depth_category"]["f1_weighted"],
            evaluations[family]["variable_depth_category"]["f1_macro"],
            evaluations[family]["variable_depth_category"]["accuracy"],
        ),
    )
    best_system = systems[winner]
    best_main, best_hierarchical = predict_hierarchical(best_system, X_validation)
    main_label_list = sorted(set(main_labels.tolist()))
    target_label_list = sorted(set(labels.tolist()) | set(best_hierarchical.tolist()))
    save_confusion_outputs(
        args.output,
        "main",
        main_labels[validation_idx],
        best_main,
        main_label_list,
        top_n=len(main_label_list),
    )
    save_confusion_outputs(
        args.output,
        "variable_depth",
        labels[validation_idx],
        best_hierarchical,
        target_label_list,
        top_n=25,
    )
    comparison_rows = []
    for family in MODEL_FAMILIES:
        for scope in ("main_category", "variable_depth_category"):
            comparison_rows.append({"model": family, "evaluation_level": scope, **evaluations[family][scope]})
    pd.DataFrame(comparison_rows).to_csv(args.output / "model_comparison.csv", index=False)

    print(f"Selected {winner}. Refitting its vectorizer and classifiers on the complete sample...", flush=True)
    final_vectorizer = make_vectorizer()
    X_all = final_vectorizer.fit_transform(documents)
    final_system = fit_hierarchical_system(X_all, main_labels, labels, winner, args.seed)
    joblib.dump(final_vectorizer, args.output / "tfidf_vectorizer.joblib", compress=3)
    joblib.dump(final_system, args.output / "hierarchical_model.joblib", compress=3)

    summary = {
        "dataset": audit,
        "input_text_columns": TEXT_COLUMNS,
        "original_target_column": "category_name",
        "target_definition": (
            f"The two-level category path is retained when its full-data count is at least "
            f"{args.min_child_count:,}; otherwise its examples receive the main-category label."
        ),
        "preprocessing": [
            "Fill blank brand_name with the token 'unknown brand'; missing title/description become empty text.",
            "Unescape HTML entities, normalize Unicode (NFKC), remove HTML tags, replace URLs with URL, lowercase and normalize whitespace.",
            "Treat the 'No description yet' placeholder as an empty description.",
            "Join product name, brand and item description into one document.",
            "Use TF-IDF word unigrams and bigrams, English stop-word filtering, min_df=3 and a 120,000 feature cap.",
        ],
        "duplicate_rows_removed_from_sample": sample_duplicates_removed,
        "sampling": {
            "method": "Uniform random sampling within each variable-depth target class using exact stratified quotas.",
            "requested_rows": args.sample_size,
            "sampled_unique_content_rows": len(sample),
            "training_rows": len(train_idx),
            "validation_rows": len(validation_idx),
            "validation_fraction": args.validation_size,
            "random_seed": args.seed,
        },
        "tfidf": {"vocabulary_size": len(final_vectorizer.vocabulary_), "matrix_dtype": "float32"},
        "models_compared": evaluations,
        "selection_rule": "Highest validation weighted F1 at variable-depth category level; macro F1 then accuracy break ties.",
        "selected_model": winner,
        "saved_artifacts": ["tfidf_vectorizer.joblib", "hierarchical_model.joblib"],
    }
    (args.output / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    report = [
        "# Mercari NLP evaluation results",
        "",
        f"- Rows in full dataset: {audit['record_count']:,}",
        f"- Unique-content modeling sample: {len(sample):,} (train {len(train_idx):,}; validation {len(validation_idx):,})",
        f"- Main categories: {audit['main_category_count']}; two-level category paths: {audit['two_level_category_count']}",
        f"- Retained child paths: {audit['retained_child_category_count']} (minimum full-data support {args.min_child_count:,})",
        f"- Shared TF-IDF vocabulary size: {len(final_vectorizer.vocabulary_):,}",
        "- Selection criterion: validation weighted F1 for the variable-depth output, then macro F1 and accuracy.",
        "",
        "| Model | Level | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        report.append(
            "| {model} | {evaluation_level} | {accuracy:.4f} | {precision_macro:.4f} | {recall_macro:.4f} | {f1_macro:.4f} | {precision_weighted:.4f} | {recall_weighted:.4f} | {f1_weighted:.4f} |".format(**row)
        )
    report += [
        "",
        f"Selected model: **{winner}**.",
        "",
        "The complete confusion matrices are in the matching CSV files. The PNG matrices display the most frequent classes for readability.",
        "The competition test split is not used here; the reported results come from a stratified validation split of the supplied training TSV.",
    ]
    (args.output / "evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved evaluation outputs and model artifacts under {args.output.resolve()}.", flush=True)


if __name__ == "__main__":
    main()
