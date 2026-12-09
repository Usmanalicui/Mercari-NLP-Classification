"""Streamlit interface for the saved Mercari hierarchical classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from mercari_nlp import predict_one


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


@st.cache_resource
def load_assets():
    model_path = ARTIFACTS / "hierarchical_model.joblib"
    vectorizer_path = ARTIFACTS / "tfidf_vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None, None
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    result_path = ARTIFACTS / "evaluation_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    return model, vectorizer, results


st.set_page_config(
    page_title="Mercari Product Category Finder",
    page_icon="🛍️",
    layout="wide",
)

st.title("🛍️ Mercari Product Category Finder")
st.write(
    "Enter a listing title and description to predict its main product category. "
    "When the listing gives enough evidence, the classifier also returns a supported subcategory."
)

model, vectorizer, results = load_assets()
if model is None:
    st.error("The saved model files are missing. Run `python train.py` before starting the app.")
    st.code("python train.py --data \"Price Suggestion Challange.tsv\"\nstreamlit run app.py", language="powershell")
    st.stop()

with st.sidebar:
    st.header("About this classifier")
    st.write("**Input:** product name, optional brand, and item description")
    st.write("**Method:** TF-IDF word features with a two-stage hierarchical classifier")
    st.write("**Rare labels:** low-support child categories fall back to their main category")
    st.write(f"**Saved model:** {model['family']}")
    if results:
        st.caption(
            f"Validation sample: {results['sampling']['validation_rows']:,} listings; "
            f"child support threshold: {results['dataset']['rare_child_threshold']:,}."
        )

with st.form("product_form"):
    name = st.text_input("Product name", placeholder="e.g. Wireless Bluetooth headphones")
    brand = st.text_input("Brand (optional)", placeholder="e.g. Sony")
    description = st.text_area(
        "Item description",
        placeholder="Describe the product, condition, size, features, or included items…",
        height=180,
    )
    submitted = st.form_submit_button("Predict category", type="primary", use_container_width=True)

if submitted:
    if not name.strip() and not description.strip():
        st.warning("Enter a product name or description first.")
    else:
        prediction = predict_one(model, vectorizer, name, brand, description)
        st.subheader("Prediction")
        st.success(prediction["predicted_category"])
        st.caption(
            f"Returned at the **{prediction['prediction_level']}** level. "
            "A parent category is returned when the model's training data does not support a reliable child label."
        )

        score_columns = st.columns(2)
        main_kind, main_value = prediction["main_score"]
        score_columns[0].metric(
            "Main category score",
            f"{main_value:.3f}" if pd.notna(main_value) else "Unavailable",
            main_kind,
        )
        if prediction["subcategory_score"] is None:
            score_columns[1].metric("Child prediction", "Parent fallback", "No child model for this category")
        else:
            child_kind, child_value = prediction["subcategory_score"]
            score_columns[1].metric(
                "Second-stage score",
                f"{child_value:.3f}" if pd.notna(child_value) else "Unavailable",
                child_kind,
            )
        if model["family"] == "Linear SVM":
            st.caption("SVM decision margins are relative model scores, not calibrated probabilities.")
        else:
            st.caption("Naive Bayes scores are conditional model probabilities; they are not calibrated confidence guarantees.")

if results:
    st.divider()
    with st.expander("Model comparison and evaluation", expanded=False):
        st.write("Results use a stratified validation split of the supplied training TSV.")
        comparison_rows = []
        for family, scopes in results["models_compared"].items():
            for scope, metrics in scopes.items():
                if scope.endswith("classification_report"):
                    continue
                comparison_rows.append({"Model": family, "Evaluation level": scope.replace("_", " "), **metrics})
        st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)
        matrix_path = ARTIFACTS / "confusion_matrix_variable_depth_top25.png"
        if matrix_path.exists():
            st.image(str(matrix_path), caption="Best model validation confusion matrix (top 25 classes)", use_container_width=True)
        st.caption("Complete confusion matrices and per-class evaluation reports are included in the project artifacts.")

st.divider()
st.caption(
    "Dataset: Mercari Price Suggestion Challenge on Kaggle. This academic project predicts product categories; "
    "the original competition objective was price prediction."
)
