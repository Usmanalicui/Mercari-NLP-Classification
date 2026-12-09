# Mercari Product Category Classification with NLP

This project turns Mercari product titles, brands, and descriptions into a variable-depth category prediction. Common two-level categories are predicted at the child level. When a child category has fewer than the configured number of records, the training target is its main category, so the model can return a broader label when the data does not support a specific one.

## Dataset

- **Source:** [Mercari Price Suggestion Challenge (Kaggle)](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge)
- **Local file:** `Price Suggestion Challange.tsv` (downloaded separately from Kaggle; excluded from Git)
- **Input text columns:** `name`, `brand_name`, `item_description`
- **Original target:** `category_name`, a three-level path such as `Women/Tops & Blouses/Blouse`
- **Project target:** the first two category levels (for example, `Women/Tops & Blouses`); paths below the support threshold map to their main category
- The competition test split is not included in the workspace. Evaluation uses a stratified validation split from the supplied training TSV.

The dataset license and the instructor's topic approval should be confirmed before submission.

## Run locally

Use Python 3.11. The saved model was built with the versions pinned in `requirements.txt`, so keep that runtime and dependency set for inference.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --data "Price Suggestion Challange.tsv"
streamlit run app.py
```

The default training run audits the full TSV in chunks, samples up to 300,000 unique-content listings with stratified quotas, makes an 80/20 stratified train/validation split, compares Multinomial Naive Bayes and Linear SVM systems, selects by validation weighted F1 (macro F1 and accuracy break ties), and refits the selected system on the complete modeling sample.

Useful options:

```powershell
python train.py --data "Price Suggestion Challange.tsv" --sample-size 150000 --min-child-count 3000 --seed 42
```

## Method

1. **Audit:** report file dimensions, missing or blank values, class counts, repeated content keys, description placeholders, and text lengths.
2. **Clean:** unescape HTML entities, normalize Unicode, remove HTML tags, replace URLs, lowercase, normalize whitespace, use an `unknown brand` token for missing brands, and treat the repeated “No description yet” placeholder as an empty description.
3. **Represent:** combine title, brand and description, then create word unigram and bigram TF-IDF features.
4. **Handle rare child categories:** retain a two-level category when its count in the full data is at least 5,000 by default; map the remaining examples to their main category.
5. **Classify hierarchically:** Stage 1 predicts one of the main categories. Stage 2 uses a separate classifier within that main category to predict an eligible child category or its parent fallback.
6. **Compare:** train both Multinomial Naive Bayes (balanced example weights) and Linear SVM (balanced class weights). Report accuracy, macro and weighted precision/recall/F1, classification reports, and confusion matrices.
7. **Persist and serve:** save the vectorizer and best model, then load those files in the Streamlit app without retraining.

## Evaluation and saved files

`artifacts/` contains the dataset audit, class distributions, model comparison, validation reports, full confusion matrices in CSV, readable confusion matrix images, the selected trained model, and its TF-IDF vectorizer. The PNG confusion matrix shows the most frequent classes; the CSV contains the full matrix. `presentation-output/Mercari_NLP_Classification_Project.pptx` contains the editable final presentation.

Metrics describe the stratified validation holdout, not the separate Kaggle competition test set. Because the file provided to this project contains training records only, there is no independent labeled test set in the workspace.

For the Linear SVM, the app displays decision margins and labels them as uncalibrated scores. For Naive Bayes, the app displays the model's conditional probabilities and explains that they are not calibrated confidence guarantees.

## Deployment

The app is deployable on Streamlit Community Cloud after the repository is pushed to GitHub and the generated files in `artifacts/` are included. Select Python 3.11 in the deployment's advanced settings, select `app.py` as the entry point, and deploy. Keep the raw Kaggle TSV out of Git; `.gitignore` excludes it. The saved model and vectorizer together are about 32 MB.

GitHub repository and live app links are added here after publishing:

- GitHub: [Mercari NLP Classification](https://github.com/Usmanalicui/Mercari-NLP-Classification)
- Streamlit app: _pending deployment_

## Project files

- `train.py` — full-data audit, stratified sampling, model comparison, evaluation and artifact saving
- `mercari_nlp.py` — text cleaning, TF-IDF configuration and hierarchical model helpers
- `app.py` — Streamlit prediction interface
- `requirements.txt` — runtime dependencies
- `artifacts/` — generated metrics, plots, model and vectorizer
- `presentation-output/` — editable 10-slide presentation

## Suggested presentation points

- The raw competition categories form a hierarchy, and rare child categories are unreliable to predict individually.
- The system first predicts a main category, then a specialized child or a parent fallback.
- Macro F1 gives each output class equal weight; weighted F1 reflects the observed validation class frequencies.
- TF-IDF makes listing words and short phrases into sparse numeric features suitable for linear text classifiers.
- The confusion matrix shows which category labels the selected model mixes up.
