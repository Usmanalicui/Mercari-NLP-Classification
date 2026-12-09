# Mercari NLP evaluation results

- Rows in full dataset: 1,482,535
- Unique-content modeling sample: 299,935 (train 239,948; validation 59,987)
- Main categories: 10; two-level category paths: 138
- Retained child paths: 53 (minimum full-data support 5,000)
- Shared TF-IDF vocabulary size: 120,000
- Selection criterion: validation weighted F1 for the variable-depth output, then macro F1 and accuracy.

| Model | Level | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | main_category | 0.8078 | 0.6709 | 0.7629 | 0.7021 | 0.8534 | 0.8078 | 0.8219 |
| Multinomial Naive Bayes | variable_depth_category | 0.6804 | 0.5801 | 0.6541 | 0.5990 | 0.7342 | 0.6804 | 0.6903 |
| Linear SVM | main_category | 0.8726 | 0.7478 | 0.7643 | 0.7556 | 0.8754 | 0.8726 | 0.8737 |
| Linear SVM | variable_depth_category | 0.7768 | 0.6735 | 0.6902 | 0.6808 | 0.7778 | 0.7768 | 0.7766 |

Selected model: **Linear SVM**.

The complete confusion matrices are in the matching CSV files. The PNG matrices display the most frequent classes for readability.
The competition test split is not used here; the reported results come from a stratified validation split of the supplied training TSV.
