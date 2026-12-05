# Global Workforce Analysis and Salary Level Classification 2026

## 1. Project Overview

This project applies Natural Language Processing (NLP) and Machine Learning techniques to classify technology job advertisements into three salary categories: **Low, Medium, and High**.

The objective is to investigate whether job-related textual information, including job titles, technical skills, locations, and job descriptions, can provide useful signals for predicting salary levels.

The project implements an end-to-end classification pipeline covering data exploration, preprocessing, feature engineering, model training, evaluation, explainability, and prediction on unseen job advertisements.

## 2. Dataset

The project uses the [Open Global Workforce Intelligence 2026 dataset](https://www.kaggle.com/datasets/saitejabandaruin/open-global-workforce-intelligence-2026), consisting of two CSV files:

- `global_tech_market_2026.csv`
- `usajobs_tech_roles_2026.csv`

The two datasets were combined into a unified dataset containing **15,000 job advertisements**.

The dataset includes job titles, company names, locations, salary ranges in USD, technical stacks, data sources, job descriptions, and posting dates.

### Salary Classification

A salary midpoint was calculated for each advertisement using its minimum and maximum salary.

The midpoint distribution was divided into three approximately equal-sized categories using the 33rd and 67th percentiles.

| Salary Category | Salary Midpoint (USD) | Records |
|---|---:|---:|
| Low | Below $99,789.83 | 5,000 |
| Medium | $99,789.83–$134,002.17 | 5,000 |
| High | Above $134,002.17 | 5,000 |

These thresholds represent the distribution of this dataset and are not universal salary classifications.

## 3. Project Objectives

- Explore and validate the source datasets.
- Combine the datasets into a unified collection.
- Identify and prevent target leakage.
- Clean and preprocess job advertisement text.
- Engineer TF-IDF features from multiple textual fields.
- Train and compare Multinomial Naive Bayes and Logistic Regression.
- Tune model hyperparameters using cross-validation.
- Evaluate model performance using classification metrics and a confusion matrix.
- Apply SHAP to investigate influential features.
- Save and reload the selected model and vectorizer.
- Test predictions on manually constructed unseen job advertisements.

## 4. Methodology

### Data Preprocessing

An important issue identified during exploration was that all 15,000 job descriptions contained explicit salary information.

Since salary values were used to construct the target categories, these sentences were removed using regular expressions to prevent the model from learning the target directly from the input text.

Text fields were converted to lowercase and cleaned. Posting dates were converted to datetime format.

### Feature Engineering

Four text features were selected:

- Job title
- Technical stack
- Location
- Cleaned job description

The fields were combined into one textual representation.

Company names and source identifiers were excluded to reduce memorisation and source-specific bias. Salary values and the target variable were excluded to prevent leakage.

### TF-IDF Vectorization

Text was transformed into numerical features using `TfidfVectorizer` with:

- Unigrams and bigrams
- English stop-word removal
- `min_df=2`
- `max_features=10000`

The resulting vocabulary contained 707 features.

The vectorizer was fitted exclusively on the training data and then applied to the validation and test sets.

### Model Training and Validation

Two classification algorithms were investigated:

1. Multinomial Naive Bayes (MNB)
2. Logistic Regression (LR)

Hyperparameter tuning was performed using five-fold cross-validation.

| Model | Best Parameter | CV Macro F1 | Validation Macro F1 |
|---|---|---:|---:|
| Multinomial Naive Bayes | alpha = 5.0 | 83.73% | 83.56% |
| Logistic Regression | C = 1.0 | 86.50% | 86.48% |

Logistic Regression was selected because it achieved stronger cross-validation and validation results.

## 5. Final Model Evaluation

The selected Logistic Regression model was evaluated on an independent test set containing 2,250 advertisements.

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 86.53% |
| Macro Precision | 86.58% |
| Macro Recall | 86.53% |
| Macro F1-score | **86.39%** |

### Class-Level Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Low | 92% | 85% | 88% |
| Medium | 81% | 78% | 79% |
| High | 87% | 97% | 92% |

The model performed particularly well when identifying High salary advertisements. Medium was the most challenging category, with some advertisements classified as either Low or High.

### SHAP Explainability

SHAP (SHapley Additive exPlanations) was applied to investigate the features influencing Logistic Regression predictions.

Influential terms included:

- `senior`
- `usa`
- `data`
- `cloud architect`
- `staff engineer`

These features indicate associations learned by the model relating to seniority, geographic context, and specialised technical roles. They should not be interpreted as evidence of causation.

## 6. Unseen Job Advertisement Predictions

The final model and fitted TF-IDF vectorizer were saved and reloaded in a separate prediction notebook.

A reusable preprocessing function ensures that new advertisements undergo the same cleaning and feature-combination process used during training.

Four manually constructed advertisements were tested:

| Job Advertisement | Location | Prediction | Model Score |
|---|---|---|---:|
| Junior Python Developer | Cairo | Low | 87.16% |
| Senior Cloud Solutions Architect | New York | High | 99.96% |
| Data Scientist | Bengaluru | Low | 82.70% |
| Senior Machine Learning Engineer | London | Medium | 62.07% |

These examples demonstrate the prediction pipeline's functionality. They are illustrative rather than an independent accuracy evaluation because their actual salary categories were not verified. Model scores are not necessarily calibrated probabilities.

## 7. Project Structure

```text
global-workforce-salary-classification-2026/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_nlp_feature_engineering.ipynb
│   ├── 04_model_training_evaluation_shap.ipynb
│   └── 05_unseen_job_salary_prediction.ipynb
│
├── models/
│   ├── final_logistic_regression_model.joblib
│   └── tfidf_vectorizer.joblib
│
├── reports/
│   ├── final_model_evaluation.csv
│   ├── confusion_matrix.csv
│   └── global_shap_feature_importance.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation and Execution

### Prerequisites

- Python 3.11
- Jupyter Notebook or Visual Studio Code
- Git

### Installation

Clone the repository:

```bash
git clone https://github.com/zad88/global-workforce-salary-classification-2026.git
cd global-workforce-salary-classification-2026
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the two CSV files from Kaggle and place them in the `data/raw/` directory.

### Notebook Execution Order

Run the notebooks in the following order:

1. `01_data_exploration.ipynb` – Dataset exploration and quality checks.
2. `02_data_preprocessing.ipynb` – Cleaning, salary classification, and leakage prevention.
3. `03_nlp_feature_engineering.ipynb` – Text feature combination, data splitting, and TF-IDF.
4. `04_model_training_evaluation_shap.ipynb` – Model training, tuning, evaluation, and SHAP explainability.
5. `05_unseen_job_salary_prediction.ipynb` – Loading the saved model and predicting salary categories for new advertisements.

**Note:** Each notebook depends on outputs generated by earlier notebooks. Run them in sequence to reproduce the complete workflow.

## 9. Limitations and Future Work

- Salary categories are based on dataset-specific quantile thresholds.
- Dataset source composition and repeated description structures may affect generalisation.
- Manually constructed advertisements demonstrate pipeline functionality but do not establish independent real-world accuracy.
- Model probability calibration has not been established.

Future improvements include evaluation on independently collected and labelled job advertisements, probability calibration, and further testing across different geographic employment markets.

## Author

**Zad Mahmoud Naanoush**