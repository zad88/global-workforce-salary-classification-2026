# Global Workforce Analysis and Salary Level Classification 2026

## Project Overview

This project applies Natural Language Processing (NLP) and Machine Learning techniques to analyze technology job advertisements and classify salary levels into three categories: Low, Medium, and High.

The project aims to investigate how job-related textual information, including job titles, technical skills, and job descriptions, can help predict salary levels.

## Dataset

The project uses two datasets from the Kaggle dataset:

[Open Global Workforce Intelligence 2026](https://www.kaggle.com/datasets/saitejabandaruin/open-global-workforce-intelligence-2026)

- `global_tech_market_2026.csv`
- `usajobs_tech_roles_2026.csv`

The datasets were combined into a unified dataset containing 15,000 job advertisements.

## Project Objectives

- Explore and understand the datasets.
- Clean and preprocess job advertisement text.
- Extract meaningful NLP features.
- Classify salaries into Low, Medium, and High categories.
- Train and compare Naive Bayes and Logistic Regression models.
- Evaluate model performance using classification metrics and a confusion matrix.
- Apply SHAP to explain model predictions.
- Test the selected model on unseen job advertisements.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- NLP and text processing techniques
- SHAP
- Jupyter Notebook

## Project Structure

```text
ZAD NLP_PROJECT/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_shap_explainability.ipynb
│
├── models/
├── reports/
│   └── figures/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Progress

- [x] Project structure created.
- [x] Dataset loading and initial exploration.
- [x] Dataset combination and quality checks.
- [x] Salary information leakage identified in job descriptions.
- [ ] Data preprocessing.
- [ ] Feature engineering and salary classification.
- [ ] Model training.
- [ ] Model evaluation and comparison.
- [ ] SHAP explainability.
- [ ] Unseen job advertisement predictions.

## Author

Zad Mahmoud Naanoush