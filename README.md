# Explainable Churn Prediction

Predict which telecom customers are about to leave, and explain why for each one. XGBoost on the IBM Telco Customer Churn dataset with feature selection, Bayesian hyperparameter search, and SHAP and LIME explanations, as one reproducible pipeline.

A churn score on its own isn't much use to a retention team. What they need is "this customer is at risk because of a month-to-month contract, high monthly charges and no tech support". So the explanation step is the point of the project, not an afterthought.

## The pipeline

`python main.py` runs these stages in order, saving artifacts between them so any stage can be re-run on its own:

1. **Preprocessing** (`src/data_preprocessing.py`). Fixes the dataset's known quirk (`TotalCharges` stored as text with blanks), label-encodes categoricals, does a stratified train/test split, and fits the scaler on the training split only.
2. **Feature selection** (`src/feature_engineering.py`). RFECV with an XGBoost base estimator, 5-fold CV scored on ROC-AUC, then SHAP importance on the survivors to keep the top 12.
3. **Training** (`src/model_training.py`). `BayesSearchCV` from scikit-optimize over an 8-dimensional XGBoost search space, 30 iterations, 5-fold CV on ROC-AUC. Best parameters and the fitted model are saved to `models/`.
4. **Evaluation** (`src/model_evaluation.py`). Accuracy, ROC-AUC, PR-AUC and a full classification report, plus precision-recall curve, ROC curve, confusion matrix and feature importance plots in `results/figures/`. The PR curve gets top billing because churners are the minority class and ROC-AUC flatters imbalanced problems.
5. **Explainability** (`src/model_explainability.py`). SHAP summary, waterfall and importance plots for global and per-customer explanations, and a LIME explanation of a single prediction as a cross-check.

Metrics are written to `results/metrics/` as JSON so runs can be compared.

## Run it

Python 3.9 to 3.11. The pinned numpy and pandas versions don't have wheels for 3.12+.

```bash
git clone https://github.com/Sidd616/Explainable-ai.git
cd Explainable-ai
python -m venv venv && source venv/bin/activate    # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Download the Telco Customer Churn CSV from Kaggle and save it as `data/raw/telco_churn.csv`, then:

```bash
python main.py
```

Most of the run time is the Bayesian search. `setup-guide.md` has a longer walkthrough.

## What I'd change

- Try LightGBM and CatBoost under the same search and evaluation, since CatBoost handles the categoricals natively.
- Calibrate the probabilities so the churn score can be read as a real probability.
- Wrap the trained model in a small API so a retention tool could call it.
