# Customer Retention (Churn) Prediction System — Engineering Reference

> **Read this first if you are Future You.** This document is written so you can re-learn this entire project in one sitting, months after you last touched it. It explains not just *what* the code does, but *why* it exists in this shape.

---

## How to read this document

This project is a **local, file-based, batch machine learning pipeline** — not a web application. Several sections in a "standard" project README template (Authentication, Database, State Management, API routes, Deployment/CI-CD) do not apply here in their usual web-app sense. Rather than force-fitting fake content, every such section below either:

- Maps the concept onto its real equivalent in an ML pipeline (e.g. "Database" → the files in `data/`, `models/`, `results/` act as the persistence layer), or
- Is explicitly marked **Not Applicable**, with the reasoning for why.

Anywhere a fact could not be verified directly from the code, it is marked **Assumption:** with the reasoning behind the guess.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Folder Structure](#2-folder-structure)
3. [System Architecture](#3-system-architecture)
4. [Project Flow (Full Lifecycle)](#4-project-flow-full-lifecycle)
5. [Code Flow (Call Graph)](#5-code-flow-call-graph)
6. [Logic Explanation (Module Deep Dive)](#6-logic-explanation-module-deep-dive)
7. [Feature Breakdown](#7-feature-breakdown)
8. [Module & Function Reference ("API" Documentation)](#8-module--function-reference-api-documentation)
9. [Data & Artifact Schema ("Database" Documentation)](#9-data--artifact-schema-database-documentation)
10. [Pipeline State Management](#10-pipeline-state-management)
11. [Authentication & Authorization](#11-authentication--authorization)
12. [Error Handling](#12-error-handling)
13. [Important Algorithms](#13-important-algorithms)
14. [Design Decisions](#14-design-decisions)
15. [Performance Optimizations](#15-performance-optimizations)
16. [Security](#16-security)
17. [Configuration](#17-configuration)
18. [Deployment](#18-deployment)
19. [Complete File Explanation](#19-complete-file-explanation)
20. [End-to-End Execution Walkthrough](#20-end-to-end-execution-walkthrough)
21. [Common Bugs (Found, Fixed, and Latent)](#21-common-bugs-found-fixed-and-latent)
22. [Future Improvements](#22-future-improvements)
23. [Interview Preparation (50+ Q&A)](#23-interview-preparation-50-qa)
24. [Viva / Presentation Notes (10-Minute Script)](#24-viva--presentation-notes-10-minute-script)
25. [Quick Revision Sheet](#25-quick-revision-sheet)
26. [How to Run / Install / Test / Deploy](#26-how-to-run--install--test--deploy)

---

## 1. Project Overview

### What problem does this solve?
- Telecom companies lose recurring revenue when customers cancel ("churn"). Acquiring a new customer costs far more than retaining one.
- This project builds a **supervised binary classifier** that predicts, per customer, the probability they will churn — and explains *why* the model thinks so, per customer and globally.
- The "explain why" part is the whole point of the project name (`explainable-ai`): a plain accuracy number is not actionable for a retention team; a ranked list of *which features drove this specific customer's risk score* is.

### Why was this project built?
- **Assumption:** Based on the docstrings ("Author: Student Team", "Course: Data Science / Machine Learning") and the structure (heavy comments, a step-by-step `setup-guide.md`, an "Educational Value" section), this is an **academic / portfolio project**, built to demonstrate a complete, correctly-sequenced ML workflow: preprocessing → feature selection → hyperparameter-tuned training → evaluation → explainability. It is not a production revenue system — there is no live data ingestion, no API, no monitoring, no retraining schedule.

### Who are the users?
| User | What they need from this project |
|---|---|
| You (maintainer / student) | A working, reproducible reference pipeline you can explain end-to-end in a viva or interview |
| A reviewer / grader / interviewer | Evidence that you understand *why* each ML technique was chosen, not just that you called a library function |
| A hypothetical retention analyst (not currently served) | Would eventually consume `results/figures/shap_summary.png` and `results/metrics/model_performance.json` if this were wired into a real product |

### High-level architecture
- A single Python process (`main.py`) runs **five sequential stages**. Each stage is its own module in `src/`, has one public orchestrator function, and communicates with the next stage **only through files on disk** (CSV / JSON / pickle) — there are no in-memory handoffs between stages and no direct imports between stage modules.
- This "pipeline as sequence of file-in / file-out steps" is the single most important architectural fact about this codebase. See [Section 10](#10-pipeline-state-management).

```mermaid
flowchart LR
    A[Raw CSV] --> B[Preprocessing]
    B --> C[Feature Engineering<br/>RFE + SHAP]
    C --> D[Model Training<br/>XGBoost + Bayesian Opt]
    D --> E[Evaluation<br/>PR/ROC curves, metrics]
    D --> F[Explainability<br/>SHAP + LIME]
```

### Key features
- Missing-value handling tuned to a specific, well-known dataset quirk (`TotalCharges` blank strings — see [Section 21](#21-common-bugs-found-fixed-and-latent)).
- Two-layer feature selection: **RFECV** (wrapper method, cross-validated) narrows the field, then **SHAP mean |value|** re-ranks and picks the final subset.
- **Bayesian Optimization** (Gaussian-process based, via `scikit-optimize`) instead of grid/random search for hyperparameter tuning — fewer training runs to reach a good optimum.
- **Model-agnostic + model-specific explainability**: SHAP (exact, tree-based, global + local) and LIME (model-agnostic, local, sampling-based) are both generated so you can compare/contrast them — a very common interview and coursework requirement.
- Every stage persists its own artifacts and a JSON summary, so you can inspect intermediate results without re-running the whole pipeline.

### Tech stack with reasons

| Technology | Why it was chosen | Alternative(s) considered |
|---|---|---|
| Python 3.9–3.11 | De facto standard for data science; every library below is Python-native | R (weaker ML-ops tooling, less industry-standard for this stack) |
| pandas / numpy | Tabular data manipulation, the baseline for the whole ecosystem | polars (faster, but far less common in coursework / less library support) |
| scikit-learn | `train_test_split`, `StandardScaler`, `LabelEncoder`, `RFECV`, metrics — the standard ML toolkit | Manual implementations (unnecessary reinvention) |
| XGBoost | Gradient-boosted trees: strong tabular performance, handles mixed numeric/categorical-encoded features, has a **fast, exact SHAP explainer** (`TreeExplainer`) | RandomForest (weaker typical accuracy on this kind of data), LightGBM (very similar, XGBoost simply more ubiquitous in tutorials/coursework) |
| scikit-optimize (`skopt.BayesSearchCV`) | Bayesian (Gaussian Process) hyperparameter search — converges in fewer iterations than grid/random search | `GridSearchCV` (exhaustive, expensive), `RandomizedSearchCV` (no informed search), Optuna (more modern/maintained, but not what was used — see [Section 14](#14-design-decisions) for the real compatibility risk this creates) |
| SHAP | Theoretically grounded (Shapley values) feature attribution; `TreeExplainer` is exact and fast for tree ensembles | LIME alone (approximate, less theoretically grounded) |
| LIME | Model-agnostic local explanation, useful as a **cross-check** against SHAP on the same instance | Anchors, Counterfactual explanations (less common in coursework, more complex to set up) |
| matplotlib / seaborn | Static plots for reports/figures — this is a batch pipeline, not a live dashboard, so no need for an interactive plotting library | Plotly (listed in `requirements.txt` but never actually imported in the code — dead dependency) |
| joblib | Persisting the model, scaler, encoders, and search results | Raw `pickle` (joblib is more efficient for numpy-heavy objects like sklearn/XGBoost models) |
| Flask / gunicorn / mlflow | Present in `requirements.txt`, marked "Optional" | Not used by any code in this repo today — they signal **intended future direction** (serving the model via an API, tracking experiments), not current architecture. Treat as a roadmap hint, not a dependency you need to understand right now. |

---

## 2. Folder Structure

```
explainable-ai/
├── main.py                    # Single entry point — orchestrates all 5 stages
├── requirements.txt           # Pinned dependencies (Python 3.9–3.11 target)
├── README.md                  # This file
├── setup-guide.md             # Step-by-step install/run walkthrough (human-facing, more verbose than this doc)
├── .gitignore                 # Excludes venv/, generated data/models/results, logs
├── src/                       # All pipeline logic. This is the ONLY place production code lives.
│   ├── __init__.py            # Makes `src` an importable package (required by `from src.x import y` in main.py)
│   ├── data_preprocessing.py  # Stage 1
│   ├── feature_engineering.py # Stage 2
│   ├── model_training.py      # Stage 3
│   ├── model_evaluation.py    # Stage 4
│   └── model_explainability.py# Stage 5 (bonus stage)
├── data/
│   ├── raw/                   # INPUT ONLY. You place telco_churn.csv here manually. Nothing writes here.
│   └── processed/              # Generated by Stage 1 & 2. Never edit these files by hand — they're overwritten every run.
├── models/                     # Generated model + preprocessing artifacts (.pkl). No source code belongs here (see Section 21 — code used to live here by mistake).
├── results/
│   ├── figures/                # Generated plots (.png)
│   └── metrics/                 # Generated metrics/summaries (.json)
├── venv/                       # Local virtual environment — machine-specific, must never be relied upon as "the" environment (see Section 21)
└── pipeline.log                 # Generated at runtime by main.py's logging config
```

### Per-folder rules

| Folder | Purpose | Should contain | Should NEVER contain |
|---|---|---|---|
| `src/` | All importable pipeline logic | `.py` modules, each with one clear stage responsibility and a single public orchestrator function | Notebooks, one-off scripts, hardcoded absolute paths, hyphenated filenames (invalid as Python module names) |
| `data/raw/` | Immutable input | The original dataset CSV, exactly as downloaded | Anything generated by the pipeline — if this folder is "dirty" you can't tell input from output |
| `data/processed/` | Generated intermediate datasets | `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `X_train_final.csv`, `X_test_final.csv` | Raw data, model files, anything you'd be upset to lose (it's fully regenerable by re-running Stage 1–2) |
| `models/` | Generated model + transformer artifacts | `.pkl` files only (scaler, encoders, selectors, the trained model, search results) | `.py` source files (this was an actual bug in this repo — see Section 21), datasets |
| `results/figures/` | Generated plots | `.png` only | Data or model files |
| `results/metrics/` | Generated metrics | `.json` only | Anything non-serializable |
| `notebooks/` | *(referenced in docs, not present in repo)* | Exploratory analysis notebooks | Production logic — a notebook cell should never be the only place a critical transformation lives |

---

## 3. System Architecture

### 3.1 Overall Architecture

```mermaid
flowchart TD
    RAW[("data/raw/telco_churn.csv")] --> MAIN[main.py]
    MAIN --> DP[src/data_preprocessing.py]
    DP -->|writes| PROC1[("data/processed/X_train.csv, X_test.csv,<br/>y_train.csv, y_test.csv")]
    DP -->|writes| ART1[("models/scaler.pkl,<br/>label_encoders.pkl")]

    MAIN --> FE[src/feature_engineering.py]
    PROC1 --> FE
    FE -->|writes| PROC2[("data/processed/X_train_final.csv,<br/>X_test_final.csv")]
    FE -->|writes| ART2[("models/rfe_selector.pkl,<br/>shap_importance.pkl, final_features.pkl")]
    FE -->|writes| MET1[("results/metrics/<br/>feature_engineering_summary.json")]

    MAIN --> MT[src/model_training.py]
    PROC2 --> MT
    MT -->|writes| ART3[("models/xgboost_final_model.pkl,<br/>best_hyperparameters.pkl,<br/>bayesian_search_results.pkl")]
    MT -->|writes| MET2[("results/metrics/training_summary.json")]

    MAIN --> ME[src/model_evaluation.py]
    ART3 --> ME
    PROC2 --> ME
    ME -->|writes| FIG1[("results/figures/*.png")]
    ME -->|writes| MET3[("results/metrics/model_performance.json,<br/>classification_report.json,<br/>confusion_matrix.json")]

    MAIN --> MX[src/model_explainability.py]
    ART3 --> MX
    PROC2 --> MX
    MX -->|writes| FIG2[("results/figures/shap_*.png,<br/>lime_explanation.png")]
    MX -->|writes| MET4[("results/metrics/explanations_summary.json")]
```

**Key insight:** notice the stage modules never point to each other. All arrows into a stage come from *files*, not from Python imports. That is deliberate — see [Section 10](#10-pipeline-state-management).

### 3.2 "Request" Flow (Pipeline Execution Sequence)

There is no HTTP request in this project — the closest equivalent is "one invocation of `python main.py`". Here is that sequence:

```mermaid
sequenceDiagram
    participant U as You (CLI)
    participant M as main.py
    participant P as data_preprocessing
    participant FE as feature_engineering
    participant T as model_training
    participant EV as model_evaluation
    participant EX as model_explainability
    participant FS as Filesystem

    U->>M: python main.py
    M->>M: create_directories()
    M->>P: preprocess_data()
    P->>FS: read data/raw/telco_churn.csv
    P->>FS: write processed splits + scaler/encoders
    M->>FE: perform_feature_engineering()
    FE->>FS: read processed splits
    FE->>FS: write RFE/SHAP artifacts + final feature-selected CSVs
    M->>T: train_model()
    T->>FS: read final feature-selected CSVs
    T->>FS: write trained model + hyperparameters
    M->>EV: evaluate_model()
    EV->>FS: read trained model + test data
    EV->>FS: write metrics + plots
    M->>EX: explain_model()
    EX->>FS: read trained model + data
    EX->>FS: write SHAP/LIME plots + summary
    M->>U: prints summary, exits 0 (or raises + logs on failure)
```

### 3.3 Component (Module) Interaction

```mermaid
flowchart LR
    main.py -->|imports & calls| data_preprocessing
    main.py -->|imports & calls| feature_engineering
    main.py -->|imports & calls| model_training
    main.py -->|imports & calls| model_evaluation
    main.py -->|imports & calls| model_explainability
```
- No stage module imports another stage module. `main.py` is the **only** place that knows the stage order.
- Each stage module *can* also be run standalone (`python src/data_preprocessing.py`) because each has an `if __name__ == "__main__":` block — useful for debugging one stage without re-running everything before it.

### 3.4 "Backend" Flow — Internal Call Graph (example: Model Training)

```mermaid
flowchart TD
    train_model --> load_final_data
    train_model --> define_search_space
    train_model --> perform_bayesian_optimization
    perform_bayesian_optimization -->|calls| BayesSearchCV_fit["skopt.BayesSearchCV.fit()"]
    train_model --> train_final_model
    train_model --> validate_model
    validate_model -->|calls| cross_val_score
    train_model --> save_model_and_results
```
This same "one orchestrator function calling several single-purpose helper functions in sequence" pattern repeats in every stage module — see [Section 5](#5-code-flow-call-graph) for the full picture across all five.

### 3.5 Authentication Flow / Database Flow (as network-service concepts)

**Not Applicable.** There is no network server, no login, no multi-tenant data. See [Section 11](#11-authentication--authorization) and [Section 9](#9-data--artifact-schema-database-documentation) for what actually plays those roles here (nothing, and "the filesystem", respectively).

### 3.6 Deployment Flow

```mermaid
flowchart LR
    subgraph Current["Current state — implemented"]
        Dev[Your machine] --> VenvBox["venv (Python 3.9–3.11) +<br/>pip install -r requirements.txt"] --> RunBox["python main.py"] --> OutBox["models/ + results/ populated locally"]
    end
    subgraph Proposed["Possible future state — NOT implemented"]
        API["Flask app<br/>(flask/gunicorn already in requirements.txt)"] --> LoadModel["load models/xgboost_final_model.pkl<br/>+ models/scaler.pkl"] --> Endpoint["/predict endpoint"] --> Caller[External caller]
    end
```
- **Assumption:** `flask`, `gunicorn`, and `mlflow` are pinned in `requirements.txt` but never imported anywhere in `src/` or `main.py`. This strongly suggests the original author intended (or was instructed) to eventually wrap the trained model in an API and/or track experiments with MLflow, but never built it. Treat the "Proposed" half of the diagram as a to-do, not a description of working code.

---

## 4. Project Flow (Full Lifecycle)

```
You run: python main.py
        ↓
Logging configured (console + pipeline.log)
        ↓
create_directories() — makes data/raw, data/processed, models, results/figures,
                        results/metrics, notebooks, src (idempotent, safe to re-run)
        ↓
STAGE 1 — preprocess_data()
   load_data()                 reads data/raw/telco_churn.csv
   handle_missing_values()     coerces TotalCharges to numeric, fills NaNs with median
   encode_categorical_features() label-encodes all remaining object columns except Churn/customerID
   prepare_features_target()   maps Churn Yes/No → 1/0, drops customerID
   train_test_split()          80/20 stratified split (preserves churn ratio in both sets)
   scale_features()            StandardScaler fit on train, applied to train+test
   → writes data/processed/{X_train,X_test,y_train,y_test}.csv
   → writes models/{scaler,label_encoders}.pkl
        ↓
STAGE 2 — perform_feature_engineering()
   load_processed_data()       reads Stage 1's CSVs
   apply_rfe_selection()       RFECV + XGBoost base estimator, 5-fold CV, scored on ROC-AUC
   calculate_shap_importance() trains a fresh XGBoost model on RFE-selected features,
                                computes mean |SHAP value| per feature
   select_final_features()     keeps top 12 features by SHAP importance
   → writes data/processed/{X_train_final,X_test_final}.csv
   → writes models/{rfe_selector,shap_importance,final_features}.pkl
   → writes results/metrics/feature_engineering_summary.json
        ↓
STAGE 3 — train_model()
   load_final_data()           reads Stage 2's 12-feature CSVs
   define_search_space()       n_estimators, max_depth, learning_rate, subsample,
                                colsample_bytree, gamma, reg_alpha, reg_lambda
   perform_bayesian_optimization() skopt.BayesSearchCV, 30 iterations, 5-fold CV, ROC-AUC
   train_final_model()         refits XGBoost with the best found hyperparameters
   validate_model()            5-fold cross_val_score sanity check on the final model
   → writes models/{xgboost_final_model,best_hyperparameters,bayesian_search_results}.pkl
   → writes results/metrics/training_summary.json
        ↓
STAGE 4 — evaluate_model()
   load_model_and_data()       loads the trained model + Stage 2's test set
   generate_predictions()      predict() and predict_proba()
   calculate_metrics()         accuracy, ROC-AUC, PR-AUC, full classification_report
   create_precision_recall_curve() / create_roc_curve() / create_confusion_matrix_plot()
   create_feature_importance_plot() XGBoost's built-in gain-based importance
   → writes results/figures/{precision_recall_curve,roc_curve,confusion_matrix,feature_importance}.png
   → writes results/metrics/{model_performance,classification_report,confusion_matrix}.json
        ↓
STAGE 5 — explain_model()  (the "bonus" step, and the project's namesake)
   generate_shap_explanations() TreeExplainer on a 100-row sample of the test set
   create_shap_summary_plot() / create_shap_waterfall_plot() / create_shap_feature_importance_plot()
   generate_lime_explanations() LimeTabularExplainer, one instance (index 0), all features
   create_lime_explanation_plot()
   → writes results/figures/{shap_summary,shap_waterfall,shap_feature_importance,lime_explanation}.png
   → writes results/metrics/explanations_summary.json
        ↓
main.py logs total duration and a results summary, exits 0
(any uncaught exception in any stage is logged with traceback and re-raised — the process exits non-zero)
```

### Explaining the transitions
- **Why is each stage a separate file-in/file-out step instead of one long function?** So you can re-run *only* the stage that changed (e.g. tweak the SHAP top-k in Stage 2) without re-running Stage 1's ~30-second preprocessing or Stage 3's multi-minute Bayesian search. This is the single biggest reason the architecture looks the way it does.
- **Why does Stage 2 create a *second* set of CSVs (`*_final.csv`) instead of overwriting Stage 1's?** So Stage 1's full-feature output is preserved for inspection/debugging even after feature selection narrows the columns. It also means if you change the SHAP `top_k`, you don't need to re-run Stage 1 first.
- **Why does Stage 4 and Stage 5 both independently `load_model_and_data()`?** They're separate, independently-runnable scripts. Sharing a loader function would mean either duplicating it (current approach) or introducing a shared `src/common.py` (a reasonable future refactor — see [Section 22](#22-future-improvements)).

---

## 5. Code Flow (Call Graph)

```
main.py :: run_pipeline()
   ├─ create_directories()
   ├─ src.data_preprocessing.preprocess_data()
   │    ├─ load_data()
   │    ├─ handle_missing_values()
   │    ├─ encode_categorical_features()
   │    ├─ prepare_features_target()
   │    ├─ train_test_split()          [sklearn]
   │    └─ scale_features()
   ├─ src.feature_engineering.perform_feature_engineering()
   │    ├─ load_processed_data()
   │    ├─ apply_rfe_selection()
   │    │    └─ RFECV.fit()            [sklearn, internally trains many XGBoost models]
   │    ├─ calculate_shap_importance()
   │    │    ├─ XGBClassifier.fit()
   │    │    └─ shap.TreeExplainer(...).shap_values()
   │    ├─ select_final_features()
   │    └─ save_feature_engineering_results()
   ├─ src.model_training.train_model()
   │    ├─ load_final_data()
   │    ├─ define_search_space()
   │    ├─ perform_bayesian_optimization()
   │    │    └─ BayesSearchCV.fit()    [skopt, internally trains 30 * 5 XGBoost models]
   │    ├─ train_final_model()
   │    ├─ validate_model()
   │    │    └─ cross_val_score()      [sklearn]
   │    └─ save_model_and_results()
   ├─ src.model_evaluation.evaluate_model()
   │    ├─ load_model_and_data()
   │    ├─ generate_predictions()
   │    ├─ calculate_metrics()
   │    ├─ create_precision_recall_curve() / create_roc_curve() / create_confusion_matrix_plot()
   │    ├─ create_feature_importance_plot()
   │    └─ save_evaluation_results()
   └─ src.model_explainability.explain_model()
        ├─ load_model_and_data()
        ├─ generate_shap_explanations()
        ├─ create_shap_summary_plot() / create_shap_waterfall_plot() / create_shap_feature_importance_plot()
        ├─ generate_lime_explanations()
        ├─ create_lime_explanation_plot()
        └─ save_explanations_summary()
```

**Who calls whom, in one sentence:** `main.py` is the only caller of the five `*_data()/*_model()` orchestrator functions; each orchestrator is the only caller of its own module's helper functions; no helper function is called from outside its own module (i.e., there is no cross-module function reuse today — see [Section 22](#22-future-improvements) for the DRY opportunity this creates).

---

## 6. Logic Explanation (Module Deep Dive)

### 6.1 `src/data_preprocessing.py`
- **Purpose:** turn a raw, messy CSV into a scaled, numeric, split, model-ready set of arrays.
- **Inputs:** `data/raw/telco_churn.csv` (IBM Telco Customer Churn dataset; **Assumption/Correction:** the dataset has **7,043 rows and 21 columns** in its well-known public form — the original project README claimed "33 attributes", which does not match the standard dataset and is likely a documentation error carried over from a template).
- **Outputs:** 4 CSVs (`X_train`, `X_test`, `y_train`, `y_test`) + 2 pickles (`scaler`, `label_encoders`).
- **Internal logic:** load → coerce `TotalCharges` to numeric → fill any resulting NaNs with the median → label-encode every remaining `object` column except `Churn`/`customerID` → map `Churn` to 0/1 → drop ID column → stratified 80/20 split → `StandardScaler` fit **only on train**, applied to both.
- **Edge cases handled:** blank-string `TotalCharges` (see [Section 21](#21-common-bugs-found-fixed-and-latent)); missing values in general (median fill, but only for `TotalCharges` — no other column is explicitly handled, which is itself a limitation, see below).
- **Edge cases NOT handled:** unseen categories at inference time (a `LabelEncoder` raises `ValueError` if it sees a category it wasn't fit on — fine for this train/test-split pipeline, but would break in a live-serving scenario); missing values in columns other than `TotalCharges`.
- **Complexity:** all operations are linear in rows × columns, O(n·m). No quadratic operations. `StandardScaler.fit_transform` is O(n·m).
- **Common mistakes to watch for:** fitting the scaler on the *full* dataset before splitting (data leakage) — this code correctly avoids that by fitting only on `X_train`.
- **Future improvement:** generalize `handle_missing_values` beyond `TotalCharges`; persist the exact column order used at scale-time so a future "predict on new data" script can validate schema before transforming.

### 6.2 `src/feature_engineering.py`
- **Purpose:** reduce ~19 features down to a smaller, high-signal subset, using two independent signals (wrapper-method CV score, and SHAP attribution) so the final feature list isn't overfit to a single method's bias.
- **Inputs:** Stage 1's processed CSVs.
- **Outputs:** 2 final CSVs (12-feature train/test), 3 pickles (`rfe_selector`, `shap_importance`, `final_features`), 1 JSON summary.
- **Internal logic:**
  1. `RFECV` with an XGBoost base estimator repeatedly trains and drops the weakest feature(s), cross-validating on ROC-AUC at each step, to find the CV-optimal feature count. **Note:** the function signature `apply_rfe_selection(X_train, y_train, n_features=15)` accepts an `n_features` argument that is **never actually passed to `RFECV`** — `RFECV` always self-selects its optimal count regardless of this argument. This is dead/misleading code (see [Section 21](#21-common-bugs-found-fixed-and-latent)).
  2. A **second, separate** XGBoost model (different hyperparameters: 200 estimators / depth 4, vs. RFE's internal 100 estimators / depth 3) is trained on just the RFE-selected columns, purely so `shap.TreeExplainer` has a concrete model to attribute.
  3. Mean absolute SHAP value per feature, sorted descending, top 12 kept.
- **Edge cases:** if RFECV selects fewer than 12 features, `select_final_features(..., top_k=12)` simply returns however many are available (Python list slicing doesn't raise on an out-of-range stop index) — no crash, but silently fewer final features than the name "top 12" implies.
- **Complexity:** RFECV is the expensive part — O(features × cv_folds) XGBoost fits, i.e. up to ~19 × 5 = 95 model trainings in the worst case. SHAP `TreeExplainer` on tree ensembles is polynomial in tree depth/leaves, not exponential — this is precisely why `TreeExplainer` (vs. the generic, exponential `KernelExplainer`) was the right choice here.
- **Common mistake:** believing `n_features=15` controls the output size — it does not (see above).
- **Future improvement:** either wire `n_features` into `RFECV(min_features_to_select=n_features, ...)` or remove the unused parameter entirely to avoid misleading future readers.

### 6.3 `src/model_training.py`
- **Purpose:** find good XGBoost hyperparameters efficiently, then train the final model.
- **Inputs:** Stage 2's 12-feature CSVs.
- **Outputs:** trained model, best hyperparameters, full search-result object, training summary JSON.
- **Internal logic:** define an 8-dimensional search space → `BayesSearchCV` builds a Gaussian Process surrogate model of "hyperparameters → CV ROC-AUC" and picks the next point to try by balancing exploration/exploitation (Expected Improvement) → after 30 iterations × 5-fold CV (150 total XGBoost fits), refit one final model on the best combination → sanity-check with an independent 5-fold `cross_val_score`.
- **Edge cases:** none explicitly handled — if the input CSVs are empty or the search space is infeasible, this will raise naturally from `sklearn`/`skopt`, which is acceptable for a batch script (fail loud, don't silently produce a garbage model).
- **Complexity:** O(n_iter × cv_folds) XGBoost trainings = 30 × 5 = 150 here, each itself bounded by tree depth/estimator count. This is the slowest stage in the pipeline (setup-guide.md estimates 5–8 minutes).
- **Common mistake:** conflating `best_score_` (the CV score *during search*, on training folds) with true held-out performance — that's exactly why Stage 4 exists as a separate, dedicated evaluation-on-test-set step. Don't report `best_score_` as "the model's accuracy."
- **Future improvement:** `scikit-optimize` is effectively unmaintained upstream and has known version-compatibility friction with newer `scikit-learn` (see [Section 14](#14-design-decisions)); Optuna is the modern default choice for new projects.

### 6.4 `src/model_evaluation.py`
- **Purpose:** answer, with numbers and pictures, "is this model actually good, and at what kind of good?"
- **Inputs:** trained model + Stage 2's test set.
- **Outputs:** 4 PNGs, 3 JSONs.
- **Internal logic:** predict + predict_proba → accuracy/ROC-AUC/PR-AUC + full per-class precision/recall/F1 → 4 diagnostic plots.
- **Why Precision-Recall curve gets top billing (per the README's own framing) over ROC:** churn datasets are **imbalanced** (churners are the minority class). ROC-AUC can look deceptively good on imbalanced data because it's dominated by the (easy) majority class' true-negative rate; PR-AUC focuses on how well you find the minority (churn) class, which is the class that actually matters for a retention team.
- **Edge cases:** none explicit — assumes both classes are present in `y_test` (guaranteed by the earlier `stratify=y` split, as long as the full dataset itself has both classes, which the Telco dataset does).
- **Complexity:** metric computation is O(n); plotting is O(n) or O(thresholds).
- **Common mistake:** reading `classification_report`'s `'0'`/`'1'` string keys as label *names* — they are label *values* stringified; this only works because the target was numerically encoded to 0/1 in Stage 1. If the target encoding ever changes, these dictionary keys will silently stop matching and raise `KeyError`.

### 6.5 `src/model_explainability.py`
- **Purpose:** turn the black-box model into a set of human-readable "why" artifacts — the actual thesis of this project.
- **Inputs:** trained model + train/test 12-feature CSVs.
- **Outputs:** 4 PNGs, 1 JSON.
- **Internal logic:**
  - SHAP: sample up to 100 test rows (full SHAP computation on the entire test set would be needlessly slow for a demonstration; `TreeExplainer` is fast, but summary/waterfall plots don't need thousands of points to be meaningful) → global summary plot → one waterfall plot for a single instance (index 0) → a mean-|SHAP| bar chart (a hand-rolled duplicate of what `shap.summary_plot(..., plot_type="bar")` would give you for free).
  - LIME: fit a `LimeTabularExplainer` on the **training** distribution (LIME needs the training distribution to know how to perturb/discretize features realistically) → explain **one single test instance** (hardcoded `instance_idx = 0`).
- **Edge cases / limitations:** only ever explains instance 0 — there is no mechanism to explain an arbitrary customer by ID; the SHAP sample is fixed via `random_state=42` so it's reproducible but always the *same* 100 rows every run.
- **Complexity:** SHAP `TreeExplainer` ≈ O(samples × trees × leaves²) in the worst case (still far cheaper than the model-agnostic `KernelExplainer`, which is exponential). LIME is O(num_perturbations × features) per explained instance — cheap for a single instance, would not scale well if you tried to explain every test row this way.
- **Common mistake:** treating SHAP and LIME values as directly comparable numbers — they are not on the same scale (SHAP values are in the model's raw output/log-odds space; LIME's `as_list()` weights come from a local linear surrogate). Compare *direction and relative ranking*, not raw magnitude, across the two methods.

---

## 7. Feature Breakdown

| Feature (Stage) | Why it exists | Files involved | Execution flow | "API" calls (library) | Data changes | Validation | Error handling |
|---|---|---|---|---|---|---|---|
| Data Preprocessing | ML models need clean numeric input; the raw CSV has strings and a hidden numeric column stored as text | `src/data_preprocessing.py` | load → clean → encode → split → scale → save | `pandas`, `sklearn.preprocessing`, `sklearn.model_selection` | Writes `data/processed/*.csv`, `models/scaler.pkl`, `models/label_encoders.pkl` | None explicit beyond `pd.to_numeric(errors='coerce')` | `FileNotFoundError` caught and re-raised with a helpful log message pointing to the Kaggle source |
| Feature Engineering | Fewer, better features → faster training, less overfitting, and a defensible "why these features" story | `src/feature_engineering.py` | load → RFECV → SHAP model → rank → save | `sklearn.feature_selection.RFECV`, `xgboost`, `shap` | Writes `data/processed/*_final.csv`, 3 pickles, 1 JSON | None explicit | None explicit — will raise naturally on bad input |
| Model Training | A tuned model outperforms a default-hyperparameter model, and Bayesian search finds good hyperparameters cheaply | `src/model_training.py` | load → define search space → Bayesian search → refit → validate → save | `xgboost`, `skopt.BayesSearchCV`, `sklearn.model_selection.cross_val_score` | Writes model + hyperparameter pickles, 1 JSON | None explicit | None explicit |
| Model Evaluation | You must quantify performance before trusting or shipping a model | `src/model_evaluation.py` | load → predict → metrics → plots → save | `sklearn.metrics` | Writes 4 PNGs, 3 JSONs | None explicit | None explicit |
| Model Explainability | Accuracy alone doesn't build stakeholder trust or satisfy the project's core ("explainable AI") goal | `src/model_explainability.py` | load → SHAP global/local → LIME local → save | `shap`, `lime.lime_tabular` | Writes 4 PNGs, 1 JSON | None explicit | None explicit |

---

## 8. Module & Function Reference ("API" Documentation)

There is no HTTP API in this project. The equivalent concept is: **the public function each module exposes for `main.py` to call**, plus each module's internal helpers.

### `src/data_preprocessing.py`

| Function | Purpose | Input | Output | Side effects |
|---|---|---|---|---|
| `load_data(filepath='data/raw/telco_churn.csv')` | Read the raw CSV | file path | `pd.DataFrame` | Raises `FileNotFoundError` if missing |
| `handle_missing_values(df)` | Fix `TotalCharges` type + fill NaNs | DataFrame | DataFrame | None |
| `encode_categorical_features(df)` | Label-encode categoricals | DataFrame | `(DataFrame, dict[str, LabelEncoder])` | None |
| `prepare_features_target(df, target_col='Churn')` | Split into X/y | DataFrame | `(X: DataFrame, y: Series)` | None |
| `scale_features(X_train, X_test)` | Standardize numeric ranges | 2 DataFrames | `(X_train_scaled, X_test_scaled, scaler)` | None |
| `preprocess_data()` | **Public entrypoint.** Runs the whole stage | none | `(X_train, X_test, y_train, y_test)` | Writes 4 CSVs + 2 pickles to disk |

### `src/feature_engineering.py`

| Function | Purpose | Input | Output | Side effects |
|---|---|---|---|---|
| `load_processed_data()` | Read Stage 1 output | none | 4 DataFrames/Series | Raises if Stage 1 hasn't run |
| `apply_rfe_selection(X_train, y_train, n_features=15)` | Wrapper feature selection | data | `(list[str], RFECV)` | `n_features` is accepted but unused (see Section 6.2) |
| `calculate_shap_importance(X_train, y_train, selected_features)` | Rank features by attribution | data + feature list | `dict[str, float]` (sorted desc) | Trains an extra XGBoost model internally |
| `select_final_features(shap_importance, top_k=12)` | Truncate to final list | dict + int | `list[str]` | None |
| `save_feature_engineering_results(rfe_selector, shap_importance, final_features)` | Persist artifacts | — | None | Writes 3 pickles + 1 JSON |
| `perform_feature_engineering()` | **Public entrypoint.** | none | `list[str]` (final features) | Writes 2 CSVs + everything above |

### `src/model_training.py`

| Function | Purpose | Input | Output | Side effects |
|---|---|---|---|---|
| `load_final_data()` | Read Stage 2 output | none | 4 DataFrames/Series | Raises if Stage 2 hasn't run |
| `define_search_space()` | Declare hyperparameter ranges | none | `dict` of `skopt.space` objects | None |
| `perform_bayesian_optimization(X_train, y_train, search_space)` | Tune hyperparameters | data + space | `(best_params, best_score, bayes_search)` | Trains 150 models internally; can take minutes |
| `train_final_model(X_train, y_train, best_params)` | Fit the model to ship | data + params | `XGBClassifier` (fitted) | None |
| `save_model_and_results(final_model, best_params, best_score, bayes_search)` | Persist artifacts | — | None | Writes 3 pickles + 1 JSON |
| `validate_model(final_model, X_train, y_train)` | Sanity-check CV score | model + data | `np.ndarray` of 5 scores | None |
| `train_model()` | **Public entrypoint.** | none | `XGBClassifier` (fitted) | Everything above |

### `src/model_evaluation.py`

| Function | Purpose | Input | Output | Side effects |
|---|---|---|---|---|
| `load_model_and_data()` | Load model + test set | none | `(model, X_test, y_test)` | Raises if Stage 3 hasn't run |
| `generate_predictions(model, X_test)` | Score the test set | model + X | `(y_pred, y_pred_proba)` | None |
| `calculate_metrics(y_test, y_pred, y_pred_proba)` | Compute all metrics | arrays | `(dict, dict)` | None |
| `create_precision_recall_curve` / `create_roc_curve` / `create_confusion_matrix_plot` / `create_feature_importance_plot` | Plot + save one figure each | varies | plot data + saved PNG | Writes to `results/figures/` |
| `save_evaluation_results(metrics, class_report, cm)` | Persist metrics | — | None | Writes 3 JSONs |
| `evaluate_model()` | **Public entrypoint.** | none | `dict` (metrics) | Everything above |

### `src/model_explainability.py`

| Function | Purpose | Input | Output | Side effects |
|---|---|---|---|---|
| `load_model_and_data()` | Load model + train/test data | none | `(model, X_train, X_test)` | Raises if Stage 3 hasn't run |
| `generate_shap_explanations(model, X_train, X_test)` | Compute SHAP values on a sample | model + data | `(explainer, shap_values, X_test_sample)` | None |
| `create_shap_summary_plot` / `create_shap_waterfall_plot` / `create_shap_feature_importance_plot` | Plot + save SHAP visuals | varies | saved PNG | Writes to `results/figures/` |
| `generate_lime_explanations(model, X_train, X_test)` | Explain instance 0 with LIME | model + data | `(explainer, explanation)` | None |
| `create_lime_explanation_plot(explanation)` | Plot LIME weights | explanation object | saved PNG | Writes to `results/figures/` |
| `save_explanations_summary(shap_values, X_test_sample, explanation)` | Persist explanation summary | — | None | Writes 1 JSON |
| `explain_model()` | **Public entrypoint.** | none | `(shap_values, explanation)` | Everything above |

---

## 9. Data & Artifact Schema ("Database" Documentation)

There is no database. The **filesystem is the persistence layer**. Below is the schema of every artifact, which is the closest equivalent to a table definition.

### 9.1 Artifact lineage ("ER diagram")

```mermaid
flowchart TD
    RAW["telco_churn.csv<br/>(7043 rows x 21 cols, Assumption based on public dataset)"] -->|Stage 1| SPLIT["X_train/X_test/y_train/y_test<br/>(~19 numeric feature cols)"]
    SPLIT -->|Stage 2| FINAL["X_train_final/X_test_final<br/>(<=12 feature cols)"]
    FINAL -->|Stage 3| MODEL["xgboost_final_model.pkl"]
    MODEL -->|Stage 4| METRICS1["model_performance.json,<br/>classification_report.json,<br/>confusion_matrix.json"]
    MODEL -->|Stage 5| METRICS2["explanations_summary.json"]
```

### 9.2 Artifact table

| Artifact | Format | Producer | Consumer | Schema / Contents |
|---|---|---|---|---|
| `data/raw/telco_churn.csv` | CSV | *(you, manually)* | Stage 1 | Raw IBM Telco columns incl. `customerID`, `TotalCharges` (string with blanks), `Churn` (Yes/No) |
| `data/processed/X_train.csv`, `X_test.csv` | CSV | Stage 1 | Stage 2 | All feature columns, label-encoded + scaled, no target, no ID |
| `data/processed/y_train.csv`, `y_test.csv` | CSV | Stage 1 | Stage 2, 3 | Single column, `Churn` as 0/1 |
| `models/scaler.pkl` | joblib pickle | Stage 1 | *(not currently re-consumed by any stage — see Section 21)* | Fitted `sklearn.preprocessing.StandardScaler` |
| `models/label_encoders.pkl` | joblib pickle | Stage 1 | *(not currently re-consumed — same note)* | `dict[str, LabelEncoder]` |
| `data/processed/X_train_final.csv`, `X_test_final.csv` | CSV | Stage 2 | Stage 3, 4, 5 | ≤12 selected feature columns |
| `models/rfe_selector.pkl` | joblib pickle | Stage 2 | *(not re-consumed)* | Fitted `RFECV` object |
| `models/shap_importance.pkl` | joblib pickle | Stage 2 | *(not re-consumed)* | `dict[str, float]` |
| `models/final_features.pkl` | joblib pickle | Stage 2 | *(not re-consumed — code re-derives via CSV columns instead)* | `list[str]` |
| `results/metrics/feature_engineering_summary.json` | JSON | Stage 2 | Human inspection | RFE optimal count, CV score, final feature list, top-10 SHAP scores |
| `models/xgboost_final_model.pkl` | joblib pickle | Stage 3 | Stage 4, 5 | Fitted `xgboost.XGBClassifier` |
| `models/best_hyperparameters.pkl`, `bayesian_search_results.pkl` | joblib pickle | Stage 3 | *(not re-consumed)* | `dict`, fitted `BayesSearchCV` |
| `results/metrics/training_summary.json` | JSON | Stage 3 | Human inspection | Best CV score, best params, search config |
| `results/figures/*.png` | PNG | Stage 4, 5 | Human inspection | 8 total plots across both stages |
| `results/metrics/model_performance.json`, `classification_report.json`, `confusion_matrix.json` | JSON | Stage 4 | Human inspection | Accuracy/ROC-AUC/PR-AUC, per-class P/R/F1, TP/TN/FP/FN counts |
| `results/metrics/explanations_summary.json` | JSON | Stage 5 | Human inspection | Global SHAP ranking, one LIME local explanation, predicted probability |

### 9.3 Why this schema?
- **CSV for tabular data:** human-inspectable, universally compatible, no schema migration tooling needed for a project this size.
- **joblib pickle for Python objects:** scalers/encoders/models are Python objects with internal state (fitted parameters) that don't serialize cleanly to CSV/JSON — pickling is the standard approach; `joblib` specifically is more efficient than raw `pickle` for numpy-array-heavy objects.
- **JSON for metrics/summaries:** human-readable, diffable in version control, directly loadable by any future dashboard/reporting tool without needing Python to deserialize.
- **No relational database:** this is a single-user, single-machine, non-concurrent batch job. A DB would add operational overhead (a server to run, a schema to migrate) with zero corresponding benefit at this scale.

---

## 10. Pipeline State Management

- **"Global state" equivalent:** the contents of `data/processed/`, `models/`, and `results/` at any point in time *is* the state of the pipeline. There is no separate state store, cache layer, or in-memory session.
- **"Local state" equivalent:** each function's local variables — pure input → output, no shared mutable state between functions except via the files each writes/reads.
- **Why file-based state instead of passing objects in memory across one long function?** Two reasons observed in the code:
  1. **Independent re-runnability.** You can re-run just Stage 4 (`python src/model_evaluation.py`) after tweaking a plot's styling, without re-running the ~10-minute Stages 1–3.
  2. **Inspectability.** Every intermediate result is a real file you can open, diff, or hand to a grader/reviewer — critical for a project whose whole purpose is *demonstrating* a correct process, not just producing a final number.
- **Cost of this approach:** no in-memory caching means every stage re-reads from disk what the previous stage already had in memory — for a 7K-row dataset this cost is negligible, but it would not scale to a large-data setting without rethinking (see [Section 22](#22-future-improvements)).
- **Consistency risk:** nothing stops you from running Stage 4 against a *stale* `models/xgboost_final_model.pkl` while `data/processed/X_test_final.csv` has since changed (e.g. you edited Stage 2's `top_k`). There is no versioning or hash-checking between artifacts. **Assumption:** acceptable for a single-developer academic project; would be a real risk in any team or production setting.

---

## 11. Authentication & Authorization

**Not Applicable.**
- There is no network-facing service, no login, no user accounts, no session, no token, no role.
- **Why this is fine here:** the "system" is a script you run yourself on your own machine against your own local files. There is no scenario in the current code where a second party interacts with this system.
- **Where this would become relevant:** the moment `flask`/`gunicorn` (already in `requirements.txt`, unused) are actually wired up into a `/predict` endpoint, you would need, at minimum: an API key or JWT check on the endpoint, rate limiting, and input-schema validation on whatever JSON body callers send. None of that exists today — treat it as day-one work for that future feature, not a gap in the current system.

---

## 12. Error Handling

| Layer | What happens today | Why |
|---|---|---|
| `main.py` | Wraps the entire `run_pipeline()` body in `try/except Exception`; logs the error with `logger.error`, then **re-raises** | Fail loud: a broken model artifact silently treated as "success" is far worse than a crashed process with a clear log line |
| `load_data()` | Catches `FileNotFoundError` specifically, logs a helpful message pointing to the Kaggle dataset URL, then re-raises | Turns a cryptic pandas traceback into an actionable message for future-you |
| Everything else | No explicit `try/except` — errors propagate naturally from `pandas`/`sklearn`/`xgboost`/`shap`/`lime` | For a linear batch script, letting a library's own exception surface (with its own message) is usually more informative than swallowing it |
| Logging | `logging.basicConfig` in `main.py` writes to both `pipeline.log` (file) and stdout; every stage module also has its own `logger = logging.getLogger(__name__)` and, when run standalone, its own `logging.basicConfig` in its `if __name__ == "__main__"` block | Lets you `tail -f pipeline.log` during a long run, and still get sensible output if you run a single stage module directly |
| Retry logic | **None anywhere.** | **Assumption:** appropriate for this project — nothing here calls a flaky network service; the only "flaky" step (`BayesSearchCV`) fails deterministically on bad input, and blindly retrying a failed hyperparameter search would just waste time, not fix a transient issue |
| Fallback UI | Not applicable — no UI | — |

---

## 13. Important Algorithms

### 13.1 RFECV (Recursive Feature Elimination with Cross-Validation)
- **Purpose:** find the subset of features that maximizes cross-validated model performance, without you having to guess the count up front.
- **Steps:**
  1. Train the estimator on all features; rank features by importance.
  2. Drop the least important feature(s) (`step=1` here → one at a time).
  3. Repeat, cross-validating (`cv=5`, scoring `roc_auc`) at every feature count.
  4. Pick the feature count with the best mean CV score; keep those features.
- **Complexity:** O(features × cv_folds) model fits — the dominant cost in Stage 2.
- **Why here, not plain RFE:** plain `RFE` requires *you* to specify the final feature count in advance; `RFECV` finds it via cross-validation instead — more defensible, less guesswork.

### 13.2 SHAP `TreeExplainer` (Shapley Additive Explanations)
- **Purpose:** attribute a prediction to its input features in a way that's theoretically fair (each feature's contribution is its average marginal effect across all possible feature orderings — a concept borrowed from cooperative game theory).
- **Why `TreeExplainer` specifically:** for tree ensembles, Shapley values can be computed **exactly** in low-order polynomial time by exploiting the tree structure (Lundberg & Lee's algorithm), instead of the exponential brute-force computation Shapley values require in general. This is *why* SHAP pairs so well with XGBoost specifically.
- **Complexity:** roughly O(samples × trees × leaves²) — fast enough to run on the full training set if needed, though this project deliberately samples 100 rows for the visualization stage for speed/clarity, not necessity.

### 13.3 Bayesian Optimization (Gaussian Process-based, via `BayesSearchCV`)
- **Purpose:** find good hyperparameters in fewer trials than grid/random search by *learning from previous trials*.
- **Steps (conceptual):**
  1. Fit a Gaussian Process (a probability distribution over functions) to model "hyperparameters → CV score" using the trials run so far.
  2. Use an acquisition function (Expected Improvement) to pick the next hyperparameter combination — one that balances trying promising regions (exploitation) against under-explored regions (exploration).
  3. Evaluate that combination (an actual 5-fold CV XGBoost fit), update the GP, repeat for `n_iter=30` rounds.
- **Why not grid search:** an 8-dimensional grid at even 5 values per dimension is 5⁸ ≈ 390,000 combinations — infeasible. Bayesian optimization gets a good answer in 30 informed trials instead.
- **Complexity:** O(n_iter × cv_folds) actual model trainings (150 here), plus a comparatively cheap GP fit/update between rounds.

### 13.4 LIME (Local Interpretable Model-agnostic Explanations)
- **Purpose:** explain one prediction by approximating the model's behavior *locally*, around that one instance, with an interpretable (linear) surrogate.
- **Steps:**
  1. Generate perturbed samples around the instance being explained (with `discretize_continuous=True`, continuous features are bucketed first).
  2. Get the real model's predictions on those perturbed samples.
  3. Fit a weighted linear model (weighted by proximity to the original instance) on (perturbed features → real model's predictions).
  4. The linear model's coefficients are the "explanation" — how much each feature pushed the prediction up or down, *locally*.
- **Complexity:** O(num_perturbations × features) per explained instance — cheap for one instance (as used here), would need batching to scale to many.
- **Why alongside SHAP, not instead of it:** SHAP is exact but model-specific (here, tree-specific); LIME is approximate but fully model-agnostic. Running both on the same instance is a standard way to sanity-check that two independent methods roughly agree — a stronger trust signal than either alone.

---

## 14. Design Decisions

| Decision | Why | Pros | Cons | Alternative considered |
|---|---|---|---|---|
| File-based pipeline (no in-memory single script) | Independent re-runnability + inspectability (see Section 10) | Easy to debug one stage; artifacts are reviewable evidence | No caching in memory; no artifact-freshness checking between stages | One monolithic script (rejected: no way to skip finished stages) |
| Two-stage feature selection (RFECV then SHAP) | Cross-validated wrapper selection *and* attribution-based ranking, each catching what the other might miss | More defensible final feature list; educational value (shows two distinct techniques) | Two separate XGBoost models trained with **different, inconsistent hyperparameters** during this stage (100 est./depth 3 for RFE's internal estimator vs. 200 est./depth 4 for the SHAP model) — a subtle inconsistency, not a hard bug, but worth knowing about if results ever look odd | RFE alone (rejected: no attribution-based cross-check); SHAP alone (rejected: no wrapper-based CV-optimal count) |
| Bayesian Optimization via `scikit-optimize` | Efficient hyperparameter search in an 8-dimensional space | Far fewer trials than grid search for similar quality | `scikit-optimize` is effectively unmaintained upstream and is known to break on newer `scikit-learn` versions (this is *why* `requirements.txt` pins old, narrow version ranges — see Section 17) | `GridSearchCV` (rejected: too expensive at this dimensionality); Optuna (arguably the better modern choice, not used here — **Assumption:** likely because `skopt`'s `BayesSearchCV` has a drop-in `*SearchCV`-style API that's faster to write against for a coursework deadline) |
| `src/` package layout with underscore filenames | Match Python's module-naming rules and the layout the project's own docs (`setup-guide.md`) always assumed | Standard, importable, greppable | None | Keeping code in `models/` with hyphenated names (this is literally what the repo had before a fix — see Section 21; hyphens are invalid in Python identifiers/module names, so `import models.data-preprocessing` would never have worked) |
| joblib for persistence (not raw `pickle`) | More efficient for numpy/sklearn-heavy objects | Faster load/save for this workload | Still inherits pickle's core security caveat: never unpickle untrusted files (see Section 16) | Raw `pickle` (works, just slower for this data shape) |
| Logging to both file and stdout, per-module loggers | Long-running stages (Stage 3 especially) need a persistent record you can review after the terminal scrolls away | Full audit trail in `pipeline.log`; each module usable standalone with its own log config | Log file grows unbounded across runs (no rotation configured) | Print statements (rejected: no timestamps, no file persistence, no log levels) |

---

## 15. Performance Optimizations

| Optimization | Where | Why it exists |
|---|---|---|
| `n_jobs=-1` | `RFECV`, `XGBClassifier` (training stage), `BayesSearchCV` | Uses all available CPU cores for cross-validation folds / tree building — the single biggest lever on wall-clock time for this pipeline |
| SHAP sample size capped at 100 | `model_explainability.py :: generate_shap_explanations` | Full-dataset SHAP is not necessary for a summary/waterfall *visualization* — 100 rows is plenty to see the pattern, and keeps this normally-fast stage fast even on a larger dataset |
| Two-stage feature reduction (RFECV → SHAP top-12) | `feature_engineering.py` | Fewer features → faster training in Stage 3, faster SHAP computation in Stage 5, and less overfitting risk |
| Bayesian Optimization instead of grid search | `model_training.py` | 30 informed trials vs. hundreds of thousands of grid combinations — see Section 13.3 |
| Stratified train/test split | `data_preprocessing.py` | Not a "speed" optimization, but a *correctness*-preserving choice that avoids a degenerate, misleadingly-easy/hard split on an imbalanced target |
| **Not present, worth knowing you'd ask for it:** caching/memoization across runs, pagination, virtualization, compression, debouncing/throttling | — | None of these apply to a single-user batch script operating on a 7K-row dataset — they're web-app/high-throughput concepts. If the dataset were orders of magnitude larger, chunked/out-of-core processing (e.g. Dask) would be the relevant next step, not these. |

---

## 16. Security

| Concern | Current state | Reasoning |
|---|---|---|
| Authentication/Authorization | N/A | See Section 11 |
| Input validation | Minimal — `pd.to_numeric(errors='coerce')` is the only explicit validation | Acceptable for a trusted, manually-provided local CSV; would need real schema validation before accepting any externally-supplied data |
| SQL Injection | N/A | No SQL anywhere in this codebase |
| XSS / CSRF | N/A | No web UI, no browser-rendered content |
| Secrets management | N/A currently | No API keys, DB credentials, or tokens exist in this codebase today |
| Deserialization risk | **Real, latent risk:** every `joblib.load(...)` call (loading the model/scaler/encoders) executes arbitrary code if the `.pkl` file is untrusted, because pickle deserialization is inherently unsafe | Fine as long as these files are only ever ones *you* generated locally. **Never** load a `.pkl` file from an untrusted source into this pipeline — this is a real, general Python risk, not specific to a bug in this code |
| Removed risky dependency | `pickle-mixin` (an unmaintained package that monkey-patches the core `pickle` module) was pinned in `requirements.txt` but never actually used anywhere in the code — it has been removed | Unused + unmaintained + monkey-patches a core stdlib module is a bad combination to keep around "just in case" |
| Rate limiting / encryption at rest / in transit | N/A | No network layer, no data leaving the local machine |

---

## 17. Configuration

There are **no environment variables read by any code today.** `setup-guide.md` describes an *optional* `.env` file, but nothing in `main.py` or `src/*.py` actually calls `os.getenv` or reads a `.env` file — this is aspirational documentation, not current behavior. **Assumption:** the intent was to eventually parameterize paths via env vars; today, every path is a hardcoded string literal inside each function (e.g. `'data/raw/telco_churn.csv'`, `'models/scaler.pkl'`).

| "Variable" (currently hardcoded, not an env var) | Purpose | Example value | Required? |
|---|---|---|---|
| Raw data path | Where `load_data()` looks for input | `data/raw/telco_churn.csv` | Yes — pipeline cannot start without it |
| Processed data directory | Where Stage 1/2 write/read splits | `data/processed/` | Created automatically by `main.py`'s `create_directories()` |
| Models directory | Where every pickle artifact is written/read | `models/` | Created automatically |
| Results directories | Where figures/metrics are written | `results/figures/`, `results/metrics/` | Created automatically |
| RFE/SHAP `top_k`, `n_features` | Controls feature-selection breadth | `12`, `15` (the latter currently unused, see Section 6.2) | No — has defaults |
| Bayesian search `n_iter`, `cv` | Controls tuning thoroughness vs. speed | `30`, `5` | No — has defaults; `setup-guide.md` explicitly suggests lowering these for faster local runs |

**Recommendation for future-you:** if you extend this project, introduce a single `src/config.py` (or a `.env` + `python-dotenv`) holding all these path/hyperparameter constants, rather than the current pattern of the same string literal repeated across multiple files.

---

## 18. Deployment

- **Build process:** none — this is an interpreted Python script, not a compiled artifact. "Building" = `pip install -r requirements.txt`.
- **Environment:** local virtualenv, Python 3.9–3.11 (see Section 21 for *why* this range specifically, and for a real, currently-broken venv found in this repo).
- **CI/CD:** **not present.** No `.github/workflows/`, no `Jenkinsfile`, no test runner wired to anything. **Future improvement**, not a regression — this project never had CI.
- **Docker:** **not present.** No `Dockerfile`.
- **Cloud:** **not present.** Runs on whatever machine you invoke `python main.py` on.
- **Production architecture:** N/A — see Section 3.6's "Proposed" diagram for the most plausible next step (a thin Flask wrapper around the already-serialized model), which is not built.
- **Scaling:** N/A at current dataset size (7K rows fits comfortably in memory on any modern laptop). If this were productionized: the model itself is a single artifact that scales trivially (load once, serve many predictions); the *training* pipeline would need more thought (out-of-core data loading, distributed CV) only if the dataset grew by orders of magnitude.

---

## 19. Complete File Explanation

| File | Purpose | Who imports/calls it | Depends on | What breaks if removed |
|---|---|---|---|---|
| `main.py` | Orchestrates all 5 stages, configures logging | You, directly (`python main.py`) | All 5 `src/` modules | Nothing else in the repo imports `main.py` — removing it just means you'd have to manually run each `python src/*.py` in order yourself |
| `src/__init__.py` | Marks `src/` as an importable Python package | Implicitly required by `from src.data_preprocessing import ...` in `main.py` | Nothing | `main.py`'s imports would fail in stricter packaging setups; harmless to be empty |
| `src/data_preprocessing.py` | Stage 1 | `main.py` | `pandas`, `numpy`, `sklearn`, `joblib` | Every downstream stage breaks — there'd be no `data/processed/*.csv` to read |
| `src/feature_engineering.py` | Stage 2 | `main.py` | `pandas`, `numpy`, `sklearn.feature_selection`, `xgboost`, `shap`, `joblib` | Stages 3–5 break — no `*_final.csv` to train/evaluate/explain on |
| `src/model_training.py` | Stage 3 | `main.py` | `pandas`, `numpy`, `sklearn.model_selection`, `xgboost`, `skopt`, `joblib` | Stages 4–5 break — no trained model to load |
| `src/model_evaluation.py` | Stage 4 | `main.py` | `pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn.metrics`, `joblib` | No performance metrics/plots produced; Stage 5 is unaffected (independent) |
| `src/model_explainability.py` | Stage 5 | `main.py` | `pandas`, `numpy`, `matplotlib`, `shap`, `lime`, `joblib` | No explanation artifacts produced; Stage 4 is unaffected (independent) |
| `requirements.txt` | Declares exact dependency versions | `pip install -r requirements.txt` | — | Nothing runs without the packages it lists |
| `.gitignore` | Keeps generated/machine-specific files out of version control | Git tooling | — | Generated CSVs/pickles/PNGs/the venv would start getting accidentally committed |
| `README.md` | This document | You | — | You lose the map back into this project after months away |
| `setup-guide.md` | More verbose, copy-pasteable install/run steps | You, when setting up a fresh machine | — | Slightly more friction re-onboarding yourself, nothing functional breaks |
| `data/raw/telco_churn.csv` | The actual input data (**not checked into the repo** — you must add it) | Stage 1 | — | Nothing runs at all — this is the root input of the entire pipeline |

---

## 20. End-to-End Execution Walkthrough

**Action: You run `python main.py` from the project root, with `data/raw/telco_churn.csv` already in place.**

1. Python starts, `main.py` module-level code runs: `logging.basicConfig(...)` wires up a `FileHandler('pipeline.log')` and a `StreamHandler(sys.stdout)` — from this point on, every `logger.info/error` call anywhere in the codebase writes to both places.
2. `if __name__ == "__main__": run_pipeline()` executes.
3. `run_pipeline()` logs a banner, records `start_time`, enters its `try:` block.
4. `create_directories()` runs `os.makedirs(..., exist_ok=True)` for 7 directories — safe to call even if they already exist; this is why re-running the pipeline never fails on "directory already exists".
5. `from src.data_preprocessing import preprocess_data` — this is the first point the module is actually imported; `preprocess_data()` is called.
   - Inside: `load_data()` reads the CSV with `pandas.read_csv`. If the file is missing, `FileNotFoundError` is caught, a helpful log line is emitted (pointing at the Kaggle URL), and the exception is **re-raised** — propagating up through `preprocess_data()`, into `run_pipeline()`'s `except Exception as e:` block, which logs it and re-raises again, terminating the process with a non-zero exit code and a traceback.
   - Assuming the file exists: `handle_missing_values()` coerces `TotalCharges` and fills any NaNs; `encode_categorical_features()` label-encodes remaining text columns; `prepare_features_target()` maps `Churn` to 0/1 and splits into `X`/`y`; `train_test_split(..., stratify=y)` produces an 80/20 split with the same churn ratio in both halves; `scale_features()` fits a `StandardScaler` on `X_train` only, transforms both.
   - Six files are written to disk: 4 CSVs + `models/scaler.pkl` + `models/label_encoders.pkl`.
   - Control returns to `run_pipeline()`, which logs "✓ Data preprocessing completed!".
6. Step 3 (Feature Engineering) begins identically: import, call, and internally: `load_processed_data()` reads back the 4 CSVs Stage 1 just wrote (note: **from disk**, not from Stage 1's in-memory return value — `run_pipeline()` never captures Stage 1's return value at all) → `RFECV.fit()` runs many internal XGBoost trainings (this is the point where CPU usage spikes and, on a slow machine, you'd notice the first real delay) → a second XGBoost model is trained for SHAP → `TreeExplainer.shap_values()` computes attributions → top-12 selected → 2 new CSVs + 3 pickles + 1 JSON written.
7. Step 4 (Model Training) begins: `load_final_data()` reads the 12-feature CSVs → `BayesSearchCV.fit()` runs 150 XGBoost trainings total (30 hyperparameter combinations × 5 CV folds) — **this is the slowest step in the entire pipeline**, matching `setup-guide.md`'s 5–8 minute estimate → the best combination is refit as `final_model` → an independent 5-fold `cross_val_score` sanity-checks it → model + hyperparameters + search object are pickled, a training summary JSON is written.
8. Step 5 (Model Evaluation): loads the model just saved + the same 12-feature test CSV → generates predictions → computes accuracy/ROC-AUC/PR-AUC + full classification report → renders and saves 4 PNGs (PR curve, ROC curve, confusion matrix heatmap, feature importance bar chart) → writes 3 JSON files.
9. Bonus step (Model Explainability): loads the same model + train/test data → samples 100 test rows for SHAP → renders SHAP summary, waterfall (instance 0), and mean-|SHAP| bar chart → fits a LIME explainer on the training distribution → explains instance 0 → renders the LIME bar chart → writes a combined summary JSON.
10. Back in `run_pipeline()`: `end_time` is recorded, duration computed and logged, a human-readable "Results Summary" is logged pointing you at `models/`, `results/figures/`, `results/metrics/`. The `try` block exits cleanly; the function returns; the process exits 0.
11. If **any** exception occurred anywhere in steps 5–9, the outer `except Exception as e:` in `run_pipeline()` logs `"❌ Pipeline failed with error: ..."`, logs a hint to check `pipeline.log`, and **re-raises** — so the traceback is still visible in the terminal, and the process exits non-zero. Nothing is silently swallowed.

---

## 21. Common Bugs (Found, Fixed, and Latent)

### Fixed during the most recent maintenance pass on this codebase

| Bug | Cause | Fix | How you'd have debugged it yourself |
|---|---|---|---|
| Pipeline couldn't start at all | `main.py` imports `src.data_preprocessing`, `src.feature_engineering`, etc., but the actual code lived in `models/` under **hyphenated** filenames (`data-preprocessing.py`, ...) — invalid Python module names, in the wrong directory, with `src/` completely empty | Moved all 5 modules into `src/` with underscore filenames, added `src/__init__.py` | `ModuleNotFoundError: No module named 'src.data_preprocessing'` — the very first line of the traceback tells you exactly where to look |
| `TotalCharges` silently corrupted into a fake category | `handle_missing_values()` checked `df.isnull().sum()` for missingness **before** converting `TotalCharges` from text to numeric — but this column's "missing" values are literal blank strings (`" "`), not `NaN`, so the check saw zero missing values and skipped the numeric conversion entirely; the column then got swept up by `encode_categorical_features()`'s `select_dtypes(include=['object'])` and label-encoded as if it were a category | Coerce `TotalCharges` to numeric **first**, unconditionally, then check for (and fill) any resulting `NaN`s | You'd notice `TotalCharges` behaving like a low-cardinality categorical in SHAP/feature-importance plots, or a suspiciously small integer range where you expected dollar amounts |
| Feature engineering crashed with `AttributeError` | `RFECV.grid_scores_` was removed from scikit-learn (renamed to `cv_results_['mean_test_score']`) in a version predating even the pinned `scikit-learn==1.2.2` | Replaced both usages with `max(rfe_selector.cv_results_['mean_test_score'])` | `AttributeError: 'RFECV' object has no attribute 'grid_scores_'` — check the installed sklearn version's changelog/docs for the attribute |
| SHAP waterfall plot was one version bump away from breaking | Used the old positional-argument `shap.waterfall_plot(expected_value, shap_values, features)` signature, which is brittle across SHAP versions — e.g. it mishandles cases where `TreeExplainer.expected_value` comes back as a length-1 array instead of a bare float for binary XGBoost models | Switched to the modern Explanation-object API: `explainer(instance)` → `shap.plots.waterfall(explanation[0])` | Would surface as a `TypeError`/`ValueError` inside `shap`'s plotting internals — always prefer the object-based `explainer(...)` call over positional legacy plotting functions in current SHAP versions |
| Unused, unsafe dependency present | `pickle-mixin` was pinned in `requirements.txt` but never imported anywhere; it's an unmaintained package that monkey-patches the core `pickle` module | Removed from `requirements.txt` | `pip-audit` / dependency review would flag an unmaintained package; a simple `grep -r "pickle_mixin"` across the codebase shows zero usages |
| Dead dependency present | `bayesian-optimization` was pinned but the code actually uses `skopt.BayesSearchCV`, a completely different package | Removed from `requirements.txt` | Same as above — grep for the import, find nothing |
| No `.gitignore` | Never added | Added one covering `venv/`, generated data/model/result files, `pipeline.log` | You'd eventually notice hundreds of generated files showing up in `git status` |

### Latent (known, not yet fixed) — good to know before you hit them

| Issue | Where | Why it matters |
|---|---|---|
| `apply_rfe_selection(..., n_features=15)`'s `n_features` parameter is accepted but never passed into `RFECV` | `src/feature_engineering.py` | Misleading — changing this value has **zero effect** on the actual feature count selected. Either wire it to `RFECV(min_features_to_select=n_features)` or remove the parameter |
| `StandardScaler` is applied uniformly to label-encoded categorical columns as well as genuinely numeric ones | `src/data_preprocessing.py :: scale_features` | Label-encoded categories (e.g. `PaymentMethod` → 0/1/2/3) have no real ordinal/magnitude meaning, so scaling them like continuous numbers is a simplification most real projects would flag; one-hot encoding + selectively scaling only true numeric columns is the more textbook-correct approach |
| The `venv/` folder currently checked into this project directory has a `pyvenv.cfg` pointing at `C:\Users\<a different user>\miniconda3\...` and a project path from an unrelated project — it is **not a working environment on this machine** | `venv/` | Attempting to use it directly (`venv\Scripts\python.exe`) fails immediately. Delete it and create a fresh one locally with a Python 3.9–3.11 interpreter before installing dependencies |
| No automated tests exist anywhere in the repo | (absence) | Every "verification" of this pipeline today is manual (running it and eyeballing the outputs/log). Any future refactor has no safety net — see Section 22 |
| `RFECV`'s internal base estimator uses different hyperparameters (100 est./depth 3) than the separate model trained for SHAP importance (200 est./depth 4) | `src/feature_engineering.py` | Not incorrect, but inconsistent — if SHAP importance rankings ever look surprising relative to RFE's own feature ranking, this hyperparameter mismatch is the first thing to check |
| `LabelEncoder`s fit in Stage 1 will raise `ValueError` on any category not seen during training | `src/data_preprocessing.py` | Fine for this train/test-split-of-one-dataset pipeline; would immediately break if you ever tried to score genuinely new incoming data through this same pipeline |

---

## 22. Future Improvements

| Area | Improvement | Why |
|---|---|---|
| Scalability | Move from CSV/pickle to a lightweight embedded format (e.g. Parquet) or an actual DB if row counts grow by orders of magnitude | CSV parsing and full-file pickle loads don't scale gracefully to large data |
| Maintainability | Extract the duplicated `load_model_and_data()` (present nearly identically in both `model_evaluation.py` and `model_explainability.py`) into a shared `src/common.py` | Removes duplication, single place to fix if the model-loading path ever changes |
| Maintainability | Centralize all hardcoded path strings and hyperparameter defaults into one `src/config.py` | Currently the same literal path string is repeated across multiple files — a rename requires a multi-file find/replace today |
| Performance | Introduce experiment tracking with MLflow (already an unused dependency in `requirements.txt`) | Lets you compare hyperparameter runs over time instead of overwriting `models/xgboost_final_model.pkl` on every run |
| Security | Never load `.pkl` files from anywhere other than this pipeline's own output | See Section 16 |
| Developer Experience | Add a real automated test suite (e.g. `pytest`) — at minimum, unit tests for `handle_missing_values`, `encode_categorical_features`, and `calculate_metrics` using small synthetic DataFrames | Today, the *entire* verification strategy is "run the whole 10-minute pipeline and look at the output" — extremely slow feedback for catching a regression |
| Developer Experience | Replace `scikit-optimize` with Optuna for hyperparameter search | `skopt` is effectively unmaintained and has known friction with newer `scikit-learn`; Optuna is the modern, actively-maintained equivalent with a similar API shape |
| Developer Experience | Wire `n_features` in `apply_rfe_selection` into `RFECV`, or delete the unused parameter | Removes a footgun for future-you |
| Feature completeness | Allow explaining an arbitrary customer (by row index or ID), not just the hardcoded instance 0 | Currently Stage 5 always explains the same single row — not useful as a real "explain this specific customer" tool yet |
| Productionization | Build the Flask `/predict` endpoint the dependencies already hint at, with input validation, versioned model loading, and basic auth/rate-limiting | Turns this from "a pipeline you run" into "a service others can call" — see Section 3.6 |

---

## 23. Interview Preparation (50+ Q&A)

### Architecture

1. **Q: Why is this pipeline split into 5 separate modules instead of one script?**
   A: So each stage can be re-run independently by reading/writing files on disk, without re-running the expensive earlier stages (e.g. re-running evaluation after tweaking a plot doesn't require re-running the 5–8 minute Bayesian search).

2. **Q: How do the stage modules communicate with each other?**
   A: Only through files — CSVs for data, joblib pickles for fitted objects/models, JSON for metrics. No stage module imports another stage module; `main.py` is the only place that knows the execution order.

3. **Q: What would happen if you deleted `data/processed/X_train_final.csv` and re-ran only `python main.py`?**
   A: Nothing breaks — `main.py` always runs all 5 stages in order, and Stage 2 (`perform_feature_engineering`) regenerates that file before Stage 3 needs it. It would only be a problem if you tried to run Stage 3 standalone without first running Stage 1–2.

4. **Q: Why does `main.py` create directories at the start of every run?**
   A: `os.makedirs(..., exist_ok=True)` is idempotent — it's cheap insurance so the pipeline works on a completely fresh checkout without a separate manual setup step, and never fails just because the directories already exist from a previous run.

5. **Q: What's the single biggest architectural risk in this design?**
   A: No versioning/consistency checking between artifacts — you could evaluate a model against test data that no longer matches what it was trained on, if you partially re-run stages out of order. There's no hash-checking or timestamp validation to catch that.

6. **Q: Why doesn't `run_pipeline()` capture and pass along each stage's return value?**
   A: Because the "real" hand-off between stages is the files each stage writes, not Python return values — the return values exist mostly for when a module is used interactively (e.g. in a notebook), not for the `main.py` orchestration path.

7. **Q: If you had to add a 6th stage (e.g. "deploy predictions to an API"), where would it go and what would it need?**
   A: A new `src/model_serving.py` with its own public entrypoint, called from `main.py` after `explain_model()`, reading `models/xgboost_final_model.pkl` + `models/scaler.pkl` + `models/label_encoders.pkl` — the same pattern every existing stage follows.

8. **Q: Why is `src/__init__.py` empty?**
   A: Its only job is to mark `src/` as a package so `from src.data_preprocessing import preprocess_data` resolves; there's no shared package-level code to put in it yet.

### Data & Pipeline Logic

9. **Q: Why is `TotalCharges` handled specially in preprocessing?**
   A: In the raw IBM Telco dataset, a handful of rows store `TotalCharges` as a blank string instead of a number (for customers with zero tenure) — it has to be explicitly coerced to numeric before any missing-value or scaling logic can treat it correctly.

10. **Q: Walk me through what would happen if you skipped the `pd.to_numeric` coercion.**
    A: `TotalCharges` would remain an `object` dtype column, be silently swept into `encode_categorical_features()`'s categorical detection, and get label-encoded as if it were a small set of unrelated categories — destroying its numeric, dollar-amount meaning without raising any error.

11. **Q: Why fit the `StandardScaler` only on `X_train`?**
    A: To avoid data leakage — if you fit on the combined train+test data, information about the test set's distribution (mean/variance) would leak into the scaling applied to the training set, making your evaluation metrics optimistic and unreliable.

12. **Q: Why use `stratify=y` in the train/test split?**
    A: Churn is an imbalanced target; without stratification, a random split could produce a test set with a meaningfully different churn ratio than the training set, skewing evaluation.

13. **Q: What does `LabelEncoder` do to a column like `Contract` with values `Month-to-month`, `One year`, `Two year`?**
    A: Maps each unique string to an integer (e.g. 0, 1, 2) based on encounter/sort order — it does **not** encode any real ordinal relationship, which is a known limitation of using `LabelEncoder` on nominal categorical data (one-hot encoding is the more "correct" alternative, at the cost of more columns).

14. **Q: Why drop `customerID` before training?**
    A: It's a unique identifier with no predictive signal — including it would either be ignored by the model or, worse, allow it to memorize training rows rather than learn generalizable patterns.

15. **Q: What guarantees does an 80/20 split give you, and what doesn't it guarantee?**
    A: It guarantees (with `stratify=y`) that both splits have the same *class ratio*; it does not guarantee the splits are demographically or otherwise representative in every other dimension — only churn ratio is explicitly controlled for.

16. **Q: If the raw dataset changes (e.g. IBM releases a new version with different columns), what in Stage 1 would need to change?**
    A: `handle_missing_values()`'s `TotalCharges`-specific logic, and potentially `id_cols`/`categorical_cols` handling if column names change — the rest (encoding loop, scaling) is column-name-agnostic and would adapt automatically.

### Algorithms / ML

17. **Q: Why RFECV instead of plain RFE?**
    A: Plain RFE requires you to specify the final feature count up front; RFECV instead cross-validates at every feature count and picks the count that actually maximizes CV performance — removing a guess from the pipeline.

18. **Q: Why train a *second* XGBoost model for SHAP instead of reusing the one inside RFECV?**
    A: `RFECV`'s internal estimator is refit many times during elimination and isn't exposed as a single clean "final" fitted model on the selected feature set — it's simpler and clearer to fit one fresh model on exactly the RFE-selected columns and explain *that*.

19. **Q: What's the intuition behind a Shapley value?**
    A: It's a feature's average marginal contribution to the prediction, computed by considering all possible orderings in which features could be "added" to a coalition — a way to fairly split credit for a prediction among the input features, borrowed from cooperative game theory.

20. **Q: Why is `TreeExplainer` exact while `KernelExplainer` is only approximate?**
    A: `TreeExplainer` exploits the tree structure of models like XGBoost to compute exact Shapley values in polynomial time; `KernelExplainer` is model-agnostic and has to approximate the exponential number of feature-subset evaluations Shapley values technically require.

21. **Q: What does Bayesian Optimization actually optimize, and over what?**
    A: It optimizes a Gaussian Process surrogate model of "hyperparameter combination → cross-validated ROC-AUC", searching for the combination expected to give the best real score, balancing exploring uncertain regions against exploiting known-good ones.

22. **Q: Why 30 iterations for Bayesian Optimization, not more or fewer?**
    A: A tradeoff between search quality and time budget — with an 8-dimensional space, 30 informed trials is a reasonable middle ground (setup-guide.md even documents "reduce to 15 for speed" as a known lever); more iterations would find marginally better hyperparameters at a roughly proportional time cost.

23. **Q: Why does the evaluation stage emphasize Precision-Recall over ROC?**
    A: Churn is a minority-class problem; ROC-AUC can look good even when the model is mediocre at finding the minority class, because it's influenced by the (easy) majority-class true-negative rate. PR-AUC focuses specifically on the tradeoff for the class that matters — churners.

24. **Q: What's the difference between what SHAP and LIME are telling you, conceptually?**
    A: SHAP gives an exact (for tree models), globally-consistent attribution derived from game theory; LIME gives an approximate, purely local linear explanation around one specific point, using a model-agnostic sampling procedure — useful as an independent cross-check, especially for non-tree models where SHAP would have to fall back to slower approximate methods.

25. **Q: Why does LIME need the *training* data distribution, not just the instance being explained?**
    A: To know how to realistically perturb/discretize features when generating the local sample it needs to fit its surrogate linear model — it needs to know plausible ranges/buckets for each feature, which only the training distribution provides.

26. **Q: If accuracy is 90% but PR-AUC is low, what does that tell you?**
    A: The model is likely just predicting the majority class ("no churn") most of the time — high accuracy on an imbalanced dataset is easy to achieve without actually being good at the harder, more important task of finding churners.

### Bugs / Debugging

27. **Q: Describe a real bug you found and fixed in this codebase.**
    A: `handle_missing_values()` checked for missing values *before* converting `TotalCharges` to numeric, but that column's missing entries are blank strings, not `NaN` — so the check silently missed them, and the column got label-encoded as text instead of treated as currency. Fixed by coercing to numeric unconditionally, first.

28. **Q: How would you have found that bug without being told about it?**
    A: By inspecting `X_train.dtypes` after preprocessing, or noticing `TotalCharges` showing up with a suspiciously small, discrete set of values in a feature-importance or SHAP plot instead of behaving like a continuous dollar amount.

29. **Q: Why did `rfe_selector.grid_scores_` break, and what replaced it?**
    A: `scikit-learn` renamed/removed that attribute in favor of `cv_results_['mean_test_score']` — a library API change unrelated to this project's own logic; fixed by switching to the new attribute name.

30. **Q: What general lesson does the `grid_scores_` bug teach about pinned dependencies?**
    A: Pinning a version in `requirements.txt` doesn't fully protect you — you still need to verify the *specific attributes/APIs* your code calls actually exist in that pinned version, especially for libraries with a history of renaming things across versions.

31. **Q: Why was the original `models/`-folder code layout a bug, not just messy?**
    A: Hyphens are invalid in Python module/identifier names, so `import models.data-preprocessing` was never actually possible — combined with `main.py` expecting `src.data_preprocessing`, the pipeline could not run at all, not just "run messily."

32. **Q: What's the risk in the SHAP waterfall plot's original implementation, even though it technically ran?**
    A: It used a legacy positional-argument API that's known to be brittle across SHAP versions — it could break on a future SHAP upgrade because of how `expected_value` shape is handled for binary classifiers, so switching to the modern Explanation-object API removes that fragility.

33. **Q: The `venv/` folder in this repo is broken — how did you figure that out, and what's the fix?**
    A: Its `pyvenv.cfg` pointed to a different user's `miniconda3` path and an unrelated project directory — clear evidence it was copied in from another machine. The fix is simply to delete it and create a fresh venv locally.

34. **Q: `apply_rfe_selection` takes an `n_features` parameter — does changing it actually change anything?**
    A: No — it's accepted but never passed into `RFECV`, which always self-selects its own optimal count via cross-validation regardless of that argument. It's a latent, misleading dead parameter.

### Design Decisions / Tradeoffs

35. **Q: Why joblib instead of raw `pickle`?**
    A: `joblib` is more efficient for objects containing large numpy arrays (which fitted sklearn/XGBoost objects are), while still being just as simple to use as `pickle.dump`/`load`.

36. **Q: Why is there no database in this project?**
    A: It's a single-user, single-machine, non-concurrent batch job — a relational database would add real operational overhead (a server, schema migrations) with no corresponding benefit at this scale; plain files (CSV/JSON/pickle) are simpler and just as sufficient.

37. **Q: What's the tradeoff of using `scikit-optimize` for Bayesian Optimization instead of Optuna?**
    A: `skopt` has a convenient drop-in `*SearchCV`-style API matching `GridSearchCV`/`RandomizedSearchCV`, which is fast to write against — but it's effectively unmaintained upstream and known to have compatibility friction with newer `scikit-learn` versions, which is exactly why this project's `requirements.txt` pins an old, narrow scikit-learn version range.

38. **Q: Why keep both SHAP and LIME instead of picking one?**
    A: Educational/trust value — showing that two independently-designed explanation methods roughly agree on the same prediction is a stronger signal than either method alone, and demonstrates breadth of technique.

39. **Q: Why label-encode instead of one-hot-encode categorical features?**
    A: Simpler, fewer resulting columns, and XGBoost (tree-based) can still find useful splits on label-encoded integers even without true ordinal meaning — though it's a real simplification, since scaling those integers afterward (as this pipeline does) treats them as if they had continuous magnitude, which they don't.

40. **Q: What would you lose by switching from XGBoost to a simple logistic regression?**
    A: Likely some raw predictive performance on this kind of mixed-feature tabular data, and you'd lose the ability to use the fast, exact `TreeExplainer` — you'd have to fall back to a slower, more general SHAP explainer (or rely on logistic regression's own coefficients, which are less nuanced than Shapley values for capturing feature interactions).

41. **Q: Why does Stage 2 keep the full-feature CSVs from Stage 1 around instead of overwriting them with the final feature set?**
    A: So the full-feature dataset remains available for inspection/debugging, and so changing the final feature count later doesn't require re-running Stage 1's preprocessing.

### "What If" Scenarios

42. **Q: What if the raw CSV had 50,000 rows instead of 7,000?**
    A: Preprocessing/evaluation would still run fine (linear operations); Stage 3's Bayesian Optimization (150 XGBoost fits) would take noticeably longer, and Stage 5's SHAP sampling of "100 rows" would still be a small, fast fraction of the total — the pipeline's architecture would not need to change, just its runtime.

43. **Q: What if you needed to score a brand-new, single customer through this pipeline right now?**
    A: You couldn't, without writing new code — there is currently no "predict on one new record" path; you'd need to replicate Stage 1's exact preprocessing (using the *saved* `scaler.pkl`/`label_encoders.pkl`, not refitting new ones) on that single record, then call `model.predict_proba` on it.

44. **Q: What if `data/raw/telco_churn.csv` were missing when you ran `python main.py`?**
    A: `load_data()` catches the `FileNotFoundError`, logs a message pointing you to the Kaggle dataset URL, and re-raises — `main.py`'s outer exception handler logs the failure and the process exits non-zero with a full traceback in `pipeline.log`.

45. **Q: What if two people ran this pipeline on the same machine at the same time?**
    A: They'd race on the same output files in `data/processed/`, `models/`, and `results/` — there's no locking or per-run namespacing, so this would produce corrupted/interleaved results. Not a concern for the intended single-user use case, but a real gap if ever shared.

46. **Q: What if you wanted to add a second candidate model (e.g. LightGBM) for comparison?**
    A: Add a parallel training function in `model_training.py` (or a new module), save it under a different filename (e.g. `models/lightgbm_final_model.pkl`), and extend `model_evaluation.py` to load and compare both — the existing file-based, stage-oriented pattern accommodates this without restructuring.

47. **Q: What if SHAP's `TreeExplainer` didn't support your model type?**
    A: You'd fall back to a model-agnostic explainer (`KernelExplainer` or `PermutationExplainer`), at the cost of exact-to-approximate attribution and significantly higher compute time — this is precisely why XGBoost (which `TreeExplainer` supports natively and exactly) was a deliberate choice, not an arbitrary one.

48. **Q: What if you wanted this to run as a scheduled nightly job?**
    A: You'd need to address the "what if two runs overlap" and "artifacts get silently overwritten with no history" gaps first (Sections 21/22) — today, every run destructively overwrites the previous run's artifacts with no versioning.

49. **Q: What if the `Churn` column in a future dataset version used different string labels (e.g. `"Churned"/"Active"` instead of `"Yes"/"No"`)?**
    A: `prepare_features_target()`'s hardcoded `.map({'Yes': 1, 'No': 0})` would silently produce `NaN` for every row (since neither label matches), and everything downstream would break in confusing ways — this hardcoded mapping is a real, brittle assumption baked into the code.

50. **Q: What if you needed to explain why a specific *misclassified* customer was misclassified?**
    A: You'd need to extend Stage 5 to accept an arbitrary instance index/ID (today it's hardcoded to `0`) — filter `X_test`/predictions for a false positive or false negative, then run the same SHAP waterfall / LIME explanation logic against that specific row instead.

51. **Q: What if `BayesSearchCV` failed to install/run on your machine?**
    A: `setup-guide.md` already documents this exact fallback: swap in `sklearn.model_selection.GridSearchCV` for `BayesSearchCV` — the surrounding code (`define_search_space`, `train_final_model`) wouldn't need to change much beyond adapting the search-space format (GridSearchCV wants discrete lists, not `skopt.space` distributions).

52. **Q: What if you wanted reproducible results across machines?**
    A: `random_state=42` is set consistently across `train_test_split`, XGBoost models, and `BayesSearchCV` — but true bit-for-bit reproducibility across different CPU architectures/library versions with XGBoost's parallel tree building is not fully guaranteed; pinned dependency versions (`requirements.txt`) are what actually gets you closest to that goal.

---

## 24. Viva / Presentation Notes (10-Minute Script)

**[0:00–1:00] The problem and the pitch**
> "This project predicts customer churn for a telecom company, but the real focus isn't just prediction accuracy — it's explainability. A model that says 'this customer will churn' with no reasoning isn't actionable for a retention team. So this pipeline pairs a tuned XGBoost classifier with two independent explanation techniques, SHAP and LIME, so every prediction comes with a 'why'."

**[1:00–2:30] The architecture**
> "It's a five-stage batch pipeline, each stage its own module: preprocessing, feature engineering, training, evaluation, and explainability. The key architectural choice is that stages talk to each other only through files on disk — CSVs, pickles, JSON — not through in-memory handoffs. That means I can re-run any single stage independently, which mattered a lot during development since the training stage alone takes several minutes."

**[2:30–4:00] Preprocessing and feature engineering**
> "The raw IBM Telco dataset has a well-known gotcha: `TotalCharges` is stored as text, and a few rows have it as a blank string rather than a proper missing value. I explicitly coerce that column to numeric before doing any missing-value handling — otherwise it silently gets treated as a categorical column and label-encoded, which destroys its meaning as a dollar amount.
> For feature selection, I use two independent signals: RFECV, a cross-validated wrapper method, narrows the field first; then I train a fresh XGBoost model and rank features by mean absolute SHAP value, keeping the top 12. Using two different techniques makes the final feature list more defensible than trusting either method alone."

**[4:00–6:00] Training with Bayesian Optimization**
> "For hyperparameter tuning, I used Bayesian Optimization via scikit-optimize's `BayesSearchCV` instead of grid search. With 8 hyperparameters, a grid search would need hundreds of thousands of combinations to cover the space at any reasonable resolution — infeasible. Bayesian Optimization instead builds a Gaussian Process model of 'hyperparameters versus cross-validated ROC-AUC' and picks each next trial by balancing exploring uncertain regions against exploiting known-good ones. I get a strong result in just 30 trials."

**[6:00–7:30] Evaluation — why Precision-Recall over ROC**
> "Churn is an imbalanced classification problem — most customers don't churn. ROC-AUC can look artificially good on imbalanced data because it's influenced by how well you identify the easy majority class. Precision-Recall curves focus specifically on how well the model finds the minority class — the churners — which is the class that actually matters to the business. That's why I generate both, but treat PR-AUC as the more meaningful number here."

**[7:30–9:00] Explainability — the actual point of the project**
> "This is where SHAP and LIME come in. SHAP's TreeExplainer computes exact Shapley values efficiently for tree ensembles like XGBoost — it tells you, globally, which features matter most, and locally, for one customer, exactly how each feature pushed their churn probability up or down. LIME does something conceptually different: it perturbs the data around one specific customer and fits a simple local linear model to approximate the black box near that point. I generate both for the same customer as a sanity check — if two very different techniques roughly agree, that's a much stronger trust signal than either alone."

**[9:00–10:00] What I'd improve next, and closing**
> "If I extended this, the biggest gaps are: no way to explain an arbitrary customer today — it's hardcoded to explain row zero; no automated tests, so every change has to be verified by running the full ~10-minute pipeline manually; and the hyperparameter search library, scikit-optimize, is effectively unmaintained, so Optuna would be the more future-proof choice. The dependencies for a Flask API are already in requirements.txt but unused — that's the natural next step to turn this from a pipeline you run into a service others can call."

---

## 25. Quick Revision Sheet

**Project in one line:** A 5-stage batch ML pipeline that predicts Telco customer churn with a tuned XGBoost model, and explains every prediction with SHAP + LIME.

**The 5 stages (in order, each its own `src/` module, all called from `main.py`):**
1. `data_preprocessing.py` → clean/encode/split/scale → `data/processed/*.csv`, `models/scaler.pkl`
2. `feature_engineering.py` → RFECV (wrapper) + SHAP (attribution) → top-12 features → `data/processed/*_final.csv`
3. `model_training.py` → 8-dim Bayesian Optimization (`skopt.BayesSearchCV`, 30 iter × 5-fold CV) → `models/xgboost_final_model.pkl`
4. `model_evaluation.py` → accuracy/ROC-AUC/PR-AUC + 4 plots (PR curve, ROC, confusion matrix, feature importance)
5. `model_explainability.py` → SHAP (global + 1 local waterfall) + LIME (1 local) → `results/figures/`, `results/metrics/explanations_summary.json`

**Architecture in one line:** Stages never import each other — they only communicate through files (CSV/pickle/JSON). `main.py` is the only thing that knows the order.

**"Database" equivalent:** none — filesystem is the persistence layer. CSV = tabular data, joblib pickle = fitted Python objects, JSON = metrics/summaries.

**Auth/DB/State-management/CI-CD:** all Not Applicable — this is a local, single-user batch script, not a networked service. See Sections 11, 9, 10, 18.

**Key files:**
| File | One-line role |
|---|---|
| `main.py` | Entry point, calls the 5 stages in order, logs to `pipeline.log` + stdout |
| `src/data_preprocessing.py` | Fixes `TotalCharges` text-with-blanks bug, label-encodes, stratified 80/20 split, scales |
| `src/feature_engineering.py` | RFECV then SHAP → top-12 features (note: `n_features` param is a dead/unused argument) |
| `src/model_training.py` | Bayesian Optimization (30 iter, 5-fold CV) on 8 hyperparameters, refits final model |
| `src/model_evaluation.py` | Metrics + PR/ROC/confusion-matrix/feature-importance plots |
| `src/model_explainability.py` | SHAP (TreeExplainer, exact for trees) + LIME (model-agnostic, local, sampling-based) |

**Key algorithms, one line each:**
- RFECV: cross-validated recursive feature elimination — finds *how many* features to keep, not just which.
- SHAP TreeExplainer: exact Shapley values in polynomial time, exploiting tree structure.
- Bayesian Optimization: Gaussian Process surrogate + Expected Improvement acquisition — fewer trials than grid search.
- LIME: perturb around one instance, fit a local weighted linear surrogate, read off its coefficients.

**Why PR-AUC over ROC-AUC here:** churn is imbalanced; ROC-AUC can look good while still being bad at finding the minority (churn) class; PR-AUC doesn't have that blind spot.

**Design decisions to be ready to defend:**
- File-based state (not one script, not a DB) → independent re-runnability + inspectability, at the cost of no artifact-freshness checking between stages.
- Two-stage feature selection (RFECV + SHAP) → cross-checks two different signals, at the cost of two models trained with inconsistent hyperparameters.
- `skopt.BayesSearchCV` over Optuna → convenient `*SearchCV` API, at the cost of an unmaintained upstream dependency (pins old sklearn as a workaround).
- Label encoding + uniform scaling over one-hot encoding → simpler, fewer columns, at the cost of implying false ordinality/magnitude on nominal categories.

**Bugs fixed this pass (know these cold):**
- Broken import path: code lived in `models/` with hyphenated filenames; moved to `src/` with underscores + `__init__.py`.
- `TotalCharges` missing-value check ran before numeric coercion → fixed order.
- `RFECV.grid_scores_` removed by sklearn → switched to `cv_results_['mean_test_score']`.
- Legacy SHAP `waterfall_plot` positional API → modern `explainer(instance)` + `shap.plots.waterfall`.
- Removed unused/risky deps: `bayesian-optimization` (unused), `pickle-mixin` (unused + unsafe).

**Latent issues to mention proactively if asked "what would you improve":**
- `n_features` parameter in `apply_rfe_selection` does nothing.
- Scaling applied uniformly to label-encoded categoricals.
- No tests, no CI, no versioning between artifacts.
- Explainability stage always explains instance `0` — no way to target an arbitrary customer.
- The checked-in `venv/` is from a different machine and doesn't work here.

**Security in one line:** no network surface today; the only real risk is `joblib.load()`/pickle deserialization of untrusted files — never load a `.pkl` from anywhere but this pipeline's own output.

**Config in one line:** no env vars are actually read; every path/hyperparameter is a hardcoded literal — `setup-guide.md`'s `.env` section is aspirational, not implemented.

**Deployment in one line:** none exists; `flask`/`gunicorn`/`mlflow` are unused dependencies hinting at a future `/predict` API that hasn't been built.

---

## 26. How to Run / Install / Test / Deploy

### Prerequisites
- **Python 3.9–3.11** specifically. `numpy==1.23.5` and `pandas==1.5.3` (pinned in `requirements.txt`) have no installable wheels for Python 3.12+, so a newer interpreter will fail during `pip install`.
- The Telco Customer Churn dataset, downloaded manually (not included in this repo).

### Installation
```bash
# 1. Create a fresh virtual environment with a 3.9–3.11 interpreter
#    (do NOT reuse any venv/ folder already in this repo — see Section 21)
python3.11 -m venv venv

# 2. Activate it
#    Windows:
venv\Scripts\activate
#    macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Get the dataset
1. Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Rename the file to `telco_churn.csv`
3. Place it at `data/raw/telco_churn.csv`

### Run the full pipeline
```bash
python main.py
```
- Expect ~10–15 minutes total (Stage 3's Bayesian Optimization dominates at ~5–8 minutes).
- Watch progress live in the terminal, or `tail -f pipeline.log` (Unix) / `Get-Content pipeline.log -Wait` (PowerShell) in a second terminal.

### Run a single stage (for debugging)
```bash
python src/data_preprocessing.py      # Stage 1 only
python src/feature_engineering.py     # Requires Stage 1 output already present
python src/model_training.py          # Requires Stage 2 output already present
python src/model_evaluation.py        # Requires Stage 3 output already present
python src/model_explainability.py    # Requires Stage 3 output already present
```

### Testing
- **There is currently no automated test suite in this repo.** Verification today is manual:
  1. Run the pipeline end-to-end and confirm it exits 0 with no traceback in `pipeline.log`.
  2. Spot-check `results/metrics/model_performance.json` for plausible metric values (see the ranges documented in `setup-guide.md`).
  3. Open the PNGs in `results/figures/` and visually sanity-check them (e.g. the PR curve should be well above its baseline line).
- If you add tests, `pytest` with small synthetic DataFrames for the pure functions (`handle_missing_values`, `encode_categorical_features`, `calculate_metrics`) is the highest-value starting point — see [Section 22](#22-future-improvements).

### Build
- Not applicable — this is an interpreted script, not a compiled/bundled artifact.

### Deployment
- Not implemented. See [Section 18](#18-deployment) and [Section 3.6](#36-deployment-flow) for the plausible next step (a Flask `/predict` wrapper around `models/xgboost_final_model.pkl`).

### Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Running from the wrong working directory | Run `python main.py` from the project root, not from inside `src/` |
| `pip install` fails building `numpy`/`pandas` | Python version is 3.12+ | Use Python 3.9–3.11 for this pinned `requirements.txt` |
| `FileNotFoundError` on `telco_churn.csv` | Dataset not downloaded/placed correctly | Confirm the exact path `data/raw/telco_churn.csv` (see "Get the dataset" above) |
| `BayesSearchCV` throws a compatibility error | Known friction between `scikit-optimize==0.9.0` and newer `scikit-learn` | Confirm you're on the pinned `scikit-learn==1.2.2`, not a newer version; as a last resort, swap in `GridSearchCV` (documented in `setup-guide.md`) |
| Pipeline runs but SHAP/LIME plots look identical every run | Expected — `random_state=42` is fixed everywhere, including the SHAP sample and split, for reproducibility | Not a bug; change the seed deliberately if you want different sampled rows |
| Activating `venv/Scripts\activate` fails or points to a strange path | The checked-in `venv/` folder was created on a different machine (see Section 21) | Delete `venv/` and create a fresh one locally |
