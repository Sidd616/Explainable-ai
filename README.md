# Customer Retention Prediction System

## 🎯 Project Overview
An end-to-end machine learning project that predicts customer churn using advanced feature engineering, XGBoost classification, and model explainability techniques (SHAP & LIME).

## 📊 Project Objectives
1. **Data Analysis**: Explore and understand customer churn patterns
2. **Feature Engineering**: Apply RFE (Recursive Feature Elimination) and SHAP for feature selection
3. **Model Training**: Train XGBoost classifier with Bayesian Optimization
4. **Model Evaluation**: Assess performance using Precision-Recall curves
5. **Model Explainability**: Explain predictions using LIME and SHAP

## 🛠️ Technologies Used
- **Python 3.8+**
- **XGBoost**: Gradient boosting algorithm
- **Scikit-learn**: Machine learning utilities
- **SHAP**: Model explainability
- **LIME**: Local interpretable explanations
- **Bayesian Optimization**: Hyperparameter tuning
- **Pandas & NumPy**: Data manipulation
- **Matplotlib & Seaborn**: Visualization

## 📁 Dataset
**IBM Telco Customer Churn Dataset**
- Source: IBM Sample Datasets / Kaggle
- Records: 7,043 customers
- Features: 33 attributes (demographics, services, account info)
- Target: Churn (Yes/No)

### Dataset Features:
- **Demographics**: Gender, Age, Senior Citizen, Dependents
- **Services**: Phone, Internet, Security, Backup, Streaming
- **Account**: Contract type, Payment method, Tenure, Charges
- **Target**: Churn (binary classification)

## 🚀 Installation & Setup

### Step 1: Clone the Repository
```bash
git clone <your-repository-url>
cd customer-retention-prediction
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Download Dataset
Place the Telco Customer Churn dataset in `data/raw/` folder:
```bash
# Download from Kaggle or use the provided dataset
# Link: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
```

### Step 5: Create Directory Structure
```bash
mkdir -p data/raw data/processed models results/figures results/metrics notebooks src
```

## 📝 Project Workflow

### 1. Data Preprocessing
```bash
python src/data_preprocessing.py
```
- Load raw data
- Handle missing values
- Encode categorical variables
- Split train/test sets (80/20)

### 2. Feature Engineering
```bash
python src/feature_engineering.py
```
- Apply Recursive Feature Elimination (RFE)
- Calculate SHAP values for feature importance
- Select top features based on importance

### 3. Model Training
```bash
python src/model_training.py
```
- Initialize XGBoost classifier
- Apply Bayesian Optimization for hyperparameter tuning
- Train final model with optimal parameters
- Save trained model

### 4. Model Evaluation
```bash
python src/model_evaluation.py
```
- Generate Precision-Recall curves
- Calculate evaluation metrics (Precision, Recall, F1, AUC)
- Create confusion matrix
- Save results

### 5. Model Explainability
```bash
python src/model_explainability.py
```
- Generate SHAP summary plots
- Create SHAP waterfall plots for individual predictions
- Generate LIME explanations for sample predictions
- Save visualizations

### Run Complete Pipeline
```bash
python main.py
```

## 📊 Model Performance Metrics

### Expected Results:
- **Accuracy**: ~85-87%
- **Precision**: ~75-78%
- **Recall**: ~80-82%
- **F1 Score**: ~77-80%
- **PR-AUC**: ~0.82-0.85

## 🔍 Key Features

### 1. Recursive Feature Elimination (RFE)
- Systematically removes least important features
- Uses cross-validation for robust selection
- Optimizes feature subset for XGBoost

### 2. SHAP (SHapley Additive exPlanations)
- Global feature importance
- Individual prediction explanations
- Force plots and waterfall plots
- Dependency plots

### 3. Bayesian Optimization
- Efficient hyperparameter search
- Uses Gaussian processes
- Finds optimal parameters faster than grid search

### 4. LIME (Local Interpretable Model-agnostic Explanations)
- Explains individual predictions
- Model-agnostic approach
- Interpretable local approximations

### 5. Precision-Recall Curves
- Optimal for imbalanced datasets
- Shows trade-off between precision and recall
- Better than ROC for minority class evaluation

## 📈 Visualizations Generated
1. **Precision-Recall Curve**: Model performance across thresholds
2. **SHAP Summary Plot**: Global feature importance
3. **SHAP Waterfall Plot**: Individual prediction breakdown
4. **LIME Explanation**: Local feature contributions
5. **Feature Importance**: Top predictive features
6. **Confusion Matrix**: Classification results
7. **ROC Curve**: Additional performance metric

## 🎓 Educational Value

### Learning Outcomes:
1. End-to-end ML pipeline development
2. Feature engineering best practices
3. Hyperparameter optimization techniques
4. Model explainability methods
5. Imbalanced classification handling
6. Production-ready code structure

## 📚 Project Structure Explanation

### `/data`
- `raw/`: Original datasets
- `processed/`: Preprocessed train/test splits

### `/src`
- `data_preprocessing.py`: Data cleaning and preparation
- `feature_engineering.py`: RFE and SHAP feature selection
- `model_training.py`: XGBoost training with Bayesian Optimization
- `model_evaluation.py`: Performance metrics and PR curves
- `model_explainability.py`: SHAP and LIME explanations

### `/models`
- Saved model files (.pkl format)
- Feature selector objects
- Preprocessing pipelines

### `/results`
- `figures/`: All generated plots
- `metrics/`: Performance metrics (JSON)

### `/notebooks`
- Jupyter notebooks for exploration
- Step-by-step analysis
- Interactive visualizations

## 🔧 Troubleshooting

### Common Issues:

1. **Import Errors**
```bash
pip install --upgrade -r requirements.txt
```

2. **Memory Issues**
```python
# Reduce dataset size or use sampling
df_sample = df.sample(frac=0.5, random_state=42)
```

3. **SHAP Installation Issues**
```bash
pip install shap --no-cache-dir
```

## 📖 References

1. **XGBoost Documentation**: https://xgboost.readthedocs.io/
2. **SHAP**: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
3. **LIME**: Ribeiro et al. (2016) - "Why Should I Trust You?"
4. **Bayesian Optimization**: Snoek et al. (2012)
5. **IBM Telco Dataset**: IBM Sample Datasets

## 👥 Contributors
- **Student Team**: [4 Students]
- **Course**: Data Science / Machine Learning
- **Institution**: [Your College Name]

## 📄 License
MIT License - Free for educational purposes

## 🙏 Acknowledgments
- IBM for the Telco Customer Churn dataset
- Scikit-learn community
- XGBoost developers
- SHAP and LIME creators

---

**Note**: This project is designed for educational purposes to demonstrate end-to-end machine learning pipeline development.