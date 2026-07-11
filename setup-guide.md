# Customer Retention Prediction System - Setup Guide
## Complete Installation and Configuration Instructions

### 🎯 System Requirements
- **Python**: 3.8 or higher
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: 2GB free space
- **OS**: Windows 10/11, macOS 10.14+, or Ubuntu 18.04+

---

## 🚀 Step-by-Step Installation

### Step 1: Download and Setup Project

#### Option A: Download from GitHub (Recommended)
```bash
# Clone the repository
git clone https://github.com/yourusername/customer-retention-prediction.git
cd customer-retention-prediction
```

#### Option B: Manual Setup
1. Create project directory:
```bash
mkdir customer-retention-prediction
cd customer-retention-prediction
```

2. Create directory structure:
```bash
mkdir -p data/raw data/processed models results/figures results/metrics notebooks src
```

3. Download all provided files and place them in appropriate directories

### Step 2: Python Environment Setup

#### Windows
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Verify activation (should show your project path)
echo $VIRTUAL_ENV
```

#### macOS/Linux
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Verify activation
echo $VIRTUAL_ENV
```

### Step 3: Install Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt

# Verify installation
pip list | grep -E "(xgboost|shap|lime|scikit)"
```

### Step 4: Dataset Setup

#### Option A: Download from Kaggle
1. Go to: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Rename to `telco_churn.csv`
4. Place in `data/raw/` folder

#### Option B: Direct Download
```bash
# Using wget (Linux/macOS)
wget -O data/raw/telco_churn.csv "https://example.com/telco_churn.csv"

# Using curl
curl -o data/raw/telco_churn.csv "https://example.com/telco_churn.csv"
```

### Step 5: Verify Installation
```bash
# Run verification script
python -c "
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import lime
print('✅ All packages installed successfully!')
print(f'XGBoost version: {xgb.__version__}')
print(f'Pandas version: {pd.__version__}')
"
```

---

## 🔧 Configuration Steps

### 1. Environment Variables (Optional)
Create `.env` file in root directory:
```bash
# Create .env file
cat > .env << EOF
PYTHONPATH=./src
PROJECT_ROOT=.
DATA_PATH=./data
MODELS_PATH=./models
RESULTS_PATH=./results
EOF
```

### 2. Logging Configuration
Create `logging.conf`:
```ini
[loggers]
keys=root

[handlers]
keys=consoleHandler,fileHandler

[formatters]
keys=standardFormatter

[logger_root]
level=INFO
handlers=consoleHandler,fileHandler

[handler_consoleHandler]
class=StreamHandler
level=INFO
formatter=standardFormatter
args=(sys.stdout,)

[handler_fileHandler]
class=FileHandler
level=INFO
formatter=standardFormatter
args=('pipeline.log',)

[formatter_standardFormatter]
format=%(asctime)s - %(name)s - %(levelname)s - %(message)s
```

### 3. Jupyter Notebook Setup (Optional)
```bash
# Install Jupyter kernel
python -m ipykernel install --user --name=customer-retention

# Start Jupyter Lab
jupyter lab
```

---

## ▶️ Running the Project

### Complete Pipeline Execution
```bash
# Run entire pipeline
python main.py
```

### Step-by-Step Execution
```bash
# 1. Data Preprocessing
python src/data_preprocessing.py

# 2. Feature Engineering
python src/feature_engineering.py

# 3. Model Training
python src/model_training.py

# 4. Model Evaluation
python src/model_evaluation.py

# 5. Model Explainability
python src/model_explainability.py
```

### Interactive Mode (Jupyter)
```bash
# Start Jupyter Lab
jupyter lab

# Open notebooks in this order:
# 1. notebooks/01_data_exploration.ipynb
# 2. notebooks/02_feature_engineering.ipynb
# 3. notebooks/03_model_training.ipynb
# 4. notebooks/04_model_evaluation.ipynb
```

---

## 📊 Expected Outputs

After successful execution, you should see:

### Directory Structure
```
customer-retention-prediction/
├── data/
│   ├── processed/
│   │   ├── X_train.csv ✅
│   │   ├── X_test.csv ✅
│   │   ├── X_train_final.csv ✅
│   │   ├── X_test_final.csv ✅
│   │   ├── y_train.csv ✅
│   │   └── y_test.csv ✅
├── models/
│   ├── xgboost_final_model.pkl ✅
│   ├── scaler.pkl ✅
│   ├── rfe_selector.pkl ✅
│   └── best_hyperparameters.pkl ✅
├── results/
│   ├── figures/
│   │   ├── precision_recall_curve.png ✅
│   │   ├── roc_curve.png ✅
│   │   ├── confusion_matrix.png ✅
│   │   ├── shap_summary.png ✅
│   │   ├── shap_waterfall.png ✅
│   │   └── lime_explanation.png ✅
│   └── metrics/
│       ├── model_performance.json ✅
│       ├── feature_engineering_summary.json ✅
│       └── training_summary.json ✅
└── pipeline.log ✅
```

### Performance Metrics
```
Expected Results:
✅ ROC-AUC: 0.88-0.90
✅ PR-AUC: 0.82-0.85
✅ Accuracy: 85-87%
✅ F1-Score: 0.77-0.80
✅ Precision (Churn): 75-78%
✅ Recall (Churn): 80-83%
```

### Execution Time
```
Expected Runtime:
- Data Preprocessing: ~30 seconds
- Feature Engineering: ~2-3 minutes
- Model Training: ~5-8 minutes
- Model Evaluation: ~1 minute
- Model Explainability: ~2-3 minutes
Total: ~10-15 minutes
```

---

## 🔍 Troubleshooting Guide

### Common Issues and Solutions

#### 1. Package Installation Errors
```bash
# Issue: SHAP installation fails
# Solution:
pip install shap --no-cache-dir --no-binary shap

# Issue: XGBoost installation fails on M1 Mac
# Solution:
conda install -c conda-forge xgboost
```

#### 2. Memory Issues
```python
# Issue: Out of memory during SHAP calculation
# Solution: Reduce sample size in model_explainability.py
sample_size = min(50, len(X_test))  # Reduced from 100
```

#### 3. Dataset Issues
```bash
# Issue: Dataset not found
# Solution: Check file exists and has correct name
ls -la data/raw/telco_churn.csv

# Issue: Different column names
# Solution: Check dataset columns match expected format
python -c "
import pandas as pd
df = pd.read_csv('data/raw/telco_churn.csv')
print('Columns:', df.columns.tolist())
print('Shape:', df.shape)
"
```

#### 4. Import Errors
```bash
# Issue: Module not found
# Solution: Ensure PYTHONPATH includes src directory
export PYTHONPATH="${PYTHONPATH}:./src"

# For Windows:
set PYTHONPATH=%PYTHONPATH%;.\src
```

#### 5. Bayesian Optimization Issues
```python
# Issue: Scikit-optimize fails
# Solution: Fallback to GridSearchCV
# Modify model_training.py to use:
from sklearn.model_selection import GridSearchCV
# Instead of BayesSearchCV
```

### Performance Optimization

#### Speed Up Training
```python
# Reduce Bayesian optimization iterations
n_iter=15  # Instead of 30

# Use fewer CV folds
cv=3  # Instead of 5

# Reduce SHAP sample size
sample_size = min(50, len(X_test))
```

#### Reduce Memory Usage
```python
# Enable XGBoost tree_method for efficiency
xgb_model = XGBClassifier(
    tree_method='hist',  # Faster training
    n_jobs=1  # Reduce parallel processing
)
```

---

## 📝 Validation Checklist

### Pre-Run Checklist
- [ ] Python 3.8+ installed and activated in virtual environment
- [ ] All requirements installed successfully
- [ ] Dataset present in `data/raw/telco_churn.csv`
- [ ] Directory structure created
- [ ] Sufficient disk space (2GB+)

### Post-Run Checklist
- [ ] Pipeline completed without errors
- [ ] All expected output files created
- [ ] Model performance metrics within expected range
- [ ] Visualizations generated and saved
- [ ] Log file shows no critical errors

### Quality Assurance
```bash
# Run automated tests
python -c "
import os
import joblib
import json

# Check critical files exist
files = [
    'models/xgboost_final_model.pkl',
    'results/metrics/model_performance.json',
    'results/figures/precision_recall_curve.png'
]

for f in files:
    if os.path.exists(f):
        print(f'✅ {f}')
    else:
        print(f'❌ {f} - MISSING')

# Check model performance
with open('results/metrics/model_performance.json', 'r') as f:
    metrics = json.load(f)
    print(f'ROC-AUC: {metrics[\"roc_auc\"]:.4f}')
    print(f'PR-AUC: {metrics[\"pr_auc\"]:.4f}')
"
```

---

## 🎓 Educational Notes

### For Students
1. **Version Control**: Consider using Git to track changes
2. **Documentation**: Each module is thoroughly documented
3. **Modularity**: Code is split into logical components
4. **Best Practices**: Logging, error handling, and type hints included
5. **Reproducibility**: Random seeds set for consistent results

### For Instructors
1. **Assessment Points**: 
   - Code quality and organization
   - Understanding of advanced techniques (RFE, SHAP, Bayesian Opt)
   - Proper evaluation methodology
   - Business interpretation of results
2. **Extension Opportunities**:
   - Add more algorithms for comparison
   - Implement cross-validation for feature selection
   - Add model monitoring capabilities
   - Create web interface for predictions

---

## 📞 Support

### Getting Help
1. **Check Logs**: Review `pipeline.log` for detailed error information
2. **GitHub Issues**: Submit issues with complete error messages
3. **Documentation**: Refer to individual module docstrings
4. **Community**: Stack Overflow for specific library issues

### Contributing
1. Fork the repository
2. Create feature branch
3. Submit pull request with tests
4. Follow existing code style

---

This setup guide ensures smooth installation and execution of the Customer Retention Prediction System for educational purposes.