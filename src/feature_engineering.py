"""
Feature Engineering Module
Implements RFE and SHAP-based feature selection.
"""

import pandas as pd
import numpy as np
import logging
from sklearn.feature_selection import RFE, RFECV
import xgboost as xgb
import shap
import joblib

logger = logging.getLogger(__name__)

def load_processed_data():
    """Load preprocessed data"""
    logger.info("Loading preprocessed data...")

    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]

    logger.info(f"Loaded data - Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def apply_rfe_selection(X_train, y_train, n_features=15):
    """
    Apply Recursive Feature Elimination

    Parameters:
    -----------
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    n_features : int
        Number of features to select

    Returns:
    --------
    selected_features : list
        List of selected feature names
    rfe_selector : RFE object
        Fitted RFE selector
    """
    logger.info(f"Applying RFE to select top {n_features} features...")

    # Initialize base estimator
    base_estimator = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )

    # Apply RFE with cross-validation
    rfe_selector = RFECV(
        estimator=base_estimator,
        step=1,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1
    )

    rfe_selector.fit(X_train, y_train)

    # Get selected features
    selected_features = X_train.columns[rfe_selector.support_].tolist()

    # RFECV.grid_scores_ was removed in scikit-learn >= 1.0 in favor of
    # cv_results_['mean_test_score'].
    best_cv_score = max(rfe_selector.cv_results_['mean_test_score'])

    logger.info(f"RFE selected {len(selected_features)} features")
    logger.info(f"Optimal number of features: {rfe_selector.n_features_}")
    logger.info(f"Cross-validation score: {best_cv_score:.4f}")

    return selected_features, rfe_selector

def calculate_shap_importance(X_train, y_train, selected_features):
    """
    Calculate SHAP feature importance values

    Parameters:
    -----------
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    selected_features : list
        Selected feature names

    Returns:
    --------
    shap_importance : dict
        Feature importance scores from SHAP
    """
    logger.info("Calculating SHAP feature importance...")

    # Use only selected features
    X_selected = X_train[selected_features]

    # Train XGBoost model
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_selected, y_train)

    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_selected)

    # Calculate mean absolute SHAP values for feature importance
    shap_importance = {}
    for i, feature in enumerate(selected_features):
        shap_importance[feature] = np.mean(np.abs(shap_values[:, i]))

    # Sort by importance
    shap_importance = dict(sorted(shap_importance.items(),
                                 key=lambda x: x[1], reverse=True))

    logger.info("SHAP importance calculated successfully")

    return shap_importance

def select_final_features(shap_importance, top_k=12):
    """
    Select final features based on SHAP importance

    Parameters:
    -----------
    shap_importance : dict
        SHAP importance scores
    top_k : int
        Number of top features to select

    Returns:
    --------
    final_features : list
        Final selected feature names
    """
    logger.info(f"Selecting top {top_k} features based on SHAP importance...")

    final_features = list(shap_importance.keys())[:top_k]

    logger.info("Final feature selection completed")
    logger.info("Selected features:")
    for i, feature in enumerate(final_features, 1):
        logger.info(f"  {i}. {feature}: {shap_importance[feature]:.4f}")

    return final_features

def save_feature_engineering_results(rfe_selector, shap_importance, final_features):
    """Save feature engineering results"""
    logger.info("Saving feature engineering results...")

    # Save RFE selector
    joblib.dump(rfe_selector, 'models/rfe_selector.pkl')

    # Save SHAP importance
    joblib.dump(shap_importance, 'models/shap_importance.pkl')

    # Save final features list
    joblib.dump(final_features, 'models/final_features.pkl')

    # Create and save feature engineering summary
    best_cv_score = max(rfe_selector.cv_results_['mean_test_score'])
    fe_summary = {
        'rfe_optimal_features': int(rfe_selector.n_features_),
        'rfe_cv_score': float(best_cv_score),
        'final_feature_count': len(final_features),
        'final_features': final_features,
        'shap_importance_top_10': dict(list(shap_importance.items())[:10])
    }

    import json
    with open('results/metrics/feature_engineering_summary.json', 'w') as f:
        json.dump(fe_summary, f, indent=2)

    logger.info("Feature engineering results saved successfully")

def perform_feature_engineering():
    """
    Main feature engineering function
    Orchestrates RFE and SHAP-based feature selection
    """
    logger.info("\n" + "="*60)
    logger.info("STARTING FEATURE ENGINEERING")
    logger.info("="*60)

    # Load processed data
    X_train, X_test, y_train, y_test = load_processed_data()

    # Apply RFE
    selected_features, rfe_selector = apply_rfe_selection(X_train, y_train)

    # Calculate SHAP importance
    shap_importance = calculate_shap_importance(X_train, y_train, selected_features)

    # Select final features
    final_features = select_final_features(shap_importance, top_k=12)

    # Save results
    save_feature_engineering_results(rfe_selector, shap_importance, final_features)

    # Create final datasets with selected features
    logger.info("Creating final feature-selected datasets...")
    X_train_final = X_train[final_features]
    X_test_final = X_test[final_features]

    # Save final datasets
    X_train_final.to_csv('data/processed/X_train_final.csv', index=False)
    X_test_final.to_csv('data/processed/X_test_final.csv', index=False)

    logger.info("\n✓ Feature engineering completed successfully!")
    logger.info(f"  - Original features: {len(X_train.columns)}")
    logger.info(f"  - RFE selected: {len(selected_features)}")
    logger.info(f"  - Final features: {len(final_features)}")
    logger.info("  - Results saved in models/ and results/metrics/")

    return final_features

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    perform_feature_engineering()
