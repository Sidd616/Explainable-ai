"""
Model Training Module
Implements XGBoost training with Bayesian Optimization.
"""

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import cross_val_score
import xgboost as xgb
from skopt import BayesSearchCV
from skopt.space import Real, Integer
import joblib

logger = logging.getLogger(__name__)

def load_final_data():
    """Load feature-selected data"""
    logger.info("Loading final feature-selected data...")

    X_train = pd.read_csv('data/processed/X_train_final.csv')
    X_test = pd.read_csv('data/processed/X_test_final.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]

    logger.info(f"Loaded data - Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def define_search_space():
    """
    Define Bayesian Optimization search space for XGBoost

    Returns:
    --------
    search_space : dict
        Parameter search space
    """
    logger.info("Defining Bayesian Optimization search space...")

    search_space = {
        'n_estimators': Integer(100, 500),
        'max_depth': Integer(3, 8),
        'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
        'subsample': Real(0.6, 1.0),
        'colsample_bytree': Real(0.6, 1.0),
        'gamma': Real(0, 5),
        'reg_alpha': Real(0, 10),
        'reg_lambda': Real(1, 10)
    }

    logger.info("Search space defined successfully")
    return search_space

def perform_bayesian_optimization(X_train, y_train, search_space):
    """
    Perform Bayesian Optimization for hyperparameter tuning

    Parameters:
    -----------
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    search_space : dict
        Parameter search space

    Returns:
    --------
    best_params : dict
        Best hyperparameters found
    best_score : float
        Best cross-validation score
    """
    logger.info("Starting Bayesian Optimization...")

    # Initialize XGBoost classifier
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        random_state=42,
        n_jobs=-1
    )

    # Initialize Bayesian Search
    bayes_search = BayesSearchCV(
        estimator=xgb_model,
        search_spaces=search_space,
        n_iter=30,  # Number of parameter combinations to try
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )

    # Perform optimization
    logger.info("Running Bayesian Optimization (this may take a while)...")
    bayes_search.fit(X_train, y_train)

    best_params = bayes_search.best_params_
    best_score = bayes_search.best_score_

    logger.info("Bayesian Optimization completed!")
    logger.info(f"Best CV Score: {best_score:.4f}")
    logger.info("Best Parameters:")
    for param, value in best_params.items():
        logger.info(f"  {param}: {value}")

    return best_params, best_score, bayes_search

def train_final_model(X_train, y_train, best_params):
    """
    Train final XGBoost model with optimized parameters

    Parameters:
    -----------
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    best_params : dict
        Optimized hyperparameters

    Returns:
    --------
    final_model : XGBClassifier
        Trained model
    """
    logger.info("Training final model with optimized parameters...")

    # Initialize model with best parameters
    final_model = xgb.XGBClassifier(
        **best_params,
        objective='binary:logistic',
        random_state=42,
        n_jobs=-1
    )

    # Train model
    final_model.fit(X_train, y_train)

    logger.info("Final model training completed!")

    return final_model

def save_model_and_results(final_model, best_params, best_score, bayes_search):
    """Save trained model and optimization results"""
    logger.info("Saving model and optimization results...")

    # Save final model
    joblib.dump(final_model, 'models/xgboost_final_model.pkl')

    # Save best parameters
    joblib.dump(best_params, 'models/best_hyperparameters.pkl')

    # Save Bayesian search results
    joblib.dump(bayes_search, 'models/bayesian_search_results.pkl')

    # Create training summary
    training_summary = {
        'best_cv_score': float(best_score),
        'best_parameters': best_params,
        'optimization_iterations': 30,
        'cv_folds': 5,
        'scoring_metric': 'roc_auc'
    }

    import json
    with open('results/metrics/training_summary.json', 'w') as f:
        json.dump(training_summary, f, indent=2)

    logger.info("Model and results saved successfully")

def validate_model(final_model, X_train, y_train):
    """Validate model with cross-validation"""
    logger.info("Performing final model validation...")

    # Cross-validation
    cv_scores = cross_val_score(
        final_model, X_train, y_train,
        cv=5, scoring='roc_auc'
    )

    logger.info(f"Cross-validation scores: {cv_scores}")
    logger.info(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    return cv_scores

def train_model():
    """
    Main model training function
    Orchestrates Bayesian Optimization and model training
    """
    logger.info("\n" + "="*60)
    logger.info("STARTING MODEL TRAINING")
    logger.info("="*60)

    # Load data
    X_train, X_test, y_train, y_test = load_final_data()

    # Define search space
    search_space = define_search_space()

    # Perform Bayesian Optimization
    best_params, best_score, bayes_search = perform_bayesian_optimization(
        X_train, y_train, search_space
    )

    # Train final model
    final_model = train_final_model(X_train, y_train, best_params)

    # Validate model
    cv_scores = validate_model(final_model, X_train, y_train)

    # Save results
    save_model_and_results(final_model, best_params, best_score, bayes_search)

    logger.info("\n✓ Model training completed successfully!")
    logger.info(f"  - Best CV Score: {best_score:.4f}")
    logger.info(f"  - Final CV Score: {cv_scores.mean():.4f}")
    logger.info("  - Model saved in models/")

    return final_model

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    train_model()
