"""
Model Evaluation Module
Evaluates model performance using various metrics including Precision-Recall curves.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, roc_curve, auc,
    average_precision_score, roc_auc_score
)
import joblib
import json

logger = logging.getLogger(__name__)

def load_model_and_data():
    """Load trained model and test data"""
    logger.info("Loading trained model and test data...")

    # Load model
    model = joblib.load('models/xgboost_final_model.pkl')

    # Load test data
    X_test = pd.read_csv('data/processed/X_test_final.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]

    logger.info(f"Model and data loaded - Test set: {X_test.shape}")
    return model, X_test, y_test

def generate_predictions(model, X_test):
    """Generate predictions and probabilities"""
    logger.info("Generating predictions...")

    # Get predictions and probabilities
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    logger.info("Predictions generated successfully")
    return y_pred, y_pred_proba

def calculate_metrics(y_test, y_pred, y_pred_proba):
    """Calculate comprehensive evaluation metrics"""
    logger.info("Calculating evaluation metrics...")

    # Basic metrics
    metrics = {
        'accuracy': float(np.mean(y_test == y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
        'pr_auc': float(average_precision_score(y_test, y_pred_proba))
    }

    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)

    # Add detailed metrics
    metrics.update({
        'precision_class_0': class_report['0']['precision'],
        'recall_class_0': class_report['0']['recall'],
        'f1_class_0': class_report['0']['f1-score'],
        'precision_class_1': class_report['1']['precision'],
        'recall_class_1': class_report['1']['recall'],
        'f1_class_1': class_report['1']['f1-score'],
        'macro_precision': class_report['macro avg']['precision'],
        'macro_recall': class_report['macro avg']['recall'],
        'macro_f1': class_report['macro avg']['f1-score'],
        'weighted_precision': class_report['weighted avg']['precision'],
        'weighted_recall': class_report['weighted avg']['recall'],
        'weighted_f1': class_report['weighted avg']['f1-score']
    })

    logger.info("Metrics calculated successfully")
    logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"PR-AUC: {metrics['pr_auc']:.4f}")
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")

    return metrics, class_report

def create_precision_recall_curve(y_test, y_pred_proba):
    """Create and save Precision-Recall curve"""
    logger.info("Creating Precision-Recall curve...")

    # Calculate precision, recall, and thresholds
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)

    # Create plot
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, 'b-', linewidth=2,
             label=f'PR Curve (AUC = {pr_auc:.3f})')

    # Add baseline
    baseline = np.mean(y_test)
    plt.axhline(y=baseline, color='r', linestyle='--',
                label=f'Baseline (No Skill) = {baseline:.3f}')

    # Formatting
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall (True Positive Rate)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve\nCustomer Churn Prediction', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)

    # Save plot
    plt.tight_layout()
    plt.savefig('results/figures/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("Precision-Recall curve saved")
    return precision, recall, thresholds

def create_roc_curve(y_test, y_pred_proba):
    """Create and save ROC curve"""
    logger.info("Creating ROC curve...")

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    # Create plot
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, 'b-', linewidth=2,
             label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2,
             label='Random Classifier (AUC = 0.5)')

    # Formatting
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve\nCustomer Churn Prediction', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # Save plot
    plt.tight_layout()
    plt.savefig('results/figures/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("ROC curve saved")
    return fpr, tpr, thresholds

def create_confusion_matrix_plot(y_test, y_pred):
    """Create and save confusion matrix plot"""
    logger.info("Creating confusion matrix...")

    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Create plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.title('Confusion Matrix\nCustomer Churn Prediction', fontsize=14, fontweight='bold')

    # Save plot
    plt.tight_layout()
    plt.savefig('results/figures/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("Confusion matrix saved")
    return cm

def create_feature_importance_plot(model):
    """Create feature importance plot"""
    logger.info("Creating feature importance plot...")

    # Get feature importance
    feature_names = model.get_booster().feature_names
    importance_scores = model.feature_importances_

    # Create DataFrame for plotting
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=True)

    # Create plot
    plt.figure(figsize=(10, 8))
    plt.barh(importance_df['feature'], importance_df['importance'])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title('XGBoost Feature Importance\nCustomer Churn Prediction',
              fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)

    # Save plot
    plt.tight_layout()
    plt.savefig('results/figures/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("Feature importance plot saved")
    return importance_df

def save_evaluation_results(metrics, class_report, cm):
    """Save all evaluation results"""
    logger.info("Saving evaluation results...")

    # Save metrics
    with open('results/metrics/model_performance.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save classification report
    with open('results/metrics/classification_report.json', 'w') as f:
        json.dump(class_report, f, indent=2)

    # Save confusion matrix
    cm_dict = {
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1])
    }

    with open('results/metrics/confusion_matrix.json', 'w') as f:
        json.dump(cm_dict, f, indent=2)

    logger.info("Evaluation results saved")

def evaluate_model():
    """
    Main evaluation function
    Orchestrates comprehensive model evaluation
    """
    logger.info("\n" + "="*60)
    logger.info("STARTING MODEL EVALUATION")
    logger.info("="*60)

    # Load model and data
    model, X_test, y_test = load_model_and_data()

    # Generate predictions
    y_pred, y_pred_proba = generate_predictions(model, X_test)

    # Calculate metrics
    metrics, class_report = calculate_metrics(y_test, y_pred, y_pred_proba)

    # Create visualizations
    precision, recall, _ = create_precision_recall_curve(y_test, y_pred_proba)
    fpr, tpr, _ = create_roc_curve(y_test, y_pred_proba)
    cm = create_confusion_matrix_plot(y_test, y_pred)
    importance_df = create_feature_importance_plot(model)

    # Save results
    save_evaluation_results(metrics, class_report, cm)

    logger.info("\n✓ Model evaluation completed successfully!")
    logger.info(f"  - ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"  - PR-AUC: {metrics['pr_auc']:.4f}")
    logger.info(f"  - Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  - F1-Score (Churn): {metrics['f1_class_1']:.4f}")
    logger.info("  - Visualizations saved in results/figures/")

    return metrics

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    evaluate_model()
