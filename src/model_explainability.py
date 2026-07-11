"""
Model Explainability Module
Generates SHAP and LIME explanations for model predictions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import shap
import lime
import lime.lime_tabular
import joblib

logger = logging.getLogger(__name__)

def load_model_and_data():
    """Load trained model and data for explanations"""
    logger.info("Loading model and data for explainability...")

    # Load model
    model = joblib.load('models/xgboost_final_model.pkl')

    # Load data
    X_train = pd.read_csv('data/processed/X_train_final.csv')
    X_test = pd.read_csv('data/processed/X_test_final.csv')

    logger.info(f"Loaded data - Train: {X_train.shape}, Test: {X_test.shape}")
    return model, X_train, X_test

def generate_shap_explanations(model, X_train, X_test):
    """Generate SHAP explanations"""
    logger.info("Generating SHAP explanations...")

    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values for test set (sample for efficiency)
    sample_size = min(100, len(X_test))
    X_test_sample = X_test.sample(n=sample_size, random_state=42)

    logger.info(f"Calculating SHAP values for {sample_size} samples...")
    shap_values = explainer.shap_values(X_test_sample)

    logger.info("SHAP explanations generated successfully")
    return explainer, shap_values, X_test_sample

def create_shap_summary_plot(shap_values, X_test_sample):
    """Create SHAP summary plot"""
    logger.info("Creating SHAP summary plot...")

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test_sample, show=False)
    plt.title('SHAP Summary Plot\nFeature Importance and Impact Direction',
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('results/figures/shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("SHAP summary plot saved")

def create_shap_waterfall_plot(explainer, X_test_sample, instance_idx=0):
    """Create SHAP waterfall plot for individual prediction"""
    logger.info(f"Creating SHAP waterfall plot for instance {instance_idx}...")

    # Use the modern Explanation-object API (explainer(...) + shap.plots.waterfall)
    # instead of the old positional shap.waterfall_plot(expected_value, shap_values,
    # features) signature, which is brittle across shap versions - e.g. it breaks
    # when TreeExplainer.expected_value comes back as a length-1 array rather than
    # a bare float for binary XGBoost models.
    instance = X_test_sample.iloc[instance_idx:instance_idx + 1]
    explanation = explainer(instance)

    plt.figure(figsize=(12, 8))
    shap.plots.waterfall(explanation[0], show=False)

    plt.title(f'SHAP Waterfall Plot\nIndividual Prediction Explanation (Instance {instance_idx})',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/figures/shap_waterfall.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("SHAP waterfall plot saved")

def create_shap_feature_importance_plot(shap_values, X_test_sample):
    """Create SHAP feature importance bar plot"""
    logger.info("Creating SHAP feature importance plot...")

    # Calculate mean absolute SHAP values
    feature_importance = np.mean(np.abs(shap_values), axis=0)
    feature_names = X_test_sample.columns

    # Create DataFrame for plotting
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=True)

    # Create plot
    plt.figure(figsize=(10, 8))
    plt.barh(importance_df['feature'], importance_df['importance'], color='steelblue')
    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title('SHAP Feature Importance\nMean Absolute SHAP Values',
              fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/figures/shap_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("SHAP feature importance plot saved")

def generate_lime_explanations(model, X_train, X_test):
    """Generate LIME explanations"""
    logger.info("Generating LIME explanations...")

    # Create LIME explainer
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns,
        class_names=['No Churn', 'Churn'],
        mode='classification',
        discretize_continuous=True
    )

    # Select instance for explanation
    instance_idx = 0
    instance = X_test.iloc[instance_idx].values

    logger.info(f"Explaining instance {instance_idx} with LIME...")

    # Generate explanation
    explanation = explainer.explain_instance(
        instance,
        model.predict_proba,
        num_features=len(X_train.columns)
    )

    logger.info("LIME explanation generated successfully")
    return explainer, explanation

def create_lime_explanation_plot(explanation):
    """Create LIME explanation plot"""
    logger.info("Creating LIME explanation plot...")

    # Get explanation data
    exp_data = explanation.as_list()
    features = [item[0] for item in exp_data]
    values = [item[1] for item in exp_data]

    # Create plot
    plt.figure(figsize=(12, 8))
    colors = ['red' if v < 0 else 'green' for v in values]
    bars = plt.barh(features, values, color=colors, alpha=0.7)

    plt.xlabel('Feature Contribution', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title('LIME Explanation\nLocal Feature Contributions to Prediction',
              fontsize=14, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    plt.grid(axis='x', alpha=0.3)

    # Add legend
    import matplotlib.patches as mpatches
    red_patch = mpatches.Patch(color='red', alpha=0.7, label='Decreases Churn Probability')
    green_patch = mpatches.Patch(color='green', alpha=0.7, label='Increases Churn Probability')
    plt.legend(handles=[green_patch, red_patch], loc='lower right')

    plt.tight_layout()
    plt.savefig('results/figures/lime_explanation.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info("LIME explanation plot saved")

def save_explanations_summary(shap_values, X_test_sample, explanation):
    """Save explanations summary"""
    logger.info("Saving explanations summary...")

    # SHAP summary
    shap_importance = {}
    for i, feature in enumerate(X_test_sample.columns):
        shap_importance[feature] = float(np.mean(np.abs(shap_values[:, i])))

    # LIME summary
    lime_explanation = {item[0]: item[1] for item in explanation.as_list()}

    # Combined summary
    explanations_summary = {
        'shap_global_importance': dict(sorted(shap_importance.items(),
                                            key=lambda x: x[1], reverse=True)),
        'lime_local_explanation': lime_explanation,
        'instance_explained': 0,
        'prediction_probability': float(explanation.predict_proba[1])
    }

    import json
    with open('results/metrics/explanations_summary.json', 'w') as f:
        json.dump(explanations_summary, f, indent=2)

    logger.info("Explanations summary saved")

def explain_model():
    """
    Main explainability function
    Orchestrates SHAP and LIME explanations
    """
    logger.info("\n" + "="*60)
    logger.info("STARTING MODEL EXPLAINABILITY")
    logger.info("="*60)

    # Load model and data
    model, X_train, X_test = load_model_and_data()

    # Generate SHAP explanations
    explainer_shap, shap_values, X_test_sample = generate_shap_explanations(
        model, X_train, X_test
    )

    # Create SHAP visualizations
    create_shap_summary_plot(shap_values, X_test_sample)
    create_shap_waterfall_plot(explainer_shap, X_test_sample, instance_idx=0)
    create_shap_feature_importance_plot(shap_values, X_test_sample)

    # Generate LIME explanations
    explainer_lime, explanation = generate_lime_explanations(model, X_train, X_test)

    # Create LIME visualization
    create_lime_explanation_plot(explanation)

    # Save summaries
    save_explanations_summary(shap_values, X_test_sample, explanation)

    logger.info("\n✓ Model explainability completed successfully!")
    logger.info("  - SHAP global explanations generated")
    logger.info("  - SHAP local explanations generated")
    logger.info("  - LIME local explanations generated")
    logger.info("  - Visualizations saved in results/figures/")

    return shap_values, explanation

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    explain_model()
