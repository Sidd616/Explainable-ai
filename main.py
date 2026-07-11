"""
Customer Retention Prediction System - Main Pipeline
This script orchestrates the complete end-to-end machine learning pipeline.

Author: Student Team
Date: October 2025
"""

import os
import sys
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories for the project"""
    directories = [
        'data/raw',
        'data/processed',
        'models',
        'results/figures',
        'results/metrics',
        'notebooks',
        'src'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Directory created/verified: {directory}")

def run_pipeline():
    """Run the complete ML pipeline"""
    
    logger.info("="*80)
    logger.info("CUSTOMER RETENTION PREDICTION SYSTEM - STARTING PIPELINE")
    logger.info("="*80)
    
    start_time = datetime.now()
    
    try:
        # Step 1: Create directories
        logger.info("\n[STEP 1/5] Creating directory structure...")
        create_directories()
        
        # Step 2: Data Preprocessing
        logger.info("\n[STEP 2/5] Running data preprocessing...")
        from src.data_preprocessing import preprocess_data
        preprocess_data()
        logger.info("✓ Data preprocessing completed!")
        
        # Step 3: Feature Engineering
        logger.info("\n[STEP 3/5] Running feature engineering (RFE + SHAP)...")
        from src.feature_engineering import perform_feature_engineering
        perform_feature_engineering()
        logger.info("✓ Feature engineering completed!")
        
        # Step 4: Model Training
        logger.info("\n[STEP 4/5] Training XGBoost with Bayesian Optimization...")
        from src.model_training import train_model
        train_model()
        logger.info("✓ Model training completed!")
        
        # Step 5: Model Evaluation
        logger.info("\n[STEP 5/5] Evaluating model performance...")
        from src.model_evaluation import evaluate_model
        evaluate_model()
        logger.info("✓ Model evaluation completed!")
        
        # Step 6: Model Explainability
        logger.info("\n[BONUS STEP] Generating model explanations (SHAP + LIME)...")
        from src.model_explainability import explain_model
        explain_model()
        logger.info("✓ Model explainability completed!")
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        logger.info("\n" + "="*80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"Total execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        logger.info("="*80)
        
        logger.info("\n📊 Results Summary:")
        logger.info("- Trained model saved in: models/")
        logger.info("- Visualizations saved in: results/figures/")
        logger.info("- Metrics saved in: results/metrics/")
        logger.info("\nCheck the results folder for detailed outputs!")
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed with error: {str(e)}")
        logger.error("Please check the logs for details.")
        raise

if __name__ == "__main__":
    run_pipeline()