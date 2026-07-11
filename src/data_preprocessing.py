"""
Data Preprocessing Module
Handles data loading, cleaning, and preparation for modeling.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

logger = logging.getLogger(__name__)

def load_data(filepath='data/raw/telco_churn.csv'):
    """
    Load the Telco Customer Churn dataset

    Parameters:
    -----------
    filepath : str
        Path to the dataset

    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    logger.info(f"Loading data from {filepath}")

    try:
        df = pd.read_csv(filepath)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        logger.info("Please download the dataset from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        raise

def handle_missing_values(df):
    """Handle missing values in the dataset"""
    logger.info("Handling missing values...")

    # TotalCharges ships as a string column with blank (" ") entries rather than
    # NaN, so it must be coerced to numeric before the missing-value check below
    # can see it - otherwise it silently stays an object column and gets
    # label-encoded as a category later, corrupting a numeric feature.
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    missing_summary = df.isnull().sum()
    if missing_summary.sum() > 0:
        logger.info(f"Missing values found:\n{missing_summary[missing_summary > 0]}")

        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    logger.info("Missing values handled")
    return df

def encode_categorical_features(df):
    """
    Encode categorical features

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe

    Returns:
    --------
    pd.DataFrame, dict
        Encoded dataframe and label encoders dictionary
    """
    logger.info("Encoding categorical features...")

    label_encoders = {}

    # Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    # Remove target column if present
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')

    # Remove ID columns
    id_cols = ['customerID']
    categorical_cols = [col for col in categorical_cols if col not in id_cols]

    # Label encode each categorical column
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    logger.info(f"Encoded {len(categorical_cols)} categorical features")

    return df, label_encoders

def prepare_features_target(df, target_col='Churn'):
    """
    Separate features and target variable

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str
        Name of target column

    Returns:
    --------
    X, y : DataFrames
        Features and target
    """
    logger.info("Preparing features and target...")

    # Encode target variable
    if df[target_col].dtype == 'object':
        df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})

    # Drop ID columns and target
    cols_to_drop = ['customerID', target_col]
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]

    X = df.drop(columns=cols_to_drop)
    y = df[target_col]

    logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
    logger.info(f"Class distribution:\n{y.value_counts()}")

    return X, y

def scale_features(X_train, X_test):
    """
    Scale numerical features

    Parameters:
    -----------
    X_train, X_test : DataFrames
        Training and test features

    Returns:
    --------
    X_train_scaled, X_test_scaled, scaler
    """
    logger.info("Scaling features...")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    logger.info("Feature scaling completed")

    return X_train_scaled, X_test_scaled, scaler

def preprocess_data():
    """
    Main preprocessing function
    Orchestrates all preprocessing steps
    """
    logger.info("\n" + "="*60)
    logger.info("STARTING DATA PREPROCESSING")
    logger.info("="*60)

    # Load data
    df = load_data()

    # Handle missing values
    df = handle_missing_values(df)

    # Encode categorical features
    df, label_encoders = encode_categorical_features(df)

    # Prepare features and target
    X, y = prepare_features_target(df)

    # Split data
    logger.info("Splitting data into train and test sets (80-20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Save processed data
    logger.info("Saving processed data...")
    X_train_scaled.to_csv('data/processed/X_train.csv', index=False)
    X_test_scaled.to_csv('data/processed/X_test.csv', index=False)
    y_train.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)

    # Save scalers and encoders
    import joblib
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')

    logger.info("\n✓ Data preprocessing completed successfully!")
    logger.info(f"  - Training set: {X_train_scaled.shape}")
    logger.info(f"  - Test set: {X_test_scaled.shape}")
    logger.info("  - Files saved in data/processed/")

    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    preprocess_data()
