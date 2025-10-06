"""
Data Loader Module for Loan Prediction Project
Handles data acquisition, loading, and initial processing
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import yaml
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Handles data loading and initial processing for loan prediction"""

    def __init__(self, config_path='config.yaml'):
        """Initialize DataLoader with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.raw_data_path = self.config['data']['raw_data_path']
        self.processed_data_path = self.config['data']['processed_data_path']
        self.test_size = self.config['data']['test_size']
        self.random_state = self.config['data']['random_state']

    def create_sample_dataset(self, n_samples=1000):
        """Create a sample loan prediction dataset"""
        np.random.seed(self.random_state)

        # Generate synthetic data
        data = {
            'Loan_ID': [f'LP{i+1:04d}' for i in range(n_samples)],
            'Gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.8, 0.2]),
            'Married': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
            'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
            'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples, p=[0.7, 0.3]),
            'Self_Employed': np.random.choice(['No', 'Yes'], n_samples, p=[0.8, 0.2]),
            'ApplicantIncome': np.random.normal(5400, 2000, n_samples).clip(1000, 20000).astype(int),
            'CoapplicantIncome': np.random.normal(1600, 1500, n_samples).clip(0, 10000).astype(int),
            'LoanAmount': np.random.normal(146, 40, n_samples).clip(50, 400).astype(int),
            'Loan_Amount_Term': np.random.choice([360, 180, 240, 300, 120], n_samples, p=[0.7, 0.1, 0.1, 0.05, 0.05]),
            'Credit_History': np.random.choice([1.0, 0.0], n_samples, p=[0.85, 0.15]),
            'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples, p=[0.4, 0.4, 0.2]),
        }

        # Create target variable with realistic correlations
        df = pd.DataFrame(data)

        # Calculate loan approval probability based on features
        prob_approved = (
            0.3 +  # base probability
            0.1 * (df['Credit_History'] == 1.0) +
            0.05 * (df['Education'] == 'Graduate') +
            0.05 * (df['Married'] == 'Yes') +
            0.02 * (df['Property_Area'] == 'Semiurban') +
            -0.03 * (df['ApplicantIncome'] < 3000) +
            -0.02 * (df['LoanAmount'] > 200) +
            0.01 * np.log(df['ApplicantIncome'] / 1000) +
            np.random.normal(0, 0.1, n_samples)  # noise
        ).clip(0, 1)

        df['Loan_Status'] = np.where(prob_approved > 0.5, 'Y', 'N')

        # Add some missing values randomly
        for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
            missing_mask = np.random.random(n_samples) < 0.05  # 5% missing
            df.loc[missing_mask, col] = np.nan

        return df

    def load_data(self, use_sample=True):
        """Load data from file or create sample dataset"""
        if use_sample or not os.path.exists(self.raw_data_path):
            logger.info("Creating sample dataset...")
            df = self.create_sample_dataset()
            os.makedirs(os.path.dirname(self.raw_data_path), exist_ok=True)
            df.to_csv(self.raw_data_path, index=False)
        else:
            logger.info(f"Loading data from {self.raw_data_path}")
            df = pd.read_csv(self.raw_data_path)

        logger.info(f"Dataset loaded with shape: {df.shape}")
        return df

    def split_data(self, df):
        """Split data into train and test sets"""
        # Separate features and target
        X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
        y = df['Loan_Status'].map({'Y': 1, 'N': 0})

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        logger.info(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def save_processed_data(self, X_train, X_test, y_train, y_test):
        """Save processed train/test splits"""
        os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)

        # Combine features and target for saving
        train_data = X_train.copy()
        train_data['Loan_Status'] = y_train

        test_data = X_test.copy()
        test_data['Loan_Status'] = y_test

        train_data.to_csv(self.processed_data_path.replace('.csv', '_train.csv'), index=False)
        test_data.to_csv(self.processed_data_path.replace('.csv', '_test.csv'), index=False)

        logger.info(f"Processed data saved to {os.path.dirname(self.processed_data_path)}")

def main():
    """Main function for testing data loader"""
    loader = DataLoader()
    df = loader.load_data(use_sample=True)
    print("Sample data info:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())

if __name__ == "__main__":
    main()
