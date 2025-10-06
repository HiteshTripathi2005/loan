"""
Data Preprocessing Module for Loan Prediction Project
Handles missing values, encoding, scaling, and feature engineering
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import yaml
import logging
from typing import Tuple, List

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handles data preprocessing for loan prediction"""

    def __init__(self, config_path='config.yaml'):
        """Initialize DataPreprocessor with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.preprocessing_config = self.config['preprocessing']
        self.scaler = None
        self.encoder = None
        self.imputer = None
        self.feature_names = None
        self.numerical_columns_for_scaling = None

    def identify_column_types(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """Identify numerical and categorical columns"""
        numerical_cols = []
        categorical_cols = []

        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                numerical_cols.append(col)
            else:
                categorical_cols.append(col)

        logger.info(f"Numerical columns: {numerical_cols}")
        logger.info(f"Categorical columns: {categorical_cols}")

        return numerical_cols, categorical_cols

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values based on configuration"""
        if not self.preprocessing_config['handle_missing_values']:
            return df

        df_processed = df.copy()

        strategy = self.preprocessing_config['missing_value_strategy']

        # Handle numerical columns
        numerical_cols, categorical_cols = self.identify_column_types(df_processed)

        if numerical_cols:
            num_imputer = SimpleImputer(strategy=strategy['numerical'])
            df_processed[numerical_cols] = num_imputer.fit_transform(df_processed[numerical_cols])
            self.imputer = num_imputer

        # Handle categorical columns
        if categorical_cols:
            cat_imputer = SimpleImputer(strategy=strategy['categorical'], fill_value='Unknown')
            df_processed[categorical_cols] = cat_imputer.fit_transform(df_processed[categorical_cols])

        logger.info("Missing values handled successfully")
        logger.info(f"Remaining missing values: {df_processed.isnull().sum().sum()}")

        return df_processed

    def encode_categorical_variables(self, df: pd.DataFrame, training=True) -> pd.DataFrame:
        """Encode categorical variables"""
        df_processed = df.copy()

        if self.preprocessing_config['encoding_method'] == 'label_encoding':
            if training:
                self.encoder = {}
                _, categorical_cols = self.identify_column_types(df_processed)
                categorical_cols = [col for col in categorical_cols if col != 'Loan_Status']

                for col in categorical_cols:
                    # Convert to string and handle NaN
                    values = df_processed[col].fillna('Unknown').astype(str)
                    le = LabelEncoder()
                    df_processed[col] = le.fit_transform(values)
                    self.encoder[col] = le
            else:
                _, categorical_cols = self.identify_column_types(df_processed)
                categorical_cols = [col for col in categorical_cols if col != 'Loan_Status']

                for col in categorical_cols:
                    if col in self.encoder:
                        # Handle unseen categories by assigning them a new label
                        values = df_processed[col].fillna('Unknown').astype(str)
                        encoder = self.encoder[col]

                        # Create a mapping for known categories
                        known_categories = set(encoder.classes_)
                        new_values = []

                        for val in values:
                            if val in known_categories:
                                new_values.append(encoder.transform([val])[0])
                            else:
                                # Assign the last class index + 1 for unseen categories
                                new_values.append(len(encoder.classes_))

                        df_processed[col] = new_values

        elif self.preprocessing_config['encoding_method'] == 'one_hot_encoding':
            categorical_cols, _ = self.identify_column_types(df_processed)
            categorical_cols = [col for col in categorical_cols if col != 'Loan_Status']

            if training:
                df_processed = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)
                self.feature_names = df_processed.columns.tolist()
            else:
                df_processed = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)
                # Ensure same columns as training data
                for col in self.feature_names:
                    if col not in df_processed.columns:
                        df_processed[col] = 0
                df_processed = df_processed[self.feature_names]

        logger.info("Categorical variables encoded successfully")
        return df_processed

    def scale_features(self, df: pd.DataFrame, training=True) -> pd.DataFrame:
        """Scale numerical features"""
        df_processed = df.copy()

        if self.preprocessing_config['scaling_method'] == 'none':
            return df_processed

        numerical_cols, _ = self.identify_column_types(df_processed)
        numerical_cols = [col for col in numerical_cols if col != 'Loan_Status']

        if not numerical_cols:
            return df_processed

        if self.preprocessing_config['scaling_method'] == 'standard':
            scaler_class = StandardScaler
        elif self.preprocessing_config['scaling_method'] == 'minmax':
            scaler_class = MinMaxScaler
        elif self.preprocessing_config['scaling_method'] == 'robust':
            scaler_class = RobustScaler

        if training:
            self.scaler = scaler_class()
            self.numerical_columns_for_scaling = numerical_cols.copy()
            df_processed[numerical_cols] = self.scaler.fit_transform(df_processed[numerical_cols])
        else:
            if self.scaler and self.numerical_columns_for_scaling:
                # Use the same columns that were used during training
                available_cols = [col for col in self.numerical_columns_for_scaling if col in df_processed.columns]
                if len(available_cols) != len(self.numerical_columns_for_scaling):
                    logger.warning(f"Missing columns for scaling: {set(self.numerical_columns_for_scaling) - set(available_cols)}")
                df_processed[available_cols] = self.scaler.transform(df_processed[available_cols])

        logger.info("Features scaled successfully")
        return df_processed

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform feature engineering"""
        if not self.preprocessing_config['feature_engineering']:
            return df

        df_processed = df.copy()

        # Create new features
        # Total income
        if 'ApplicantIncome' in df_processed.columns and 'CoapplicantIncome' in df_processed.columns:
            df_processed['TotalIncome'] = df_processed['ApplicantIncome'] + df_processed['CoapplicantIncome']

        # Income to loan ratio
        if 'TotalIncome' in df_processed.columns and 'LoanAmount' in df_processed.columns:
            df_processed['IncomeToLoanRatio'] = df_processed['TotalIncome'] / (df_processed['LoanAmount'] * 1000)

        # Loan term in years
        if 'Loan_Amount_Term' in df_processed.columns:
            df_processed['LoanTermYears'] = df_processed['Loan_Amount_Term'] / 12

        # Monthly payment (simplified)
        if 'LoanAmount' in df_processed.columns and 'Loan_Amount_Term' in df_processed.columns:
            df_processed['MonthlyPayment'] = (df_processed['LoanAmount'] * 1000) / df_processed['Loan_Amount_Term']

        # Debt to income ratio
        if 'MonthlyPayment' in df_processed.columns and 'TotalIncome' in df_processed.columns:
            df_processed['DebtToIncomeRatio'] = df_processed['MonthlyPayment'] / (df_processed['TotalIncome'] / 12)

        logger.info("Feature engineering completed")
        return df_processed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform data (training phase)"""
        logger.info("Starting data preprocessing pipeline...")

        # Handle missing values
        df_processed = self.handle_missing_values(df)

        # Feature engineering
        df_processed = self.feature_engineering(df_processed)

        # Encode categorical variables
        df_processed = self.encode_categorical_variables(df_processed, training=True)

        # Scale features
        df_processed = self.scale_features(df_processed, training=True)

        self.feature_names = df_processed.columns.tolist()

        logger.info(f"Preprocessing completed. Final shape: {df_processed.shape}")
        return df_processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data (inference phase)"""
        # Handle missing values
        df_processed = self.handle_missing_values(df)

        # Feature engineering
        df_processed = self.feature_engineering(df_processed)

        # Encode categorical variables
        df_processed = self.encode_categorical_variables(df_processed, training=False)

        # Scale features
        df_processed = self.scale_features(df_processed, training=False)

        return df_processed

    def save_preprocessor(self, path: str = 'models/preprocessor.joblib'):
        """Save preprocessor object"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Preprocessor saved to {path}")

    @classmethod
    def load_preprocessor(cls, path: str = 'models/preprocessor.joblib'):
        """Load preprocessor object"""
        return joblib.load(path)

def main():
    """Main function for testing data preprocessing"""
    from data_loader import DataLoader

    # Load data
    loader = DataLoader()
    df = loader.load_data(use_sample=True)

    # Initialize preprocessor
    preprocessor = DataPreprocessor()

    # Fit and transform
    df_processed = preprocessor.fit_transform(df.drop(['Loan_ID', 'Loan_Status'], axis=1))

    print("Preprocessed data info:")
    print(df_processed.head())
    print(f"\nShape: {df_processed.shape}")
    print(f"Data types: {df_processed.dtypes.value_counts()}")

if __name__ == "__main__":
    main()
