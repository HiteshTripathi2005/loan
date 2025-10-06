"""
Utility Functions for Loan Prediction Project
Helper functions for data analysis, visualization, and general utilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, Any, List
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_logging(log_level=logging.INFO, log_file=None):
    """Setup logging configuration"""
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )

def load_config(config_path='config.yaml') -> Dict[str, Any]:
    """Load configuration from YAML file"""
    import yaml
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        return {}

def save_dataframe_info(df: pd.DataFrame, output_path: str = 'docs/dataset_info.txt'):
    """Save comprehensive dataset information to file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        f.write("=== LOAN PREDICTION DATASET INFORMATION ===\n\n")

        f.write(f"Dataset Shape: {df.shape}\n\n")

        f.write("Data Types:\n")
        f.write(str(df.dtypes))
        f.write("\n\n")

        f.write("Missing Values:\n")
        missing_info = df.isnull().sum()
        f.write(str(missing_info[missing_info > 0]))
        f.write("\n\n")

        f.write("Descriptive Statistics:\n")
        f.write(str(df.describe()))
        f.write("\n\n")

        # Categorical columns summary
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            f.write("Categorical Columns Summary:\n")
            for col in categorical_cols:
                f.write(f"\n{col}:\n")
                f.write(str(df[col].value_counts()))
                f.write("\n")

    logger.info(f"Dataset information saved to {output_path}")

def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """Plot correlation matrix for numerical features"""
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns

    if len(numerical_cols) < 2:
        logger.warning("Not enough numerical columns for correlation matrix")
        return

    # Calculate correlation matrix
    corr_matrix = df[numerical_cols].corr()

    # Plot correlation matrix
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm',
                center=0, square=True, linewidths=0.5)
    plt.title('Correlation Matrix of Numerical Features')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Correlation matrix saved to {save_path}")

    plt.show()

def plot_feature_distributions(df: pd.DataFrame, target_col: str = 'Loan_Status',
                             save_dir: str = 'docs/plots'):
    """Plot distributions of features by target variable"""
    os.makedirs(save_dir, exist_ok=True)

    # Separate numerical and categorical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object']).columns

    # Remove target column from features
    numerical_cols = [col for col in numerical_cols if col != target_col]
    categorical_cols = [col for col in categorical_cols if col != target_col]

    # Plot numerical features
    for col in numerical_cols:
        plt.figure(figsize=(10, 6))

        if target_col in df.columns:
            # Plot distribution by target
            sns.histplot(data=df, x=col, hue=target_col, multiple="stack",
                        palette="husl", alpha=0.7)
        else:
            sns.histplot(data=df, x=col, alpha=0.7)

        plt.title(f'Distribution of {col}')
        plt.tight_layout()

        save_path = os.path.join(save_dir, f'{col}_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    # Plot categorical features
    for col in categorical_cols:
        plt.figure(figsize=(10, 6))

        if target_col in df.columns:
            # Create cross-tabulation
            cross_tab = pd.crosstab(df[col], df[target_col], normalize='index')

            # Plot as stacked bar chart
            cross_tab.plot(kind='bar', stacked=True, colormap='Set2')
            plt.title(f'{col} vs {target_col}')
            plt.xlabel(col)
            plt.ylabel('Proportion')
            plt.legend(title=target_col)
        else:
            df[col].value_counts().plot(kind='bar')
            plt.title(f'Distribution of {col}')
            plt.xlabel(col)
            plt.ylabel('Count')

        plt.xticks(rotation=45)
        plt.tight_layout()

        save_path = os.path.join(save_dir, f'{col}_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    logger.info(f"Feature distributions saved to {save_dir}")

def calculate_loan_approval_stats(df: pd.DataFrame, target_col: str = 'Loan_Status') -> Dict[str, Any]:
    """Calculate loan approval statistics"""
    stats = {}

    if target_col not in df.columns:
        return stats

    # Overall approval rate
    approval_rate = df[target_col].value_counts(normalize=True)
    stats['overall_approval_rate'] = approval_rate.get('Y', 0)

    # Approval rate by categorical features
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != target_col]

    approval_by_category = {}
    for col in categorical_cols:
        approval_rate_by_cat = df.groupby(col)[target_col].apply(
            lambda x: (x == 'Y').mean()
        ).sort_values(ascending=False)
        approval_by_category[col] = approval_rate_by_cat.to_dict()

    stats['approval_by_category'] = approval_by_category

    # Average loan amount by approval status
    if 'LoanAmount' in df.columns:
        avg_loan_by_status = df.groupby(target_col)['LoanAmount'].mean()
        stats['avg_loan_amount'] = avg_loan_by_status.to_dict()

    # Average income by approval status
    if 'ApplicantIncome' in df.columns:
        avg_income_by_status = df.groupby(target_col)['ApplicantIncome'].mean()
        stats['avg_applicant_income'] = avg_income_by_status.to_dict()

    return stats

def print_model_summary(evaluation_results: Dict[str, Dict]):
    """Print a summary of model evaluation results"""
    print("\n" + "="*60)
    print("MODEL EVALUATION SUMMARY")
    print("="*60)

    for model_name, results in evaluation_results.items():
        metrics = results['metrics']
        print(f"\n{model_name.upper()}:")
        print("-" * len(model_name))

        for metric_name, value in metrics.items():
            if not np.isnan(value):
                print("15")

    print("\n" + "="*60)

def create_model_report(evaluation_results: Dict[str, Dict],
                       comparison_df: pd.DataFrame,
                       output_path: str = 'docs/model_report.md'):
    """Create a comprehensive model report"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        f.write("# Loan Prediction Model Report\n\n")

        f.write("## Overview\n\n")
        f.write("This report summarizes the performance of various machine learning models ")
        f.write("for loan approval prediction.\n\n")

        f.write("## Model Comparison\n\n")
        f.write(comparison_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## Detailed Results\n\n")

        for model_name, results in evaluation_results.items():
            f.write(f"### {model_name}\n\n")
            metrics = results['metrics']

            f.write("#### Metrics\n\n")
            for metric_name, value in metrics.items():
                if not np.isnan(value):
                    f.write(f"- **{metric_name}**: {value:.4f}\n")
            f.write("\n")

            if 'classification_report' in results:
                f.write("#### Classification Report\n\n")
                f.write("```\n")
                f.write(str(results['classification_report']))
                f.write("\n```\n\n")

    logger.info(f"Model report saved to {output_path}")

def validate_input_data(data: Dict[str, Any], required_fields: List[str]) -> List[str]:
    """Validate input data for prediction"""
    errors = []

    for field in required_fields:
        if field not in data:
            errors.append(f"Missing required field: {field}")
        elif data[field] is None or str(data[field]).strip() == "":
            errors.append(f"Empty value for field: {field}")

    return errors
