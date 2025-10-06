"""
Model Evaluation Module for Loan Prediction Project
Provides comprehensive evaluation metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, precision_recall_curve
)
import yaml
import logging
import os
from typing import Dict, Any, Tuple
import joblib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Handles model evaluation and visualization"""

    def __init__(self, config_path='config.yaml'):
        """Initialize ModelEvaluator with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.eval_config = self.config['evaluation']
        self.plots_dir = 'docs/plots'
        os.makedirs(self.plots_dir, exist_ok=True)

        # Set style for plots
        plt.style.use('default')
        sns.set_palette("husl")

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_pred_proba: np.ndarray = None) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics"""
        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred)
        metrics['recall'] = recall_score(y_true, y_pred)
        metrics['f1'] = f1_score(y_true, y_pred)

        # ROC-AUC if probabilities are available
        if y_pred_proba is not None:
            if len(np.unique(y_true)) > 1:  # Check if both classes present
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            else:
                metrics['roc_auc'] = np.nan

        return metrics

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            model_name: str, save_path: str = None):
        """Plot confusion matrix"""
        if not self.eval_config['plot_confusion_matrix']:
            return

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Rejected', 'Approved'],
                   yticklabels=['Rejected', 'Approved'])

        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")

        plt.show()

    def plot_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                      model_name: str, save_path: str = None):
        """Plot ROC curve"""
        if not self.eval_config['plot_roc_curve'] or y_pred_proba is None:
            return

        if len(np.unique(y_true)) <= 1:
            logger.warning("ROC curve requires both classes in true labels")
            return

        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random classifier')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")

        plt.show()

    def plot_feature_importance(self, feature_importance: pd.DataFrame,
                               model_name: str, save_path: str = None, top_n: int = 15):
        """Plot feature importance"""
        if not self.eval_config['plot_feature_importance'] or feature_importance is None:
            return

        plt.figure(figsize=(10, 8))

        # Take top N features
        top_features = feature_importance.head(top_n)

        sns.barplot(x='importance', y='feature', data=top_features,
                   palette='viridis')

        plt.title(f'Feature Importance - {model_name}')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")

        plt.show()

    def evaluate_model(self, model: Any, model_name: str, X_test: pd.DataFrame,
                      y_test: np.ndarray, feature_names: list = None) -> Dict[str, Any]:
        """Comprehensive model evaluation"""
        logger.info(f"Evaluating {model_name}...")

        # Get predictions
        y_pred = model.predict(X_test)

        # Get prediction probabilities if available
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = None

        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)

        # Create evaluation directory for this model
        model_eval_dir = os.path.join(self.plots_dir, model_name)
        os.makedirs(model_eval_dir, exist_ok=True)

        # Generate plots
        self.plot_confusion_matrix(
            y_test, y_pred, model_name,
            save_path=os.path.join(model_eval_dir, 'confusion_matrix.png')
        )

        if y_pred_proba is not None:
            self.plot_roc_curve(
                y_test, y_pred_proba, model_name,
                save_path=os.path.join(model_eval_dir, 'roc_curve.png')
            )

        # Get feature importance if available
        feature_importance = None
        if feature_names and hasattr(model, 'feature_importances_'):
            try:
                from .model_training import ModelTrainer
            except ImportError:
                from model_training import ModelTrainer
            trainer = ModelTrainer()
            feature_importance = trainer.get_feature_importance(model_name, feature_names)

        if feature_importance is not None:
                self.plot_feature_importance(
                    feature_importance, model_name,
                    save_path=os.path.join(model_eval_dir, 'feature_importance.png')
                )

        # Generate classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)

        evaluation_results = {
            'metrics': metrics,
            'classification_report': class_report,
            'predictions': y_pred,
            'prediction_probabilities': y_pred_proba
        }

        logger.info(f"{model_name} evaluation completed")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")

        return evaluation_results

    def compare_models(self, evaluation_results: Dict[str, Dict]) -> pd.DataFrame:
        """Compare multiple models based on evaluation results"""
        logger.info("Comparing model performances...")

        comparison_data = []

        for model_name, results in evaluation_results.items():
            metrics = results['metrics']
            row = {
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1']
            }

            if 'roc_auc' in metrics and not np.isnan(metrics['roc_auc']):
                row['ROC-AUC'] = metrics['roc_auc']

            comparison_data.append(row)

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.round(4)

        # Save comparison
        comparison_path = os.path.join(self.plots_dir, 'model_comparison.csv')
        comparison_df.to_csv(comparison_path, index=False)

        logger.info(f"Model comparison saved to {comparison_path}")
        return comparison_df

    def plot_model_comparison(self, comparison_df: pd.DataFrame, save_path: str = None):
        """Create comparison plots for multiple models"""
        # Prepare data for plotting
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        if 'ROC-AUC' in comparison_df.columns:
            metrics_to_plot.append('ROC-AUC')

        # Melt dataframe for easier plotting
        plot_data = comparison_df.melt(id_vars='Model', value_vars=metrics_to_plot,
                                     var_name='Metric', value_name='Score')

        plt.figure(figsize=(12, 8))
        sns.barplot(x='Model', y='Score', hue='Metric', data=plot_data, palette='Set2')

        plt.title('Model Performance Comparison')
        plt.xlabel('Model')
        plt.ylabel('Score')
        plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")

        plt.show()

def main():
    """Main function for testing model evaluation"""
    from data_loader import DataLoader
    from data_preprocessing import DataPreprocessor
    from model_training import ModelTrainer

    # Load and preprocess data
    loader = DataLoader()
    df = loader.load_data(use_sample=True)
    X_train, X_test, y_train, y_test = loader.split_data(df)

    preprocessor = DataPreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Train models
    trainer = ModelTrainer()
    models = trainer.train_all_models(X_train_processed, y_train, perform_tuning=False)

    # Evaluate all models
    evaluator = ModelEvaluator()
    evaluation_results = {}

    for model_name, model in models.items():
        if model is not None:
            results = evaluator.evaluate_model(
                model, model_name, X_test_processed, y_test.values,
                feature_names=X_test_processed.columns.tolist()
            )
            evaluation_results[model_name] = results

    # Compare models
    comparison_df = evaluator.compare_models(evaluation_results)
    print("\nModel Comparison:")
    print(comparison_df)

    evaluator.plot_model_comparison(
        comparison_df,
        save_path=os.path.join(evaluator.plots_dir, 'model_comparison.png')
    )

if __name__ == "__main__":
    main()
