"""
Model Training Module for Loan Prediction Project
Implements multiple ML algorithms with hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
import yaml
import logging
from typing import Dict, Any, Tuple
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles model training for loan prediction"""

    def __init__(self, config_path='config.yaml'):
        """Initialize ModelTrainer with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.models_config = self.config['models']
        self.training_config = self.config['training']
        self.trained_models = {}

    def get_model(self, model_name: str):
        """Get model instance based on configuration"""
        model_config = self.models_config[model_name]

        if not model_config['enabled']:
            return None

        params = model_config['params']

        if model_name == 'logistic_regression':
            model = LogisticRegression(
                C=params['C'],
                max_iter=params['max_iter'],
                random_state=42
            )
        elif model_name == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                min_samples_split=params['min_samples_split'],
                min_samples_leaf=params['min_samples_leaf'],
                random_state=42,
                n_jobs=-1
            )
        elif model_name == 'svm':
            model = SVC(
                C=params['C'],
                kernel=params['kernel'],
                gamma=params['gamma'],
                probability=True,
                random_state=42
            )
        elif model_name == 'xgboost':
            model = xgb.XGBClassifier(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                learning_rate=params['learning_rate'],
                subsample=params['subsample'],
                random_state=42,
                eval_metric='logloss'
            )
        elif model_name == 'lightgbm':
            model = lgb.LGBMClassifier(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                learning_rate=params['learning_rate'],
                num_leaves=params['num_leaves'],
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        return model

    def hyperparameter_tuning(self, model, model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
        """Perform hyperparameter tuning using GridSearchCV"""
        logger.info(f"Performing hyperparameter tuning for {model_name}")

        # Define parameter grids for different models
        param_grids = {
            'logistic_regression': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'svm': {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto', 0.1, 1.0]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 1.0]
            },
            'lightgbm': {
                'n_estimators': [50, 100, 200],
                'max_depth': [-1, 10, 20],
                'learning_rate': [0.01, 0.1, 0.3],
                'num_leaves': [20, 31, 40]
            }
        }

        if model_name in param_grids:
            grid_search = GridSearchCV(
                model,
                param_grids[model_name],
                cv=self.training_config['cross_validation_folds'],
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )

            grid_search.fit(X_train, y_train)
            logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
            logger.info(f"Best CV score for {model_name}: {grid_search.best_score_:.4f}")

            return grid_search.best_estimator_
        else:
            return model

    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   perform_tuning: bool = False) -> Any:
        """Train a specific model"""
        logger.info(f"Training {model_name}...")

        model = self.get_model(model_name)
        if model is None:
            logger.info(f"{model_name} is disabled in configuration")
            return None

        if perform_tuning:
            model = self.hyperparameter_tuning(model, model_name, X_train, y_train)

        # Train the model
        model.fit(X_train, y_train)

        # Cross-validation score
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=self.training_config['cross_validation_folds'],
            scoring='roc_auc'
        )

        logger.info(f"{model_name} CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        self.trained_models[model_name] = model
        return model

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        perform_tuning: bool = False) -> Dict[str, Any]:
        """Train all enabled models"""
        logger.info("Training all enabled models...")

        for model_name in self.models_config.keys():
            self.train_model(model_name, X_train, y_train, perform_tuning)

        logger.info(f"Trained {len(self.trained_models)} models")
        return self.trained_models

    def save_models(self, path: str = 'models/'):
        """Save trained models"""
        os.makedirs(path, exist_ok=True)

        for model_name, model in self.trained_models.items():
            model_path = os.path.join(path, f'{model_name}.joblib')
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")

    def load_models(self, path: str = 'models/') -> Dict[str, Any]:
        """Load trained models"""
        loaded_models = {}

        for model_name in self.models_config.keys():
            model_path = os.path.join(path, f'{model_name}.joblib')
            if os.path.exists(model_path):
                loaded_models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded {model_name} from {model_path}")

        self.trained_models = loaded_models
        return loaded_models

    def get_feature_importance(self, model_name: str, feature_names: list) -> pd.DataFrame:
        """Get feature importance for a trained model"""
        if model_name not in self.trained_models:
            logger.warning(f"Model {model_name} not trained")
            return None

        model = self.trained_models[model_name]

        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            logger.warning(f"Model {model_name} doesn't support feature importance")
            return None

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return feature_importance

def main():
    """Main function for testing model training"""
    from data_loader import DataLoader
    from data_preprocessing import DataPreprocessor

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

    # Save models
    trainer.save_models()

    print("Training completed successfully!")
    print(f"Trained models: {list(models.keys())}")

if __name__ == "__main__":
    main()
