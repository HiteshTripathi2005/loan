"""
Main Training Script for Loan Prediction Project
Orchestrates the complete ML pipeline: data loading, preprocessing, training, and evaluation
"""

import os
import logging
import yaml
from datetime import datetime
from src.data_loader import DataLoader
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.utils import save_dataframe_info, print_model_summary, create_model_report

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Main training pipeline"""
    logger.info("="*60)
    logger.info("LOAN APPROVAL PREDICTION - TRAINING PIPELINE")
    logger.info("="*60)

    start_time = datetime.now()

    try:
        # Step 1: Load configuration
        logger.info("Step 1: Loading configuration...")
        with open('config.yaml', 'r') as file:
            config = yaml.safe_load(file)
        logger.info("Configuration loaded successfully")

        # Step 2: Load and prepare data
        logger.info("Step 2: Loading and preparing data...")
        loader = DataLoader()
        df = loader.load_data(use_sample=True)
        X_train, X_test, y_train, y_test = loader.split_data(df)
        logger.info("Data loaded and split successfully")

        # Save dataset information
        save_dataframe_info(df)

        # Step 3: Preprocess data
        logger.info("Step 3: Preprocessing data...")
        preprocessor = DataPreprocessor()
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Save preprocessor
        preprocessor.save_preprocessor()
        logger.info("Data preprocessing completed")

        # Step 4: Train models
        logger.info("Step 4: Training models...")
        trainer = ModelTrainer()
        models = trainer.train_all_models(X_train_processed, y_train, perform_tuning=False)
        trainer.save_models()
        logger.info("Model training completed")

        # Step 5: Evaluate models
        logger.info("Step 5: Evaluating models...")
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
        logger.info("Model evaluation completed")

        # Step 6: Generate reports
        logger.info("Step 6: Generating reports...")
        print_model_summary(evaluation_results)
        create_model_report(evaluation_results, comparison_df)
        logger.info("Reports generated successfully")

        # Training summary
        end_time = datetime.now()
        training_duration = end_time - start_time

        logger.info("="*60)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*60)
        logger.info(f"Training duration: {training_duration}")
        logger.info(f"Models trained: {len(models)}")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Testing samples: {len(X_test)}")
        logger.info("")
        logger.info("Generated files:")
        logger.info("• models/preprocessor.joblib")
        logger.info("• models/*.joblib (trained models)")
        logger.info("• docs/plots/* (evaluation plots)")
        logger.info("• docs/dataset_info.txt")
        logger.info("• docs/model_report.md")
        logger.info("• docs/plots/model_comparison.png")
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Review model performance in docs/model_report.md")
        logger.info("2. Run web app: streamlit run app.py")
        logger.info("3. Run API: uvicorn api:app --reload")
        logger.info("="*60)

        # Print final model comparison
        print("\n" + "="*60)
        print("FINAL MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False))
        print("="*60)

    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        logger.error("Please check the logs and configuration")
        raise

if __name__ == "__main__":
    main()
