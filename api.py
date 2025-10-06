"""
Loan Approval Prediction API
REST API built with FastAPI for programmatic access
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os
import logging
from typing import Dict, Any, List
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.utils import validate_input_data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Loan Approval Prediction API",
    description="API for predicting loan approval status using machine learning models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class LoanApplication(BaseModel):
    """Loan application input model"""
    gender: str = Field(..., description="Gender (Male/Female)")
    married: str = Field(..., description="Marital status (Yes/No)")
    dependents: str = Field(..., description="Number of dependents (0/1/2/3+)")
    education: str = Field(..., description="Education level (Graduate/Not Graduate)")
    self_employed: str = Field(..., description="Self employment status (No/Yes)")
    applicant_income: float = Field(..., ge=0, description="Applicant monthly income")
    coapplicant_income: float = Field(..., ge=0, description="Co-applicant monthly income")
    loan_amount: float = Field(..., gt=0, description="Loan amount in thousands")
    loan_amount_term: int = Field(..., gt=0, description="Loan term in months")
    credit_history: float = Field(..., ge=0, le=1, description="Credit history (0 or 1)")
    property_area: str = Field(..., description="Property area (Urban/Semiurban/Rural)")

class PredictionResponse(BaseModel):
    """Prediction response model"""
    model_name: str
    prediction: str
    probability: float = None
    confidence: str

class BatchPredictionRequest(BaseModel):
    """Batch prediction request model"""
    applications: List[LoanApplication]

class BatchPredictionResponse(BaseModel):
    """Batch prediction response model"""
    predictions: List[Dict[str, Any]]

# Global variables for models
preprocessor = None
models = {}

def load_models():
    """Load trained models and preprocessor"""
    global preprocessor, models

    try:
        # Load preprocessor
        preprocessor_path = 'models/preprocessor.joblib'
        if os.path.exists(preprocessor_path):
            preprocessor = DataPreprocessor.load_preprocessor(preprocessor_path)
            logger.info("Preprocessor loaded successfully")
        else:
            logger.warning("Preprocessor not found")

        # Load trained models
        trainer = ModelTrainer()
        models = trainer.load_models()
        logger.info(f"Loaded {len(models)} models")

    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")

def get_confidence_level(probability: float) -> str:
    """Get confidence level based on probability"""
    if probability >= 0.8:
        return "Very High"
    elif probability >= 0.6:
        return "High"
    elif probability >= 0.4:
        return "Medium"
    else:
        return "Low"

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    load_models()

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Loan Approval Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "preprocessor_loaded": preprocessor is not None
    }

@app.post("/predict", response_model=List[PredictionResponse])
async def predict_loan_approval(application: LoanApplication):
    """
    Predict loan approval for a single application

    Returns predictions from all available models
    """
    if not preprocessor or not models:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please train models first."
        )

    try:
        # Convert input to dictionary
        input_data = {
            "Gender": application.gender,
            "Married": application.married,
            "Dependents": application.dependents,
            "Education": application.education,
            "Self_Employed": application.self_employed,
            "ApplicantIncome": application.applicant_income,
            "CoapplicantIncome": application.coapplicant_income,
            "LoanAmount": application.loan_amount,
            "Loan_Amount_Term": application.loan_amount_term,
            "Credit_History": application.credit_history,
            "Property_Area": application.property_area
        }

        # Validate input
        required_fields = list(input_data.keys())
        errors = validate_input_data(input_data, required_fields)
        if errors:
            raise HTTPException(status_code=400, detail=errors)

        # Convert to DataFrame and preprocess
        input_df = pd.DataFrame([input_data])
        processed_input = preprocessor.transform(input_df)

        # Make predictions with all models
        predictions = []
        for model_name, model in models.items():
            if model is not None:
                pred = model.predict(processed_input)[0]

                # Get probability if available
                probability = None
                if hasattr(model, 'predict_proba'):
                    probability = float(model.predict_proba(processed_input)[0][1])

                prediction = "Approved" if pred == 1 else "Rejected"
                confidence = get_confidence_level(probability) if probability is not None else "Unknown"

                predictions.append(PredictionResponse(
                    model_name=model_name,
                    prediction=prediction,
                    probability=probability,
                    confidence=confidence
                ))

        return predictions

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict loan approval for multiple applications

    Returns predictions for each application from all models
    """
    if not preprocessor or not models:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please train models first."
        )

    if len(request.applications) > 100:
        raise HTTPException(
            status_code=400,
            detail="Batch size limited to 100 applications"
        )

    try:
        batch_predictions = []

        for application in request.applications:
            # Convert to dict
            input_data = {
                "Gender": application.gender,
                "Married": application.married,
                "Dependents": application.dependents,
                "Education": application.education,
                "Self_Employed": application.self_employed,
                "ApplicantIncome": application.applicant_income,
                "CoapplicantIncome": application.coapplicant_income,
                "LoanAmount": application.loan_amount,
                "Loan_Amount_Term": application.loan_amount_term,
                "Credit_History": application.credit_history,
                "Property_Area": application.property_area
            }

            # Validate and process
            errors = validate_input_data(input_data, list(input_data.keys()))
            if errors:
                batch_predictions.append({"error": errors})
                continue

            input_df = pd.DataFrame([input_data])
            processed_input = preprocessor.transform(input_df)

            # Predictions from all models
            app_predictions = {}
            for model_name, model in models.items():
                if model is not None:
                    pred = model.predict(processed_input)[0]
                    probability = None
                    if hasattr(model, 'predict_proba'):
                        probability = float(model.predict_proba(processed_input)[0][1])

                    app_predictions[model_name] = {
                        "prediction": "Approved" if pred == 1 else "Rejected",
                        "probability": probability,
                        "confidence": get_confidence_level(probability) if probability else "Unknown"
                    }

            batch_predictions.append(app_predictions)

        return BatchPredictionResponse(predictions=batch_predictions)

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": list(models.keys()),
        "total_models": len(models)
    }

@app.get("/features")
async def get_features():
    """Get expected features"""
    if preprocessor and hasattr(preprocessor, 'feature_names'):
        return {"features": preprocessor.feature_names}
    else:
        return {"features": [
            "Gender", "Married", "Dependents", "Education", "Self_Employed",
            "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History", "Property_Area"
        ]}

# Example usage endpoint
@app.get("/example")
async def get_example():
    """Get example loan application"""
    return {
        "example_application": {
            "gender": "Male",
            "married": "Yes",
            "dependents": "0",
            "education": "Graduate",
            "self_employed": "No",
            "applicant_income": 5000,
            "coapplicant_income": 2000,
            "loan_amount": 150,
            "loan_amount_term": 360,
            "credit_history": 1.0,
            "property_area": "Urban"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
