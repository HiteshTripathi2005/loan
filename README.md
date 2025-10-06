# Loan Approval Prediction System

A comprehensive machine learning project for predicting loan approval status based on applicant information. This project demonstrates end-to-end ML pipeline from data preprocessing to deployment.

## 📁 Project Structure

```
loan-predect/
├── data/                    # Dataset storage and data utilities
├── models/                  # Trained models and model artifacts
├── src/                     # Source code
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── utils.py
├── notebooks/               # Jupyter notebooks for analysis
│   ├── 01_eda.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_model_comparison.ipynb
├── docs/                    # Documentation and reports
└── requirements.txt         # Python dependencies
```

## 🚀 Features

- **Data Preprocessing**: Comprehensive data cleaning and feature engineering
- **Multiple ML Models**: Logistic Regression, Random Forest, SVM, XGBoost, LightGBM
- **Model Evaluation**: Detailed performance metrics and visualizations
- **Web Interface**: Interactive prediction interface using Streamlit
- **API Endpoints**: RESTful API for loan prediction
- **Exploratory Data Analysis**: Comprehensive data insights and visualizations

## 📊 Dataset

The project uses a loan prediction dataset with the following features:
- Personal Information: Gender, Marital Status, Dependents, Education
- Financial Information: Applicant Income, Co-applicant Income, Loan Amount, Loan Term
- Property Information: Credit History, Property Area
- Target: Loan Status (Approved/Rejected)

## 🛠 Installation & Setup

### Option 1: Automated Setup (Recommended)
```bash
# Clone the repository
git clone <repository-url>
cd loan-predect

# Run automated setup (includes training)
python setup.py
```

### Option 2: Manual Setup
```bash
# Clone the repository
git clone <repository-url>
cd loan-predect

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train models
python train.py
```

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Internet connection (for downloading dependencies)

## 📈 Usage

### 1. Data Exploration
```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 2. Model Training
```bash
python src/model_training.py
```

### 3. Web Application
```bash
streamlit run app.py
```

### 4. API Server
```bash
uvicorn api:app --reload
```

## 🔧 Configuration

Key parameters can be configured in `config.yaml`:
- Model hyperparameters
- Feature engineering options
- Evaluation metrics
- API settings

## 📊 Model Performance

The project implements and compares multiple algorithms:
- **Logistic Regression**: Baseline model
- **Random Forest**: Ensemble method for better accuracy
- **SVM**: Effective for classification with non-linear boundaries
- **XGBoost**: Gradient boosting for high performance
- **LightGBM**: Fast and efficient boosting algorithm

## 🎯 Evaluation Metrics

- Accuracy Score
- Precision, Recall, F1-Score
- ROC-AUC Curve
- Confusion Matrix
- Feature Importance Analysis

## 📝 API Documentation

### POST /predict
Predict loan approval probability for a single application.

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "prediction": "Approved",
  "probability": 0.78,
  "confidence": "High"
}
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [Your GitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- Dataset source: [Kaggle Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- Inspired by various ML tutorials and research papers on credit risk assessment
