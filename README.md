# Credit Card Fraud Detection System

An end-to-end Machine Learning-based Credit Card Fraud Detection System that predicts fraudulent transactions using a trained classification model. The project includes model training, evaluation, a FastAPI backend for real-time predictions, Docker support, and rule-based risk assessment.

---

## Features

- Machine Learning model for fraud detection
- FastAPI REST API for real-time predictions
- Rule-based transaction risk assessment
- Model training, hyperparameter tuning, and evaluation scripts
- Dockerized application for easy deployment
- Modular project structure
- Input validation using Pydantic

---

## Project Structure

```
Credit-Card-Fraud-Detection/
│
├── app/
│   ├── main.py               # FastAPI application
│   ├── model_loader.py       # Loads trained model
│   └── schemas.py            # Request/Response schemas
│
├── model/
│   ├── fraud_model.pkl       # Trained ML model
│   ├── risk_logic.py         # Rule-based risk scoring
│   └── __init__.py
│
├── training/
│   ├── train.py              # Train model
│   ├── evaluate.py           # Model evaluation
│   ├── tune.py               # Hyperparameter tuning
│   └── __init__.py
│
├── data/
│   └── creditcard.csv        # Dataset
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Tech Stack

- Python 3.10
- FastAPI
- Scikit-learn
- Pandas
- NumPy
- Joblib/Pickle
- Uvicorn
- Docker

---

## Dataset

This project uses the **Credit Card Fraud Detection Dataset** containing anonymized transaction features (`V1`–`V28`) along with transaction `Amount` and `Time`.

Target Variable:

- **0** → Legitimate Transaction
- **1** → Fraudulent Transaction

---

## Installation

Clone the repository

```bash
git clone https://github.com/Ashya-Joselin/Credit-Card-Fraud-Detection-System.git
```

Navigate into the project

```bash
cd Credit-Card-Fraud-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the API

Start the FastAPI server

```bash
uvicorn app.main:app --reload
```

Server runs on

```
http://127.0.0.1:8000
```

Interactive API documentation

```
http://127.0.0.1:8000/docs
```

Alternative documentation

```
http://127.0.0.1:8000/redoc
```

---

## Training the Model

Train the model

```bash
python training/train.py
```

Evaluate the model

```bash
python training/evaluate.py
```

Hyperparameter tuning

```bash
python training/tune.py
```

---

## Docker

Build the Docker image

```bash
docker build -t fraud-detection .
```

Run the container

```bash
docker run -p 8000:8000 fraud-detection
```

---

## API Endpoint

### POST `/predict`

Predict whether a transaction is fraudulent.

### Example Request

```json
{
    "Time": 1000,
    "Amount": 250.50,
    "V1": 0.12,
    "V2": -0.45,
    "...": "...",
    "V28": 0.08
}
```

### Example Response

```json
{
    "prediction": "Fraud",
    "risk_score": 0.96
}
```

---

## Model Workflow

1. Load transaction data
2. Preprocess features
3. Train classification model
4. Save trained model
5. Load model using FastAPI
6. Predict fraud probability
7. Apply rule-based risk logic
8. Return prediction through REST API

---

## Future Improvements

- XGBoost and LightGBM support
- Explainable AI using SHAP
- Model monitoring
- Database integration
- JWT Authentication
- CI/CD with GitHub Actions
- Cloud deployment (AWS/Azure/GCP)

---

## Author

Ashya J

B.Tech Computer Science and Engineering (AI & Robotics)
Vellore Institute of Technology, Chennai
