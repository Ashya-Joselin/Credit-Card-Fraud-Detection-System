import joblib

def load_model():
    model = joblib.load("model/fraud_model.pkl")
    return model