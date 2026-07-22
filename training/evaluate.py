import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve
from model.risk_logic import assign_risk

def evaluate_model(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print(confusion_matrix(y_test, y_pred))

    # F1-based threshold optimization
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)

    best_threshold = thresholds[best_idx]
    print("Optimal Threshold:", best_threshold)

    # Risk analysis
    risk_levels = [assign_risk(p) for p in y_prob]

    risk_df = pd.DataFrame({
        "probability": y_prob,
        "true_label": y_test.values,
        "risk_level": risk_levels
    })

    print(risk_df["risk_level"].value_counts())

    high_risk = risk_df[risk_df["risk_level"] == "HIGH"]
    print("HIGH Risk Fraud Rate:", high_risk["true_label"].mean())