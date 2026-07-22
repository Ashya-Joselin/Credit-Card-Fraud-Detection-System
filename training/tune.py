from training.train import load_data
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
import joblib
import os

def tune_model(data_path):
    X_train, X_test, y_train, y_test = load_data(data_path)

    neg = y_train.value_counts()[0]
    pos = y_train.value_counts()[1]
    scale_pos_weight = neg / pos

    xgb_model = XGBClassifier(
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )

    param_dist = {
        'n_estimators': [200, 300, 400],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'gamma': [0, 0.1, 0.3]
    }

    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_dist,
        n_iter=15,
        scoring='roc_auc',
        cv=5,
        verbose=1,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    best_model = random_search.best_estimator_

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, "model/fraud_model.pkl")

    print("Model saved successfully.")
    print("Best Params:", random_search.best_params_)
    print("Best CV ROC-AUC:", random_search.best_score_)

    return best_model


if __name__ == "__main__":
    tune_model("data/creditcard.csv")