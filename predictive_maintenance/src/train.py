import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier
)
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_and_evaluate():
    train_df = pd.read_csv("artifacts/train.csv")
    test_df = pd.read_csv("artifacts/test.csv")

    X_train, y_train = train_df.drop(columns=["Engine_Condition"]), train_df["Engine_Condition"]
    X_test, y_test = test_df.drop(columns=["Engine_Condition"]), test_df["Engine_Condition"]

    # Define models and hyperparameter grids per rubric
    models = {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}
        ),
        "Bagging": (
            BaggingClassifier(random_state=42),
            {"n_estimators": [50, 100], "max_samples": [0.8, 1.0]}
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [5, 10, None]}
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=42),
            {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1, 1.0]}
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=42),
            {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}
        ),
        "XGBoost": (
            XGBClassifier(random_state=42, eval_metric="logloss"),
            {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}
        )
    }

    experiment_logs = {}
    best_score = -1
    best_model = None
    best_model_name = ""

    for name, (estimator, param_grid) in models.items():
        print(f"Tuning {name}...")
        grid = GridSearchCV(estimator, param_grid, cv=5, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        # Exhaustively extract and log all configurations explored
        cv_results = grid.cv_results_
        runs_logged = []
        for idx in range(len(cv_results["params"])):
            runs_logged.append({
                "parameters": cv_results["params"][idx],
                "mean_test_f1_score": round(float(cv_results["mean_test_score"][idx]), 4),
                "std_test_f1_score": round(float(cv_results["std_test_score"][idx]), 4)
            })

        preds = grid.best_estimator_.predict(X_test)
        metrics = {
            "best_params": grid.best_params_,
            "all_explored_runs": runs_logged,
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds), 4),
            "recall": round(recall_score(y_test, preds), 4),
            "f1_score": round(f1_score(y_test, preds), 4)
        }
        experiment_logs[name] = metrics
        print(f"{name} -> Best F1: {metrics['f1_score']} | Recall: {metrics['recall']}")

        if metrics["f1_score"] > best_score:
            best_score = metrics["f1_score"]
            best_model = grid.best_estimator_
            best_model_name = name

    # Log experiments and save winning model
    with open("models/experiment_logs.json", "w") as f_json:
        json.dump(experiment_logs, f_json, indent=4)

    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nSaved best model ({best_model_name}, F1={best_score}) to models/best_model.pkl")

    # Generate and save Confusion Matrix
    best_preds = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_preds)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Faulty"], yticklabels=["Normal", "Faulty"])
    plt.title(f"Confusion Matrix - Best Model: {best_model_name}")
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.tight_layout()
    plt.savefig("models/best_model_confusion_matrix.png", dpi=300)
    plt.close()
    print("Saved confusion matrix plot to models/best_model_confusion_matrix.png")

if __name__ == "__main__":
    train_and_evaluate()
