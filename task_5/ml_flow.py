import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

sns.set_theme(style="white")

data = load_wine()
X, y = data.data, data.target
feature_names = data.feature_names
target_names = data.target_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment("Wine_Classification_Lab")

hyperparameter_configs = [
    {"run_name": "Run_1_Baseline", "n_estimators": 10, "max_depth": 3, "min_samples_split": 2},
    {"run_name": "Run_2_Deeper_Trees", "n_estimators": 50, "max_depth": 10, "min_samples_split": 2},
    {"run_name": "Run_3_Regularized", "n_estimators": 100, "max_depth": 5, "min_samples_split": 5}
]

for config in hyperparameter_configs:
    with mlflow.start_run(run_name=config["run_name"]):
        rf = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_split=config["min_samples_split"],
            random_state=42
        )
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')

        mlflow.log_params({
            "n_estimators": config["n_estimators"],
            "max_depth": config["max_depth"],
            "min_samples_split": config["min_samples_split"]
        })
        mlflow.log_metrics({"accuracy": acc, "precision": prec, "recall": rec})

        fig_cm, ax = plt.subplots(figsize=(6, 5))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_title(f"Confusion Matrix ({config['run_name']})")
        ax.set_ylabel("Actual Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()

        mlflow.log_figure(fig_cm, "visualizations/confusion_matrix.png")
        plt.close(fig_cm)

        fig_fi, ax = plt.subplots(figsize=(8, 5))
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices], palette="viridis", ax=ax)
        ax.set_title(f"Feature Importances ({config['run_name']})")
        ax.set_xlabel("Relative Importance")
        plt.tight_layout()

        mlflow.log_figure(fig_fi, "visualizations/feature_importance.png")
        plt.close(fig_fi)

        mlflow.sklearn.log_model(rf, name="model")
        
        print(f"Logged {config['run_name']} | Accuracy: {acc:.4f}")

print("\nAll experiments with custom plots logged successfully!")