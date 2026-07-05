import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# ==========================================================
# Load Test Data
# ==========================================================

X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

X_embeddings_test = None
if os.path.exists("models/X_embeddings_test.pkl"):
    X_embeddings_test = joblib.load("models/X_embeddings_test.pkl")

def evaluate_model_set(model_set_name, model_paths, X_data, image_dir, results_file=None):

    results = []

    os.makedirs(image_dir, exist_ok=True)

    print("=" * 80)
    print(f"MODEL EVALUATION - {model_set_name}")
    print("=" * 80)

    for name, path in model_paths.items():

        print(f"\n{name}")

        model = joblib.load(path)

        predictions = model.predict(X_data)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        print("\nClassification Report")
        print(classification_report(y_test, predictions))

        cm = confusion_matrix(y_test, predictions)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Real", "Fake"]
        )

        disp.plot()

        plt.title(f"{model_set_name} - {name}")

        filename = name.lower().replace(" ", "_") + "_cm.png"

        plt.savefig(os.path.join(image_dir, filename))

        plt.close()

        results.append([
            name,
            accuracy,
            precision,
            recall,
            f1
        ])

    results_df = pd.DataFrame(
        results,
        columns=[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
    )

    if results_file is not None:
        results_df.to_csv(results_file, index=False)

    print("\n")
    print("=" * 80)
    print(f"FINAL RESULTS - {model_set_name}")
    print("=" * 80)

    print(results_df)

    return results_df

tfidf_model_paths = {
    "Logistic Regression": "models/trained_models/logistic_regression.pkl",
    "KNN": "models/trained_models/knn.pkl",
    "Random Forest": "models/trained_models/random_forest.pkl",
    "Neural Network": "models/trained_models/neural_network.pkl"
}

tfidf_results = evaluate_model_set(
    "TF-IDF",
    tfidf_model_paths,
    X_test,
    "images/evaluation",
    "reports/model_results.csv"
)

if X_embeddings_test is not None:
    embedding_model_paths = {
        "Logistic Regression": "models/trained_models_embeddings/logistic_regression.pkl",
        "KNN": "models/trained_models_embeddings/knn.pkl",
        "Random Forest": "models/trained_models_embeddings/random_forest.pkl",
        "Neural Network": "models/trained_models_embeddings/neural_network.pkl"
    }

    evaluate_model_set(
        "EMBEDDINGS",
        embedding_model_paths,
        X_embeddings_test,
        "images/evaluation/embeddings",
        "reports/embedding_model_results.csv"
    )
else:
    print("Embedding evaluation skipped because X_embeddings_test.pkl was not found.")

print("\nResults saved to reports/model_results.csv")
print("Confusion matrices saved to images/evaluation/")