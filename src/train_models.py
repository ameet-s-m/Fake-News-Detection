import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score

# ==========================================================
# Load Processed Data
# ==========================================================

X_train = joblib.load("models/X_train.pkl")
X_test = joblib.load("models/X_test.pkl")
y_train = joblib.load("models/y_train.pkl")
y_test = joblib.load("models/y_test.pkl")

X_embeddings_train = None
X_embeddings_test = None

if os.path.exists("models/X_embeddings_train.pkl") and os.path.exists("models/X_embeddings_test.pkl"):
    X_embeddings_train = joblib.load("models/X_embeddings_train.pkl")
    X_embeddings_test = joblib.load("models/X_embeddings_test.pkl")

# ==========================================================
# Create Trained Models Folders
# ==========================================================

os.makedirs("models/trained_models", exist_ok=True)
os.makedirs("models/trained_models_embeddings", exist_ok=True)

# ==========================================================
# Models
# ==========================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "Neural Network":
        MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=300,
            random_state=42
        )
}


def train_and_save(model_set_name, X_train_data, X_test_data, y_train_data, y_test_data, output_dir):

    results_local = []

    print("\n" + "=" * 70)
    print(f"MODEL TRAINING - {model_set_name}")
    print("=" * 70)

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train_data, y_train_data)

        predictions = model.predict(X_test_data)

        accuracy = accuracy_score(y_test_data, predictions)

        print(f"Accuracy : {accuracy:.4f}")

        results_local.append((name, accuracy))

        filename = name.lower().replace(" ", "_") + ".pkl"

        joblib.dump(
            model,
            os.path.join(output_dir, filename)
        )

    print("\n" + "=" * 70)
    print(f"SUMMARY - {model_set_name}")
    print("=" * 70)

    for name, accuracy in results_local:

        print(f"{name:25} : {accuracy:.4f}")

    return results_local

tfidf_results = train_and_save(
    "TF-IDF",
    X_train,
    X_test,
    y_train,
    y_test,
    "models/trained_models"
)

if X_embeddings_train is not None and X_embeddings_test is not None:
    train_and_save(
        "EMBEDDINGS",
        X_embeddings_train,
        X_embeddings_test,
        y_train,
        y_test,
        "models/trained_models_embeddings"
    )
else:
    print("\nEmbeddings artifacts were not found, so the embedding model set was skipped.")

print("\nTraining Completed Successfully!")