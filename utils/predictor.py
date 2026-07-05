import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# --------------------------------------------------
# Load Models
# --------------------------------------------------

MODELS = [
    joblib.load("models/trained_models/knn.pkl"),
    joblib.load("models/trained_models/random_forest.pkl"),
    joblib.load("models/trained_models/neural_network.pkl"),
]

VECTORIZER = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

STOP_WORDS = set(ENGLISH_STOP_WORDS)


def safe_predict_proba(model, vector):

    try:
        return model.predict_proba(vector)[0]

    except Exception:

        prediction = model.predict(vector)[0]

        classes = getattr(model, "classes_", np.array([0, 1]))

        probabilities = np.zeros(len(classes), dtype=float)

        class_index = np.where(classes == prediction)[0]

        if len(class_index) > 0:
            probabilities[class_index[0]] = 1.0
        else:
            probabilities[0] = 1.0

        return probabilities


# --------------------------------------------------
# Clean Text
# --------------------------------------------------

def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = [
        word
        for word in text.split()
        if word not in STOP_WORDS
    ]

    return " ".join(words)


# --------------------------------------------------
# Predict News
# --------------------------------------------------

def predict_news(title, article):

    combined = title + " " + article

    cleaned = clean_text(combined)

    vector = VECTORIZER.transform([cleaned])

    probabilities = np.array([
        safe_predict_proba(model, vector)
        for model in MODELS
    ])

    probability = probabilities.mean(axis=0)

    prediction = int(np.argmax(probability))

    confidence = float(np.max(probability) * 100)

    if prediction == 0:
        label = "REAL NEWS"
    else:
        label = "FAKE NEWS"

    return {
        "prediction": label,
        "confidence": confidence,
        "probability": probability
    }