import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ==========================================================
# Load Model
# ==========================================================

model = joblib.load("models/trained_models/random_forest.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = [
        word
        for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)


print("=" * 75)
print("AI POWERED FAKE NEWS DETECTION")
print("=" * 75)

while True:

    print("\n")

    title = input("News Title : ")

    if title.lower() == "exit":
        break

    article = input("\nNews Article : ")

    if article.lower() == "exit":
        break

    text = clean_text(title + " " + article)

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = max(probabilities) * 100

    print("\n" + "=" * 75)

    if prediction == 0:
        print("Prediction        : REAL NEWS")
    else:
        print("Prediction        : FAKE NEWS")

    print(f"Confidence        : {confidence:.2f}%")
    print("Model             : Random Forest")
    print("Vectorizer        : TF-IDF")

    print("=" * 75)