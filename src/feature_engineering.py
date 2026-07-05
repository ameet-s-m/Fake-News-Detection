import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD

# ==========================================================
# Create models directory if it doesn't exist
# ==========================================================
os.makedirs("models", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================
df = pd.read_csv("dataset/clean_news_dataset.csv")

# Fill missing values
df["clean_text"] = df["clean_text"].fillna("").astype(str)

X = df["clean_text"]
y = df["label"]

print("=" * 60)
print("DATASET LOADED")
print("=" * 60)
print("Total Samples :", len(df))
print()

# ==========================================================
# BAG OF WORDS
# ==========================================================

print("=" * 60)
print("BAG OF WORDS")
print("=" * 60)

bow_vectorizer = CountVectorizer(max_features=5000)

X_bow = bow_vectorizer.fit_transform(X)

print("BoW Shape :", X_bow.shape)

joblib.dump(
    bow_vectorizer,
    "models/bow_vectorizer.pkl"
)

# ==========================================================
# TF-IDF
# ==========================================================

print("\n" + "=" * 60)
print("TF-IDF")
print("=" * 60)

tfidf_vectorizer = TfidfVectorizer(max_features=5000)

X_tfidf = tfidf_vectorizer.fit_transform(X)

print("TF-IDF Shape :", X_tfidf.shape)

joblib.dump(
    tfidf_vectorizer,
    "models/tfidf_vectorizer.pkl"
)

# ==========================================================
# EMBEDDINGS (LATENT SEMANTIC REPRESENTATION)
# ==========================================================

print("\n" + "=" * 60)
print("EMBEDDINGS")
print("=" * 60)

embedding_components = min(300, max(2, X_tfidf.shape[1] - 1))

embedding_model = TruncatedSVD(
    n_components=embedding_components,
    random_state=42
)

X_embeddings = embedding_model.fit_transform(X_tfidf)

print("Embeddings Shape :", X_embeddings.shape)

joblib.dump(
    embedding_model,
    "models/embedding_model.pkl"
)

joblib.dump(
    X_embeddings,
    "models/X_embeddings.pkl"
)

# ==========================================================
# Train Test Split (TF-IDF + Embeddings)
# ==========================================================

X_train, X_test, X_embeddings_train, X_embeddings_test, y_train, y_test = train_test_split(
    X_tfidf,
    X_embeddings,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

print("Training Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])
print("Embedding Train  :", X_embeddings_train.shape)
print("Embedding Test   :", X_embeddings_test.shape)

# ==========================================================
# Save Processed Data
# ==========================================================

joblib.dump(X_train, "models/X_train.pkl")
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(X_embeddings_train, "models/X_embeddings_train.pkl")
joblib.dump(X_embeddings_test, "models/X_embeddings_test.pkl")
joblib.dump(y_train, "models/y_train.pkl")
joblib.dump(y_test, "models/y_test.pkl")

print("\nSaved:")
print("✓ bow_vectorizer.pkl")
print("✓ tfidf_vectorizer.pkl")
print("✓ X_train.pkl")
print("✓ X_test.pkl")
print("✓ X_embeddings_train.pkl")
print("✓ X_embeddings_test.pkl")
print("✓ y_train.pkl")
print("✓ y_test.pkl")
print("✓ embedding_model.pkl")
print("✓ X_embeddings.pkl")

print("\nFeature Engineering Completed Successfully!")