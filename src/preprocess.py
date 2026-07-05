import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load dataset
df = pd.read_csv("dataset/news_dataset.csv")

print("=" * 60)
print("Missing Values Before Cleaning")
print("=" * 60)
print(df.isnull().sum())

# Fill missing values
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# Combine title and text
df["combined_text"] = df["title"] + " " + df["text"]

stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\\S+|www\\S+", "", text)

    # Remove HTML
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation and numbers
    text = re.sub(r"[^a-zA-Z\\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\\s+", " ", text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Clean combined text
df["clean_text"] = df["combined_text"].apply(clean_text)

print("\n")
print("=" * 60)
print("Sample Combined Text")
print("=" * 60)

print(df.loc[0, "combined_text"][:600])

print("\n")
print("=" * 60)
print("Sample Cleaned Text")
print("=" * 60)

print(df.loc[0, "clean_text"][:600])

print("\n")
print("=" * 60)
print("Missing Values After Cleaning")
print("=" * 60)

print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(
    "dataset/clean_news_dataset.csv",
    index=False
)

print("\nClean dataset saved successfully!")