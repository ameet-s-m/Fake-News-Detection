import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load cleaned dataset
df = pd.read_csv("dataset/clean_news_dataset.csv")

# Fill any missing values
df["clean_text"] = df["clean_text"].fillna("").astype(str)

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(df.info())

print("\nShape:", df.shape)

print("\nLabel Counts:")
print(df["label"].value_counts())

# ======================================================
# Class Distribution
# ======================================================

plt.figure(figsize=(6, 4))

df["label"].value_counts().plot(kind="bar")

plt.title("Fake vs Real News")
plt.xlabel("Label")
plt.ylabel("Number of Articles")

plt.xticks([0, 1], ["Fake", "Real"])

plt.tight_layout()

plt.savefig("images/eda/class_distribution.png")

plt.close()

# ======================================================
# Fake News Word Cloud
# ======================================================

fake_text = " ".join(df[df["label"] == 1]["clean_text"])

fake_wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(fake_text)

plt.figure(figsize=(12, 6))
plt.imshow(fake_wordcloud)
plt.axis("off")
plt.title("Fake News Word Cloud")
plt.tight_layout()

plt.savefig("images/eda/fake_wordcloud.png")

plt.close()

# ======================================================
# Real News Word Cloud
# ======================================================

real_text = " ".join(df[df["label"] == 0]["clean_text"])

real_wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(real_text)

plt.figure(figsize=(12, 6))
plt.imshow(real_wordcloud)
plt.axis("off")
plt.title("Real News Word Cloud")
plt.tight_layout()

plt.savefig("images/eda/real_wordcloud.png")

plt.close()

print("\nEDA completed successfully!")
print("Images saved in images/eda/")