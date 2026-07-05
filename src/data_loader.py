import pandas as pd

# Load datasets
fake_df = pd.read_csv("dataset/fake.csv")
true_df = pd.read_csv("dataset/true.csv")

# Add labels
fake_df["label"] = 1
true_df["label"] = 0

# Combine datasets
news_df = pd.concat([fake_df, true_df], ignore_index=True)

# Shuffle the dataset
news_df = news_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Display information
print("=" * 60)
print("Combined Dataset")
print("=" * 60)

print(news_df.head())

print("\nShape:", news_df.shape)

print("\nColumns:")
print(news_df.columns.tolist())

print("\nLabel Distribution:")
print(news_df["label"].value_counts())

# Check missing values
print("\nMissing Values:")
print(news_df.isnull().sum())

# Save dataset
news_df.to_csv("dataset/news_dataset.csv", index=False)

print("\nDataset saved successfully!")