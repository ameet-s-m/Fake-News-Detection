import streamlit as st


def show():

    st.header("ℹ️ About Project")

    st.markdown("""
## AI Fake News Detection System

This application detects whether a news article is **Real** or **Fake**
using Machine Learning and Natural Language Processing techniques.

---

## Objective

The objective of this project is to automatically classify online news
articles as **Real** or **Fake** using supervised machine learning
algorithms.

---

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Text Preprocessing
4. Feature Extraction (TF-IDF)
5. Model Training
6. Model Evaluation
7. Prediction

---

## Algorithms Used

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest
- Neural Network (MLPClassifier)

---

## Feature Extraction

- Bag of Words
- TF-IDF

(Random Forest + TF-IDF was selected as the final model.)

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Dataset

Fake and Real News Dataset

Total Articles : **44,898**

Classes : **2**

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-Learn
- NLTK
- Streamlit
- Plotly

---

## Future Scope

- Deep Learning Models
- Transformer Models (BERT)
- Live News API Integration
- Multilingual Fake News Detection
""")