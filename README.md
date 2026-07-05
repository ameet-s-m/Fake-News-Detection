# AI-Powered Fake News Detection Using Text Classification

A complete, end-to-end Machine Learning and NLP system designed to classify news articles as **Real** or **Fake**. This project implements data preprocessing, hybrid feature extraction (Bag of Words, TF-IDF, and Latent Semantic Embeddings), and parallel model training to benchmark and compare four classifiers: KNN, Logistic Regression, Random Forest, and a Neural Network. The system is deployed via an interactive **Streamlit dashboard** for real-time article verification.

---

## 🚀 Key Features

*   **Linguistic Preprocessing:** Sanitizes raw news articles by lowercasing, stripping URLs/HTML tags, removing non-alphabetic punctuation, and filtering out high-frequency stopwords.
*   **Multi-Representation Feature Engineering:**
    *   *Bag of Words (BoW):* Counts standard token occurrences (5,000 max features).
    *   *TF-IDF Vectorization:* Computes relative word weightings across the corpus.
    *   *Semantic Embeddings:* Uses Truncated Singular Value Decomposition (SVD) to project high-dimensional text vectors into a dense, low-dimensional semantic space (300 components).
*   **Interactive Streamlit Dashboard (`app.py`):**
    *   *Home:* Project introduction, overview of data balance, and objectives.
    *   *Detect News:* A live testing area where users can paste article title/body to check for veracity and check formatting indicators.
    *   *Analytics:* Exploratory Data Analysis, word clouds, and text length distributions.
    *   *Models:* Displays comparative benchmarks and confusion matrices.
    *   *History:* Session-based prediction logs.
*   **Jupyter Notebook:** Ready-to-run Jupyter notebook detailing the whole pipeline from loading raw data to plotting validation metrics.

---

## 📂 Project Architecture

```
Fake-News-Detection/
│
├── dataset/                  # Labeled corpus files (fake.csv and true.csv)
│
├── models/                   # Serialized vectorizers & trained classifiers
│   ├── trained_models/       # TF-IDF models (Logistic Reg, KNN, Random Forest, MLP)
│   ├── trained_models_embeddings/ # Dense Semantic Embeddings models
│   ├── bow_vectorizer.pkl    # Fits CountVectorizer (5,000 features)
│   ├── tfidf_vectorizer.pkl  # Fits TfidfVectorizer (5,000 features)
│   └── embedding_model.pkl   # Fits TruncatedSVD dimensionality reduction
│
├── src/                      # Source pipeline files
│   ├── data_loader.py        # Dataset merger & column mapping
│   ├── preprocess.py         # Cleaning preprocessor
│   ├── feature_engineering.py# Fits BoW, TF-IDF, and SVD embeddings
│   ├── train_models.py       # Fits classifiers concurrently
│   └── evaluate_models.py    # Computes scores & confusion matrices
│
├── components/               # Streamlit page modules
│   ├── home.py, predict.py, analytics.py, models.py, history_page.py, about.py
│   └── navbar.py             # Shared styling component
│
├── images/                   # Dashboard images & figures
│   └── evaluation/           # Saved confusion matrix charts
│
├── reports/                  # Pipeline reports
│   └── model_results.csv     # Metrics benchmark CSV
│
├── app.py                    # Main Streamlit entrance script
├── requirements.txt          # Python dependencies list
└── README.md                 # Project documentation
```

---

## 📈 Trained Model Benchmarks

Models are fit on an 80/20 train/test stratified split of the **44,898 news article corpus**:

### TF-IDF Models
*   **Neural Network (MLP):** ~98.9% accuracy
*   **Random Forest:** ~98.3% accuracy
*   **Logistic Regression:** ~97.9% accuracy
*   **KNN:** ~83.1% accuracy

---

## ⚙️ How to Run the Application

### 1. Set Up Environment
Create a virtual environment and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
Launch the interactive application locally:
```bash
streamlit run app.py
```
This will start the local server (typically at `http://localhost:8501`) and automatically open the interface in your default browser.

### 3. Pipeline Execution (Optional)
To run the full model building pipeline from raw data to model saving:
1. Combine datasets: `python src/data_loader.py`
2. Clean text: `python src/preprocess.py`
3. Fit vectorizers & embeddings: `python src/feature_engineering.py`
4. Train models: `python src/train_models.py`
5. Generate reports & charts: `python src/evaluate_models.py`
