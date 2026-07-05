import streamlit as st
import config


def show():

    st.markdown("""
    <div class="hero">
        <h1>🤖 AI Fake News Detection System</h1>
        <p>
        Detect Fake News using Machine Learning,
        Natural Language Processing and TF-IDF.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "📰 Articles",
            f"{config.DATASET_SIZE:,}"
        )

    with c2:
        st.metric(
            "🤖 Models",
            len(config.MODELS)
        )

    with c3:
        st.metric(
            "🏆 Best Model",
            config.PRIMARY_MODEL
        )

    with c4:
        st.metric(
            "🎯 Accuracy",
            f"{config.MODEL_ACCURACY['Random Forest']}%"
        )

    st.markdown("---")

    left, right = st.columns([2, 1])

    with left:

        st.subheader("📌 Project Overview")

        st.write("""
This project detects whether a news article is **Real** or **Fake**
using Natural Language Processing and Machine Learning.

### Machine Learning Pipeline

1. Data Collection
2. Data Preprocessing
3. Text Cleaning
4. TF-IDF Feature Extraction
5. Model Training
6. Model Evaluation
7. Prediction
""")

        st.success(
            "✔ Best Performing Model : Random Forest (99.84%)"
        )

    with right:

        st.subheader("📊 Dataset")

        st.info(f"Articles\n\n{config.DATASET_SIZE:,}")

        st.info("Classes\n\n2")

        st.info("Vectorizer\n\nTF-IDF")

        st.info("Algorithms\n\n4")

    st.markdown("---")

    st.subheader("🛠 Technology Stack")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("✅ Python")
        st.write("✅ Pandas")
        st.write("✅ NumPy")

    with col2:
        st.write("✅ Scikit-Learn")
        st.write("✅ NLTK")
        st.write("✅ Joblib")

    with col3:
        st.write("✅ Streamlit")
        st.write("✅ Plotly")
        st.write("✅ Matplotlib")