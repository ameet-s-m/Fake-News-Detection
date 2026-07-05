import streamlit as st

from utils.predictor import predict_news
from utils.history import add_prediction


def show():

    st.header("🔍 Detect Fake News")

    st.write(
        "Enter a news title and article content to classify it as **REAL** or **FAKE**."
    )

    title = st.text_input(
        "📰 News Title",
        placeholder="Enter the news headline..."
    )

    article = st.text_area(
        "📝 News Article",
        height=220,
        placeholder="Paste the complete news article here..."
    )

    col1, col2 = st.columns([3, 1])

    with col1:

        predict = st.button(
            "🚀 Detect News",
            use_container_width=True
        )

    with col2:

        clear = st.button(
            "🗑 Clear",
            use_container_width=True
        )

    if clear:

        st.rerun()

    if predict:

        if title.strip() == "" or article.strip() == "":

            st.warning("Please enter both the title and article.")

            return

        with st.spinner("Analyzing Article..."):

            result = predict_news(title, article)

        prediction = result["prediction"]

        confidence = result["confidence"]

        probability = result["probability"]

        add_prediction(
            title,
            prediction,
            confidence
        )

        st.markdown("---")

        if prediction == "REAL NEWS":

            st.markdown(
                f"""
<div class="result-real">

✅ REAL NEWS

</div>
""",
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                f"""
<div class="result-fake">

❌ FAKE NEWS

</div>
""",
                unsafe_allow_html=True,
            )

        st.write("")

        st.subheader("Confidence")

        st.progress(confidence / 100)

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        fake_probability = probability[1] * 100

        real_probability = probability[0] * 100

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "🟢 Real News Probability",
                f"{real_probability:.2f}%"
            )

        with c2:

            st.metric(
                "🔴 Fake News Probability",
                f"{fake_probability:.2f}%"
            )

        st.markdown("---")

        st.subheader("Model Information")

        st.success("Model : Ensemble (KNN + Random Forest + Neural Net)")

        st.success("Feature Extraction : TF-IDF")

        st.success("Dataset : Fake & Real News Dataset")