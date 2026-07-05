import streamlit as st
import pandas as pd
from pathlib import Path


def show():

    st.header("📊 Dataset Analytics")

    df = pd.read_csv("dataset/clean_news_dataset.csv")

    total = len(df)
    fake = len(df[df["label"] == 1])
    real = len(df[df["label"] == 0])

    c1, c2, c3 = st.columns(3)

    c1.metric("📰 Total Articles", f"{total:,}")
    c2.metric("❌ Fake News", f"{fake:,}")
    c3.metric("✅ Real News", f"{real:,}")

    st.markdown("---")

    st.subheader("Dataset Distribution")

    chart_path = Path("images/eda/class_distribution.png")

    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)
    else:
        st.warning("class_distribution.png not found.")

    st.markdown("---")

    st.subheader("Word Clouds")

    left, right = st.columns(2)

    fake_cloud = Path("images/eda/fake_wordcloud.png")
    real_cloud = Path("images/eda/real_wordcloud.png")

    with left:

        st.markdown("### ❌ Fake News")

        if fake_cloud.exists():
            st.image(str(fake_cloud), use_container_width=True)
        else:
            st.warning("fake_wordcloud.png not found.")

    with right:

        st.markdown("### ✅ Real News")

        if real_cloud.exists():
            st.image(str(real_cloud), use_container_width=True)
        else:
            st.warning("real_wordcloud.png not found.")

    st.markdown("---")

    st.subheader("Dataset Information")

    info = pd.DataFrame({
        "Property": [
            "Total Samples",
            "Fake News",
            "Real News",
            "Features",
            "Classes"
        ],
        "Value": [
            total,
            fake,
            real,
            5000,
            2
        ]
    })

    st.dataframe(
        info,
        use_container_width=True,
        hide_index=True
    )