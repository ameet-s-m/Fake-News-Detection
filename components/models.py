import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


def show():

    st.header("📈 Model Performance Comparison")

    df = pd.read_csv("reports/model_results.csv")

    st.subheader("Performance Summary")

    st.dataframe(
        df.style.highlight_max(
            subset=["Accuracy"],
            color="#90EE90"
        ),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(df["Model"], df["Accuracy"], color="#2563eb")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Machine Learning Model")
    ax.set_title("Accuracy Comparison of ML Models")
    ax.set_ylim(0, max(df["Accuracy"]) * 1.1)
    ax.tick_params(axis="x", rotation=15)

    for bar, value in zip(bars, df["Accuracy"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    st.pyplot(fig, clear_figure=True)

    st.markdown("---")

    st.subheader("Precision vs Recall")

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    width = 0.35
    index = range(len(df))
    ax2.bar([i - width / 2 for i in index], df["Precision"], width=width, label="Precision", color="#16a34a")
    ax2.bar([i + width / 2 for i in index], df["Recall"], width=width, label="Recall", color="#dc2626")
    ax2.set_xticks(list(index))
    ax2.set_xticklabels(df["Model"], rotation=15)
    ax2.set_ylabel("Score")
    ax2.set_title("Precision vs Recall")
    ax2.legend()
    ax2.set_ylim(0, 1.05)

    st.pyplot(fig2, clear_figure=True)

    st.markdown("---")

    st.subheader("F1 Score")

    fig3, ax3 = plt.subplots(figsize=(10, 4.5))
    ax3.plot(df["Model"], df["F1 Score"], marker="o", color="#0f766e")
    ax3.set_xlabel("Machine Learning Model")
    ax3.set_ylabel("F1 Score")
    ax3.set_title("F1 Score by Model")
    ax3.set_ylim(0, 1.05)
    ax3.tick_params(axis="x", rotation=15)

    st.pyplot(fig3, clear_figure=True)

    st.success(
        "🏆 Best Performing Model : Random Forest (99.84% Accuracy)"
    )