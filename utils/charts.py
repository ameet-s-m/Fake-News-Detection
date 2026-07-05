import pandas as pd
import matplotlib.pyplot as plt


def accuracy_chart():

    df = pd.read_csv("reports/model_results.csv")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(df["Model"], df["Accuracy"], color="#2563eb")
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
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

    return fig