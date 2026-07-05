import streamlit as st
import pandas as pd
from datetime import datetime


def initialize_history():
    """
    Initialize prediction history in Streamlit session state.
    """
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []


def add_prediction(title, prediction, confidence):
    """
    Add a prediction to history.
    """

    initialize_history()

    st.session_state.prediction_history.append(
        {
            "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Title": title,
            "Prediction": prediction,
            "Confidence (%)": round(confidence, 2)
        }
    )


def get_history():
    """
    Return prediction history as DataFrame.
    """

    initialize_history()

    return pd.DataFrame(st.session_state.prediction_history)


def clear_history():
    """
    Clear all prediction history.
    """

    st.session_state.prediction_history = []