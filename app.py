import streamlit as st

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Load Custom CSS
# -----------------------------
from components.navbar import load_css

load_css()

# -----------------------------
# Import Components
# -----------------------------
from components import (
    home,
    predict,
    analytics,
    models,
    history_page,
    about,
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🤖 AI Fake News")
st.sidebar.caption("Machine Learning Based News Verification")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔍 Detect News",
        "📊 Analytics",
        "📈 Models",
        "📜 History",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
**Best Model**

🌲 Random Forest

**Feature Extraction**

TF-IDF

**Dataset**

44,898 News Articles
"""
)

st.sidebar.markdown("---")
st.sidebar.caption("Version 1.0")

# -----------------------------
# Main Page Routing
# -----------------------------
try:

    if page == "🏠 Home":
        home.show()

    elif page == "🔍 Detect News":
        predict.show()

    elif page == "📊 Analytics":
        analytics.show()

    elif page == "📈 Models":
        models.show()

    elif page == "📜 History":
        history_page.show()

    elif page == "ℹ️ About":
        about.show()

except FileNotFoundError as e:

    st.error("Required project file is missing.")
    st.exception(e)

except Exception as e:

    st.error("Unexpected error occurred.")
    st.exception(e)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.markdown(
    """
<div style='text-align:center;
padding:10px;
font-size:14px;
color:gray;'>

AI Fake News Detection System

Developed using
Python • Streamlit • Scikit-Learn • TF-IDF • Random Forest

</div>
""",
    unsafe_allow_html=True,
)