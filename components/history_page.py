import streamlit as st

from utils.history import (
    get_history,
    clear_history
)

from utils.export import (
    dataframe_to_csv
)


def show():

    st.header("📜 Prediction History")

    history = get_history()

    if history.empty:

        st.info("No predictions have been made yet.")

        return

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    csv = dataframe_to_csv(history)

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(

            label="📥 Download CSV",

            data=csv,

            file_name="prediction_history.csv",

            mime="text/csv",

            use_container_width=True

        )

    with c2:

        if st.button(

            "🗑 Clear History",

            use_container_width=True

        ):

            clear_history()

            st.success("History Cleared Successfully")

            st.rerun()