import streamlit as st


def inject_enterprise_css():

    st.markdown(
        """
        <style>

        .stApp {
            background-color: #080c12;
            color: white;
        }

        .block-container {
            padding-top: 1rem;
        }

        div[data-testid="metric-container"] {

            background: #111c2e;

            border: 1px solid #1e3050;

            padding: 20px;

            border-radius: 14px;

            box-shadow:
                0 4px 20px rgba(0,0,0,0.4);
        }

        div[data-testid="metric-container"] label {

            color: #7a9bb5 !important;

            font-size: 14px;
        }

        div[data-testid="metric-container"] div {

            color: white !important;
        }

        .stSidebar {

            background-color: #0d1520;
        }

        </style>
        """,
        unsafe_allow_html=True
    )