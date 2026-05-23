"""
auth.py
========

Enterprise-Style Role-Based Authentication
Healthcare Claim Denial Prevention System
"""

import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Load Users
# ---------------------------------------------------------

USERS_PATH = "data/security/users.csv"

USERS_DF = pd.read_csv(
    USERS_PATH
)

# ---------------------------------------------------------
# Login
# ---------------------------------------------------------

def login():

    st.markdown(
        "# 🔐 Secure Login"
    )

    st.markdown(
        "Healthcare Claim AI Platform"
    )

    username = st.text_input(
        "Username"
    )

    password = st.text_input(
        "Password",
        type="password"
    )

    login_btn = st.button(
        "Login",
        type="primary"
    )

    if login_btn:

        # -------------------------------------------------
        # Find User
        # -------------------------------------------------

        user_row = USERS_DF[
            USERS_DF["username"] == username
        ]

        # -------------------------------------------------
        # Validate User
        # -------------------------------------------------

        if not user_row.empty:

            stored_password = (
                user_row.iloc[0]["password"]
            )

            if stored_password == password:

                st.session_state[
                    "authenticated"
                ] = True

                st.session_state[
                    "username"
                ] = username

                st.session_state[
                    "role"
                ] = user_row.iloc[0]["role"]

                st.session_state[
                    "department"
                ] = user_row.iloc[0][
                    "department"
                ]

                st.success(
                    "Login successful"
                )

                st.rerun()

        st.error(
            "Invalid username or password"
        )

# ---------------------------------------------------------
# Logout
# ---------------------------------------------------------

def logout():

    st.session_state[
        "authenticated"
    ] = False

    st.session_state[
        "username"
    ] = None

    st.session_state[
        "role"
    ] = None

    st.session_state[
        "department"
    ] = None

    st.rerun()