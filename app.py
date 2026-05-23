import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.title("Claim Denial Prevention Dashboard")

# --- Claims Data ---
st.header("Claims Data")

claims_res = requests.get(f"{API_URL}/claims")

if claims_res.status_code == 200:
    data = claims_res.json()
    df = pd.DataFrame(data["claims"])
    st.dataframe(df.head(50))
else:
    st.error("Failed to load claims data")

# --- Issues Summary ---
st.header("Data Issues Summary")

issues_res = requests.get(f"{API_URL}/issues")

if issues_res.status_code == 200:
    issues = issues_res.json()["missing_summary"]
    st.write(issues)
else:
    st.error("Failed to load issues")

# --- Claim-level Issues ---
st.header("Problematic Claims")

claim_issues_res = requests.get(f"{API_URL}/claim_issues")

if claim_issues_res.status_code == 200:
    issues_data = claim_issues_res.json()["claims"]
    st.write(issues_data[:10])
else:
    st.error("Failed to load claim issues")


st.header("📅 Claims History")

if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
    st.line_chart(df.groupby("date").size())





st.header("👨‍⚕️ Provider Activity")

if "provider_id" in df.columns:
    provider_counts = df["provider_id"].value_counts()
    st.bar_chart(provider_counts)


st.header("💰 Claim Amount Trend")

if "billed_amount" in df.columns:
    df["billed_amount"] = pd.to_numeric(df["billed_amount"], errors="coerce")
    st.line_chart(df["billed_amount"])