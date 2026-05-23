import pandas as pd
import plotly.express as px
import streamlit as st


def render_analytics_dashboard(csv_path):

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------

    try:

        df = pd.read_csv(csv_path)

    except Exception as e:

        st.error(f"Error loading analytics data: {e}")

        return

    st.subheader("📊 Analytics Dashboard")

    # ---------------------------------------------------------
    # Create Risk Score Column
    # ---------------------------------------------------------

    # Your dataset does not contain denial_probability
    # So we use warning_severity_score instead

    if "warning_severity_score" in df.columns:

        df["risk_score"] = df["warning_severity_score"]

    else:

        st.warning(
            "warning_severity_score column not found."
        )

        return

    # ---------------------------------------------------------
    # Denial Trend Line Chart
    # ---------------------------------------------------------

    st.markdown("### 📈 Denial Trend")

    if "claim_month" in df.columns:

        trend_df = (

            df.groupby("claim_month")
            .size()
            .reset_index(name="claims")
        )

        fig1 = px.line(

            trend_df,

            x="claim_month",

            y="claims",

            markers=True,

            title="Monthly Claim Trend"
        )

        fig1.update_layout(

            template="plotly_dark",

            paper_bgcolor="#111827",

            plot_bgcolor="#111827",

            font=dict(color="white"),
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    # ---------------------------------------------------------
    # Missing Field Distribution
    # ---------------------------------------------------------

    st.markdown("### 🥧 Missing Field Distribution")

    missing_columns = [

        "diag_was_missing",

        "proc_was_missing",

        "provider_was_missing",

        "amount_was_missing"
    ]

    available_missing_cols = [

        col for col in missing_columns
        if col in df.columns
    ]

    if available_missing_cols:

        missing_counts = {

            col: int(df[col].sum())
            for col in available_missing_cols
        }

        pie_df = pd.DataFrame({

            "category": list(missing_counts.keys()),

            "count": list(missing_counts.values())
        })

        fig2 = px.pie(

            pie_df,

            names="category",

            values="count",

            title="Missing Field Categories"
        )

        fig2.update_layout(

            template="plotly_dark",

            paper_bgcolor="#111827",

            plot_bgcolor="#111827",

            font=dict(color="white"),
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # ---------------------------------------------------------
    # Provider Risk Chart
    # ---------------------------------------------------------

    st.markdown("### 🏥 Provider Risk")

    if "provider_id" in df.columns:

        provider_df = (

            df.groupby("provider_id")[
                "risk_score"
            ]
            .mean()
            .reset_index()
        )

        provider_df = provider_df.sort_values(

            by="risk_score",

            ascending=False
        ).head(10)

        fig3 = px.bar(

            provider_df,

            x="provider_id",

            y="risk_score",

            title="Top High-Risk Providers"
        )

        fig3.update_layout(

            template="plotly_dark",

            paper_bgcolor="#111827",

            plot_bgcolor="#111827",

            font=dict(color="white"),
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    # ---------------------------------------------------------
    # Severity Distribution Histogram
    # ---------------------------------------------------------

    st.markdown("### ⚠ Claim Severity Distribution")

    fig4 = px.histogram(

        df,

        x="risk_score",

        nbins=20,

        title="Risk Score Distribution"
    )

    fig4.update_layout(

        template="plotly_dark",

        paper_bgcolor="#111827",

        plot_bgcolor="#111827",

        font=dict(color="white"),
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )