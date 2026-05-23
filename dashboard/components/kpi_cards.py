import streamlit as st


def render_kpi_cards(
    total_claims: int,
    high_risk_claims: int,
    avg_denial_risk: float,
    critical_claims: int
):

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Claims",
            f"{total_claims:,}"
        )

    with c2:
        st.metric(
            "High Risk Claims",
            high_risk_claims,
            delta_color="inverse"
        )

    with c3:
        st.metric(
            "Average Denial Risk",
            f"{avg_denial_risk:.1f}%"
        )

    with c4:
        st.metric(
            "Critical Claims",
            critical_claims,
            delta_color="inverse"
        )