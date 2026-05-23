"""
dashboard/app.py
================
Healthcare Claim Denial Prevention System — Streamlit Dashboard
Week 8 — Enterprise UI Foundation

Architecture:
  Gold Layer → ML Pipeline → Agent → THIS DASHBOARD
                                         ↑
                              Billing team triage interface

Design philosophy:
  Dark clinical-grade UI with precise information hierarchy.
  Every panel maps to one specific output of the agent pipeline.
  Zero hardcoded values — all content flows from run_agent_pipeline().
"""

import sys
import time
from pathlib import Path

from dashboard.auth import (
    login,
    logout
)

import streamlit as st

# ── Page config must be the very first Streamlit call ────────────────────
st.set_page_config(
    page_title="ClaimGuard AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Path bootstrap ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ===========================================================================
# STYLING — dark clinical theme
# ===========================================================================

def _inject_css() -> None:
    """
    Inject the complete design system as a single CSS block.

    Design language: "Clinical Command Center"
      - Near-black background with blue-tinted surfaces
      - Cyan/teal primary accent (medical instrument aesthetic)
      - Amber for warnings, crimson for high-risk, emerald for safe
      - IBM Plex Mono for data values (monospaced precision)
      - IBM Plex Sans for prose (clean legibility)
    """
    st.markdown(
        """
        <style>
        /* ── Google Fonts ── */
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Sans+Condensed:wght@600;700&display=swap');

        /* ── Design tokens ── */
        :root {
            --bg-base:        #080c12;
            --bg-surface:     #0d1520;
            --bg-card:        #111c2e;
            --bg-card-hover:  #162236;
            --bg-input:       #0a1220;
            --border-subtle:  #1e3050;
            --border-active:  #1e5080;

            --accent-cyan:    #00c8d4;
            --accent-cyan-dim:#00a0aa;
            --accent-blue:    #2196f3;

            --risk-critical:  #ff3b55;
            --risk-high:      #ff6b35;
            --risk-medium:    #f5a623;
            --risk-low:       #00d084;
            --risk-clean:     #34d399;

            --text-primary:   #e8f4ff;
            --text-secondary: #7a9bb5;
            --text-muted:     #3d5a73;
            --text-data:      #00c8d4;

            --font-ui:        'IBM Plex Sans', sans-serif;
            --font-mono:      'IBM Plex Mono', monospace;
            --font-display:   'IBM Plex Sans Condensed', sans-serif;

            --radius-sm:  4px;
            --radius-md:  8px;
            --radius-lg:  12px;
            --shadow-card: 0 4px 24px rgba(0,0,0,0.5);
        }

        /* ── Base reset ── */
        .stApp {
            background-color: var(--bg-base);
            font-family: var(--font-ui);
            color: var(--text-primary);
        }

        /* ── Hide Streamlit chrome ── */
        #MainMenu, footer, header { visibility: hidden; }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: var(--bg-surface);
            border-right: 1px solid var(--border-subtle);
        }
        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3 {
            color: var(--text-primary);
        }

        /* ── Inputs ── */
        .stTextInput > div > div > input {
            background:    var(--bg-input) !important;
            border:        1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color:         var(--text-primary) !important;
            font-family:   var(--font-mono) !important;
            font-size:     1rem !important;
            padding:       0.65rem 1rem !important;
            letter-spacing: 0.05em;
        }
        .stTextInput > div > div > input:focus {
            border-color: var(--accent-cyan) !important;
            box-shadow: 0 0 0 2px rgba(0,200,212,0.15) !important;
        }
        .stTextInput label {
            color: var(--text-secondary) !important;
            font-size: 0.75rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }

        /* ── Primary button ── */
        .stButton > button[kind="primary"] {
            background:    linear-gradient(135deg, #006878, #00c8d4) !important;
            border:        none !important;
            border-radius: var(--radius-md) !important;
            color:         #000 !important;
            font-family:   var(--font-display) !important;
            font-size:     0.9rem !important;
            font-weight:   700 !important;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding:       0.65rem 2rem !important;
            width:         100% !important;
            transition:    all 0.2s ease;
        }
        .stButton > button[kind="primary"]:hover {
            opacity: 0.88;
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(0,200,212,0.35);
        }
        .stButton > button[kind="primary"]:active {
            transform: translateY(0);
        }

        /* ── Secondary button ── */
        .stButton > button[kind="secondary"] {
            background:    transparent !important;
            border:        1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color:         var(--text-secondary) !important;
            font-family:   var(--font-ui) !important;
            font-size:     0.8rem !important;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.45rem 1rem !important;
            width: 100% !important;
            transition: all 0.2s ease;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: var(--accent-cyan) !important;
            color: var(--accent-cyan) !important;
        }

        /* ── Selectbox / Radio ── */
        .stSelectbox label, .stRadio label {
            color: var(--text-secondary) !important;
            font-size: 0.75rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .stSelectbox > div > div {
            background: var(--bg-input) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color: var(--text-primary) !important;
        }

        /* ── Divider ── */
        hr { border-color: var(--border-subtle) !important; }

        /* ── Spinner ── */
        .stSpinner > div { border-top-color: var(--accent-cyan) !important; }

        /* ── Scrollbar ── */
        ::-webkit-scrollbar { width: 5px; }
        ::-webkit-scrollbar-track { background: var(--bg-surface); }
        ::-webkit-scrollbar-thumb { background: var(--border-subtle); border-radius: 10px; }

        /* ── Custom component classes ── */

        .cg-topbar {
            display: flex;
            align-items: center;
            gap: 1rem;
            padding: 1rem 1.5rem;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            margin-bottom: 1.5rem;
        }
        .cg-topbar-logo {
            font-family: var(--font-display);
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--accent-cyan);
            letter-spacing: -0.01em;
        }
        .cg-topbar-sub {
            font-size: 0.7rem;
            color: var(--text-muted);
            font-family: var(--font-mono);
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .cg-topbar-badge {
            margin-left: auto;
            background: rgba(0,200,212,0.1);
            border: 1px solid rgba(0,200,212,0.3);
            border-radius: 20px;
            padding: 0.25rem 0.75rem;
            font-size: 0.65rem;
            font-family: var(--font-mono);
            color: var(--accent-cyan);
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }

        /* ── Metric card ── */
        .cg-metric {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 1.25rem 1.5rem;
            position: relative;
            overflow: hidden;
        }
        .cg-metric::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
        }
        .cg-metric.critical::before { background: var(--risk-critical); }
        .cg-metric.high::before     { background: var(--risk-high); }
        .cg-metric.medium::before   { background: var(--risk-medium); }
        .cg-metric.low::before      { background: var(--risk-low); }
        .cg-metric.clean::before    { background: var(--risk-clean); }
        .cg-metric.neutral::before  { background: var(--accent-cyan); }

        .cg-metric-label {
            font-size: 0.65rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 0.5rem;
            font-family: var(--font-mono);
        }
        .cg-metric-value {
            font-family: var(--font-mono);
            font-size: 2rem;
            font-weight: 600;
            line-height: 1;
            color: var(--text-primary);
        }
        .cg-metric-value.critical { color: var(--risk-critical); }
        .cg-metric-value.high     { color: var(--risk-high); }
        .cg-metric-value.medium   { color: var(--risk-medium); }
        .cg-metric-value.low      { color: var(--risk-low); }
        .cg-metric-value.clean    { color: var(--risk-clean); }
        .cg-metric-sub {
            font-size: 0.72rem;
            color: var(--text-secondary);
            margin-top: 0.35rem;
            font-family: var(--font-ui);
        }

        /* ── Section card ── */
        .cg-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
            box-shadow: var(--shadow-card);
        }
        .cg-card-title {
            font-family: var(--font-display);
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .cg-card-title-accent {
            width: 12px; height: 2px;
            background: var(--accent-cyan);
            display: inline-block;
        }

        /* ── Risk gauge bar ── */
        .cg-gauge-track {
            background: var(--bg-base);
            border-radius: 99px;
            height: 10px;
            width: 100%;
            margin: 0.75rem 0 0.4rem;
            overflow: hidden;
            border: 1px solid var(--border-subtle);
        }
        .cg-gauge-fill {
            height: 100%;
            border-radius: 99px;
            transition: width 0.6s ease;
        }
        .cg-gauge-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.6rem;
            color: var(--text-muted);
            font-family: var(--font-mono);
            letter-spacing: 0.06em;
        }

        /* ── Warning pill ── */
        .cg-pill {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 99px;
            font-size: 0.68rem;
            font-weight: 600;
            font-family: var(--font-mono);
            letter-spacing: 0.06em;
            margin: 0.2rem 0.2rem 0.2rem 0;
        }
        .cg-pill.high     { background: rgba(255,59,85,0.15);  color: var(--risk-critical); border: 1px solid rgba(255,59,85,0.3); }
        .cg-pill.medium   { background: rgba(245,166,35,0.15); color: var(--risk-medium);   border: 1px solid rgba(245,166,35,0.3); }
        .cg-pill.low      { background: rgba(0,208,132,0.12);  color: var(--risk-low);      border: 1px solid rgba(0,208,132,0.3); }

        /* ── Warning row ── */
        .cg-warning-row {
            padding: 0.8rem 1rem;
            border-radius: var(--radius-md);
            margin-bottom: 0.5rem;
            border-left: 3px solid transparent;
            background: rgba(255,255,255,0.025);
        }
        .cg-warning-row.HIGH   { border-left-color: var(--risk-critical); }
        .cg-warning-row.MEDIUM { border-left-color: var(--risk-medium); }
        .cg-warning-row.LOW    { border-left-color: var(--risk-low); }
        .cg-warning-code {
            font-family: var(--font-mono);
            font-size: 0.7rem;
            color: var(--text-muted);
            letter-spacing: 0.08em;
        }
        .cg-warning-type {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 0.15rem 0;
        }
        .cg-warning-reason {
            font-size: 0.78rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }
        .cg-warning-fix {
            font-size: 0.73rem;
            color: var(--accent-cyan-dim);
            margin-top: 0.3rem;
            font-style: italic;
        }

        /* ── Reason tag ── */
        .cg-reason {
            display: flex;
            align-items: flex-start;
            gap: 0.6rem;
            padding: 0.65rem 0;
            border-bottom: 1px solid var(--border-subtle);
        }
        .cg-reason:last-child { border-bottom: none; }
        .cg-reason-icon {
            font-size: 0.9rem;
            flex-shrink: 0;
            margin-top: 0.05rem;
        }
        .cg-reason-text {
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.5;
        }

        /* ── Policy block ── */
        .cg-policy-source {
            font-family: var(--font-mono);
            font-size: 0.68rem;
            color: var(--text-muted);
            letter-spacing: 0.1em;
            margin-bottom: 0.5rem;
        }
        .cg-policy-text {
            font-size: 0.84rem;
            color: var(--text-secondary);
            line-height: 1.65;
            border-left: 2px solid var(--accent-cyan-dim);
            padding-left: 0.9rem;
        }
        .cg-policy-score {
            font-family: var(--font-mono);
            font-size: 0.65rem;
            color: var(--text-muted);
            margin-top: 0.4rem;
        }

        /* ── Recommendation card ── */
        .cg-rec {
            padding: 0.9rem 1rem;
            border-radius: var(--radius-md);
            margin-bottom: 0.5rem;
            background: rgba(0,200,212,0.04);
            border: 1px solid rgba(0,200,212,0.12);
        }
        .cg-rec-priority {
            font-family: var(--font-mono);
            font-size: 0.62rem;
            color: var(--accent-cyan);
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }
        .cg-rec-action {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.25rem;
        }
        .cg-rec-detail {
            font-size: 0.77rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }

        /* ── Priority badge (large) ── */
        .cg-priority-badge {
            display: inline-block;
            padding: 0.5rem 1.2rem;
            border-radius: var(--radius-md);
            font-family: var(--font-display);
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .cg-priority-badge.CRITICAL { background: rgba(255,59,85,0.2);  color: var(--risk-critical); border: 1px solid rgba(255,59,85,0.4); }
        .cg-priority-badge.HIGH     { background: rgba(255,107,53,0.2); color: var(--risk-high);     border: 1px solid rgba(255,107,53,0.4); }
        .cg-priority-badge.MEDIUM   { background: rgba(245,166,35,0.2); color: var(--risk-medium);   border: 1px solid rgba(245,166,35,0.4); }
        .cg-priority-badge.LOW      { background: rgba(0,208,132,0.15); color: var(--risk-low);      border: 1px solid rgba(0,208,132,0.35); }

        /* ── Empty / idle state ── */
        .cg-idle {
            text-align: center;
            padding: 4rem 2rem;
            color: var(--text-muted);
        }
        .cg-idle-icon { font-size: 2.5rem; margin-bottom: 1rem; opacity: 0.4; }
        .cg-idle-text {
            font-family: var(--font-mono);
            font-size: 0.78rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }

        /* ── Claim metadata table ── */
        .cg-meta-table { width: 100%; border-collapse: collapse; }
        .cg-meta-table td {
            padding: 0.45rem 0;
            font-size: 0.8rem;
            border-bottom: 1px solid var(--border-subtle);
            vertical-align: top;
        }
        .cg-meta-table tr:last-child td { border-bottom: none; }
        .cg-meta-table td:first-child {
            color: var(--text-muted);
            font-family: var(--font-mono);
            font-size: 0.68rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            width: 45%;
            padding-right: 1rem;
        }
        .cg-meta-table td:last-child {
            color: var(--text-primary);
            font-family: var(--font-mono);
        }

        /* ── Sidebar nav ── */
        .cg-nav-item {
            padding: 0.55rem 0.9rem;
            border-radius: var(--radius-md);
            font-size: 0.82rem;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.15s ease;
            margin-bottom: 0.2rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }
        .cg-nav-item:hover { background: rgba(0,200,212,0.06); color: var(--text-primary); }
        .cg-nav-item.active {
            background: rgba(0,200,212,0.1);
            color: var(--accent-cyan);
            font-weight: 600;
            border-left: 2px solid var(--accent-cyan);
        }

        .cg-section-header {
            font-family: var(--font-mono);
            font-size: 0.6rem;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: var(--text-muted);
            padding: 1.2rem 0.9rem 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# AGENT PIPELINE BRIDGE
# ===========================================================================

def _load_pipeline():

    """
    Load real backend pipeline.
    Fallback to mock pipeline if backend fails.
    """

    try:

        from rag.rag_pipeline import run_agent_pipeline

        return run_agent_pipeline

    except Exception as e:

        st.error(
            f"Pipeline loading failed: {e}"
        )

        return _mock_pipeline


def _mock_pipeline(claim_id: str) -> dict:
    """
    Deterministic mock agent output for dashboard development and demos.

    Returns the same structured contract that run_agent_pipeline() must
    produce. When the real backend is ready, this function becomes unreachable.

    Contract keys (all required for the dashboard to render fully):
      denial_probability  : float 0–1
      priority_level      : "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
      claim_metadata      : dict of raw claim fields
      validation_warnings : list of warning dicts
      explainability      : list of reason strings
      policy_results      : list of retrieved policy chunk dicts
      recommendations     : list of recommendation dicts
      processing_ms       : int (pipeline latency for status display)
    """
    import random
    rng = random.Random(hash(claim_id) % (2**31))

    # Vary output based on claim_id so different IDs give different results
    base_prob = rng.uniform(0.12, 0.92)

    prob = round(base_prob, 4)
    if prob >= 0.75:
        priority = "CRITICAL"
    elif prob >= 0.50:
        priority = "HIGH"
    elif prob >= 0.25:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    warnings = []
    if prob > 0.3:
        warnings.append({
            "issue_type": "CPT_ICD_MISMATCH",
            "error_code": "VAL_CLAIM_002",
            "severity": "MEDIUM",
            "reason": "Procedure code P200 is not a clinically valid match for diagnosis code D001. Valid procedures for D001 are P100 and P101.",
            "suggested_fix": "Review clinical documentation and update procedure code or diagnosis to ensure alignment.",
        })
    if prob > 0.55:
        warnings.append({
            "issue_type": "MISSING_REQUIRED_FIELD",
            "error_code": "VAL_CLAIM_003",
            "severity": "HIGH",
            "reason": "diagnosis_code is missing or empty on the submitted claim.",
            "suggested_fix": "Retrieve the ICD-10 diagnosis code from the source EHR system and resubmit.",
        })
    if prob > 0.78:
        warnings.append({
            "issue_type": "INVALID_BILLED_AMOUNT",
            "error_code": "VAL_CLAIM_004",
            "severity": "MEDIUM",
            "reason": f"Billed amount ${rng.randint(5000, 250000):,} exceeds the maximum threshold of $1,000,000.",
            "suggested_fix": "Verify the amount against the provider charge master before resubmission.",
        })

    reasons = [
        "CPT-ICD code pair mismatch detected — procedure not indicated for given diagnosis",
        f"Billed amount is {rng.uniform(1.4, 2.8):.1f}× the procedure average across peer providers",
        "Provider denial rate (historical 90-day) is above the 75th percentile",
        "Claim submitted {rng.randint(42, 89)} days after service — approaching timely-filing limit",
        f"Validation severity score: {round(prob * 12)} — above threshold of 3",
    ]
    selected_reasons = reasons[: max(2, int(prob * 5))]

    policy_results = [
        {
            "rank": 1,
            "score": round(rng.uniform(0.82, 0.97), 4),
            "filename": "authorization_policy.txt",
            "source": "data/policies/authorization_policy.txt",
            "text": (
                "Prior authorization is required for all MRI procedures. "
                "Requests must be submitted at least 72 hours before the scheduled procedure date. "
                "Failure to obtain prior authorization may result in claim denial."
            ),
        },
        {
            "rank": 2,
            "score": round(rng.uniform(0.60, 0.82), 4),
            "filename": "billing_guidelines.txt",
            "source": "data/policies/billing_guidelines.txt",
            "text": (
                "Claims must be submitted within 90 days of the service date. "
                "Late submissions will be denied regardless of clinical validity. "
                "Providers must verify claim status before resubmitting."
            ),
        },
    ]

    recommendations = []
    if warnings:
        recommendations.append({
            "priority": "IMMEDIATE",
            "action": "Resolve CPT-ICD code mismatch before submission",
            "detail": "Update procedure code to P100 or P101 to align with diagnosis D001, or revise the diagnosis code based on clinical documentation.",
        })
    if prob > 0.5:
        recommendations.append({
            "priority": "REQUIRED",
            "action": "Obtain prior authorization for MRI procedure",
            "detail": "Submit authorization request at least 72 hours before the procedure date per the payer authorization policy.",
        })
    recommendations.append({
        "priority": "RECOMMENDED",
        "action": "Verify provider enrollment status",
        "detail": "Confirm the rendering provider NPI is active and enrolled in the payer network to prevent automatic denial at adjudication.",
    })

    return {
        "denial_probability": prob,
        "priority_level": priority,
        "claim_metadata": {
            "claim_id":       claim_id,
            "patient_id":     f"PAT-{rng.randint(10000, 99999)}",
            "provider_id":    f"NPI{rng.randint(1000000, 9999999)}",
            "diagnosis_code": rng.choice(["D001", "D002", "D003", "", "D004"]),
            "procedure_code": rng.choice(["P100", "P200", "P300", "", "P101"]),
            "billed_amount":  f"${rng.randint(150, 48000):,}.00",
            "claim_date":     f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
        },
        "validation_warnings": warnings,
        "explainability": selected_reasons,
        "policy_results": policy_results,
        "recommendations": recommendations,
        "processing_ms": rng.randint(280, 1400),
    }


# ===========================================================================
# COMPONENT RENDERERS
# ===========================================================================

def _render_topbar() -> None:
    st.markdown(
        """
        <div class="cg-topbar">
            <div>
                <div class="cg-topbar-logo">⬡ ClaimGuard AI</div>
                <div class="cg-topbar-sub">Denial Prevention · Prediction Engine · v4.0</div>
            </div>
            <div class="cg-topbar-badge">● Live</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def _render_sidebar(
    available_claims: list[str]
) -> str:

    """
    Enterprise Sidebar
    """

    with st.sidebar:

        # ---------------------------------------------------------
        # Brand Header
        # ---------------------------------------------------------

        st.markdown(
            """
            <div style="padding: 0.5rem 0 1rem;">

                <div style="
                    font-family: var(--font-display);
                    font-size:1.1rem;
                    font-weight:700;
                    color: var(--accent-cyan);
                    letter-spacing:-0.01em;
                ">
                    ⬡ ClaimGuard AI
                </div>

                <div style="
                    font-size:0.6rem;
                    color: var(--text-muted);
                    font-family: var(--font-mono);
                    letter-spacing:0.12em;
                    text-transform:uppercase;
                    margin-top:0.2rem;
                ">
                    Healthcare Denial Prevention Platform
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------------------------------------------------
        # User Session
        # ---------------------------------------------------------

        st.markdown("---")

        st.markdown(
            f"""
            ### 👤 User Session

            **Username:**  
            {st.session_state['username']}

            **Role:**  
            {st.session_state['role']}

            **Department:**  
            {st.session_state['department']}
            """
        )

        # ---------------------------------------------------------
        # Navigation
        # ---------------------------------------------------------

        st.markdown(
            '<div class="cg-section-header">Navigation</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cg-nav-item active">
                🔍 Claim Analysis
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------------------------------------------------
        # Claim Input
        # ---------------------------------------------------------

        st.markdown(
            '<div class="cg-section-header">Claim Input</div>',
            unsafe_allow_html=True,
        )

        claim_id = st.text_input(
            "Claim ID",

            value=st.session_state.get(
                "last_claim_id",
                ""
            ),

            placeholder="e.g. C0001",

            key="claim_id_input",
        )

        # ---------------------------------------------------------
        # Quick Select
        # ---------------------------------------------------------

        if available_claims:

            st.caption("Quick Select")

            selected = st.selectbox(

                "Available Claims",

                options=["—"] + available_claims,

                index=0,

                key="quick_select",

                label_visibility="collapsed",
            )

            if selected != "—":

                claim_id = selected

        # ---------------------------------------------------------
        # Buttons
        # ---------------------------------------------------------

        st.markdown(
            "<div style='height:0.5rem'></div>",
            unsafe_allow_html=True
        )

        analyze_clicked = st.button(

            "▶ Analyze Claim",

            type="primary",

            key="analyze_btn",
        )

        clear_clicked = st.button(

            "↺ Clear",

            type="secondary",

            key="clear_btn",
        )

        # ---------------------------------------------------------
        # System Status
        # ---------------------------------------------------------

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown(
            '<div class="cg-section-header">System Status</div>',
            unsafe_allow_html=True,
        )

        status_items = [

            (
                "ML Model",
                "● Logistic Regression",
                "#00d084"
            ),

            (
                "Vector Store",
                "● FAISS Loaded",
                "#00d084"
            ),

            (
                "Validation",
                "● Rules Active",
                "#00d084"
            ),

            (
                "RAG Pipeline",
                "● Operational",
                "#00d084"
            ),
        ]
        for label, val, color in status_items:

         st.markdown(
            f"""
    <div style='display:flex; justify-content:space-between;
    padding:0.3rem 0;
    border-bottom:1px solid var(--border-subtle);'>

    <span style='color:var(--text-muted);
    font-size:0.68rem;
    font-family:var(--font-mono);'>
    {label}
    </span>

<span style='color:{color};
font-size:0.72rem;
font-family:var(--font-mono);'>
{val}
</span>

</div>
        """,
        unsafe_allow_html=True
    )

        

        # ---------------------------------------------------------
        # Logout
        # ---------------------------------------------------------

        st.markdown("<hr>", unsafe_allow_html=True)

        if st.button(

            "Logout",

            type="secondary",

            key="logout_btn"
        ):

            logout()

        # ---------------------------------------------------------
        # Trigger Analysis
        # ---------------------------------------------------------

        if analyze_clicked and claim_id.strip():

            st.session_state[
                "last_claim_id"
            ] = claim_id.strip()

            st.session_state[
                "trigger_analysis"
            ] = True

        if clear_clicked:

            st.session_state[
                "last_result"
            ] = None

            st.session_state[
                "last_claim_id"
            ] = ""

            st.rerun()

    return claim_id.strip()

def _render_idle_state() -> None:
    st.markdown(
        """
        <div class="cg-idle">
            <div class="cg-idle-icon">⬡</div>
            <div class="cg-idle-text">Enter a Claim ID and click Analyze</div>
            <div style="margin-top:0.6rem; font-size:0.7rem;
                        color: #2a3a4a; font-family: var(--font-mono);">
                Powered by XGBoost · FAISS RAG · Validation Engine
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _prob_to_css_class(prob: float) -> str:
    if prob >= 0.75:
        return "critical"
    elif prob >= 0.50:
        return "high"
    elif prob >= 0.25:
        return "medium"
    else:
        return "low"


def _gauge_color(prob: float) -> str:
    if prob >= 0.75:
        return "linear-gradient(90deg, #c0002a, #ff3b55)"
    elif prob >= 0.50:
        return "linear-gradient(90deg, #c04010, #ff6b35)"
    elif prob >= 0.25:
        return "linear-gradient(90deg, #b07010, #f5a623)"
    else:
        return "linear-gradient(90deg, #009050, #00d084)"


def _render_hero_metrics(result: dict) -> None:
    """Render the four top-line KPI cards."""
    prob     = result["denial_probability"]
    priority = result["priority_level"]
    n_warns  = len(result.get("validation_warnings", []))
    n_recs   = len(result.get("recommendations", []))
    css      = _prob_to_css_class(prob)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="cg-metric {css}">
                <div class="cg-metric-label">Denial Probability</div>
                <div class="cg-metric-value {css}">{prob*100:.1f}%</div>
                <div class="cg-gauge-track">
                    <div class="cg-gauge-fill"
                         style="width:{prob*100:.1f}%;
                                background:{_gauge_color(prob)};"></div>
                </div>
                <div class="cg-gauge-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        prio_css = priority.upper()
        st.markdown(
            f"""
            <div class="cg-metric neutral">
                <div class="cg-metric-label">Priority Level</div>
                <div style="margin-top:0.5rem;">
                    <span class="cg-priority-badge {prio_css}">{priority}</span>
                </div>
                <div class="cg-metric-sub" style="margin-top:0.6rem;">
                    Billing team action required
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        warn_css = "critical" if n_warns >= 3 else ("medium" if n_warns >= 1 else "clean")
        st.markdown(
            f"""
            <div class="cg-metric {warn_css}">
                <div class="cg-metric-label">Validation Warnings</div>
                <div class="cg-metric-value {warn_css}">{n_warns}</div>
                <div class="cg-metric-sub">
                    {"Issues require resolution" if n_warns else "All checks passed"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            f"""
            <div class="cg-metric neutral">
                <div class="cg-metric-label">Recommendations</div>
                <div class="cg-metric-value">{n_recs}</div>
                <div class="cg-metric-sub">
                    Action items generated
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_claim_metadata(metadata: dict) -> None:
    st.markdown(
        """
        <div class="cg-card">
            <div class="cg-card-title">
                <span class="cg-card-title-accent"></span>
                Claim Details
            </div>
        """,
        unsafe_allow_html=True,
    )
    rows = "".join(
        f"<tr><td>{k.replace('_', ' ').title()}</td><td>{v if v else '—'}</td></tr>"
        for k, v in metadata.items()
    )
    st.markdown(
        f'<table class="cg-meta-table">{rows}</table></div>',
        unsafe_allow_html=True,
    )

def _render_validation_warnings(warnings: list[dict]) -> None:
    if not warnings:
        st.markdown(
            """
            <div class="cg-card">
                <div class="cg-card-title">
                    <span class="cg-card-title-accent"></span>
                    Validation Warnings
                </div>
                <div style="color:var(--risk-clean); font-size:0.85rem;
                            font-family:var(--font-mono);">
                    ✓ &nbsp;No validation warnings — claim passed all checks
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    pills = "".join(
        f'<span class="cg-pill {w["severity"].lower()}">'
        f'{w["severity"]}: {w["issue_type"]}</span>'
        for w in warnings
    )

    rows = ""
    for w in warnings:
        sev = w.get("severity", "LOW")
        rows += f"""
        <div class="cg-warning-row {sev}">
            <div class="cg-warning-code">{w.get('error_code', '')} · {sev}</div>
            <div class="cg-warning-type">{w.get('issue_type', '').replace('_', ' ')}</div>
            <div class="cg-warning-reason">{w.get('reason', '')}</div>
            <div class="cg-warning-fix">→ {w.get('suggested_fix', '')}</div>
        </div>
        """

    st.markdown(
        f"""
        <div class="cg-card">
            <div class="cg-card-title">
                <span class="cg-card-title-accent"></span>
                Validation Warnings
            </div>
            <div style="margin-bottom:0.85rem;">{pills}</div>
            {rows}
        </div>
        """,
        unsafe_allow_html=True,
    )

def _render_explainability(reasons: list[str]) -> None:

    st.markdown("### Explainability — Why This Risk Score")

    if not reasons:

        st.info("No explainability insights generated.")

        return

    for reason in reasons:

        st.write("•", str(reason))


def _render_policy_results(policy_results: list[dict]) -> None:

    st.markdown("### Relevant Policy Sections")

    if not policy_results:

        st.info("No policy results found.")

        return

    for result in policy_results:

        st.markdown("---")

        st.write(
            f"Policy File: {result.get('filename', 'unknown')}"
        )

        st.write(
            f"Relevance Score: {result.get('score', 0):.4f}"
        )

        st.write(
            str(result.get('text', ''))
        )


def _render_recommendations(recommendations: list[dict]) -> None:
    if not recommendations:
        return

    priority_order = {"IMMEDIATE": 0, "REQUIRED": 1, "RECOMMENDED": 2}
    sorted_recs = sorted(
        recommendations,
        key=lambda r: priority_order.get(r.get("priority", "RECOMMENDED"), 9),
    )

    cards = "".join(
        f"""
        <div class="cg-rec">
            <div class="cg-rec-priority">{r.get('priority', 'RECOMMENDED')}</div>
            <div class="cg-rec-action">{r.get('action', '')}</div>
            <div class="cg-rec-detail">{r.get('detail', '')}</div>
        </div>
        """
        for r in sorted_recs
    )

    st.markdown(
        f"""
        <div class="cg-card">
            <div class="cg-card-title">
                <span class="cg-card-title-accent"></span>
                Recommended Actions
            </div>
            {cards}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_processing_footer(result: dict) -> None:
    ms   = result.get("processing_ms", 0)
    cid  = result.get("claim_metadata", {}).get("claim_id", "")
    prob = result["denial_probability"]

    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center;
                    padding:0.6rem 1rem; background:var(--bg-surface);
                    border:1px solid var(--border-subtle); border-radius:var(--radius-md);
                    margin-top:0.5rem;">
            <span style="font-family:var(--font-mono); font-size:0.65rem;
                         color:var(--text-muted); letter-spacing:0.1em;">
                CLAIM {cid} · PIPELINE v4.0
            </span>
            <span style="font-family:var(--font-mono); font-size:0.65rem;
                         color:var(--text-muted); letter-spacing:0.1em;">
                {ms} ms · P(denial)={prob:.4f}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# RESULTS LAYOUT
# ===========================================================================

def _render_results(result: dict) -> None:
    """
    Render the full analysis output in a two-column layout.

    Left column  (7/12): primary signals — risk metrics, warnings, explainability
    Right column (5/12): supporting context — metadata, policy, recommendations
    """
    _render_hero_metrics(result)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    left, right = st.columns([7, 5])

    with left:
        _render_validation_warnings(result.get("validation_warnings", []))
        _render_explainability(result.get("explainability", []))
        _render_policy_results(result.get("policy_results", []))

    with right:
        _render_claim_metadata(result.get("claim_metadata", {}))
        _render_recommendations(result.get("recommendations", []))

    _render_processing_footer(result)


# ===========================================================================
# MAIN APP
# ===========================================================================

def _load_available_claims() -> list[str]:
    """Load claim IDs from the Gold feature table for the quick-select dropdown."""
    try:
        import pandas as pd
        gold_path = PROJECT_ROOT / "data" / "gold" / "gold_claims_features.csv"
        if gold_path.exists():
            df = pd.read_csv(gold_path, usecols=["claim_id"], dtype=str)
            return sorted(df["claim_id"].dropna().tolist())
    except Exception:
        pass
    return [f"C{i:03d}" for i in range(1, 14)]


def main() -> None:

    # ---------------------------------------------------------
    # Inject CSS
    # ---------------------------------------------------------

    _inject_css()

    # ---------------------------------------------------------
    # Authentication Session State
    # ---------------------------------------------------------

    if "authenticated" not in st.session_state:

        st.session_state[
            "authenticated"
        ] = False

    if "username" not in st.session_state:

        st.session_state[
            "username"
        ] = None

    if "role" not in st.session_state:

        st.session_state[
            "role"
        ] = None

    if "department" not in st.session_state:

        st.session_state[
            "department"
        ] = None

    # ---------------------------------------------------------
    # Login Screen
    # ---------------------------------------------------------

    if not st.session_state[
        "authenticated"
    ]:

        login()

        return

    # ---------------------------------------------------------
    # Session State Initialisation
    # ---------------------------------------------------------

    if "trigger_analysis" not in st.session_state:

        st.session_state[
            "trigger_analysis"
        ] = False

    if "last_result" not in st.session_state:

        st.session_state[
            "last_result"
        ] = None

    if "last_claim_id" not in st.session_state:

        st.session_state[
            "last_claim_id"
        ] = ""

    # ---------------------------------------------------------
    # Load Agent Pipeline
    # ---------------------------------------------------------

    run_pipeline = _load_pipeline()

    # ---------------------------------------------------------
    # Load Available Claims
    # ---------------------------------------------------------

    available_claims = (
        _load_available_claims()
    )

    # ---------------------------------------------------------
    # Sidebar
    # ---------------------------------------------------------

    claim_id = _render_sidebar(
        available_claims
    )

    # ---------------------------------------------------------
    # Logout Button
    # ---------------------------------------------------------

    

    # ---------------------------------------------------------
    # Top Bar
    # ---------------------------------------------------------

    _render_topbar()

    # ---------------------------------------------------------
    # Clear Dashboard
    # ---------------------------------------------------------

    if st.session_state.get(
        "clear_btn"
    ):

        st.session_state[
            "last_result"
        ] = None

        st.session_state[
            "last_claim_id"
        ] = ""

        st.session_state[
            "trigger_analysis"
        ] = False

        st.rerun()

    # ---------------------------------------------------------
    # Analysis Trigger
    # ---------------------------------------------------------

    should_run = (

        st.session_state.get(
            "trigger_analysis"
        )

        and claim_id
    )

    # ---------------------------------------------------------
    # Execute Pipeline
    # ---------------------------------------------------------

    if should_run:

        st.session_state[
            "trigger_analysis"
        ] = False

        with st.spinner(""):

            prog = st.progress(
                0,
                text="Initialising pipeline..."
            )

            time.sleep(0.1)

            prog.progress(
                20,
                text="Loading claim features..."
            )

            time.sleep(0.1)

            prog.progress(
                45,
                text="Running ML prediction..."
            )

            time.sleep(0.1)

            prog.progress(
                65,
                text="Executing validation rules..."
            )

            time.sleep(0.08)

            prog.progress(
                82,
                text="Retrieving policy context..."
            )

            time.sleep(0.08)

            prog.progress(
                95,
                text="Generating recommendations..."
            )

            try:

                result = run_pipeline(
                    claim_id
                )

                st.session_state[
                    "last_result"
                ] = result

                prog.progress(
                    100,
                    text="Complete"
                )

                time.sleep(0.25)

                prog.empty()

            except Exception as exc:

                prog.empty()

                st.error(
                    f"**Pipeline error for claim `{claim_id}`**\n\n"
                    f"`{type(exc).__name__}: {exc}`",
                    icon="🚨",
                )

                st.session_state[
                    "last_result"
                ] = None

    # ---------------------------------------------------------
    # Main Content Area
    # ---------------------------------------------------------

    if st.session_state[
        "last_result"
    ] is not None:

        _render_results(
            st.session_state[
                "last_result"
            ]
        )

    else:

        _render_idle_state()

    



if __name__ == "__main__":
    main()