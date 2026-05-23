"""
recommendation_engine.py
=========================

Healthcare Agentic AI — Recommendation Engine

Purpose:
    Generate corrective recommendations for risky claims
    using:
    - validation warnings
    - ML denial risk
    - SHAP reasons
    - RAG policy evidence
"""

import logging

from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

LOGS_DIR = Path("logs")

def setup_logging():

    LOGS_DIR.mkdir(exist_ok=True)

    log_file = LOGS_DIR / f"recommendation_engine_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file)
        ]
    )

    return logging.getLogger("recommendation_engine")


logger = setup_logging()

# ---------------------------------------------------------------------
# Recommendation Logic
# ---------------------------------------------------------------------

def generate_recommendations(
    denial_probability: float,
    warning_flags: list,
    shap_reasons: list,
    rag_response: dict
) -> dict:
    """
    Generate intelligent remediation plan.
    """

    recommendations = []

    # -------------------------------------------------------------
    # Validation Warnings
    # -------------------------------------------------------------

    if "missing_authorization" in warning_flags:

        recommendations.append(
            "Attach valid authorization number before submission."
        )

    if "cpt_icd_mismatch" in warning_flags:

        recommendations.append(
            "Validate CPT and ICD code mapping consistency."
        )

    if "missing_diagnosis" in warning_flags:

        recommendations.append(
            "Add missing diagnosis codes to claim."
        )

    # -------------------------------------------------------------
    # SHAP / ML Reasons
    # -------------------------------------------------------------

    for reason in shap_reasons:

        if "high billed amount" in reason.lower():

            recommendations.append(
                "Perform utilization review for high-cost procedure."
            )

        if "provider denial history" in reason.lower():

            recommendations.append(
                "Review provider documentation before submission."
            )

    # -------------------------------------------------------------
    # RAG Policy Recommendations
    # -------------------------------------------------------------

    if rag_response:

        policy_action = rag_response.get(
            "recommendation",
            None
        )

        if policy_action:
            recommendations.append(policy_action)

    # -------------------------------------------------------------
    # Deduplicate
    # -------------------------------------------------------------

    recommendations = list(set(recommendations))

    # -------------------------------------------------------------
    # Final Output
    # -------------------------------------------------------------

    result = {
        "denial_probability": round(denial_probability, 4),
        "total_recommendations": len(recommendations),
        "recommendations": recommendations
    }

    logger.info(
        f"Generated {len(recommendations)} recommendations"
    )

    return result


# ---------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------

if __name__ == "__main__":

    sample_output = generate_recommendations(
        denial_probability=0.84,
        warning_flags=[
            "missing_authorization",
            "cpt_icd_mismatch"
        ],
        shap_reasons=[
            "High billed amount",
            "Provider denial history"
        ],
        rag_response={
            "recommendation":
            "Verify prior authorization approval before submission."
        }
    )

    print("\nRECOMMENDATION ENGINE OUTPUT:\n")

    for rec in sample_output["recommendations"]:
        print(f"- {rec}")