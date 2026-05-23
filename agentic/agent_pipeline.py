"""
agent_pipeline.py
==================

Healthcare Agentic AI — Final Dynamic Pipeline

Purpose:
    End-to-end intelligent healthcare claim analysis system.

Flow:
    Claim ID
        ↓
    Claim Loader
        ↓
    ML Inference
        ↓
    Validation Analysis
        ↓
    RAG Policy Retrieval
        ↓
    Recommendation Engine
        ↓
    Priority Engine
        ↓
    Final Intelligent Response
"""

# ---------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------

from core.claim_loader import load_claim
from core.inference_engine import predict_claim_risk

from rag.rag_pipeline import run_rag_pipeline

from agentic.recommendation_engine import (
    generate_recommendations
)

from agentic.priority_engine import (
    assign_priority
)

# ---------------------------------------------------------------------
# Dynamic Warning Generator
# ---------------------------------------------------------------------

def generate_warning_flags(claim_data):

    warning_flags = []

    if claim_data.get(
        "has_missing_required_field", 0
    ) == 1:

        warning_flags.append(
            "missing_required_field"
        )

    if claim_data.get(
        "has_cpt_icd_mismatch", 0
    ) == 1:

        warning_flags.append(
            "cpt_icd_mismatch"
        )

    if claim_data.get(
        "has_high_severity_warning", 0
    ) == 1:

        warning_flags.append(
            "high_severity_warning"
        )

    return warning_flags

# ---------------------------------------------------------------------
# Dynamic SHAP-like Reason Generator
# ---------------------------------------------------------------------

def generate_reasoning(claim_data):

    reasons = []

    if claim_data.get(
        "warning_severity_score", 0
    ) >= 5:

        reasons.append(
            "High warning severity score"
        )

    if claim_data.get(
        "provider_risk", 0
    ) >= 0.7:

        reasons.append(
            "Provider denial history"
        )

    if claim_data.get(
        "billed_amount", 0
    ) > 10000:

        reasons.append(
            "High billed amount"
        )

    if claim_data.get(
        "total_warning_count", 0
    ) >= 2:

        reasons.append(
            "Multiple validation warnings"
        )

    return reasons

# ---------------------------------------------------------------------
# Dynamic RAG Query Builder
# ---------------------------------------------------------------------

def build_rag_query(claim_data):

    procedure = str(
        claim_data.get(
            "procedure_code",
            "procedure"
        )
    )

    diagnosis = str(
        claim_data.get(
            "diagnosis_code",
            "diagnosis"
        )
    )

    query = (
        f"{procedure} procedure "
        f"with diagnosis {diagnosis} "
        f"and claim submission issues"
    )

    return query

# ---------------------------------------------------------------------
# Main Agentic Pipeline
# ---------------------------------------------------------------------

def run_agent_pipeline(claim_id):

    # -------------------------------------------------------------
    # Step 1: Load Claim
    # -------------------------------------------------------------

    claim_data = load_claim(claim_id)

    # -------------------------------------------------------------
    # Step 2: Predict Denial Risk
    # -------------------------------------------------------------

    denial_probability = predict_claim_risk(
        claim_data
    )

    # -------------------------------------------------------------
    # Step 3: Generate Warning Flags
    # -------------------------------------------------------------

    warning_flags = generate_warning_flags(
        claim_data
    )

    # -------------------------------------------------------------
    # Step 4: Generate Explainability Reasons
    # -------------------------------------------------------------

    shap_reasons = generate_reasoning(
        claim_data
    )

    # -------------------------------------------------------------
    # Step 5: Build Dynamic RAG Query
    # -------------------------------------------------------------

    rag_query = build_rag_query(
        claim_data
    )

    # -------------------------------------------------------------
    # Step 6: Run RAG Pipeline
    # -------------------------------------------------------------

    rag_response = run_rag_pipeline(
        rag_query
    )

    # -------------------------------------------------------------
    # Step 7: Generate Recommendations
    # -------------------------------------------------------------

    recommendation_output = generate_recommendations(
        denial_probability=denial_probability,
        warning_flags=warning_flags,
        shap_reasons=shap_reasons,
        rag_response=rag_response
    )

    # -------------------------------------------------------------
    # Step 8: Assign Priority
    # -------------------------------------------------------------

    priority_output = assign_priority(
        denial_probability=denial_probability,
        warning_flags=warning_flags
    )

    # -------------------------------------------------------------
    # Step 9: Final Intelligent Response
    # -------------------------------------------------------------

    final_response = {

        "claim_id": claim_id,

        "denial_probability":
            denial_probability,

        "priority_level":
            priority_output["priority_level"],

        "warning_flags":
            warning_flags,

        "explainability_reasons":
            shap_reasons,

        "policy_explanation":
            rag_response.get(
                "policy_explanation",
                "No policy explanation found."
            ),

        "recommendations":
            recommendation_output[
                "recommendations"
            ]
    }

    return final_response

# ---------------------------------------------------------------------
# Pretty Printer
# ---------------------------------------------------------------------

def print_final_response(response):

    print("\n" + "=" * 70)
    print("  HEALTHCARE AGENTIC AI SYSTEM")
    print("=" * 70)

    print(f"\nClaim ID:")
    print(f"  {response['claim_id']}")

    print(f"\nPredicted Denial Risk:")
    print(f"  {response['denial_probability']}")

    print(f"\nPriority Level:")
    print(f"  {response['priority_level']}")

    print(f"\nValidation Warnings:")

    if response["warning_flags"]:

        for flag in response["warning_flags"]:

            print(f"  - {flag}")

    else:

        print("  No major warnings detected.")

    print(f"\nTop Risk Reasons:")

    if response["explainability_reasons"]:

        for reason in response[
            "explainability_reasons"
        ]:

            print(f"  - {reason}")

    else:

        print("  No major explainability risks.")

    print(f"\nPolicy Explanation:")
    print(f"  {response['policy_explanation']}")

    print(f"\nRecommended Actions:")

    for idx, rec in enumerate(
        response["recommendations"],
        start=1
    ):

        print(f"  {idx}. {rec}")

    print("\n" + "=" * 70)

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":

    claim_id = input(
        "\nEnter Claim ID: "
    )

    response = run_agent_pipeline(
        claim_id
    )

    print_final_response(
        response
    )