"""
priority_engine.py
===================

Healthcare Agentic AI — Priority Engine
"""

def assign_priority(
    denial_probability: float,
    warning_flags: list
) -> dict:

    critical_flags = [
        "missing_authorization",
        "cpt_icd_mismatch"
    ]

    critical_count = sum(
        1 for flag in warning_flags
        if flag in critical_flags
    )

    # ---------------------------------------------------------
    # Priority Logic
    # ---------------------------------------------------------

    if denial_probability >= 0.80 or critical_count >= 2:

        priority = "URGENT"

    elif denial_probability >= 0.60:

        priority = "HIGH"

    elif denial_probability >= 0.40:

        priority = "MEDIUM"

    else:

        priority = "LOW"

    return {
        "priority_level": priority,
        "critical_flags": critical_count
    }


# -------------------------------------------------------------
# Test
# -------------------------------------------------------------

if __name__ == "__main__":

    output = assign_priority(
        denial_probability=0.84,
        warning_flags=[
            "missing_authorization",
            "cpt_icd_mismatch"
        ]
    )

    print("\nPRIORITY ENGINE OUTPUT:\n")
    print(output)