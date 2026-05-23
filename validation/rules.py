"""
validation/rules.py
===================
Healthcare Claims — Business Rule Validation Engine

DESIGN PHILOSOPHY
-----------------
Each rule in this module is a **pure, isolated function** that:
  - Receives exactly ONE claim row (a plain Python dict)
  - Returns a warning dict if the rule is violated, or None if the claim passes
  - Does NOT modify the input row
  - Does NOT perform any I/O (no file reads, no DB calls, no network)
  - Does NOT log internally (logging is the caller's responsibility)

WHY ISOLATION?
  Rules are isolated so they can be:
    1. Unit-tested individually without any infrastructure
    2. Composed freely — run all rules, or only a subset
    3. Migrated to Apache Spark UDFs or Databricks notebooks with zero refactoring
    4. Audited and updated independently without risk of side effects

WHY RETURN WARNING OBJECTS INSTEAD OF RAISING EXCEPTIONS?
  Healthcare pipelines must be fault-tolerant. A single bad claim should NOT
  crash the pipeline. Returning a structured warning allows:
    - Downstream aggregation of ALL issues across ALL claims in one pass
    - Severity-based triage (HIGH vs MEDIUM vs LOW)
    - Full audit trail for compliance and reporting

WHY NO DATA MODIFICATION?
  Validation is observational, not corrective. Modifying data inside a rule
  violates the single-responsibility principle and makes debugging impossible.
  Fixes should happen in a separate, explicit correction layer.


"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Type alias for clarity
# ---------------------------------------------------------------------------
ClaimRow = dict          # One row from the claims dataset (plain Python dict)
Warning  = Optional[dict] # A warning dict, or None when the claim passes

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum realistic billed amount for a single claim (configurable threshold).
# Claims above this value are flagged — not rejected — for human review.
MAX_BILLED_AMOUNT: float = 1_000_000.00

# Expected date format coming from the CSV ingestion layer.
CLAIM_DATE_FORMAT: str = "%Y-%m-%d"

# ---------------------------------------------------------------------------
# Mock CPT → ICD mapping (Procedure → valid Diagnosis codes)
#
# In production this would be loaded from a reference table (e.g., a Parquet
# lookup file, a database, or a Databricks Delta table).  The mock below
# covers enough cases to validate the rule logic end-to-end.
#
# Structure:  { diagnosis_code: {valid procedure codes} }
# ---------------------------------------------------------------------------
VALID_CPT_ICD_MAP: dict[str, set[str]] = {
    "D001": {"P100", "P101"},
    "D002": {"P200"},
    "D003": {"P300", "P301", "P302"},
    "D004": {"P400"},
}


# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def _is_blank(value) -> bool:
    """
    Return True when a value is considered 'missing' in a claim row.

    Handles:
      - None / NaN (from pandas/CSV ingestion)
      - Empty string or whitespace-only string
      - The literal string "nan" (common artifact from pandas CSV export)
    """
    if value is None:
        return True
    str_val = str(value).strip().lower()
    return str_val in ("", "nan", "none", "null")


def _to_float(value) -> Optional[float]:
    """
    Safely cast a value to float.

    Returns the float on success, or None if the value cannot be converted.
    This avoids try/except clutter in individual rule functions.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_warning(
    claim_id: str,
    error_code: str,
    issue_type: str,
    severity: str,
    reason: str,
    suggested_fix: str,
) -> dict:
    """
    Construct a standardised warning dictionary.

    Centralising this here ensures every warning emitted by any rule has
    exactly the same keys — important for downstream aggregation and reporting.

    Parameters
    ----------
    claim_id      : Unique identifier of the offending claim.
    error_code    : E5xx code from utils/error_codes.py.
    issue_type    : Short machine-readable label (e.g. "MISSING_DIAGNOSIS").
    severity      : "HIGH" | "MEDIUM" | "LOW"
    reason        : Human-readable explanation of the violation.
    suggested_fix : Actionable remediation hint for the data team.
    """
    return {
        "claim_id":      claim_id,
        "error_code":    error_code,
        "issue_type":    issue_type,
        "severity":      severity,
        "reason":        reason,
        "suggested_fix": suggested_fix,
    }


# ===========================================================================
# RULE FUNCTIONS
# ===========================================================================

def check_missing_diagnosis(row: ClaimRow) -> Warning:
    """
    Rule: Every claim MUST have a diagnosis code.

    A missing diagnosis code makes a claim clinically meaningless and
    unpayable under standard billing rules (ICD-10 requirement).

    Parameters
    ----------
    row : dict — One claims record with at least the key 'diagnosis_code'.

    Returns
    -------
    Warning dict (severity=HIGH, E503) if diagnosis_code is blank, else None.
    """
    if _is_blank(row.get("diagnosis_code")):
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E503",
            issue_type   = "MISSING_DIAGNOSIS",
            severity     = "HIGH",
            reason       = "diagnosis_code is missing or empty.",
            suggested_fix= (
                "Retrieve the ICD-10 diagnosis code from the source EHR system "
                "and resubmit the claim."
            ),
        )
    return None


def check_missing_procedure(row: ClaimRow) -> Warning:
    """
    Rule: Every claim MUST have a procedure code.

    Procedure codes (CPT/HCPCS) identify the service rendered.  Without one,
    the payer cannot determine medical necessity or reimbursement rate.

    Parameters
    ----------
    row : dict — One claims record with at least the key 'procedure_code'.

    Returns
    -------
    Warning dict (severity=HIGH, E503) if procedure_code is blank, else None.
    """
    if _is_blank(row.get("procedure_code")):
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E503",
            issue_type   = "MISSING_PROCEDURE",
            severity     = "HIGH",
            reason       = "procedure_code is missing or empty.",
            suggested_fix= (
                "Assign the correct CPT or HCPCS procedure code based on the "
                "clinical documentation and resubmit."
            ),
        )
    return None


def check_missing_billed_amount(row: ClaimRow) -> Warning:
    """
    Rule: Every claim MUST have a billed amount.

    A missing billed amount means the claim cannot be adjudicated.
    This check is separate from check_invalid_billed_amount so that
    'missing' and 'invalid' failures have distinct error messages.

    Parameters
    ----------
    row : dict — One claims record with at least the key 'billed_amount'.

    Returns
    -------
    Warning dict (severity=HIGH, E503) if billed_amount is blank, else None.
    """
    if _is_blank(row.get("billed_amount")):
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E503",
            issue_type   = "MISSING_BILLED_AMOUNT",
            severity     = "HIGH",
            reason       = "billed_amount is missing or empty.",
            suggested_fix= (
                "Enter the correct billed amount from the provider's charge "
                "master and resubmit the claim."
            ),
        )
    return None


def check_invalid_billed_amount(row: ClaimRow) -> Warning:
    """
    Rule: The billed_amount, when present, must be a positive number within
    a realistic clinical range.

    Three sub-conditions are detected:
      1. Non-numeric value      — data entry or ETL error
      2. Amount <= 0            — logically invalid (free or credit claims handled separately)
      3. Amount > MAX_BILLED    — potential data entry error or fraud indicator

    NOTE: This rule only fires when billed_amount is NOT blank.
    check_missing_billed_amount handles the blank case to keep concerns separated.

    Parameters
    ----------
    row : dict — One claims record with at least the key 'billed_amount'.

    Returns
    -------
    Warning dict (severity=MEDIUM, E504) if amount is invalid, else None.
    """
    raw = row.get("billed_amount")

    # Skip this rule if value is blank — check_missing_billed_amount owns that case.
    if _is_blank(raw):
        return None

    amount = _to_float(raw)

    # Sub-condition 1: Non-numeric
    if amount is None:
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E504",
            issue_type   = "INVALID_BILLED_AMOUNT",
            severity     = "MEDIUM",
            reason       = f"billed_amount '{raw}' is not a valid number.",
            suggested_fix= (
                "Correct the billed_amount to a numeric dollar value and resubmit."
            ),
        )

    # Sub-condition 2: Zero or negative
    if amount <= 0:
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E504",
            issue_type   = "INVALID_BILLED_AMOUNT",
            severity     = "MEDIUM",
            reason       = f"billed_amount {amount} is zero or negative.",
            suggested_fix= (
                "Billed amount must be greater than $0.00. "
                "Verify against the provider's charge master."
            ),
        )

    # Sub-condition 3: Suspiciously high value
    if amount > MAX_BILLED_AMOUNT:
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E504",
            issue_type   = "INVALID_BILLED_AMOUNT",
            severity     = "MEDIUM",
            reason       = (
                f"billed_amount ${amount:,.2f} exceeds the maximum threshold "
                f"of ${MAX_BILLED_AMOUNT:,.2f}."
            ),
            suggested_fix= (
                "Verify this is not a data entry error (e.g. extra zeros). "
                "Escalate to the billing compliance team if the amount is correct."
            ),
        )

    return None


def check_cpt_icd_mapping(row: ClaimRow) -> Warning:
    """
    Rule: The procedure_code must be clinically valid for the given diagnosis_code.

    Payers use CPT-to-ICD crosswalk tables to detect unbundling, upcoding,
    and medical-necessity violations.  This rule implements a mock mapping
    (VALID_CPT_ICD_MAP) as a stand-in for a production reference table.

    Skips gracefully if either code is missing (those cases are handled by
    check_missing_diagnosis and check_missing_procedure).

    Parameters
    ----------
    row : dict — One claims record with 'diagnosis_code' and 'procedure_code'.

    Returns
    -------
    Warning dict (severity=MEDIUM, E502) if codes are mismatched, else None.
    """
    diag = str(row.get("diagnosis_code", "")).strip().upper()
    proc = str(row.get("procedure_code", "")).strip().upper()

    # Skip if either code is absent — upstream rules already flag those.
    if not diag or not proc or diag in ("NAN", "NONE") or proc in ("NAN", "NONE"):
        return None

    # If the diagnosis is in our reference map, validate the procedure against it.
    if diag in VALID_CPT_ICD_MAP:
        valid_procedures = VALID_CPT_ICD_MAP[diag]
        if proc not in valid_procedures:
            return _build_warning(
                claim_id     = str(row.get("claim_id", "UNKNOWN")),
                error_code   = "E502",
                issue_type   = "CPT_ICD_MISMATCH",
                severity     = "MEDIUM",
                reason       = (
                    f"procedure_code '{proc}' is not a recognised match for "
                    f"diagnosis_code '{diag}'. "
                    f"Valid procedures for {diag}: {sorted(valid_procedures)}."
                ),
                suggested_fix= (
                    "Review the clinical documentation to confirm the correct "
                    "procedure was performed, or update the diagnosis code to "
                    "align with the procedure billed."
                ),
            )

    # Diagnosis not in reference map — treat as informational pass
    # (unknown codes are handled by a separate code-set validation rule).
    return None


def check_missing_provider(row: ClaimRow) -> Warning:
    """
    Rule: Every claim MUST have a provider_id.

    The provider_id (NPI in the US context) ties the claim to a credentialed,
    enrolled provider.  Without it, the claim cannot be routed for payment and
    may indicate a fraudulent submission.

    Parameters
    ----------
    row : dict — One claims record with at least the key 'provider_id'.

    Returns
    -------
    Warning dict (severity=HIGH, E503) if provider_id is blank, else None.
    """
    if _is_blank(row.get("provider_id")):
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E503",
            issue_type   = "MISSING_PROVIDER",
            severity     = "HIGH",
            reason       = "provider_id is missing or empty.",
            suggested_fix= (
                "Supply the rendering provider's NPI or internal provider ID "
                "before resubmitting the claim."
            ),
        )
    return None


def check_invalid_claim_date(row: ClaimRow) -> Warning:
    """
    Rule: The claim_date must be a valid calendar date and must not be in the future.

    Two sub-conditions:
      1. Unparseable date string — format or typo error from the source system
      2. Future date            — logically invalid (cannot bill for future services)

    Parameters
    ----------
    row : dict — One claims record with at least the key 'claim_date'.

    Returns
    -------
    Warning dict (severity=LOW, E506) if date is invalid or future, else None.
    """
    raw_date = row.get("claim_date")

    if _is_blank(raw_date):
        # Missing date is LOW severity — a separate rule can escalate if needed.
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E506",
            issue_type   = "INVALID_CLAIM_DATE",
            severity     = "LOW",
            reason       = "claim_date is missing or empty.",
            suggested_fix= (
                "Provide the service date in YYYY-MM-DD format."
            ),
        )

    # Sub-condition 1: Try to parse the date string.
    parsed_date = None
    try:
        parsed_date = datetime.strptime(str(raw_date).strip(), CLAIM_DATE_FORMAT).date()
    except ValueError:
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E506",
            issue_type   = "INVALID_CLAIM_DATE",
            severity     = "LOW",
            reason       = (
                f"claim_date '{raw_date}' does not match expected format "
                f"{CLAIM_DATE_FORMAT}."
            ),
            suggested_fix= (
                f"Convert claim_date to {CLAIM_DATE_FORMAT} format (e.g. 2024-03-15)."
            ),
        )

    # Sub-condition 2: Date must not be in the future.
    if parsed_date > date.today():
        return _build_warning(
            claim_id     = str(row.get("claim_id", "UNKNOWN")),
            error_code   = "E506",
            issue_type   = "INVALID_CLAIM_DATE",
            severity     = "LOW",
            reason       = (
                f"claim_date '{parsed_date}' is in the future. "
                f"Today is {date.today()}."
            ),
            suggested_fix= (
                "Correct the service date to the actual date of service. "
                "Future-dated claims are rejected by most payers."
            ),
        )

    return None


# ===========================================================================
# RULE REGISTRY
# ===========================================================================
# A single ordered list of all active rules.
#
# WHY A REGISTRY?
#   - validator.py can import ALL_RULES and iterate without knowing rule names
#   - Adding or disabling a rule requires changing ONE line here
#   - Order matters: HIGH-severity rules run first for early-exit optimisations
# ===========================================================================

ALL_RULES = [
    check_missing_diagnosis,
    check_missing_procedure,
    check_missing_billed_amount,
    check_missing_provider,
    check_invalid_billed_amount,
    check_cpt_icd_mapping,
    check_invalid_claim_date,
]