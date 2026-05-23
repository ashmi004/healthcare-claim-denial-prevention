"""
explainability.py
=================
Healthcare Claim Denial Prevention System — Explainable AI Layer
Architecture: Bronze → Validation → Gold Features → ML Training → [THIS MODULE]

Purpose:
    Explain WHY the XGBoost model predicts a claim as high-risk for denial.
    Transforms raw SHAP values into human-readable, audit-ready healthcare reasons
    that clinicians, coders, and revenue cycle staff can act on — BEFORE submission.

Design Philosophy:
    - Explainability matters more than raw accuracy in healthcare AI
    - Every denial prediction must be traceable to a specific, actionable reason
    - HIPAA audit trails require model decisions to be human-interpretable
    - No black boxes: every risk flag maps to a concrete clinical or billing concept

Healthcare Principles Applied:
    - Denial prevention requires explanation, not just prediction
    - Validation warnings from upstream rule engine are first-class signals
    - Missingness indicators (e.g., auth_number_missing) surface as actionable flags
    - All outputs are structured for downstream API, Streamlit, and audit use

Future Compatibility:
    - API: explain_claim() returns a plain dict → drop into FastAPI response directly
    - Streamlit: explain_batch() returns a list of dicts → DataFrame-ready
    - Databricks/Spark: feature pipeline is pandas-based with explicit column contracts
    - MLflow: logging calls map directly to mlflow.log_dict() / mlflow.log_metrics()
    - SHAP: uses TreeExplainer — compatible with shap.plots.* for visual dashboards
"""

import os
import json
import logging
import warnings
import joblib
import numpy as np
import pandas as pd
import shap

from datetime import datetime
from typing import Optional

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH         = "models/xgboost_classifier.pkl"
FEATURE_NAMES_PATH = "models/feature_names.pkl"
GOLD_DATA_PATH     = "data/gold/gold_claims_features.csv"
EXPLANATIONS_DIR   = "data/explanations"
LOG_LEVEL          = logging.INFO

# Risk thresholds — tunable per organisation's risk tolerance
RISK_THRESHOLDS = {
    "HIGH":   0.65,   # ≥ 65% denial probability → HIGH
    "MEDIUM": 0.35,   # ≥ 35% denial probability → MEDIUM
    "LOW":    0.0,    # < 35%                    → LOW
}

# How many top SHAP features to surface per claim
TOP_N_FEATURES = 5

# Columns that are identifiers, not features — excluded from SHAP input
EXCLUDE_COLUMNS = [
    "claim_id", "patient_id", "member_id", "provider_id",
    "submission_date", "denial_reason", "denial_date", "denied",
]

# ---------------------------------------------------------------------------
# Human-readable explanation map
# ---------------------------------------------------------------------------
# Maps feature name patterns → healthcare-friendly explanation strings.
# Order matters: more specific patterns should appear before generic ones.
# Extend this map as new gold features are added upstream.
#
# Design note: these strings are intentionally written for a non-technical
# audience (coders, billers, clinical managers). They answer: "What should
# I check before submitting this claim?"

FEATURE_EXPLANATION_MAP = [
    # --- Validation warning signals (from upstream rule engine) ---
    ("has_auth_warning",         "Prior authorization is missing or expired — obtain auth before submission"),
    ("has_coding_warning",       "ICD/CPT code mismatch detected — verify diagnosis-to-procedure alignment"),
    ("has_eligibility_warning",  "Member eligibility could not be confirmed for the date of service"),
    ("has_duplicate_warning",    "Potential duplicate claim detected — check for prior submission"),
    ("warning_count",            "Multiple validation warnings detected — review claim thoroughly before submission"),

    # --- Missingness indicators ---
    ("auth_number_missing",      "Authorization number is absent — required for this procedure/plan type"),
    ("npi_missing",              "Provider NPI is missing — claim will likely reject at clearinghouse"),
    ("referral_missing",         "Referral information is missing — required for this plan type"),
    ("dx_missing",               "Diagnosis code is missing or incomplete — required for medical necessity"),

    # --- Provider risk signals ---
    ("prior_denial_rate",        "Provider has an elevated historical denial rate with this payer"),
    ("provider_in_network",      "Provider is out-of-network — benefit limitations may apply"),
    ("provider_specialty",       "Provider specialty may not align with the billed procedure"),

    # --- Financial signals ---
    ("billed_amount",            "Billed amount is unusually high relative to the allowed amount benchmark"),
    ("allowed_amount",           "Allowed amount is significantly lower than billed — medical necessity review likely"),
    ("deductible_amount",        "High deductible amount may indicate patient cost-sharing complexity"),

    # --- Plan / authorisation rules ---
    ("requires_prior_auth",      "This plan requires prior authorization for the billed procedure"),
    ("requires_referral",        "This plan requires a referral — confirm referral is on file"),
    ("plan_type",                "Plan type has strict network or referral requirements"),

    # --- Clinical coding ---
    ("modifier_count",           "Unusual number of modifiers — verify medical necessity documentation"),
    ("diagnosis_code_count",     "High diagnosis code volume — confirm all codes are supported by documentation"),
    ("primary_diagnosis_group",  "Diagnosis category has elevated denial rates with this payer"),
    ("procedure_category",       "Procedure category is frequently reviewed for medical necessity"),

    # --- Temporal signals ---
    ("days_to_submission",       "Claim was submitted significantly past the date of service — timely filing risk"),
    ("claim_age_days",           "Claim age is approaching payer timely filing deadline"),

    # --- Place of service ---
    ("place_of_service",         "Place of service may not match the billed procedure or plan requirements"),
    ("bill_type_code",           "Bill type code may be inconsistent with the facility or service type"),
    ("claim_type",               "Claim type designation may require additional documentation"),
]


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging.
    In Databricks/MLflow environments, replace FileHandler with mlflow.log_artifact().
    """
    os.makedirs("logs", exist_ok=True)
    log_filename = f"logs/explainability_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_filename),
        ],
    )
    logger = logging.getLogger("claim_explainability")
    logger.info(f"Logging initialised → {log_filename}")
    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# 1. Asset Loading
# ---------------------------------------------------------------------------

def load_model(path: str = MODEL_PATH):
    """
    Load the trained XGBoost classifier from disk.

    This module is READ-ONLY with respect to models — it never retrains.
    The model file is the immutable output of model_training.py.

    Args:
        path: Path to xgboost_classifier.pkl

    Returns:
        Fitted XGBClassifier instance.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'. "
            "Run model_training.py first to generate the model file."
        )
    model = joblib.load(path)
    logger.info(f"XGBoost model loaded from: {path}")
    return model


def load_feature_names(path: str = FEATURE_NAMES_PATH) -> list[str]:
    """
    Load the ordered feature name list saved during model training.

    Feature names must match exactly the column order the model was trained on.
    This is the contract between the training pipeline and this explainability layer.

    Args:
        path: Path to feature_names.pkl

    Returns:
        Ordered list of feature column names.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature names not found at '{path}'. "
            "Run model_training.py first."
        )
    feature_names = joblib.load(path)
    logger.info(f"Loaded {len(feature_names)} feature names from: {path}")
    return feature_names


def load_claims_data(path: str = GOLD_DATA_PATH,
                     n_samples: Optional[int] = None) -> pd.DataFrame:
    """
    Load gold-layer claim features for explanation.

    If the gold CSV is unavailable, generates synthetic demo claims.
    n_samples limits how many rows are loaded (useful for batch explanation).

    Args:
        path:      Path to gold_claims_features.csv
        n_samples: Optional row limit (None = all rows)

    Returns:
        pd.DataFrame of claim features.
    """
    if not os.path.exists(path):
        logger.warning(
            f"Gold features not found at '{path}'. "
            "Generating synthetic demo claims for validation."
        )
        return _generate_synthetic_claims(n_samples or 10)

    df = pd.read_csv(path)
    if n_samples:
        df = df.head(n_samples)

    logger.info(f"Loaded {len(df):,} claims from: {path}")
    return df


def _generate_synthetic_claims(n: int = 5) -> pd.DataFrame:
    """
    Minimal synthetic claim generator for pipeline validation.
    Mirrors the gold feature schema from model_training.py.
    """
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "claim_id":                [f"CLM{i:05d}" for i in range(n)],
        "billed_amount":           rng.uniform(100, 50000, n).round(2),
        "allowed_amount":          rng.uniform(50, 40000, n).round(2),
        "copay_amount":            rng.uniform(0, 500, n).round(2),
        "deductible_amount":       rng.uniform(0, 3000, n).round(2),
        "claim_type":              rng.choice(["professional", "institutional", "dental"], n),
        "place_of_service":        rng.choice(["office", "hospital", "telehealth", "urgent_care"], n),
        "bill_type_code":          rng.choice(["11", "12", "21", "22", "31"], n),
        "primary_diagnosis_group": rng.choice(["cardiovascular", "respiratory", "musculoskeletal",
                                                "mental_health", "preventive", "other"], n),
        "procedure_category":      rng.choice(["evaluation", "surgery", "imaging", "lab", "therapy"], n),
        "modifier_count":          rng.integers(0, 5, n),
        "diagnosis_code_count":    rng.integers(1, 8, n),
        "provider_specialty":      rng.choice(["primary_care", "specialist", "surgeon",
                                                "radiologist", "lab"], n),
        "provider_in_network":     rng.integers(0, 2, n),
        "prior_denial_rate":       rng.uniform(0.0, 0.5, n).round(3),
        "warning_count":           rng.integers(0, 8, n),
        "has_auth_warning":        rng.integers(0, 2, n),
        "has_coding_warning":      rng.integers(0, 2, n),
        "has_eligibility_warning": rng.integers(0, 2, n),
        "has_duplicate_warning":   rng.integers(0, 2, n),
        "npi_missing":             rng.integers(0, 2, n),
        "auth_number_missing":     rng.integers(0, 2, n),
        "referral_missing":        rng.integers(0, 2, n),
        "dx_missing":              rng.integers(0, 2, n),
        "days_to_submission":      rng.integers(0, 365, n),
        "claim_age_days":          rng.integers(0, 180, n),
        "plan_type":               rng.choice(["HMO", "PPO", "EPO", "HDHP"], n),
        "requires_referral":       rng.integers(0, 2, n),
        "requires_prior_auth":     rng.integers(0, 2, n),
        "denied":                  rng.integers(0, 2, n),
    })


# ---------------------------------------------------------------------------
# 2. Feature Preprocessing
# ---------------------------------------------------------------------------

def preprocess_for_inference(df: pd.DataFrame,
                              feature_names: list[str]) -> pd.DataFrame:
    """
    Prepare raw claim data for model inference and SHAP explanation.

    Applies the same transformations as model_training.py — critically,
    this must be kept in sync with the training pipeline's preprocessing:
        1. Drop non-feature columns
        2. Impute missing values
        3. One-hot encode categoricals
        4. Align to the exact feature column set the model was trained on

    Note: StandardScaler is embedded inside the Logistic Regression Pipeline
    object from training. XGBoost does not require scaling, so raw encoded
    features are used here directly.

    Future Spark note: replace pd.get_dummies with a fitted
    pyspark.ml.feature.OneHotEncoderEstimator when migrating.

    Args:
        df:            Raw claim DataFrame (may include claim_id, denied, etc.)
        feature_names: Ordered list from models/feature_names.pkl

    Returns:
        DataFrame with exactly the columns the model expects, in the right order.
    """
    # Extract claim_id before dropping for later result assembly
    exclude_present = [c for c in EXCLUDE_COLUMNS if c in df.columns]
    X = df.drop(columns=exclude_present)

    # Impute: numeric → median, categorical → 'UNKNOWN'
    num_cols = X.select_dtypes(include=[np.number]).columns
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    X[cat_cols] = X[cat_cols].fillna("UNKNOWN")

    # One-hot encode categoricals
    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=list(cat_cols), drop_first=False)

    # Align to exact training feature set (fill unseen dummies with 0)
    X = X.reindex(columns=feature_names, fill_value=0)

    logger.info(f"Preprocessed {len(X)} claims → {X.shape[1]} features")
    return X


# ---------------------------------------------------------------------------
# 3. SHAP Explanation Engine
# ---------------------------------------------------------------------------

def build_shap_explainer(model) -> shap.TreeExplainer:
    """
    Instantiate a SHAP TreeExplainer for the XGBoost model.

    TreeExplainer is the correct explainer class for tree-based models.
    It computes exact Shapley values efficiently using the tree structure,
    making it suitable for real-time claim-level explanations in production.

    SHAP value interpretation:
        - Positive SHAP value → feature pushed prediction TOWARD denial
        - Negative SHAP value → feature pushed prediction AWAY from denial
        - Magnitude → strength of that feature's contribution

    For Logistic Regression explanations, use shap.LinearExplainer instead
    (the LR model Pipeline is saved and SHAP-compatible with that class).

    Args:
        model: Fitted XGBClassifier

    Returns:
        shap.TreeExplainer instance.
    """
    explainer = shap.TreeExplainer(model)
    logger.info("SHAP TreeExplainer initialised")
    return explainer


def compute_shap_values(explainer: shap.TreeExplainer,
                         X: pd.DataFrame) -> np.ndarray:
    """
    Compute SHAP values for a batch of preprocessed claim features.

    Returns a 2D array of shape (n_claims, n_features).
    Each value represents how much that feature contributed to moving the
    model's output away from the base (expected) value for that claim.

    Args:
        explainer: Fitted SHAP TreeExplainer
        X:         Preprocessed feature DataFrame (output of preprocess_for_inference)

    Returns:
        np.ndarray of SHAP values, shape (n_claims, n_features).
    """
    shap_values = explainer.shap_values(X)

    # XGBoost binary classification: shap_values may be a list [neg_class, pos_class]
    # We want the positive class (denied=1) SHAP values
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    logger.info(f"SHAP values computed | shape: {shap_values.shape}")
    return shap_values


# ---------------------------------------------------------------------------
# 4. Denial Probability & Risk Level
# ---------------------------------------------------------------------------

def get_denial_probability(model, X: pd.DataFrame) -> np.ndarray:
    """
    Compute denial probability for each claim using the trained XGBoost model.

    Returns probability of the positive class (denied=1).

    Args:
        model: Fitted XGBClassifier
        X:     Preprocessed feature DataFrame

    Returns:
        np.ndarray of denial probabilities, shape (n_claims,).
    """
    probabilities = model.predict_proba(X)[:, 1]
    return probabilities


def classify_risk_level(denial_probability: float) -> str:
    """
    Convert a raw denial probability into a human-readable risk tier.

    Thresholds are defined in RISK_THRESHOLDS and should be calibrated
    per payer or claim type in production.

    Args:
        denial_probability: Float in [0.0, 1.0]

    Returns:
        'HIGH', 'MEDIUM', or 'LOW'
    """
    if denial_probability >= RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif denial_probability >= RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# 5. Feature → Healthcare Reason Translation
# ---------------------------------------------------------------------------

def feature_to_healthcare_reason(feature_name: str,
                                  shap_value: float,
                                  feature_value) -> Optional[str]:
    """
    Translate a raw SHAP feature name into a healthcare-meaningful explanation.

    Only surfaces features with POSITIVE SHAP values (features that pushed
    the claim toward denial). Negative contributors are not surfaced as risk
    factors to avoid confusing reviewers.

    The translation uses prefix-matching against FEATURE_EXPLANATION_MAP,
    allowing the map to cover both exact feature names and one-hot encoded
    variants (e.g., 'claim_type_professional' matches 'claim_type').

    Args:
        feature_name:  Column name from the model's feature set
        shap_value:    SHAP value for this feature on this claim
        feature_value: Actual feature value (used for context, future use)

    Returns:
        Human-readable explanation string, or None if not a denial risk contributor.
    """
    if shap_value <= 0:
        return None  # This feature reduced denial risk — not a risk factor

    feature_lower = feature_name.lower()

    for pattern, explanation in FEATURE_EXPLANATION_MAP:
        if feature_lower.startswith(pattern.lower()):
            return explanation

    # Fallback: surface the raw feature name with context
    # This catches gold features added after this map was last updated
    return f"Feature '{feature_name}' contributed to elevated denial risk (SHAP: {shap_value:.3f})"


def extract_top_risk_factors(shap_row: np.ndarray,
                              feature_names: list[str],
                              X_row: pd.Series,
                              top_n: int = TOP_N_FEATURES) -> list[str]:
    """
    Extract the top N denial-contributing features for a single claim and
    translate them into human-readable healthcare reasons.

    Process:
        1. Rank features by SHAP value magnitude (descending)
        2. Filter to only positive contributors (denial risk drivers)
        3. Translate each to a healthcare reason via FEATURE_EXPLANATION_MAP
        4. Deduplicate (one-hot variants of the same feature map to same reason)

    Args:
        shap_row:      1D SHAP value array for a single claim (n_features,)
        feature_names: Ordered feature name list
        X_row:         Actual feature values for this claim (pd.Series)
        top_n:         Maximum number of reasons to return

    Returns:
        List of human-readable denial risk reason strings.
    """
    # Pair each feature with its SHAP value and sort by absolute impact descending
    feature_shap_pairs = sorted(
        zip(feature_names, shap_row, X_row.values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    seen_reasons = set()
    risk_factors = []

    for feature_name, shap_value, feature_value in feature_shap_pairs:
        if len(risk_factors) >= top_n:
            break

        reason = feature_to_healthcare_reason(feature_name, shap_value, feature_value)
        if reason and reason not in seen_reasons:
            seen_reasons.add(reason)
            risk_factors.append(reason)

    # If no positive SHAP features found (unlikely but defensive), surface top magnitude
    if not risk_factors:
        fallback = feature_shap_pairs[0]
        risk_factors.append(
            f"Claim flagged by model — primary signal: '{fallback[0]}' "
            f"(SHAP: {fallback[1]:.3f})"
        )

    return risk_factors


# ---------------------------------------------------------------------------
# 6. Single Claim Explanation
# ---------------------------------------------------------------------------

def explain_claim(claim_id: str,
                  shap_row: np.ndarray,
                  denial_prob: float,
                  X_row: pd.Series,
                  feature_names: list[str]) -> dict:
    """
    Produce a complete, structured explanation for a single claim.

    The output dict is the core unit of this module — designed to be:
        - Returned directly from a FastAPI endpoint (/api/v1/explain/{claim_id})
        - Rendered in a Streamlit risk card component
        - Logged to an audit trail (HIPAA-compliant explanation on file)
        - Stored in data/explanations/ for downstream analysis

    Output schema:
        claim_id            : str   — original claim identifier
        denial_probability  : float — model's denial probability (0–1)
        risk_level          : str   — HIGH / MEDIUM / LOW
        top_risk_factors    : list  — human-readable denial risk reasons
        shap_feature_scores : dict  — raw SHAP values for audit/SHAP plots
        explanation_timestamp: str  — ISO timestamp for audit trail

    Args:
        claim_id:      Claim identifier string
        shap_row:      SHAP values for this claim (1D array)
        denial_prob:   Model's denial probability for this claim
        X_row:         Preprocessed feature values for this claim
        feature_names: Ordered feature names list

    Returns:
        Dict conforming to the output schema above.
    """
    risk_level   = classify_risk_level(denial_prob)
    risk_factors = extract_top_risk_factors(shap_row, feature_names, X_row)

    # SHAP audit scores: top features by absolute impact (for audit trail)
    top_shap_indices = np.argsort(np.abs(shap_row))[::-1][:TOP_N_FEATURES]
    shap_audit = {
        feature_names[i]: round(float(shap_row[i]), 5)
        for i in top_shap_indices
    }

    explanation = {
        "claim_id":             claim_id,
        "denial_probability":   round(float(denial_prob), 4),
        "risk_level":           risk_level,
        "top_risk_factors":     risk_factors,
        "shap_feature_scores":  shap_audit,         # for SHAP plots / audit
        "explanation_timestamp": datetime.now().isoformat(),
    }

    logger.info(
        f"[{claim_id}] risk={risk_level} | "
        f"denial_prob={denial_prob:.1%} | "
        f"factors={len(risk_factors)}"
    )
    return explanation


# ---------------------------------------------------------------------------
# 7. Batch Explanation
# ---------------------------------------------------------------------------

def explain_batch(df: pd.DataFrame,
                  model,
                  explainer: shap.TreeExplainer,
                  feature_names: list[str],
                  n_samples: Optional[int] = None) -> list[dict]:
    """
    Generate structured SHAP explanations for a batch of claims.

    Designed for:
        - Nightly batch processing of all pending claims
        - Streamlit dashboard rendering (returns list of dicts → DataFrame)
        - Databricks job output (JSON serialisable, Spark-ready schema)

    Args:
        df:           Raw gold features DataFrame (with claim_id column)
        model:        Fitted XGBClassifier
        explainer:    SHAP TreeExplainer
        feature_names: Ordered feature names from training
        n_samples:    Optional: limit to first N claims

    Returns:
        List of explanation dicts (one per claim).
    """
    if n_samples:
        df = df.head(n_samples)

    claim_ids = df["claim_id"].tolist() if "claim_id" in df.columns else [
        f"CLM{i:05d}" for i in range(len(df))
    ]

    logger.info(f"Generating SHAP explanations for {len(df):,} claims...")

    X = preprocess_for_inference(df, feature_names)
    denial_probs = get_denial_probability(model, X)
    shap_values  = compute_shap_values(explainer, X)

    explanations = []
    for i, claim_id in enumerate(claim_ids):
        explanation = explain_claim(
            claim_id=claim_id,
            shap_row=shap_values[i],
            denial_prob=denial_probs[i],
            X_row=X.iloc[i],
            feature_names=feature_names,
        )
        explanations.append(explanation)

    # Summary statistics
    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for e in explanations:
        risk_counts[e["risk_level"]] += 1

    logger.info(
        f"Batch complete | "
        f"HIGH={risk_counts['HIGH']} | "
        f"MEDIUM={risk_counts['MEDIUM']} | "
        f"LOW={risk_counts['LOW']}"
    )
    return explanations


# ---------------------------------------------------------------------------
# 8. Output Persistence
# ---------------------------------------------------------------------------

def save_explanations(explanations: list[dict],
                      output_dir: str = EXPLANATIONS_DIR) -> str:
    """
    Save explanation batch to a timestamped JSON file.

    Each run produces a separate file for auditability:
        data/explanations/explanations_YYYYMMDD_HHMMSS.json

    The JSON structure is:
        {
          "generated_at": "<ISO timestamp>",
          "total_claims": N,
          "risk_summary": { "HIGH": N, "MEDIUM": N, "LOW": N },
          "explanations": [ ... ]
        }

    Future: replace json.dump with Delta Lake write or mlflow.log_artifact()
    when deploying on Databricks.

    Args:
        explanations: List of explanation dicts from explain_batch()
        output_dir:   Directory to write output JSON

    Returns:
        Path to the saved JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)

    risk_summary = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for e in explanations:
        risk_summary[e["risk_level"]] += 1

    output = {
        "generated_at": datetime.now().isoformat(),
        "total_claims":  len(explanations),
        "risk_summary":  risk_summary,
        "explanations":  explanations,
    }

    filename = f"explanations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Explanations saved → {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# 9. Console Summary (human-readable output for operational use)
# ---------------------------------------------------------------------------

def print_explanation_summary(explanation: dict) -> None:
    """
    Print a formatted, human-readable explanation to console.
    Useful for CLI validation and operational reviews.

    Args:
        explanation: Single explanation dict from explain_claim()
    """
    risk_icons = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
    icon = risk_icons.get(explanation["risk_level"], "⚪")

    print("\n" + "=" * 60)
    print(f"  CLAIM DENIAL RISK ASSESSMENT")
    print("=" * 60)
    print(f"  Claim ID          : {explanation['claim_id']}")
    print(f"  Denial Probability: {explanation['denial_probability']:.1%}")
    print(f"  Risk Level        : {icon} {explanation['risk_level']}")
    print("-" * 60)
    print("  TOP DENIAL RISK FACTORS:")
    for i, factor in enumerate(explanation["top_risk_factors"], 1):
        print(f"    {i}. {factor}")
    print("-" * 60)
    print("  SHAP AUDIT SCORES (top contributing features):")
    for feat, score in explanation["shap_feature_scores"].items():
        direction = "↑ denial risk" if score > 0 else "↓ denial risk"
        print(f"    {feat:<35}: {score:+.4f}  ({direction})")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 10. Main Orchestrator
# ---------------------------------------------------------------------------

def run_explainability_pipeline(n_samples: int = 10) -> list[dict]:
    """
    Full explainability pipeline orchestrator.

    Pipeline steps:
        1. Load XGBoost model
        2. Load feature names
        3. Load gold claim data
        4. Build SHAP TreeExplainer
        5. Generate explanations (denial probability + SHAP reasons)
        6. Print human-readable summaries to console
        7. Save full batch to JSON

    Args:
        n_samples: Number of claims to explain (None = all)

    Returns:
        List of explanation dicts — usable directly by FastAPI or Streamlit.
    """
    logger.info("\n" + "=" * 60)
    logger.info("  HEALTHCARE CLAIM DENIAL — EXPLAINABILITY LAYER")
    logger.info("=" * 60)

    # Step 1-2: Load assets
    model         = load_model()
    feature_names = load_feature_names()

    # Step 3: Load claims
    df = load_claims_data(n_samples=n_samples)

    # Step 4: Build explainer
    X = preprocess_for_inference(df, feature_names)
    explainer = build_shap_explainer(model)

    # Step 5: Generate batch explanations
    explanations = explain_batch(df, model, explainer, feature_names)

    # Step 6: Print summaries for the highest-risk claims
    high_risk = [e for e in explanations if e["risk_level"] == "HIGH"]
    logger.info(f"\nPrinting summaries for {min(3, len(high_risk))} highest-risk claims:")
    for e in sorted(explanations, key=lambda x: x["denial_probability"], reverse=True)[:3]:
        print_explanation_summary(e)

    # Step 7: Save to JSON
    output_path = save_explanations(explanations)
    logger.info(f"\n✓ Explainability pipeline complete.")
    logger.info(f"  Output: {output_path}")
    logger.info("  Next step: integrate explanation dicts into FastAPI /explain endpoint")

    return explanations


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_explainability_pipeline(n_samples=10)