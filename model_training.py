"""
model_training.py
=================
Healthcare Claim Denial Prevention System — ML Prediction Layer
Architecture: Bronze → Validation → Gold Features → [THIS MODULE] → Saved Models

Purpose:
    Train baseline denial prediction models (Logistic Regression + XGBoost)
    on gold-layer engineered features to identify high-risk claims BEFORE
    submission, enabling proactive denial prevention.

Healthcare Principles Applied:
    - Recall is prioritized over precision (see train_models() docstring)
    - Validation warnings from upstream are treated as first-class ML signals
    - Missingness indicators preserved from gold feature engineering
    - No raw Bronze data is touched or modified here
    - Models saved locally for audit traceability

Future Compatibility:
    - SHAP: models returned as plain sklearn/xgboost objects, SHAP-ready
    - Spark: feature pipeline is pandas-based but column contracts are
      explicit, enabling PySpark DataFrame migration with minimal refactoring
    - Databricks: logging calls can be replaced with mlflow.log_* directly
"""

import os
import logging
import warnings
import xgboost
import joblib
import numpy as np
import pandas as pd

from datetime import datetime
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GOLD_FEATURES_PATH = "gold_claims_features.csv"
MODEL_OUTPUT_DIR = "models"
RANDOM_STATE = 42
TEST_SIZE = 0.2
LOG_LEVEL = logging.INFO

# Columns that should never be used as features (identifiers, targets, leakage)
EXCLUDE_COLUMNS = [
    "claim_id",
    "patient_id",
    "member_id",
    "provider_id",
    "submission_date",
    "denial_reason",       # would be leakage
    "denial_date",         # would be leakage
    "denied",              # target variable
]

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging for the training pipeline.
    In a Databricks/MLflow environment, replace handlers with mlflow.log_* calls.
    """
    os.makedirs("logs", exist_ok=True)
    log_filename = f"logs/training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_filename),
        ],
    )
    logger = logging.getLogger("claim_denial_model")
    logger.info(f"Logging initialised → {log_filename}")
    return logger


logger = setup_logging()

# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_gold_features(path: str = GOLD_FEATURES_PATH) -> pd.DataFrame:
    """
    Load the gold-layer feature CSV produced by the upstream feature
    engineering module.

    The gold layer is READ-ONLY from this module's perspective.
    Bronze immutability guarantee: no upstream files are modified here.

    Args:
        path: Path to gold_claims_features.csv

    Returns:
        pd.DataFrame with all engineered features.
    """
    logger.info(f"Loading gold features from: {path}")

    if not os.path.exists(path):
        logger.warning(
            f"Gold features file not found at '{path}'. "
            "Generating synthetic demo data for pipeline validation."
        )
        return _generate_synthetic_claims(n_samples=1000)

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} claims | {df.shape[1]} columns")
    return df


def _generate_synthetic_claims(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate synthetic healthcare claim data for pipeline validation when
    real gold features are unavailable.

    NOTE: This is a development scaffold only. Replace with real gold data
    in production. Synthetic labels do NOT represent real denial patterns.

    Mimics typical gold-layer columns including:
    - Claim financials
    - Validation warning counts (from upstream rule engine)
    - Missingness indicators (signals, not noise)
    - Procedure/diagnosis codes (encoded)
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples

    df = pd.DataFrame({
        # --- Claim identifiers (excluded from features) ---
        "claim_id": [f"CLM{i:05d}" for i in range(n)],

        # --- Financial features ---
        "billed_amount":        rng.uniform(100, 50000, n).round(2),
        "allowed_amount":       rng.uniform(50, 40000, n).round(2),
        "copay_amount":         rng.uniform(0, 500, n).round(2),
        "deductible_amount":    rng.uniform(0, 3000, n).round(2),

        # --- Claim metadata ---
        "claim_type":           rng.choice(["professional", "institutional", "dental"], n),
        "place_of_service":     rng.choice(["office", "hospital", "telehealth", "urgent_care"], n),
        "bill_type_code":       rng.choice(["11", "12", "21", "22", "31"], n),

        # --- Clinical coding ---
        "primary_diagnosis_group": rng.choice(["cardiovascular", "respiratory", "musculoskeletal",
                                                "mental_health", "preventive", "other"], n),
        "procedure_category":   rng.choice(["evaluation", "surgery", "imaging", "lab", "therapy"], n),
        "modifier_count":       rng.integers(0, 5, n),
        "diagnosis_code_count": rng.integers(1, 8, n),

        # --- Provider features ---
        "provider_specialty":   rng.choice(["primary_care", "specialist", "surgeon",
                                             "radiologist", "lab"], n),
        "provider_in_network":  rng.integers(0, 2, n),      # binary: 1=in-network
        "prior_denial_rate":    rng.uniform(0.0, 0.5, n).round(3),  # provider's historical denial %

        # --- Validation warning signals (from upstream rule engine) ---
        # These are first-class ML signals, not noise
        "warning_count":        rng.integers(0, 8, n),
        "has_auth_warning":     rng.integers(0, 2, n),      # prior auth missing/expired
        "has_coding_warning":   rng.integers(0, 2, n),      # ICD/CPT mismatch
        "has_eligibility_warning": rng.integers(0, 2, n),   # member eligibility issues
        "has_duplicate_warning": rng.integers(0, 2, n),     # potential duplicate claim

        # --- Missingness indicators (from gold feature engineering) ---
        # Missingness itself can be predictive in healthcare claims
        "npi_missing":          rng.integers(0, 2, n),
        "auth_number_missing":  rng.integers(0, 2, n),
        "referral_missing":     rng.integers(0, 2, n),
        "dx_missing":           rng.integers(0, 2, n),

        # --- Temporal features ---
        "days_to_submission":   rng.integers(0, 365, n),    # lag between service and submission
        "claim_age_days":       rng.integers(0, 180, n),

        # --- Plan features ---
        "plan_type":            rng.choice(["HMO", "PPO", "EPO", "HDHP"], n),
        "requires_referral":    rng.integers(0, 2, n),
        "requires_prior_auth":  rng.integers(0, 2, n),
    })

    # --- Synthetic target with realistic signal ---
    # Denial probability driven by real-world risk factors
    denial_prob = (
        0.05                                          # base denial rate
        + 0.15 * df["has_auth_warning"]
        + 0.12 * df["has_coding_warning"]
        + 0.10 * df["has_eligibility_warning"]
        + 0.08 * df["auth_number_missing"]
        + 0.06 * df["npi_missing"]
        + 0.04 * (df["warning_count"] / 8)
        + 0.05 * (1 - df["provider_in_network"])
        + 0.03 * df["prior_denial_rate"]
        + rng.uniform(-0.05, 0.05, n)                # noise
    ).clip(0.0, 1.0)

    df["denied"] = (rng.uniform(0, 1, n) < denial_prob).astype(int)

    denial_rate = df["denied"].mean()
    logger.info(
        f"Synthetic dataset generated | n={n:,} | "
        f"denial_rate={denial_rate:.1%} | columns={df.shape[1]}"
    )
    return df


# ---------------------------------------------------------------------------
# 2. Target Variable & Feature Preparation
# ---------------------------------------------------------------------------

def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create mock denial labels for development/testing.

    denied = 1
    approved = 0
    """

    if "denied" not in df.columns:

        logger.warning(
            "No target variable found. Generating mock denial labels "
            "for pipeline validation."
        )

        np.random.seed(RANDOM_STATE)

        # Simple synthetic risk logic
        denial_prob = (
            0.05
            + 0.15 * (df["total_warning_count"] > 2).astype(int)
            + 0.10 * (df["has_high_severity_warning"]).astype(int)
            + 0.05 * (df["amount_vs_provider_mean"] > 1.5).astype(int)
        )

        denial_prob = denial_prob.clip(0, 0.95)

        df["denied"] = (
            np.random.rand(len(df)) < denial_prob
        ).astype(int)

    logger.info(
        f"Target variable ready | "
        f"denied={df['denied'].sum()} | "
        f"approved={(df['denied'] == 0).sum()}"
    )

    return df
    """
    Ensure the target variable 'denied' exists and is binary (0/1).

    If a 'claim_status' or 'status' column exists in the gold data,
    derive 'denied' from it. Otherwise expects 'denied' to already exist.

    Encoding:
        denied = 1  →  claim was denied (positive class, the outcome we predict)
        denied = 0  →  claim was approved

    Args:
        df: Gold features DataFrame

    Returns:
        DataFrame guaranteed to have a binary 'denied' column.
    """
    if "denied" in df.columns:
        df["denied"] = df["denied"].astype(int)
        logger.info(
            f"Target variable 'denied' found | "
            f"denied={df['denied'].sum():,} ({df['denied'].mean():.1%}) | "
            f"approved={(~df['denied'].astype(bool)).sum():,}"
        )
        return df

    # Derive from claim_status if available
    status_cols = [c for c in df.columns if "status" in c.lower()]
    if status_cols:
        status_col = status_cols[0]
        logger.info(f"Deriving 'denied' from column: '{status_col}'")
        df["denied"] = df[status_col].str.lower().str.contains("den").astype(int)
        return df

    raise ValueError(
        "Cannot find or derive target variable 'denied'. "
        "Gold features must contain 'denied' or a 'claim_status' column."
    )


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Separate features from target, drop non-feature columns, and return
    column names for downstream SHAP compatibility.

    Args:
        df: Full DataFrame including target

    Returns:
        X: Feature DataFrame
        y: Target Series
        feature_names: List of feature column names (SHAP-compatible)
    """
    target = df["denied"].copy()

    # Drop excluded columns that exist in this dataset
    cols_to_drop = [c for c in EXCLUDE_COLUMNS if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    logger.info(
        f"Feature matrix shape: {X.shape} | "
        f"Dropped columns: {cols_to_drop}"
    )

    feature_names = list(X.columns)
    return X, target, feature_names


# ---------------------------------------------------------------------------
# 3. Preprocessing Pipeline
# ---------------------------------------------------------------------------

def encode_categoricals(X_train: pd.DataFrame,
                         X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One-hot encode categorical columns using training set vocabulary only.
    Test set is aligned to training columns to prevent data leakage.

    Note: In a Spark/Databricks migration, replace with
    pyspark.ml.feature.StringIndexer + OneHotEncoder in a PipelineStage.

    Args:
        X_train: Training features
        X_test:  Test features

    Returns:
        Encoded X_train and X_test with aligned columns.
    """
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    if not cat_cols:
        logger.info("No categorical columns found — skipping encoding")
        return X_train, X_test

    logger.info(f"One-hot encoding {len(cat_cols)} categorical columns: {cat_cols}")

    X_train_enc = pd.get_dummies(X_train, columns=cat_cols, drop_first=False)
    X_test_enc  = pd.get_dummies(X_test,  columns=cat_cols, drop_first=False)

    # Align test to train — fill unseen categories with 0
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    return X_train_enc, X_test_enc


def handle_missing_values(X: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values conservatively.

    Healthcare note: Upstream gold feature engineering should have already
    created missingness indicator columns (e.g., 'auth_number_missing').
    Those binary flags ARE features — we do not drop them.
    We only fill NaN in the value columns to satisfy sklearn requirements.

    Strategy:
        - Numeric  → median (robust to outliers common in billed_amount)
        - Categorical → 'UNKNOWN' (preserves missingness as a category)
    """
    num_cols = X.select_dtypes(include=[np.number]).columns
    cat_cols = X.select_dtypes(include=["object", "category"]).columns

    missing_num = X[num_cols].isnull().sum()
    missing_cat = X[cat_cols].isnull().sum()

    if missing_num.sum() > 0:
        logger.info(f"Imputing {missing_num.sum()} numeric NaNs with median")
        X[num_cols] = X[num_cols].fillna(X[num_cols].median())

    if missing_cat.sum() > 0:
        logger.info(f"Imputing {missing_cat.sum()} categorical NaNs with 'UNKNOWN'")
        X[cat_cols] = X[cat_cols].fillna("UNKNOWN")

    return X


def split_data(X: pd.DataFrame,
               y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split preserving denial class ratio in both sets.

    Args:
        X: Feature DataFrame
        y: Target Series

    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,          # preserve class ratio — important for imbalanced data
    )
    logger.info(
        f"Train: {len(X_train):,} samples | "
        f"Test: {len(X_test):,} samples | "
        f"Train denial rate: {y_train.mean():.1%} | "
        f"Test denial rate: {y_test.mean():.1%}"
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. Class Imbalance Handling
# ---------------------------------------------------------------------------

def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Compute scale_pos_weight for XGBoost — the ratio of negative to positive
    class samples. This is the recommended XGBoost approach for imbalanced
    healthcare data rather than oversampling, which can distort clinical patterns.

    Args:
        y_train: Training target Series

    Returns:
        scale_pos_weight float for XGBoost
    """
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    weight = n_neg / n_pos
    logger.info(
        f"Class imbalance | approved={n_neg:,} | denied={n_pos:,} | "
        f"scale_pos_weight={weight:.2f}"
    )
    return weight


def compute_lr_class_weights(y_train: pd.Series) -> dict:
    """
    Compute balanced class weights for Logistic Regression.

    Returns:
        Dict mapping class label → weight for sklearn class_weight parameter.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weight_dict = dict(zip(classes, weights))
    logger.info(f"Logistic Regression class weights: {weight_dict}")
    return weight_dict


# ---------------------------------------------------------------------------
# 5. Model Training
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train: pd.DataFrame,
                               y_train: pd.Series,
                               class_weights: dict) -> Pipeline:
    """
    Train a Logistic Regression baseline with StandardScaler.

    Why Logistic Regression first:
        - Highly interpretable coefficients map directly to HIPAA audit trails
        - Establishes a performance floor — XGBoost should beat this
        - Coefficients are a fast proxy for feature importance pre-SHAP
        - Regularlization (C=1.0) prevents overfitting on small claims datasets

    SHAP compatibility: LogisticRegression is supported by shap.LinearExplainer.

    Args:
        X_train: Encoded, imputed training features
        y_train: Binary target
        class_weights: Balanced class weights to handle denial class imbalance

    Returns:
        Fitted sklearn Pipeline (scaler + classifier).
    """
    logger.info("Training Logistic Regression baseline...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight=class_weights,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ))
    ])

    pipeline.fit(X_train, y_train)
    logger.info("Logistic Regression training complete")
    return pipeline


def train_xgboost(X_train: pd.DataFrame,
                  y_train: pd.Series,
                  scale_pos_weight: float) -> XGBClassifier:
    """
    Train an XGBoost baseline for non-linear denial pattern detection.

    Why XGBoost for healthcare claims:
        - Handles mixed feature types (financial amounts + binary flags + counts)
        - Naturally captures interaction effects (e.g., auth_missing AND out_of_network)
        - Built-in feature importance aligns with SHAP TreeExplainer (next phase)
        - scale_pos_weight handles class imbalance without synthetic oversampling

    Hyperparameters are intentionally conservative for a baseline:
        - n_estimators=200: enough signal, not overfit
        - max_depth=4: shallow trees are more interpretable
        - learning_rate=0.05: slow learning for stable convergence
        - subsample=0.8: row sampling reduces overfitting

    SHAP compatibility: XGBClassifier is natively supported by shap.TreeExplainer.

    Future Spark: replace with pyspark.ml.classification.GBTClassifier or
    Databricks' managed XGBoost on Spark when migrating.

    Args:
        X_train: Encoded, imputed training features
        y_train: Binary target
        scale_pos_weight: Class imbalance correction weight

    Returns:
        Fitted XGBClassifier.
    """
    logger.info("Training XGBoost baseline...")

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        verbosity=0,
        use_label_encoder=False,
    )

    xgb_model.fit(X_train, y_train)
    logger.info("XGBoost training complete")
    return xgb_model


# ---------------------------------------------------------------------------
# 6. Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model,
                   X_test: pd.DataFrame,
                   y_test: pd.Series,
                   model_name: str) -> dict:
    """
    Evaluate a trained model and log all healthcare-relevant metrics.

    Why RECALL is the most important metric for denial prevention:
    ---------------------------------------------------------------
    In healthcare claim denial prevention, a False Negative means:
        "We predicted APPROVED, but the claim was actually DENIED."

    Consequences of a False Negative:
        - Claim is submitted without intervention
        - Payer denies the claim
        - Revenue cycle team must work a denial (costly: $25-$118 per denial)
        - Patient receives an unexpected bill
        - Re-submission may be past the timely filing limit
        - Appeals process delays reimbursement 30-90+ days

    Consequences of a False Positive (we flag a claim that would have passed):
        - A coder reviews a claim that didn't need review
        - Slight workflow inefficiency — recoverable

    Therefore: maximize RECALL (catch all likely denials) while keeping
    PRECISION reasonable (don't flood reviewers with false alarms).
    F1-score balances both. ROC-AUC measures ranking quality across thresholds.

    The decision threshold (default 0.5) should be tuned in production
    based on the organization's cost-benefit tolerance for false alarms
    versus missed denials.

    Args:
        model: Fitted sklearn-compatible model
        X_test: Test features
        y_test: True labels
        model_name: Display name for logging

    Returns:
        Dict of metric name → float value.
    """
    y_pred = model.predict(X_test)

    # get_probability handles both Pipeline (lr) and plain XGBClassifier
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1_score":  f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
    }

    # --- Logging ---
    separator = "=" * 55
    logger.info(f"\n{separator}")
    logger.info(f"  MODEL EVALUATION: {model_name}")
    logger.info(separator)
    for metric, value in metrics.items():
        marker = " ◄ PRIMARY" if metric == "recall" else ""
        logger.info(f"  {metric:<12}: {value:.4f}{marker}")
    logger.info(separator)

    # Full classification report
    report = classification_report(
        y_test, y_pred,
        target_names=["Approved (0)", "Denied (1)"]
    )
    logger.info(f"\nClassification Report:\n{report}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(
        f"Confusion Matrix:\n"
        f"  TN={cm[0,0]}  FP={cm[0,1]}\n"
        f"  FN={cm[1,0]}  TP={cm[1,1]}\n"
        f"  → False Negatives (missed denials) = {cm[1,0]}"
    )

    return metrics


def compare_models(results: dict[str, dict]) -> None:
    """
    Print a side-by-side comparison table of all trained models.

    Args:
        results: Dict of model_name → metrics dict
    """
    metrics_order = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    col_width = 14

    header = f"{'Metric':<14}" + "".join(f"{name:<{col_width}}" for name in results)
    separator = "-" * len(header)

    logger.info(f"\n{'=' * len(header)}")
    logger.info("  MODEL COMPARISON")
    logger.info(f"{'=' * len(header)}")
    logger.info(header)
    logger.info(separator)

    for metric in metrics_order:
        row = f"{metric:<14}"
        values = [results[name][metric] for name in results]
        best_idx = int(np.argmax(values))
        for i, (name, res) in enumerate(results.items()):
            val_str = f"{res[metric]:.4f}"
            marker = " ★" if i == best_idx else ""
            row += f"{val_str + marker:<{col_width}}"
        logger.info(row)

    logger.info(separator)
    logger.info("★ = best performing model for this metric")


# ---------------------------------------------------------------------------
# 7. Model Persistence
# ---------------------------------------------------------------------------

def save_models(models: dict, feature_names: list[str]) -> None:
    """
    Save trained models and feature column metadata for reproducibility.

    Saved artifacts:
        models/logistic_regression.pkl   — sklearn Pipeline
        models/xgboost_classifier.pkl    — XGBClassifier
        models/feature_names.pkl         — list of column names

    Feature names are saved separately for SHAP explainability:
        shap.Explainer(model, X_test, feature_names=feature_names)

    Args:
        models: Dict of model_name → fitted model object
        feature_names: Ordered list of feature column names
    """
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    filename_map = {
        "Logistic Regression": "logistic_regression.pkl",
        "XGBoost":             "xgboost_classifier.pkl",
    }

    for name, model in models.items():
        filename = filename_map.get(name, f"{name.lower().replace(' ', '_')}.pkl")
        path = os.path.join(MODEL_OUTPUT_DIR, filename)
        joblib.dump(model, path)
        logger.info(f"Saved: {path}")

    # Save feature names for SHAP and inference reproducibility
    feature_path = os.path.join(MODEL_OUTPUT_DIR, "feature_names.pkl")
    joblib.dump(feature_names, feature_path)
    logger.info(f"Saved feature names: {feature_path}")


# ---------------------------------------------------------------------------
# 8. Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_training_pipeline() -> dict:
    """
    Full training pipeline orchestrator.

    Pipeline steps:
        1. Load gold features
        2. Create/validate target variable
        3. Handle missing values
        4. Split into train/test
        5. Encode categorical features (fit on train only)
        6. Compute class imbalance weights
        7. Train Logistic Regression
        8. Train XGBoost
        9. Evaluate both models
       10. Compare models
       11. Save models + feature names

    Returns:
        Dict with models, metrics, and feature names for downstream use
        (e.g., SHAP explainability module in next phase).
    """
    logger.info("\n" + "=" * 60)
    logger.info("  HEALTHCARE CLAIM DENIAL PREVENTION — MODEL TRAINING")
    logger.info("=" * 60)

    # Step 1: Load
    df = load_gold_features()

    # Step 2: Target
    df = create_target_variable(df)

    # Step 3: Feature separation
    X, y, feature_names_raw = prepare_features(df)

    # Step 4: Impute missing values (preserves upstream missingness indicators)
    X = handle_missing_values(X)

    # Step 5: Train/test split (stratified)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 6: Encode categoricals (fit on train only to prevent leakage)
    X_train_enc, X_test_enc = encode_categoricals(X_train, X_test)
    feature_names = list(X_train_enc.columns)
    logger.info(f"Final feature count after encoding: {len(feature_names)}")

    # Step 7: Class imbalance weights
    lr_weights      = compute_lr_class_weights(y_train)
    xgb_spw         = compute_scale_pos_weight(y_train)

    # Step 8: Train models
    lr_model  = train_logistic_regression(X_train_enc, y_train, lr_weights)
    xgb_model = train_xgboost(X_train_enc, y_train, xgb_spw)

    # Step 9: Evaluate
    results = {}
    results["Logistic Regression"] = evaluate_model(lr_model,  X_test_enc, y_test, "Logistic Regression")
    results["XGBoost"]             = evaluate_model(xgb_model, X_test_enc, y_test, "XGBoost")

    # Step 10: Compare
    compare_models(results)

    # Step 11: Save
    models = {
        "Logistic Regression": lr_model,
        "XGBoost":             xgb_model,
    }
    save_models(models, feature_names)

    logger.info("\n✓ Training pipeline complete. Models saved to: models/")
    logger.info("  Next step: shap_explainability.py → load models/xgboost_classifier.pkl")

    return {
        "models":        models,
        "metrics":       results,
        "feature_names": feature_names,
        "X_test":        X_test_enc,    # returned for SHAP module (next phase)
        "y_test":        y_test,
    }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_training_pipeline()