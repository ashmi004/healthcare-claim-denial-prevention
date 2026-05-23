"""
feature_engineering.py
======================
Healthcare Claims — Gold Layer Feature Engineering Pipeline

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ROLE IN THE ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Bronze  → raw CSV ingestion
  Silver  → validated, cleaned, tokenized claims
  Gold    → ML-ready feature table         ← THIS FILE
  Model   → XGBoost / LightGBM (future)

This file reads the Silver layer and claim_warnings.json, computes
every Gold-layer feature defined in the feature design document, and
writes a single flat CSV to data/gold/gold_claims_features.csv.

Each feature group has its own function. build_gold_features() is the
single entry point that orchestrates them in the correct order.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPARK MIGRATION NOTES  (inline throughout)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Every transformation is written to map cleanly onto a Spark equivalent:

  pandas groupby().transform()  →  Window + F.avg() / F.count()
  pd.merge(..., how="left")     →  df.join(..., how="left")
  pd.to_datetime()              →  F.to_date() / F.to_timestamp()
  df[col].dt.month              →  F.month(col)
  df[col].fillna(0)             →  F.coalesce(col, F.lit(0))

No iterrows(), no Python-object state, no row-order dependencies.

Author:  Healthcare Data Engineering Team
Version: 4.0.0  (Week 4 — Gold Feature Engineering)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

# ── Path bootstrap ────────────────────────────────────────────────────────
# Allows:  python feature_engineering.py   (from project root)
# and:     import feature_engineering      (from any sub-package)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger("feature_engineering")

# ── File-path constants ───────────────────────────────────────────────────
# All paths are relative to PROJECT_ROOT so the pipeline is portable
# across local dev, Docker, and cloud runners without env-var hacks.
SILVER_PATH:   Path = PROJECT_ROOT / "data" / "bronze"     / "bronze_claims.csv"
WARNINGS_PATH: Path = PROJECT_ROOT / "data" / "validation" / "claim_warnings.json"
GOLD_PATH:     Path = PROJECT_ROOT / "data" / "gold"       / "gold_claims_features.csv"

# Sentinel value written into every Gold output file for lineage tracking.
PIPELINE_VERSION: str = "4.0.0"

# ── Severity weight map ───────────────────────────────────────────────────
# Encodes domain-expert knowledge: a HIGH warning is 3× as denial-predictive
# as a LOW warning. Used by add_validation_features().
SEVERITY_WEIGHTS: dict[str, int] = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}

# ── Issue types that mean a mandatory field is absent ────────────────────
# Claims with ANY of these warnings carry near-certain denial risk.
MISSING_FIELD_ISSUE_TYPES: frozenset[str] = frozenset({
    "MISSING_DIAGNOSIS",
    "MISSING_PROCEDURE",
    "MISSING_PROVIDER",
    "MISSING_BILLED_AMOUNT",
})


# ===========================================================================
# STEP 1 — Load Silver claims
# ===========================================================================

def load_silver_claims(path: Path = SILVER_PATH) -> pd.DataFrame:
    """
    Load the Silver-layer claims file into a typed DataFrame.

    WHY dtype=str ON READ?
      We read everything as string first, then cast explicitly below.
      This preserves exact original values for audit purposes and avoids
      pandas silently coercing "abc" to NaN before we can record it.

    Spark equivalent:
      spark.read.option("header", True).csv(path)
      # Spark also reads all columns as StringType by default without schema.

    Parameters
    ----------
    path : Path to the Silver (or Bronze) claims CSV.

    Returns
    -------
    pd.DataFrame with columns cast to appropriate types.
    Raises SystemExit(1) if the file is missing or unreadable.
    """
    logger.info(f"[LOAD] Reading Silver claims from: {path}")

    if not path.exists():
        logger.critical(f"[LOAD] File not found: {path}")
        sys.exit(1)

    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as exc:
        logger.critical(f"[LOAD] CSV read failed — {exc}")
        sys.exit(1)

    logger.info(f"[LOAD] Loaded {len(df):,} rows × {len(df.columns)} columns")
    logger.info(f"[LOAD] Columns: {list(df.columns)}")

    # ── Explicit type casting after raw string load ───────────────────────
    # billed_amount: coerce non-numeric to NaN; do NOT drop those rows —
    # the amount_was_missing flag will capture them.
    df["billed_amount"] = pd.to_numeric(df["billed_amount"], errors="coerce")

    # claim_date: coerce bad date strings to NaT; dayfirst=False enforces
    # YYYY-MM-DD; out-of-range dates (e.g. 2026-12-31) parse fine — the
    # validation engine has already flagged them.
    df["claim_date"] = pd.to_datetime(
        df["claim_date"], format="%Y-%m-%d", errors="coerce"
    )

    return df


# ===========================================================================
# STEP 2 — Load claim warnings
# ===========================================================================

def load_warnings(path: Path = WARNINGS_PATH) -> pd.DataFrame:
    """
    Load claim_warnings.json and return a flat DataFrame of warning records.

    The warnings file is produced by validation/validator.py and contains
    one record per (claim_id, issue_type) pair. A single claim can have
    multiple rows in this DataFrame.

    Spark equivalent:
      spark.read.json(path)   # Spark reads JSON arrays natively

    Parameters
    ----------
    path : Path to claim_warnings.json.

    Returns
    -------
    pd.DataFrame with columns: claim_id, error_code, issue_type,
    severity, reason, suggested_fix.
    Returns an empty DataFrame (with correct columns) if file is missing,
    so downstream feature functions can always assume the frame exists.
    """
    _empty = pd.DataFrame(columns=[
        "claim_id", "error_code", "issue_type", "severity",
        "reason", "suggested_fix"
    ])

    if not path.exists():
        logger.warning(
            f"[WARNINGS] File not found: {path}. "
            "All validation-derived features will be 0."
        )
        return _empty

    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        logger.error(f"[WARNINGS] Failed to parse JSON — {exc}")
        return _empty

    raw_warnings = payload.get("warnings", [])

    if not raw_warnings:
        logger.warning("[WARNINGS] No warning records found in file.")
        return _empty

    warnings_df = pd.DataFrame(raw_warnings)
    logger.info(f"[WARNINGS] Loaded {len(warnings_df):,} warning records "
                f"across {warnings_df['claim_id'].nunique():,} unique claims")
    return warnings_df


# ===========================================================================
# STEP 3 — Missingness flags
# ===========================================================================

def add_missingness_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Capture which mandatory fields were absent BEFORE any imputation occurs.

    WHY THIS RUNS FIRST:
      Missingness is a predictive signal, not a data-quality problem to erase.
      A missing diagnosis code means the claim was submitted without one —
      a near-certain denial reason — not that the diagnosis is "unknown".
      These flags must be computed from the raw loaded data, before any
      fill/coerce operation could mask the absence.

    Feature contract:
      diag_was_missing     = 1 if diagnosis_code was NaN/empty, else 0
      proc_was_missing     = 1 if procedure_code  was NaN/empty, else 0
      provider_was_missing = 1 if provider_id     was NaN/empty, else 0
      amount_was_missing   = 1 if billed_amount   was NaN/empty, else 0

    Spark equivalent:
      F.when(F.col("diagnosis_code").isNull(), 1).otherwise(0).alias("diag_was_missing")

    Parameters
    ----------
    df : Silver claims DataFrame (raw, pre-imputation).

    Returns
    -------
    df with four new binary integer columns.
    """
    logger.info("[FLAGS] Computing missingness flags")

    def _is_missing(series: pd.Series) -> pd.Series:
        """True when a cell is NaN, None, empty string, or literal 'nan'."""
        return (
            series.isna() |
            series.astype(str).str.strip().str.lower().isin(["", "nan", "none", "null"])
        ).astype(int)

    df["diag_was_missing"]     = _is_missing(df["diagnosis_code"])
    df["proc_was_missing"]     = _is_missing(df["procedure_code"])
    df["provider_was_missing"] = _is_missing(df["provider_id"])

    # billed_amount was already cast to numeric — NaN means it was missing/invalid
    df["amount_was_missing"]   = df["billed_amount"].isna().astype(int)

    for col in ["diag_was_missing", "proc_was_missing",
                "provider_was_missing", "amount_was_missing"]:
        n = df[col].sum()
        logger.info(f"[FLAGS]   {col}: {n:,} missing ({n/len(df)*100:.1f}%)")

    return df


# ===========================================================================
# STEP 4 — Numerical features
# ===========================================================================

def add_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all continuous numerical features.

    Feature definitions
    -------------------
    amount_vs_procedure_mean
        billed_amount normalised by the mean amount for the same procedure_code.
        Ratio > 2.0 signals overbilling relative to peer claims.
        Computed via groupby transform — no row-level loop required.

    amount_vs_provider_mean
        billed_amount normalised by the provider's own mean billed amount.
        Detects a provider billing unusually high on a specific claim even if
        the absolute amount is within the fee schedule.

    claim_age_days
        Days between claim_date and today's UTC date.
        Captures timely-filing limit risk. Claims near or past the 90–365 day
        window have sharply elevated denial rates.

    claim_month
        Calendar month of claim_date (1–12).
        Captures end-of-year benefit-reset effects and payer processing patterns.

    claim_day_of_week
        Day of week of claim_date (0=Monday … 6=Sunday).
        Friday submissions and weekend-backdated dates show higher denial rates.

    Imputation policy (safe defaults for invalid/missing values):
      - amount_vs_procedure_mean / amount_vs_provider_mean → 1.0
        (neutral ratio — claim is "average"; avoids implying it is under or over)
      - claim_age_days  → median of valid values
        (filing delay is operational; median is a safe central-tendency estimate)
      - claim_month / claim_day_of_week → -1 sentinel
        (model can learn that -1 = "date was invalid"; do NOT impute with mode
        because a wrong month could introduce spurious seasonality signal)

    Spark equivalents:
      amount_vs_procedure_mean:
        F.avg("billed_amount").over(Window.partitionBy("procedure_code"))
      claim_age_days:
        F.datediff(F.current_date(), F.col("claim_date"))
      claim_month:
        F.month(F.col("claim_date"))
      claim_day_of_week:
        F.dayofweek(F.col("claim_date"))

    Parameters
    ----------
    df : Silver claims DataFrame with billed_amount (numeric) and
         claim_date (datetime) already cast.

    Returns
    -------
    df with five new numerical feature columns.
    """
    logger.info("[NUMERICAL] Computing numerical features")

    # ── amount_vs_procedure_mean ──────────────────────────────────────────
    # groupby().transform() computes the group mean and broadcasts it back
    # to every row with that procedure_code — identical to a Spark window.
    # Groups with only one member get the mean = that member's value → ratio 1.0.
    proc_mean = df.groupby("procedure_code", dropna=True)["billed_amount"].transform("mean")
    df["amount_vs_procedure_mean"] = np.where(
        proc_mean.notna() & (proc_mean != 0),
        df["billed_amount"] / proc_mean,
        np.nan,            # can't normalise if group mean is unknown
    )
    df["amount_vs_procedure_mean"] = df["amount_vs_procedure_mean"].fillna(1.0).round(4)
    logger.info("[NUMERICAL]   amount_vs_procedure_mean: computed")

    # ── amount_vs_provider_mean ───────────────────────────────────────────
    prov_mean = df.groupby("provider_id", dropna=True)["billed_amount"].transform("mean")
    df["amount_vs_provider_mean"] = np.where(
        prov_mean.notna() & (prov_mean != 0),
        df["billed_amount"] / prov_mean,
        np.nan,
    )
    df["amount_vs_provider_mean"] = df["amount_vs_provider_mean"].fillna(1.0).round(4)
    logger.info("[NUMERICAL]   amount_vs_provider_mean: computed")

    # ── claim_age_days ────────────────────────────────────────────────────
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    df["claim_age_days"] = (today - df["claim_date"]).dt.days

    # Median imputation for missing/invalid dates (operational field, low clinical risk)
    valid_ages = df["claim_age_days"].dropna()
    age_fill = int(valid_ages.median()) if not valid_ages.empty else 0
    df["claim_age_days"] = df["claim_age_days"].fillna(age_fill).astype(int)
    logger.info(f"[NUMERICAL]   claim_age_days: computed (median fill = {age_fill} days)")

    # ── claim_month ───────────────────────────────────────────────────────
    # -1 sentinel for unparseable dates — intentionally NOT imputed with mode
    # because an arbitrary month would inject false seasonality.
    df["claim_month"] = df["claim_date"].dt.month.fillna(-1).astype(int)
    logger.info("[NUMERICAL]   claim_month: computed")

    # ── claim_day_of_week ─────────────────────────────────────────────────
    # Monday=0, Sunday=6; -1 for missing dates (same reasoning as above)
    df["claim_day_of_week"] = df["claim_date"].dt.dayofweek.fillna(-1).astype(int)
    logger.info("[NUMERICAL]   claim_day_of_week: computed")

    return df


# ===========================================================================
# STEP 5 — Validation-derived features
# ===========================================================================

def add_validation_features(
    df: pd.DataFrame,
    warnings_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Derive ML features from claim_warnings.json validation output.

    This is the bridge between the validation engine (Week 3) and the
    ML model (Week 5+). Each feature encodes expert-programmed knowledge
    about denial risk without requiring the model to re-discover it from
    labelled examples.

    Features computed
    -----------------
    total_warning_count
        How many validation rules flagged this claim?
        Zero vs any-positive is already a meaningful binary split.

    warning_severity_score
        Weighted sum: HIGH×3 + MEDIUM×2 + LOW×1.
        Encodes the severity ordering that domain experts assigned in rules.py.
        A score of 9 (three HIGH warnings) is far more predictive than a
        score of 3 (three LOW warnings).

    has_high_severity_warning
        Binary: 1 if ANY warning on this claim has severity = "HIGH".
        HIGH-severity warnings (missing diagnosis, missing provider) are
        near-deterministic denial signals. This flag makes that explicit.

    has_cpt_icd_mismatch
        Binary: 1 if CPT_ICD_MISMATCH was raised on this claim.
        The single most common medical-necessity denial reason. Near-certain
        denial when the payer's crosswalk table agrees with ours.

    has_missing_required_field
        Binary: 1 if ANY mandatory field was absent (diagnosis, procedure,
        provider, or billed amount). Technically unprocessable claims.

    Implementation strategy — no row-level loop:
      All features are computed via groupby aggregations on warnings_df,
      then left-merged onto df. Identical to a Spark join after windowing.

    Spark equivalent:
      warnings_df
        .groupBy("claim_id")
        .agg(F.count("*").alias("total_warning_count"), ...)
        .join(df, on="claim_id", how="right")
        .fillna(0, subset=[...])

    Parameters
    ----------
    df          : Gold feature DataFrame (after numerical features).
    warnings_df : Flat warnings DataFrame from load_warnings().

    Returns
    -------
    df with five new validation-derived feature columns.
    """
    logger.info("[VALIDATION] Computing validation-derived features")

    if warnings_df.empty:
        logger.warning("[VALIDATION] No warnings data — all validation features set to 0")
        for col in ["total_warning_count", "warning_severity_score",
                    "has_high_severity_warning", "has_cpt_icd_mismatch",
                    "has_missing_required_field"]:
            df[col] = 0
        return df

    # ── total_warning_count ───────────────────────────────────────────────
    count_agg = (
        warnings_df
        .groupby("claim_id", sort=False)
        .size()
        .rename("total_warning_count")
        .reset_index()
    )

    # ── warning_severity_score ────────────────────────────────────────────
    # Map severity labels to weights, then sum per claim.
    warnings_df = warnings_df.copy()                       # avoid mutating caller's frame
    warnings_df["_weight"] = warnings_df["severity"].map(SEVERITY_WEIGHTS).fillna(0)
    score_agg = (
        warnings_df
        .groupby("claim_id", sort=False)["_weight"]
        .sum()
        .rename("warning_severity_score")
        .astype(int)
        .reset_index()
    )

    # ── has_high_severity_warning ─────────────────────────────────────────
    high_claims = (
        warnings_df[warnings_df["severity"] == "HIGH"]["claim_id"]
        .drop_duplicates()
    )
    high_agg = pd.DataFrame({
        "claim_id":              high_claims,
        "has_high_severity_warning": 1,
    })

    # ── has_cpt_icd_mismatch ──────────────────────────────────────────────
    mismatch_claims = (
        warnings_df[warnings_df["issue_type"] == "CPT_ICD_MISMATCH"]["claim_id"]
        .drop_duplicates()
    )
    mismatch_agg = pd.DataFrame({
        "claim_id":          mismatch_claims,
        "has_cpt_icd_mismatch": 1,
    })

    # ── has_missing_required_field ────────────────────────────────────────
    missing_field_claims = (
        warnings_df[warnings_df["issue_type"].isin(MISSING_FIELD_ISSUE_TYPES)]["claim_id"]
        .drop_duplicates()
    )
    missing_agg = pd.DataFrame({
        "claim_id":                  missing_field_claims,
        "has_missing_required_field": 1,
    })

    # ── Left-merge all aggregations onto the main feature DataFrame ───────
    # Using sequential left merges is equivalent to a Spark multi-join.
    # Claims with no warnings receive 0 via fillna after each merge.
    for agg_df, fill_cols in [
        (count_agg,    ["total_warning_count"]),
        (score_agg,    ["warning_severity_score"]),
        (high_agg,     ["has_high_severity_warning"]),
        (mismatch_agg, ["has_cpt_icd_mismatch"]),
        (missing_agg,  ["has_missing_required_field"]),
    ]:
        df = df.merge(agg_df, on="claim_id", how="left")
        df[fill_cols] = df[fill_cols].fillna(0).astype(int)

    # Log distribution for each binary flag
    for col in ["has_high_severity_warning", "has_cpt_icd_mismatch",
                "has_missing_required_field"]:
        n = int(df[col].sum())
        logger.info(f"[VALIDATION]   {col}: {n}/{len(df)} claims flagged")

    logger.info(
        f"[VALIDATION]   warning_severity_score: "
        f"min={df['warning_severity_score'].min()} "
        f"max={df['warning_severity_score'].max()} "
        f"mean={df['warning_severity_score'].mean():.2f}"
    )

    return df


# ===========================================================================
# STEP 6 — Save Gold table
# ===========================================================================

def save_gold_features(df: pd.DataFrame, path: Path = GOLD_PATH) -> None:
    """
    Write the completed Gold feature table to CSV.

    WHY CSV AT THIS STAGE?
      The project currently uses CSV throughout (Bronze, Silver).
      Parquet would be preferred in production for column pruning and
      compression, but CSV keeps the Gold output human-inspectable
      during development and consistent with the existing toolchain.

    Spark / production migration:
      Replace this call with:
          df.write.format("delta").mode("overwrite").save(gold_path)
      No other function needs to change.

    Parameters
    ----------
    df   : Completed Gold feature DataFrame.
    path : Destination CSV path. Default: GOLD_PATH.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(path, index=False)
        size_kb = path.stat().st_size / 1024
        logger.info(
            f"[SAVE] Gold features written → {path} "
            f"({len(df):,} rows × {len(df.columns)} columns | {size_kb:.1f} KB)"
        )
        logger.info(f"[SAVE] Columns: {list(df.columns)}")
    except OSError as exc:
        logger.critical(f"[SAVE] Write failed — {exc}")
        sys.exit(1)


# ===========================================================================
# ORCHESTRATOR — build_gold_features
# ===========================================================================

def build_gold_features(
    silver_path:   Path = SILVER_PATH,
    warnings_path: Path = WARNINGS_PATH,
    gold_path:     Path = GOLD_PATH,
) -> pd.DataFrame:
    """
    End-to-end Gold feature engineering orchestrator.

    Execution order
    ---------------
    1. load_silver_claims()       — typed DataFrame from Silver CSV
    2. load_warnings()            — flat warnings DataFrame from JSON
    3. add_missingness_flags()    — MUST run BEFORE any imputation
    4. add_numerical_features()   — ratios, age, temporal components
    5. add_validation_features()  — warning counts, severity, binary flags
    6. _select_gold_columns()     — drop raw source columns not used as features
    7. save_gold_features()       — write to data/gold/

    WHY THIS ORDER MATTERS:
      Missingness flags (step 3) must come before numerical features (step 4)
      because step 4 imputes billed_amount NaN to compute ratios. If flags
      ran after, amount_was_missing would always be 0 (the NaN would be gone).

    Parameters
    ----------
    silver_path   : Path to Silver claims CSV.
    warnings_path : Path to claim_warnings.json.
    gold_path     : Destination path for gold_claims_features.csv.

    Returns
    -------
    pd.DataFrame — the completed Gold feature table (also saved to disk).
    """
    _div = "─" * 60
    logger.info(_div)
    logger.info(f"Gold Feature Engineering Pipeline — START (v{PIPELINE_VERSION})")
    logger.info(f"Silver source  : {silver_path}")
    logger.info(f"Warnings source: {warnings_path}")
    logger.info(f"Gold output    : {gold_path}")
    logger.info(_div)

    # ── Step 1 & 2: Load inputs ───────────────────────────────────────────
    df          = load_silver_claims(silver_path)
    warnings_df = load_warnings(warnings_path)

    # ── Step 3: Missingness flags — MUST precede imputation ───────────────
    df = add_missingness_flags(df)

    # ── Step 4: Numerical features ────────────────────────────────────────
    df = add_numerical_features(df)

    # ── Step 5: Validation-derived features ───────────────────────────────
    df = add_validation_features(df, warnings_df)

    # ── Step 6: Select and order final Gold columns ───────────────────────
    df = _select_gold_columns(df)

    # ── Step 7: Persist ───────────────────────────────────────────────────
    save_gold_features(df, gold_path)

    logger.info(_div)
    logger.info("Gold Feature Engineering Pipeline — COMPLETE")
    logger.info(_div)

    return df


def _select_gold_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Define the canonical column order of the Gold feature table and drop
    raw source columns that are not model features.

    WHY EXPLICIT COLUMN SELECTION?
      Dropping columns here rather than never computing them keeps each
      feature function self-contained — it computes everything it needs,
      and this function decides what the downstream model actually sees.
      It also makes the Gold schema immediately readable as documentation.

    Columns retained
    ----------------
    claim_id                 — primary key (not a model feature, kept for joins)
    diagnosis_code           — raw code retained for future target encoding
    procedure_code           — raw code retained for future target encoding
    provider_id              — raw id retained for future target encoding
    billed_amount            — raw amount (model uses ratio features, but raw
                               amount itself is informative)

    Numerical features:
    amount_vs_procedure_mean, amount_vs_provider_mean,
    claim_age_days, claim_month, claim_day_of_week

    Missingness flags:
    diag_was_missing, proc_was_missing,
    provider_was_missing, amount_was_missing

    Validation features:
    total_warning_count, warning_severity_score,
    has_high_severity_warning, has_cpt_icd_mismatch,
    has_missing_required_field
    """
    gold_columns = [
        # ── Identifiers (not model inputs) ──────────────────────────────
        "claim_id",

        # ── Raw source fields (kept for target encoding in model step) ──
        "diagnosis_code",
        "procedure_code",
        "provider_id",
        "billed_amount",

        # ── Numerical features ───────────────────────────────────────────
        "amount_vs_procedure_mean",
        "amount_vs_provider_mean",
        "claim_age_days",
        "claim_month",
        "claim_day_of_week",

        # ── Missingness flags ────────────────────────────────────────────
        "diag_was_missing",
        "proc_was_missing",
        "provider_was_missing",
        "amount_was_missing",

        # ── Validation-derived features ──────────────────────────────────
        "total_warning_count",
        "warning_severity_score",
        "has_high_severity_warning",
        "has_cpt_icd_mismatch",
        "has_missing_required_field",
    ]

    # Retain only columns that actually exist (guards against schema drift)
    available = [c for c in gold_columns if c in df.columns]
    missing   = [c for c in gold_columns if c not in df.columns]

    if missing:
        logger.warning(f"[SELECT] Expected columns not found in DataFrame: {missing}")

    logger.info(f"[SELECT] Final Gold schema: {len(available)} columns selected")
    return df[available]


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":
    gold_df = build_gold_features()

    # ── Quick summary printed to stdout for local dev visibility ──────────
    print("\n" + "═" * 60)
    print("GOLD FEATURE TABLE — PREVIEW")
    print("═" * 60)
    print(f"Shape : {gold_df.shape[0]} rows × {gold_df.shape[1]} columns")
    print(f"Output: {GOLD_PATH}")
    print("\n── Numerical feature stats ──")
    num_cols = [
        "billed_amount", "amount_vs_procedure_mean",
        "amount_vs_provider_mean", "claim_age_days",
    ]
    print(gold_df[[c for c in num_cols if c in gold_df.columns]]
          .describe().round(2).to_string())
    print("\n── Validation feature counts ──")
    val_cols = [
        "total_warning_count", "warning_severity_score",
        "has_high_severity_warning", "has_cpt_icd_mismatch",
        "has_missing_required_field",
    ]
    print(gold_df[[c for c in val_cols if c in gold_df.columns]].to_string())
    print("\n── Full Gold table ──")
    print(gold_df.to_string())
    print("═" * 60)
