"""
validation/validator.py
=======================
Healthcare Claims Pipeline — Validation Orchestration Engine

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ROLE IN THE ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  rules.py      defines WHAT a violation is     (pure business logic)
  validator.py  defines HOW rules are applied   (orchestration + I/O)

  This file owns everything infrastructural:
    - Reading the Bronze layer                 (pandas today → Spark tomorrow)
    - Iterating over every claim row
    - Running every rule safely, never crashing the pipeline
    - Collecting and aggregating all warnings
    - Persisting the result set + summary to JSON
    - Emitting structured, severity-aware log events

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY ORCHESTRATION IS SEPARATED FROM BUSINESS RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  1. PORTABILITY — rules.py functions are pure Python dicts → pure Python
     dicts.  They can be dropped directly into a Spark UDF, a Databricks
     notebook, or an AWS Glue job with zero changes.  If this file mixed
     pandas operations into the rules, that portability would be lost.

  2. TESTABILITY — rules are unit-testable with a single dict argument,
     no fixtures, no database, no filesystem.  Mixing I/O into rules would
     force integration tests for every business-logic change.

  3. SINGLE RESPONSIBILITY — each file has one job.  A rule change never
     risks breaking the pipeline runner, and a pipeline change (e.g. reading
     from S3 instead of local disk) never touches business logic.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHY WARNINGS ARE ACCUMULATED INSTEAD OF STOPPING EXECUTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Healthcare pipelines process tens of thousands of claims per run.
  A stop-on-first-error approach would:
    - Block an entire batch for a single bad row
    - Hide downstream errors that compound the first one
    - Force the billing team to rerun the pipeline repeatedly to find
      all issues, multiplying remediation time

  Accumulating ALL warnings in one pass means the billing team receives
  a complete audit report and can prioritise fixes by severity in a
  single review cycle.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FUTURE MIGRATION PATH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Local pandas CSV read   → replace load_bronze_claims() with
                            spark.read.csv() or Delta table read

  for-loop in run_validation() → replace with
                            df.rdd.flatMap(lambda row: run_all_rules(row))

  Local JSON write        → replace save_warnings() with
                            Delta Lake write or S3 put_object()

  No other file needs to change for any of these migrations.

Author:  Healthcare Data Engineering Team
Version: 4.0.0 (Week 3 — Step 4, metadata-driven error integration)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap — allows direct execution from the project root without
# installing the package:   python validation/validator.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Internal imports
# ---------------------------------------------------------------------------
from utils.logger import get_logger
from utils.error_codes import (
    FileErrors,
    SchemaErrors,
    PipelineErrors,
    ValidationErrors,
    get_error_code,
    get_error_message,
    log_error,
)
from validation.rules import ALL_RULES

# ---------------------------------------------------------------------------
# Module-level logger
# One logger per module keeps log records traceable to their exact source
# without adding caller-name boilerplate to every log call.
# ---------------------------------------------------------------------------
logger = get_logger("validator")

# ---------------------------------------------------------------------------
# File-path constants
# Centralised here so environment-variable overrides or config injection
# require changes in exactly one place.
# ---------------------------------------------------------------------------
BRONZE_CLAIMS_PATH: Path   = PROJECT_ROOT / "data" / "bronze"     / "bronze_claims.csv"
WARNINGS_OUTPUT_PATH: Path = PROJECT_ROOT / "data" / "validation" / "claim_warnings.json"

# Written into every JSON output for downstream traceability and replay.
PIPELINE_VERSION: str = "4.0.0"

# Severity display order used in summary logs and the JSON report.
SEVERITY_ORDER: list[str] = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]


# ===========================================================================
# HELPER — pandas row → plain dict
# ===========================================================================

def _row_to_dict(row: pd.Series) -> dict[str, Any]:
    """
    Convert one pandas Series (a single CSV row) to a plain Python dict.

    WHY THIS BOUNDARY EXISTS:
      All rule functions in rules.py accept plain dicts — not pandas objects.
      This keeps rules free of any pandas import, which is the precondition
      for Spark UDF compatibility.  Without this conversion step, every rule
      would silently depend on pandas behaviour (NaN propagation, index access)
      and break the moment the pipeline migrates to a distributed engine.

    NaN normalisation:
      pandas represents missing CSV values as float NaN.  We normalise them
      to None here so that the _is_blank() helper in rules.py handles missing
      values consistently regardless of how they arrived (None, "", "nan", NaN).
    """
    return {
        col: (None if pd.isna(val) else val)
        for col, val in row.items()
    }


# ===========================================================================
# FUNCTION 1 — load_bronze_claims
# ===========================================================================

def load_bronze_claims(path: Path = BRONZE_CLAIMS_PATH) -> pd.DataFrame:
    """
    Load the Bronze-layer claims CSV into a pandas DataFrame.

    DESIGN CONTRACT — this function must honour three invariants:
      1. READ-ONLY  — it never writes back to the Bronze path.
      2. STRING-TYPED — dtype=str keeps every column as raw text, preserving
         the original values exactly as stored.  Numeric / date parsing is
         the responsibility of individual rule functions, not the loader.
         This ensures validation results are reproducible from the source file.
      3. FAULT-TOLERANT — file-not-found and read errors return an empty
         DataFrame rather than raising an exception, so the caller can decide
         whether to abort or continue.

    Parameters
    ----------
    path : Path to bronze_claims.csv. Defaults to BRONZE_CLAIMS_PATH.

    Returns
    -------
    pd.DataFrame with all columns as string dtype, or an empty DataFrame
    if the file is missing or unreadable.
    """
    log_error(logger, PipelineErrors.LOAD_STEP_FAILED,
              detail=f"Attempting load from: {path}")
    logger.info(
        f"[{get_error_code(FileErrors.FILE_NOT_FOUND)}] "
        f"Checking Bronze source path: {path}"
    )

    if not path.exists():
        log_error(logger, FileErrors.FILE_NOT_FOUND, detail=str(path))
        return pd.DataFrame()

    try:
        df = pd.read_csv(path, dtype=str)

        logger.info(
            f"[{get_error_code(FileErrors.CSV_READ_ERROR)}] "   # using code for traceability
            f"Bronze claims loaded — "
            f"rows: {len(df):,} | columns: {list(df.columns)}"
        )

        # Guard: empty file is a schema-level problem, not a file-not-found.
        if df.empty:
            log_error(logger, SchemaErrors.EMPTY_DATAFRAME, detail=str(path))
            return pd.DataFrame()

        return df

    except Exception as exc:
        log_error(logger, FileErrors.CSV_READ_ERROR, detail=str(exc))
        return pd.DataFrame()


# ===========================================================================
# FUNCTION 2 — run_validation
# ===========================================================================

def run_validation(df: pd.DataFrame) -> list[dict]:
    """
    Apply every rule in ALL_RULES to every claim row in the DataFrame.

    THIS IS THE CORE LOOP OF THE ENGINE.

    Processing model:
    ─────────────────
      for each row in df:
          row_dict = convert row to plain dict       ← pandas boundary
          for each rule in ALL_RULES:
              warning = rule(row_dict)               ← pure function, no I/O
              if warning is not None:
                  accumulate warning

    Key guarantees:
      - ONE claim can produce MULTIPLE warnings (one per failing rule).
      - A rule that raises an unexpected exception is caught, logged with
        VAL_SYS_001, and skipped — the pipeline continues uninterrupted.
      - The original DataFrame is never modified.

    Spark migration note:
      Replace the for-loop with:
          df.rdd.flatMap(lambda row: _apply_all_rules(row.asDict()))
      _apply_all_rules() is extracted below as a standalone function for
      exactly this reason.

    Parameters
    ----------
    df : DataFrame from load_bronze_claims().

    Returns
    -------
    List of warning dicts. Empty list means all claims are clean.
    """
    if df.empty:
        log_error(logger, SchemaErrors.EMPTY_DATAFRAME,
                  detail="Empty DataFrame passed to run_validation — skipping")
        return []

    total_claims      = len(df)
    claims_with_issues = 0
    all_warnings: list[dict] = []

    logger.info(
        f"[{get_error_code(ValidationErrors.VALIDATION_FAILED)}] "
        f"Validation run started — "
        f"claims: {total_claims:,} | active rules: {len(ALL_RULES)}"
    )

    for idx, row in df.iterrows():
        # ── Pandas boundary ─────────────────────────────────────────────
        # Beyond this line, no pandas object is passed to any rule.
        row_dict = _row_to_dict(row)
        # ────────────────────────────────────────────────────────────────

        row_warnings = _apply_all_rules(row_dict, row_index=idx)

        if row_warnings:
            claims_with_issues += 1
            all_warnings.extend(row_warnings)

    # Post-run statistics log
    _log_run_summary(total_claims, claims_with_issues, all_warnings)

    return all_warnings


def _apply_all_rules(row_dict: dict, row_index: int = -1) -> list[dict]:
    """
    Run every rule in ALL_RULES against a single claim row dict.

    Extracted as a standalone function so it can be passed directly to
    Spark's flatMap() without modification when migrating off pandas.

    Parameters
    ----------
    row_dict  : Plain dict representing one claim row.
    row_index : Original DataFrame index (for log context only).

    Returns
    -------
    List of warning dicts generated for this row (may be empty).
    """
    row_warnings: list[dict] = []

    for rule in ALL_RULES:
        try:
            warning = rule(row_dict)
            if warning is not None:
                row_warnings.append(warning)

        except Exception as exc:
            # A rule crash must NEVER kill the pipeline.
            # Log it with the system-level error code and continue.
            log_error(
                logger,
                ValidationErrors.RULE_EXECUTION_ERROR,
                detail=(
                    f"rule='{rule.__name__}' | "
                    f"claim_id='{row_dict.get('claim_id', 'UNKNOWN')}' | "
                    f"row_index={row_index} | "
                    f"exception='{exc}'"
                ),
            )

    return row_warnings


def _log_run_summary(
    total: int,
    with_issues: int,
    warnings: list[dict],
) -> None:
    """
    Emit structured log lines summarising the completed validation run.

    Broken out from run_validation() to keep the main loop readable
    and to make the summary independently testable.
    """
    clean   = total - with_issues
    pct_ok  = (clean / total * 100) if total > 0 else 0.0

    logger.info(
        f"[{get_error_code(ValidationErrors.VALIDATION_FAILED)}] "
        f"Run complete — "
        f"processed: {total:,} | "
        f"clean: {clean:,} ({pct_ok:.1f}%) | "
        f"with warnings: {with_issues:,} | "
        f"total warnings: {len(warnings):,}"
    )

    if not warnings:
        logger.info("All claims passed validation — no warnings generated.")
        return

    sev_counts = Counter(w["severity"] for w in warnings)
    for sev in SEVERITY_ORDER:
        count = sev_counts.get(sev, 0)
        if count:
            # Route log level by severity so monitoring tools can
            # trigger alerts on ERROR/CRITICAL without custom filters.
            msg = (
                f"[{get_error_code(ValidationErrors.MISSING_REQUIRED_FIELD)}] "
                f"Severity {sev:8s}: {count:>4} warning(s)"
            )
            if sev in ("CRITICAL", "HIGH"):
                logger.error(msg)
            elif sev == "MEDIUM":
                logger.warning(msg)
            else:
                logger.info(msg)


# ===========================================================================
# FUNCTION 3 — validation_summary
# ===========================================================================

def validation_summary(warnings: list[dict]) -> dict:
    """
    Compute structured summary statistics over all collected warnings.

    The returned dict is:
      - Embedded inside claim_warnings.json for offline analysis
      - Consumed by the FastAPI /summary endpoint (Step 5)
      - Rendered on the Streamlit dashboard (Step 6)

    Parameters
    ----------
    warnings : Full list returned by run_validation().

    Returns
    -------
    dict with four keys:
      total_warnings  — int
      by_severity     — { "HIGH": N, "MEDIUM": N, ... }
      by_issue_type   — { "MISSING_DIAGNOSIS": N, ... }  sorted by count desc
      by_error_code   — { "VAL_CLAIM_003": N, ... }
    """
    if not warnings:
        logger.info("Validation summary: zero warnings — dataset is clean.")
        return {
            "total_warnings": 0,
            "by_severity":    {},
            "by_issue_type":  {},
            "by_error_code":  {},
        }

    by_severity   = Counter(w["severity"]   for w in warnings)
    by_issue_type = Counter(w["issue_type"] for w in warnings)
    by_error_code = Counter(w["error_code"] for w in warnings)

    summary = {
        "total_warnings": len(warnings),
        # Severity in canonical priority order, not alphabetical.
        "by_severity":    {
            sev: by_severity[sev]
            for sev in SEVERITY_ORDER
            if sev in by_severity
        },
        # Issue types sorted by frequency — most common problems first.
        "by_issue_type":  dict(by_issue_type.most_common()),
        # Error codes sorted alphanumerically for deterministic output.
        "by_error_code":  dict(sorted(by_error_code.items())),
    }

    # Emit one log line per issue type so the summary is scannable in logs.
    logger.info(
        f"[{get_error_code(ValidationErrors.VALIDATION_FAILED)}] "
        f"Summary — {summary['total_warnings']} total warning(s)"
    )
    for issue, count in summary["by_issue_type"].items():
        logger.info(f"  ↳ {issue:35s} {count:>4} warning(s)")

    return summary


# ===========================================================================
# FUNCTION 4 — save_warnings
# ===========================================================================

def save_warnings(
    warnings: list[dict],
    summary:  dict,
    output_path: Path = WARNINGS_OUTPUT_PATH,
) -> None:
    """
    Persist the complete warning set and summary to a JSON file.

    OUTPUT DOCUMENT STRUCTURE
    ──────────────────────────
    {
        "pipeline_version":  "4.0.0",
        "run_timestamp":     "2024-03-15T14:32:00Z",   ← UTC, ISO-8601
        "total_claims_in_source": N,                    ← added by main()
        "summary": {
            "total_warnings": N,
            "by_severity":    { ... },
            "by_issue_type":  { ... },
            "by_error_code":  { ... }
        },
        "warnings": [
            {
                "claim_id":      "C003",
                "error_code":    "VAL_CLAIM_003",
                "issue_type":    "MISSING_DIAGNOSIS",
                "severity":      "HIGH",
                "reason":        "diagnosis_code is missing or empty.",
                "suggested_fix": "Retrieve the ICD-10 diagnosis code ..."
            },
            ...
        ]
    }

    WHY JSON?
      - Human-readable for audit review by the billing compliance team
      - Directly consumable by the FastAPI endpoint without transformation
      - Loadable into pandas / Spark for downstream Silver-layer analysis
      - Zero-dependency serialisation — no Avro / Parquet schema registry needed
        at this stage of the pipeline

    FUTURE MIGRATION:
      Replace the json.dump() call with a Delta Lake write:
          spark.createDataFrame(warnings).write.format("delta").save(path)
      The payload structure stays identical.

    Parameters
    ----------
    warnings    : List of warning dicts from run_validation().
    summary     : Summary dict from validation_summary().
    output_path : Destination JSON path. Default: WARNINGS_OUTPUT_PATH.
    """
    # Ensure the output directory exists — create it silently if absent.
    # This removes a manual setup step from the deployment runbook.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "run_timestamp":    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary":          summary,
        "warnings":         warnings,
    }

    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        file_size_kb = output_path.stat().st_size / 1024
        logger.info(
            f"[{get_error_code(PipelineErrors.BRONZE_WRITE_FAILED)}] "  # using code for log traceability
            f"Warnings saved — path: {output_path} | "
            f"size: {file_size_kb:.1f} KB | "
            f"records: {len(warnings):,}"
        )

    except OSError as exc:
        log_error(logger, FileErrors.FILE_WRITE_ERROR, detail=str(exc))


# ===========================================================================
# MAIN EXECUTION BLOCK
# ===========================================================================

def main() -> None:
    """
    End-to-end validation pipeline entry point.

    Execution order:
      1. Load Bronze claims CSV
      2. Run all validation rules over every row
      3. Compute summary statistics
      4. Persist warnings + summary to JSON
      5. Exit with a meaningful code for CI/CD and orchestration tools

    Exit codes:
      0  — clean run, no warnings generated
      1  — aborted: Bronze file missing or unreadable
      2  — completed with HIGH-severity warnings (data issues found)

    The exit code distinction matters in orchestration:
      - Airflow / Prefect can mark a DAG task as "succeeded with warnings"
        on exit code 2 rather than treating it as a task failure.
      - CI/CD pipelines can block Silver-layer promotion on any exit code > 0.
    """
    _divider = "─" * 62

    logger.info(_divider)
    logger.info(
        f"Healthcare Claims Validation Pipeline — START "
        f"(v{PIPELINE_VERSION})"
    )
    logger.info(f"Bronze source  : {BRONZE_CLAIMS_PATH}")
    logger.info(f"Output target  : {WARNINGS_OUTPUT_PATH}")
    logger.info(f"Active rules   : {len(ALL_RULES)}")
    logger.info(_divider)

    # ── Step 1: Load ──────────────────────────────────────────────────────
    df = load_bronze_claims()
    if df.empty:
        log_error(
            logger,
            PipelineErrors.LOAD_STEP_FAILED,
            detail="Aborting — no claims data available to validate",
        )
        sys.exit(1)

    total_claims = len(df)
    logger.info(f"Claims loaded  : {total_claims:,}")

    # ── Step 2: Validate ──────────────────────────────────────────────────
    warnings = run_validation(df)

    # ── Step 3: Summarise ─────────────────────────────────────────────────
    summary = validation_summary(warnings)
    # Stitch total_claims into the summary for downstream consumers
    # (dashboard, API) so they don't need to reload the Bronze file.
    summary["total_claims_processed"] = total_claims

    # ── Step 4: Save ──────────────────────────────────────────────────────
    save_warnings(warnings, summary)

    # ── Step 5: Exit signal ───────────────────────────────────────────────
    high_count = summary["by_severity"].get("HIGH", 0)

    logger.info(_divider)
    if high_count > 0:
        logger.error(
            f"[{get_error_code(ValidationErrors.MISSING_REQUIRED_FIELD)}] "
            f"Pipeline completed with {high_count} HIGH-severity warning(s). "
            f"Inspect {WARNINGS_OUTPUT_PATH} before promoting to Silver layer."
        )
        sys.exit(2)

    logger.info(
        f"[{get_error_code(ValidationErrors.VALIDATION_FAILED)}] "
        f"Pipeline completed — "
        + ("no warnings generated (clean run)." if not warnings
           else f"{len(warnings)} MEDIUM/LOW warning(s) logged for review.")
    )
    logger.info(_divider)


if __name__ == "__main__":
    main()
