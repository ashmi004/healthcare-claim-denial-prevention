"""
profiling/profiler.py
---------------------
Computes basic data quality metrics for each Bronze dataset.

What this module does:
  - Counts total rows
  - Finds missing values per column (null or blank)
  - Counts fully duplicate rows
  - Prints a readable summary to the console
  - Saves the full report as JSON to data/reports/

What it does NOT do:
  - Modify any data
  - Clean or fix anything
  - Make decisions — it only reports what it finds

Usage:
    from profiling.profiler import profile_all, profile_dataset
    report = profile_all(datasets)
"""

import json
import os

import pandas as pd

from utils.logger import get_logger
from utils.config import REPORTS_DIR

from utils.error_codes import (
    EMPTY_DATAFRAME,
    INVALID_FORMAT
)

log = get_logger(__name__)

# Where the JSON report is saved
REPORT_PATH = os.path.join(REPORTS_DIR, "profiling_report.json")


# ── Core function ─────────────────────────────────────────────────────────────

def profile_dataset(name: str, df: pd.DataFrame) -> dict:
    """
    Compute quality metrics for a single DataFrame.

    Metrics collected:
      - row_count       : total number of rows
      - duplicate_rows  : rows that are 100% identical to another row
      - missing_values  : per column — count and percentage of nulls/blanks

    Args:
        name (str)          : Dataset name, used in log messages.
        df   (pd.DataFrame) : The DataFrame to profile.

    Returns:
        dict : Metrics for this dataset.
               Returns a dict with an "error" key if the input is empty.
    """
    # ── Guard: empty DataFrame ────────────────────────────────────────────────
    if df.empty:
        log.warning("Profiling skipped for '%s'  |  DataFrame is empty.", name)
        return {"error": "DataFrame is empty"}

    metrics = {}

    # ── Total rows ────────────────────────────────────────────────────────────
    metrics["row_count"] = len(df)

    # ── Duplicate rows ────────────────────────────────────────────────────────
    # duplicated() marks every row that is an exact copy of a previous row
    metrics["duplicate_rows"] = int(df.duplicated().sum())

    # ── Missing values per column ─────────────────────────────────────────────
    # We treat both NaN and empty/whitespace-only strings as "missing"
    missing = {}
    for col in df.columns:
        null_count  = df[col].isna().sum()
        blank_count = (df[col].astype(str).str.strip() == "").sum()
        total_missing = int(null_count + blank_count)

        if total_missing > 0:
            pct = round(total_missing / len(df) * 100, 1)
            missing[col] = {"count": total_missing, "pct": pct}

    metrics["missing_values"]        = missing
    metrics["columns_with_missing"]  = len(missing)

    return metrics


def profile_all(datasets: dict[str, pd.DataFrame]) -> dict:
    """
    Profile all datasets and save a combined report.

    Calls profile_dataset() for each entry, prints a summary,
    then writes the full report to JSON.

    Args:
        datasets (dict[str, pd.DataFrame]):
            Mapping of dataset name → DataFrame.
            Typically the Bronze-layer DataFrames.

    Returns:
        dict : Full report — one entry per dataset.
    """
    log.info("=" * 50)
    log.info("Running data profiling")
    log.info("=" * 50)

    report = {}

    for name, df in datasets.items():
        report[name] = profile_dataset(name, df)
        _print_summary(name, report[name])

    # Save report to disk
    _save_report(report)

    log.info("Profiling complete  |  %d datasets profiled", len(report))
    return report


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_summary(name: str, metrics: dict) -> None:
    """
    Print a clean, readable summary for one dataset to the console.

    Args:
        name    (str)  : Dataset name.
        metrics (dict) : Output of profile_dataset().
    """
    if "error" in metrics:
        log.warning("  [%s]  Skipped — %s", name, metrics["error"])
        return

    log.info("  [%s]", name)
    log.info("    Rows            : %d", metrics["row_count"])
    log.info("    Duplicate rows  : %d", metrics["duplicate_rows"])
    log.info("    Columns missing : %d", metrics["columns_with_missing"])

    # Show each column that has missing values
    for col, info in metrics["missing_values"].items():
        log.info("      %-20s  %d missing  (%.1f%%)", col, info["count"], info["pct"])


def _save_report(report: dict) -> None:
    """
    Write the full profiling report to a JSON file.

    Creates the reports directory if it doesn't exist.
    Logs an error if the write fails — profiling results are still
    returned in memory even if the file save fails.

    Args:
        report (dict) : The full report to save.
    """
    try:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        log.info("Report saved  |  %s", REPORT_PATH)
    except OSError as exc:
        log.error("Failed to save report  |  %s", exc)