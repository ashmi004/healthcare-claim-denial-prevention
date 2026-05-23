"""
main.py
-------
Entry point for the Week 1 healthcare data pipeline.

Runs four steps in sequence:
  Step 1 — Load all 4 source CSV files
  Step 2 — Tokenize PHI fields in claims data
  Step 3 — Save all datasets to the Bronze layer
  Step 4 — Profile Bronze data and save quality report

How to run:
    python main.py

Exit codes:
    0 — all steps completed successfully
    1 — pipeline stopped due to a critical error (check logs)
"""

import sys

from ingestion.loader    import load_all_datasets
from utils.tokenizer import tokenize_column
from bronze.writer       import save_all_to_bronze
from profiling.profiler  import profile_all
from utils.logger        import get_logger

from utils.error_codes import (
    LOAD_STEP_FAILED,
    TOKEN_STEP_FAILED,
    BRONZE_STEP_FAILED,
    PROFILE_STEP_FAILED
)

log = get_logger("main")


# ── Helpers ───────────────────────────────────────────────────────────────────

def log_step(number: int, title: str) -> None:
    """Print a visible step header so the log is easy to scan."""
    log.info("")
    log.info("=" * 50)
    log.info("  STEP %d — %s", number, title)
    log.info("=" * 50)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline() -> int:
    """
    Execute all four pipeline steps in order.

    Each step is wrapped in its own try/except so:
      - The error message tells you exactly which step failed.
      - Steps 1–3 are critical: a failure stops the pipeline.
      - Step 4 (profiling) is non-critical: a failure is logged
        but the pipeline still exits with success since the data
        is already safely written.

    Returns:
        int : 0 for success, 1 for failure.
    """
    log.info("Pipeline starting.")

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    log_step(1, "Load source datasets")
    try:
        datasets = load_all_datasets()

        if not datasets:
            log.error("Step 1 failed  |  No datasets loaded  |  Check data/raw/ folder.")
            return 1

        log.info("Step 1 complete  |  %d datasets loaded: %s", len(datasets), list(datasets.keys()))

    except Exception as exc:
        log.error("Step 1 failed  |  Unexpected error  |  %s", exc, exc_info=True)
        return 1

    # ── Step 2: Tokenize PHI fields ───────────────────────────────────────────
    log_step(2, "Tokenize PHI fields")
    try:
        # Tokenize patient_id in claims — other datasets have no PHI fields
        if "claims" in datasets:
            datasets["claims"] = tokenize_column(datasets["claims"], column="patient_id")
            log.info("Step 2 complete  |  patient_id tokenized in claims.")
        else:
            log.warning("Step 2 skipped  |  'claims' dataset not available.")

    except Exception as exc:
        log.error("Step 2 failed  |  Tokenization error  |  %s", exc, exc_info=True)
        return 1

    # ── Step 3: Write Bronze layer ────────────────────────────────────────────
    log_step(3, "Save Bronze tables")
    try:
        results = save_all_to_bronze(datasets)

        failed = [name for name, ok in results.items() if not ok]
        if failed:
            log.error("Step 3 partial failure  |  These datasets were not saved: %s", failed)
            return 1

        log.info("Step 3 complete  |  All Bronze tables saved.")

    except Exception as exc:
        log.error("Step 3 failed  |  Bronze write error  |  %s", exc, exc_info=True)
        return 1

    # ── Step 4: Profile data ──────────────────────────────────────────────────
    log_step(4, "Run data profiling")
    try:
        profile_all(datasets)
        log.info("Step 4 complete  |  Profiling report saved.")

    except Exception as exc:
        # Non-critical — data is already written safely
        log.error("Step 4 failed  |  Profiling error  |  %s", exc, exc_info=True)
        log.warning("Profiling failed but Bronze data is intact.")

    # ── Done ──────────────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 50)
    log.info("  Pipeline complete.")
    log.info("=" * 50)
    return 0


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(run_pipeline())



