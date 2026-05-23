"""
ingestion/loader.py
-------------------
Loads the 4 raw CSV source files into pandas DataFrames.

What this module does:
  - Provides one reusable function: load_csv()
  - Validates file exists before reading
  - Checks required columns are present
  - Logs file name and row count on success
  - Logs a clear error message on failure
  - Does NOT clean or transform data in any way

Usage:
    from ingestion.loader import load_all_datasets
    datasets = load_all_datasets()
    claims_df = datasets["claims"]
"""

import os
import pandas as pd

from utils.logger import get_logger
from utils.config import SOURCE_FILES

# ✅ NEW: standardized error codes
from utils.error_codes import (
    FILE_NOT_FOUND,
    CSV_READ_ERROR,
    MISSING_COLUMN,
)

log = get_logger(__name__)

# ── Required columns per dataset ─────────────────────────────────────────────
# If any of these are missing, loading will fail with a clear message.
# Add or remove column names here if the source schema changes.
REQUIRED_COLUMNS = {
    "claims": [
        "claim_id",
        "patient_id",
        "provider_id",
        "diagnosis_code",
        "procedure_code",
        "billed_amount",
        "claim_date",
    ],
    "provider": [
        "provider_id",
        "doctor_name",
        "specialty",
        "location",
    ],
    "diagnosis": [
        "diagnosis_code",
        "category",
        "severity",
    ],
    "cost": [
        "procedure_code",
        "average_cost",
        "expected_cost",
    ],
}


# ── Core reusable function ────────────────────────────────────────────────────

def load_csv(file_path: str, required_columns: list[str] | None = None) -> pd.DataFrame | None:
    """
    Load a single CSV file into a pandas DataFrame.

    Steps:
      1. Check the file exists on disk.
      2. Read it into a DataFrame (all columns as strings — no type changes).
      3. Validate required columns are present (if a list is provided).
      4. Log success with row count, or log a clear error on failure.

    Args:
        file_path        (str)             : Full path to the CSV file.
        required_columns (list[str] | None): Column names that must be present.
                                             Pass None to skip the column check.

    Returns:
        pd.DataFrame : The loaded data if everything is OK.
        None         : If the file is missing or columns are invalid.
                       Caller should check for None before using the result.
    """

    file_name = os.path.basename(file_path)

    # ── Step 1: Check file exists ─────────────────────────────────────────────
    if not os.path.isfile(file_path):
        log.error(
            "[%s] File not found: '%s'  |  Full path: %s  |  "
            "Check that the file exists in data/raw/ and re-run.",
            FILE_NOT_FOUND,
            file_name,
            file_path,
        )
        return None

    # ── Step 2: Read the CSV ──────────────────────────────────────────────────
    try:
        # dtype=str keeps all values exactly as they appear in the file.
        # We are loading, not cleaning — no type coercion at this stage.
        df = pd.read_csv(file_path, dtype=str)

    except Exception as exc:
        log.error(
            "[%s] Could not read '%s': %s  |  "
            "The file may be corrupt or use an unsupported encoding.",
            CSV_READ_ERROR,
            file_name,
            exc,
        )
        return None

    log.info(
        "Loaded '%s'  —  %d rows, %d columns",
        file_name,
        len(df),
        len(df.columns),
    )

    # ── Step 3: Validate required columns ────────────────────────────────────
    if required_columns:

        # Strip whitespace from real column names to catch CSV formatting quirks
        actual = {c.strip() for c in df.columns}

        missing = [c for c in required_columns if c not in actual]

        if missing:
            log.error(
                "[%s] Column check failed for '%s'  |  "
                "Missing columns: %s  |  "
                "Found: %s",
                MISSING_COLUMN,
                file_name,
                missing,
                sorted(actual),
            )
            return None

        log.info("Column check passed for '%s'", file_name)

    return df


# ── Load all 4 datasets ───────────────────────────────────────────────────────

def load_all_datasets() -> dict[str, pd.DataFrame]:
    """
    Load all four source CSV files defined in config.SOURCE_FILES.

    Calls load_csv() for each file and collects the results.

    - Successfully loaded datasets are included in the returned dict.
    - Failed datasets are skipped and logged — one bad file does not
      stop the others from loading.

    Returns:
        dict[str, pd.DataFrame]:
            Keys are dataset names:
            ("claims", "provider", "diagnosis", "cost").

            Only successfully loaded datasets are present.

    Example:
        datasets = load_all_datasets()

        if "claims" in datasets:
            print(datasets["claims"].head())
    """

    log.info("=" * 50)
    log.info("Loading all source datasets")
    log.info("=" * 50)

    results = {}

    for name, file_path in SOURCE_FILES.items():

        required_cols = REQUIRED_COLUMNS.get(name)

        df = load_csv(
            file_path,
            required_columns=required_cols
        )

        if df is not None:
            results[name] = df

        else:
            log.warning(
                "Dataset '%s' was skipped due to errors above.",
                name,
            )

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("-" * 50)

    log.info(
        "Loading complete  —  %d / %d datasets loaded successfully  %s",
        len(results),
        len(SOURCE_FILES),
        list(results.keys()),
    )

    if len(results) < len(SOURCE_FILES):

        failed = [
            n for n in SOURCE_FILES
            if n not in results
        ]

        log.warning(
            "Failed datasets: %s  |  Check errors above.",
            failed,
        )

    return results