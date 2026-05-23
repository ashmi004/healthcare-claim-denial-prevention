"""
ingestion/tokenizer.py
----------------------
Replaces PHI field values (e.g. patient_id) with opaque tokens.

What this module does:
  - Replaces a real PHI value with a random token (e.g. TKN-3A7F2C91)
  - Same input value always gets the same token (deterministic)
  - Saves the token → original mapping to a JSON file (the "vault")
  - Never modifies other columns — only the PHI column you specify
  - Does NOT use any encryption library — this is a simulation

Why determinism matters:
  If patient PAT001 appears in both claims and provider tables,
  they must receive the same token so downstream joins still work.

Usage:
    from ingestion.tokenizer import tokenize_column
    tokenized_df = tokenize_column(df, column="patient_id")
"""

import json
import os
import secrets

import pandas as pd

from utils.logger import get_logger
from utils.config import BASE_DIR

from utils.error_codes import (
    TOKEN_VAULT_READ,
    TOKEN_VAULT_WRITE,
    TOKEN_FAILED
)

log = get_logger(__name__)

# Where the token vault file is saved on disk
VAULT_PATH = os.path.join(BASE_DIR, "data", "token_vault.json")


# ── Core function ─────────────────────────────────────────────────────────────

def tokenize_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Replace every value in `column` with a token.

    How it works:
      1. Load the existing vault from disk (if any prior runs exist).
      2. For each unique value in the column:
           - If already in the vault → reuse the same token.
           - If new → generate a fresh random token and store it.
      3. Replace the column values with their tokens.
      4. Save the updated vault back to disk.

    Args:
        df     (pd.DataFrame) : The DataFrame containing the PHI column.
        column (str)          : Name of the column to tokenize (e.g. "patient_id").

    Returns:
        pd.DataFrame : A copy of df with the specified column tokenized.
                       The original df is not modified.
        Returns the original df unchanged if the column is missing or
        an error occurs — always check logs when the output looks wrong.
    """
    # ── Guard: column must exist ──────────────────────────────────────────────
    if column not in df.columns:
        log.error(
            "Tokenization failed  |  Column '%s' not found in DataFrame  |  "
            "Available columns: %s",
            column, list(df.columns),
        )
        return df  # return unchanged — do not crash the pipeline

    # ── Load existing vault (tokens from previous runs) ───────────────────────
    vault = _load_vault()
    tokens_before = len(vault)

    # ── Build token mapping for every unique value in this column ─────────────
    # We tokenize unique values (not every row) so the same value always
    # maps to the same token regardless of how many rows contain it.
    unique_values = df[column].dropna().unique()

    for raw_value in unique_values:
        key = str(raw_value).strip()
        if key not in vault:
            vault[key] = _generate_token()  # only generate if not seen before

    # ── Replace column values with their tokens ───────────────────────────────
    result = df.copy()  # never mutate the caller's DataFrame
    result[column] = result[column].map(
        lambda val: vault.get(str(val).strip(), "TKN-NULL") if pd.notna(val) else "TKN-NULL"
    )

    # ── Log how many records were tokenized ───────────────────────────────────
    new_tokens = len(vault) - tokens_before
    log.info(
        "Tokenized column '%s'  |  %d records processed  |  "
        "%d new tokens created  |  %d total in vault",
        column, len(result), new_tokens, len(vault),
    )

    # ── Save updated vault to disk ────────────────────────────────────────────
    _save_vault(vault)

    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _generate_token() -> str:
    """
    Generate a random token string.

    Format: TKN-<8 random hex characters>
    Example: TKN-3A7F2C91

    Uses secrets.token_hex() which is cryptographically random —
    tokens cannot be guessed or reverse-engineered.
    No encryption library needed; this is standard Python.

    Returns:
        str: A unique token string.
    """
    return f"TKN-{secrets.token_hex(4).upper()}"


def _load_vault() -> dict:
    """
    Load the token vault from disk.

    The vault is a plain JSON file that maps original PHI values to tokens.
    If the file doesn't exist yet (first run), return an empty dict.
    If the file is corrupted, log a warning and start fresh.

    Returns:
        dict: { "PAT001": "TKN-3A7F2C91", ... }
    """
    if not os.path.isfile(VAULT_PATH):
        log.info("No vault found at '%s'  |  Starting with empty vault.", VAULT_PATH)
        return {}

    try:
        with open(VAULT_PATH, "r", encoding="utf-8") as fh:
            vault = json.load(fh)
        log.info("Vault loaded  |  %d existing mappings found.", len(vault))
        return vault
    except (json.JSONDecodeError, OSError) as exc:
        log.warning(
            "Could not read vault file: %s  |  Starting with empty vault. "
            "Existing tokens will be regenerated.",
            exc,
        )
        return {}


def _save_vault(vault: dict) -> None:
    """
    Save the in-memory vault to disk as JSON.

    Creates the data/ directory if it doesn't exist.
    Logs an error if the write fails — tokens are still in memory
    for this run but won't persist to the next.

    Args:
        vault (dict): The full token mapping to save.
    """
    try:
        os.makedirs(os.path.dirname(VAULT_PATH), exist_ok=True)
        with open(VAULT_PATH, "w", encoding="utf-8") as fh:
            json.dump(vault, fh, indent=2)
        log.info("Vault saved  |  %d mappings written to '%s'", len(vault), VAULT_PATH)
    except OSError as exc:
        log.error(
            "Failed to save vault: %s  |  Tokens exist in memory only this run.",
            exc,
        )