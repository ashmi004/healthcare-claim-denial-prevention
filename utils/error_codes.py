# utils/error_codes.py


"""
utils/error_codes.py
====================
Healthcare Claims Pipeline — Enterprise Metadata-Driven Error Registry
"""

from __future__ import annotations
from typing import Any

# ---------------------------------------------------------------------------
# Error object type
# ---------------------------------------------------------------------------

ErrorObject = dict[str, str]


# ===========================================================================
# BASE CLASS — shared registry utilities
# ===========================================================================

class _ErrorRegistry:
    """
    Base class for all error-domain classes.

    Automatically discovers all error dictionaries declared
    inside subclasses.
    """

    @classmethod
    def _collect(cls) -> list[ErrorObject]:
        return [
            val for name, val in vars(cls).items()
            if not name.startswith("_")
            and isinstance(val, dict)
            and "code" in val
        ]

    @classmethod
    def list(cls) -> list[ErrorObject]:
        return cls._collect()

    @classmethod
    def find(cls, code: str) -> ErrorObject | None:
        return next((e for e in cls._collect() if e["code"] == code), None)

    @classmethod
    def by_severity(cls, severity: str) -> list[ErrorObject]:
        return [
            e for e in cls._collect()
            if e.get("severity") == severity.upper()
        ]


# ===========================================================================
# FILE / IO ERRORS
# ===========================================================================

class FileErrors(_ErrorRegistry):

    FILE_NOT_FOUND = {
        "code": "FILE_IO_001",
        "category": "FILE",
        "subcategory": "IO",
        "message": "Source file not found on disk",
        "severity": "CRITICAL"
    }

    CSV_READ_ERROR = {
        "code": "FILE_IO_002",
        "category": "FILE",
        "subcategory": "READ",
        "message": "Failed to read CSV file",
        "severity": "CRITICAL"
    }

    FILE_WRITE_ERROR = {
        "code": "FILE_IO_003",
        "category": "FILE",
        "subcategory": "WRITE",
        "message": "Failed to write output file",
        "severity": "CRITICAL"
    }


# ===========================================================================
# SCHEMA ERRORS
# ===========================================================================

class SchemaErrors(_ErrorRegistry):

    MISSING_COLUMN = {
        "code": "SCHEMA_COL_001",
        "category": "SCHEMA",
        "subcategory": "COLUMN",
        "message": "Required column missing from dataset",
        "severity": "CRITICAL"
    }

    TYPE_MISMATCH = {
        "code": "SCHEMA_COL_002",
        "category": "SCHEMA",
        "subcategory": "TYPE",
        "message": "Column datatype mismatch",
        "severity": "HIGH"
    }

    EMPTY_DATAFRAME = {
        "code": "SCHEMA_COL_003",
        "category": "SCHEMA",
        "subcategory": "DATA",
        "message": "DataFrame contains no rows",
        "severity": "CRITICAL"
    }


# ===========================================================================
# TOKENIZATION ERRORS
# ===========================================================================

class TokenizationErrors(_ErrorRegistry):

    TOKEN_FAILED = {
        "code": "TOKEN_PII_001",
        "category": "TOKENIZATION",
        "subcategory": "PII",
        "message": "Failed to tokenize sensitive field",
        "severity": "CRITICAL"
    }

    KEY_NOT_FOUND = {
        "code": "TOKEN_KEY_001",
        "category": "TOKENIZATION",
        "subcategory": "KEY_MGMT",
        "message": "Encryption key not found",
        "severity": "CRITICAL"
    }


# ===========================================================================
# PIPELINE ERRORS
# ===========================================================================

class PipelineErrors(_ErrorRegistry):

    LOAD_STEP_FAILED = {
        "code": "PIPE_ORCH_001",
        "category": "PIPELINE",
        "subcategory": "ORCHESTRATION",
        "message": "Data loading step failed",
        "severity": "CRITICAL"
    }

    BRONZE_WRITE_FAILED = {
        "code": "PIPE_LAYER_001",
        "category": "PIPELINE",
        "subcategory": "LAYER",
        "message": "Failed to write Bronze layer",
        "severity": "CRITICAL"
    }

    RESOURCE_EXHAUSTED = {
        "code": "PIPE_ORCH_002",
        "category": "PIPELINE",
        "subcategory": "RESOURCE",
        "message": "Pipeline ran out of compute resources",
        "severity": "HIGH"
    }


# ===========================================================================
# API ERRORS
# ===========================================================================

class ApiErrors(_ErrorRegistry):

    API_FILE_NOT_FOUND = {
        "code": "API_HTTP_001",
        "category": "API",
        "subcategory": "HTTP",
        "message": "Requested resource not found",
        "severity": "MEDIUM"
    }

    INVALID_REQUEST_PARAMS = {
        "code": "API_HTTP_002",
        "category": "API",
        "subcategory": "REQUEST",
        "message": "Invalid request parameters",
        "severity": "MEDIUM"
    }

    INTERNAL_SERVER_ERROR = {
        "code": "API_SRV_001",
        "category": "API",
        "subcategory": "SERVER",
        "message": "Internal server error",
        "severity": "CRITICAL"
    }


# ===========================================================================
# VALIDATION ERRORS
# ===========================================================================

class ValidationErrors(_ErrorRegistry):

    VALIDATION_FAILED = {
        "code": "VAL_CLAIM_001",
        "category": "VALIDATION",
        "subcategory": "CLAIM",
        "message": "Claim failed validation",
        "severity": "HIGH"
    }

    CPT_ICD_MISMATCH = {
        "code": "VAL_CLAIM_002",
        "category": "VALIDATION",
        "subcategory": "CODING",
        "message": "Procedure code does not match diagnosis code",
        "severity": "MEDIUM"
    }

    MISSING_REQUIRED_FIELD = {
        "code": "VAL_CLAIM_003",
        "category": "VALIDATION",
        "subcategory": "COMPLETENESS",
        "message": "Required claim field missing",
        "severity": "HIGH"
    }

    INVALID_FIELD_VALUE = {
        "code": "VAL_CLAIM_004",
        "category": "VALIDATION",
        "subcategory": "INTEGRITY",
        "message": "Invalid field value detected",
        "severity": "MEDIUM"
    }

    INVALID_DATE = {
        "code": "VAL_CLAIM_005",
        "category": "VALIDATION",
        "subcategory": "DATE",
        "message": "Invalid or future claim date",
        "severity": "LOW"
    }


# ===========================================================================
# GLOBAL REGISTRY
# ===========================================================================

_ALL_CLASSES = [
    FileErrors,
    SchemaErrors,
    TokenizationErrors,
    PipelineErrors,
    ApiErrors,
    ValidationErrors,
]


# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def get_all_errors() -> list[ErrorObject]:
    """
    Return all registered errors.
    """

    all_errors: list[ErrorObject] = []

    for cls in _ALL_CLASSES:
        all_errors.extend(cls.list())

    return sorted(all_errors, key=lambda e: e["code"])


def find_by_code(code: str) -> ErrorObject | None:
    """
    Search all error registries by code.
    """

    for cls in _ALL_CLASSES:
        result = cls.find(code)

        if result is not None:
            return result

    return None


# ===========================================================================
# ACCESSOR HELPERS
# ===========================================================================

def get_error_code(error_obj: ErrorObject) -> str:
    return error_obj["code"]


def get_error_message(error_obj: ErrorObject) -> str:
    return error_obj["message"]


def get_error_category(error_obj: ErrorObject) -> str:
    return error_obj["category"]


# ===========================================================================
# STANDARDIZED LOGGER HELPER
# ===========================================================================

def log_error(logger: Any, error_obj: ErrorObject, detail: str = "") -> None:
    """
    Standardized enterprise logging helper.
    """

    code = error_obj["code"]
    message = error_obj["message"]
    severity = error_obj.get("severity", "LOW")

    suffix = f" — {detail}" if detail else ""

    full_msg = f"[{code}] {message}{suffix}"

    if severity == "CRITICAL":
        logger.critical(full_msg)

    elif severity == "HIGH":
        logger.error(full_msg)

    elif severity == "MEDIUM":
        logger.warning(full_msg)

    else:
        logger.info(full_msg)

