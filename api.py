"""
api.py
------
Simple FastAPI backend for the healthcare pipeline project.

Endpoints:
  GET /health   — confirms the API is running
  GET /claims   — reads Bronze claims CSV and returns rows as JSON

How to run locally (in VS Code terminal):
  1. pip install fastapi uvicorn pandas
  2. python -m uvicorn api:app --reload

Then open in browser:
  http://127.0.0.1:8000/health
  http://127.0.0.1:8000/claims
  http://127.0.0.1:8000/docs      ← auto-generated Swagger UI
"""

import os
import pandas as pd
from fastapi import FastAPI, HTTPException
import json
from utils.logger import get_logger
from utils.error_codes import (
    API_FILE_NOT_FOUND,
    API_READ_ERROR
)
from datetime import datetime

log = get_logger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Claim Denial Pipeline API",
    description="Reads Bronze layer data from the healthcare pipeline",
    version="1.0.0",
)

# Path to the Bronze claims CSV produced by the pipeline
BRONZE_CLAIMS_PATH = os.path.join("data", "bronze", "bronze_claims.csv")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """
    Health check endpoint.

    Returns a simple OK response so you can confirm the API is running.
    Call this first to verify the server started correctly.
    """
    return {"status": "ok", "message": "API is running"}


@app.get("/claims")
def get_claims():
    """
    Read the Bronze claims CSV and return all rows as JSON.

    Steps:
      1. Check the CSV file exists.
      2. Read it with pandas.
      3. Replace NaN values with None so JSON serialises cleanly.
      4. Return the rows as a list of dicts.

    Returns:
      {
        "total_rows": 50,
        "claims": [ { "claim_id": "CLM001", ... }, ... ]
      }

    Raises:
      404 if the CSV file is not found.
      500 if the file cannot be read.
    """
    # Step 1: Check file exists
    if not os.path.isfile(BRONZE_CLAIMS_PATH):
        raise HTTPException(
            status_code=404,
            detail=f"Bronze claims file not found at '{BRONZE_CLAIMS_PATH}'. "
                   "Run the pipeline first: python main.py",
        )

    # Step 2: Read CSV
    try:
        df = pd.read_csv(BRONZE_CLAIMS_PATH, dtype=str)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read claims file: {exc}",
        )

    # Step 3: Replace NaN with None (JSON-safe)
    df = df.where(df.notna(), other=None)

    # Step 4: Return as JSON
    return {
        "total_rows": len(df),
        "claims": df.to_dict(orient="records"),
    }


@app.get("/issues")
def get_issues():
    try:
        file_path = BRONZE_CLAIMS_PATH

        log.info("Issues endpoint called")

        # File exists check
        if not os.path.isfile(file_path):
            log.error(f"{API_FILE_NOT_FOUND} - Bronze file missing")
            raise HTTPException(status_code=404, detail="Bronze file not found")

        df = pd.read_csv(file_path)

        log.debug(f"Columns found: {list(df.columns)}")

        total_rows = len(df)

        # Safe column checking
        missing_counts = {}

        columns_to_check = ["diagnosis_code", "procedure_code", "billed_amount"]

        for col in columns_to_check:
            if col in df.columns:
                missing_counts[col] = int(df[col].isna().sum())
            else:
                missing_counts[col] = "COLUMN NOT FOUND"

        return {
            "total_records": total_rows,
            "missing_summary": missing_counts
        }

    except Exception as e:
        log.error(f"{API_READ_ERROR} - Issue detection failed: {str(e)}")

        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/claim_issues")
def claim_level_issues():
    try:
        file_path = BRONZE_CLAIMS_PATH

        log.info("Claim-level issues endpoint called")

        if not os.path.isfile(file_path):
            log.error(f"{ERROR_CODES['FILE_NOT_FOUND']} - Bronze file missing")
            raise HTTPException(status_code=404, detail="Bronze file not found")

        df = pd.read_csv(file_path)

        results = []

        for _, row in df.iterrows():
            issues = []

            # Check diagnosis
            if pd.isna(row.get("diagnosis_code")):
                issues.append({
                    "reason": "Missing diagnosis_code",
                    "suggestion": "Add diagnosis_code before submission"
                })

            # Check procedure
            if pd.isna(row.get("procedure_code")):
                issues.append({
                    "reason": "Missing procedure_code",
                    "suggestion": "Add procedure_code"
                })

            # Check amount
            if pd.isna(row.get("billed_amount")):
                issues.append({
                    "reason": "Missing billed_amount",
                    "suggestion": "Add billed_amount"
                })

            # Only include problematic claims
            if issues:
                results.append({
                    "claim_id": row.get("claim_id"),
                    "issues": issues
                })

        log.debug(f"Total problematic claims: {len(results)}")

        return {
            "total_problematic_claims": len(results),
            "claims": results[:20]  # limit for readability
        }

    except Exception as e:
        log.error(f"{ERROR_CODES['CSV_ERROR']} - Claim issue detection failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
from pydantic import BaseModel

class Feedback(BaseModel):
    claim_id: str
    field_corrected: str
    new_value: str


@app.post("/feedback")
def save_feedback(feedback: Feedback):
    try:
        log.info("Feedback endpoint called")

        feedback_record = {
            "claim_id": feedback.claim_id,
            "field_corrected": feedback.field_corrected,
            "new_value": feedback.new_value,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        file_path = "data/feedback.json"

        # Load existing data
        if os.path.isfile(file_path):
            with open(file_path, "r") as f:
                try:
                    feedback_list = json.load(f)
                except:
                    feedback_list = []
        else:
            feedback_list = []

        # Append
        feedback_list.append(feedback_record)

        with open(file_path, "w") as f:
            json.dump(feedback_list, f, indent=4)

        return {"message": "Feedback saved", "data": feedback_record}

    except Exception as e:
        log.error(f"{ERROR_CODES['UNKNOWN_ERROR']} - Feedback failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))