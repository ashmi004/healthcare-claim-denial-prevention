import os

# Base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw")
BRONZE_DATA_PATH = os.path.join(BASE_DIR, "data", "bronze")

BRONZE_DIR=BRONZE_DATA_PATH
# Log path
LOG_PATH = os.path.join(BASE_DIR, "logs")

# Reports path
REPORTS_DIR = os.path.join(BASE_DIR, "data", "reports")
# Input files (IMPORTANT)
SOURCE_FILES = {
    "claims": os.path.join(RAW_DATA_PATH, "claims.csv"),
    "provider": os.path.join(RAW_DATA_PATH, "provider.csv"),
    "diagnosis": os.path.join(RAW_DATA_PATH, "diagnosis.csv"),
    "cost": os.path.join(RAW_DATA_PATH, "cost.csv"),
}

# Output files
BRONZE_FILES = {
    "claims": os.path.join(BRONZE_DATA_PATH, "bronze_claims.csv"),
    "provider": os.path.join(BRONZE_DATA_PATH, "bronze_provider.csv"),
    "diagnosis": os.path.join(BRONZE_DATA_PATH, "bronze_diagnosis.csv"),
    "cost": os.path.join(BRONZE_DATA_PATH, "bronze_cost.csv"),
}