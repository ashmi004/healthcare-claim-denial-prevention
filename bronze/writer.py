import os
from datetime import datetime
from utils.config import BRONZE_FILES
from utils.logger import get_logger

log = get_logger(__name__)

def save_to_bronze(df, dataset_name):
    """
    Save a dataset to Bronze layer
    """
    try:
        path = BRONZE_FILES[dataset_name]

        # Ensure directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Add metadata
        df["ingestion_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df["source_file"] = dataset_name + ".csv"

        # Save file
        df.to_csv(path, index=False)

        log.info(f"Saved {dataset_name} to Bronze")

        return True

    except Exception as e:
        log.error(f"Error saving {dataset_name}: {str(e)}")
        return False


def save_all_to_bronze(datasets):
    """
    Save all datasets to Bronze layer
    """
    results = {}

    for name, df in datasets.items():
        results[name] = save_to_bronze(df, name)

    return results