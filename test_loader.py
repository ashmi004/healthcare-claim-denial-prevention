from ingestion.loader import load_all_datasets
from utils.logger import get_logger

log = get_logger(__name__)

def main():
    log.info("Testing full dataset loading...")

    datasets = load_all_datasets()

    if not datasets:
        log.error("No datasets loaded")
        return

    print("\n--- Loaded Datasets ---\n")

    for name, df in datasets.items():
        print(f"{name}: {df.shape}")
        print(df.head())
        print("-" * 40)


if __name__ == "__main__":
    main()