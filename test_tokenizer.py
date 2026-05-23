from ingestion.loader import load_all_datasets
from utils.tokenizer import tokenize_column

print("Loading datasets...\n")

datasets = load_all_datasets()

# Get claims dataset
claims_df = datasets.get("claims")

if claims_df is None:
    print("Claims data not loaded")
    exit()

print("\nBefore tokenization:\n")
print(claims_df[["patient_id"]].head())

# Apply tokenization
tokenized_df = tokenize_column(claims_df, column="patient_id")

print("\nAfter tokenization:\n")
print(tokenized_df[["patient_id"]].head())