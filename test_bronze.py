from ingestion.loader import load_all_datasets
from utils.tokenizer import tokenize_column
from bronze.writer import save_all_to_bronze

print("Running Bronze pipeline...\n")

# Step 1: Load
datasets = load_all_datasets()

# Step 2: Tokenize claims
claims_df = datasets.get("claims")

if claims_df is None:
    print("Claims not loaded")
    exit()

tokenized_claims = tokenize_column(claims_df, "patient_id")

datasets["claims"] = tokenized_claims

# Step 3: Save to Bronze
results = save_all_to_bronze(datasets)

print("\nBronze Results:")
print(results)