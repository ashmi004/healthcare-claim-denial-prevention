import joblib
import pandas as pd
import numpy as np

from core.claim_loader import load_claim

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

MODEL_PATH = "models/logistic_regression.pkl"
FEATURES_PATH = "models/feature_names.pkl"

# ---------------------------------------------------------
# Load model + feature names
# ---------------------------------------------------------

model = joblib.load(MODEL_PATH)

feature_names = joblib.load(FEATURES_PATH)

# ---------------------------------------------------------
# Prediction Function
# ---------------------------------------------------------

def predict_claim_risk(claim_data):

    # Convert claim to DataFrame
    claim_df = pd.DataFrame([claim_data])

    # Keep only model-required columns
    claim_df = claim_df.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Replace invalid values
    claim_df = claim_df.replace(
        [np.inf, -np.inf],
        0
    ).fillna(0)

    # Predict denial probability
    probability = model.predict_proba(
        claim_df
    )[0][1]

    return round(float(probability), 4)

# ---------------------------------------------------------
# Main Test
# ---------------------------------------------------------

if __name__ == "__main__":

    claim_id = input("Enter Claim ID: ")

    claim_data = load_claim(claim_id)

    denial_risk = predict_claim_risk(claim_data)

    print("\n" + "=" * 50)

    print(f"Claim ID: {claim_id}")

    print(f"Predicted Denial Risk: {denial_risk}")

    print("=" * 50)