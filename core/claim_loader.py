import pandas as pd

GOLD_PATH = "data/gold/gold_claims_features.csv"

def load_claim(claim_id):

    df = pd.read_csv(GOLD_PATH)

    claim = df[df["claim_id"] == claim_id]

    if claim.empty:
        raise ValueError(
            f"Claim ID {claim_id} not found"
        )

    return claim.iloc[0].to_dict()


if __name__ == "__main__":

    claim_id = input("Enter Claim ID: ")

    claim = load_claim(claim_id)

    print("\nCLAIM LOADED:\n")

    print(claim)