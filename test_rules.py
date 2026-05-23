from validation.rules import check_invalid_billed_amount

sample_claim = {
    "claim_id": "CLM002",
    "billed_amount": "-500"
}

print(check_invalid_billed_amount(sample_claim))