import pandas as pd
from datetime import datetime
from pathlib import Path


FEEDBACK_FILE = Path(
    "feedback/feedback_data.csv"
)


def log_feedback(

    claim_id,
    predicted_risk,
    priority_level,
    analyst_feedback
):

    feedback_entry = {

        "claim_id": claim_id,

        "predicted_risk": predicted_risk,

        "priority_level": priority_level,

        "analyst_feedback": analyst_feedback,

        "timestamp": datetime.now()
    }

    df = pd.DataFrame(
        [feedback_entry]
    )

    if FEEDBACK_FILE.exists():

        df.to_csv(

            FEEDBACK_FILE,

            mode="a",

            header=False,

            index=False
        )

    else:

        df.to_csv(

            FEEDBACK_FILE,

            index=False
        )