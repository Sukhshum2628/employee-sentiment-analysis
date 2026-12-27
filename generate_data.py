import os
import random
from datetime import datetime, timedelta
import pandas as pd

random.seed(42)

EMPLOYEES = [
    ("E001", "Alice Johnson", "Engineering"),
    ("E002", "Bob Smith", "Engineering"),
    ("E003", "Carol Davis", "Product"),
    ("E004", "David Lee", "Sales"),
    ("E005", "Eva Martinez", "HR"),
    ("E006", "Frank Wilson", "Engineering"),
    ("E007", "Grace Kim", "Marketing"),
    ("E008", "Henry Brown", "Sales"),
]

POSITIVE_MSGS = [
    "Great collaboration on the sprint release today, really proud of the team!",
    "Thanks for the helpful feedback and support on the client demo.",
    "Excited about the new roadmap and growth opportunities this quarter.",
    "Awesome job everyone, the deployment went smoothly and ahead of schedule.",
    "I appreciate the recognition and clear communication from leadership.",
]

NEUTRAL_MSGS = [
    "Attended the weekly sync and updated the project tracker.",
    "Please review the attached document before Friday's meeting.",
    "The quarterly report has been uploaded to the shared drive.",
    "Scheduled a follow-up call for next Tuesday at 2 PM.",
    "Standard maintenance window is planned for this weekend.",
]

NEGATIVE_MSGS = [
    "Feeling overwhelmed with constant overtime and unclear priorities.",
    "Frustrated by the repeated delays and lack of support on this ticket.",
    "Burnout is becoming a serious issue with the current workload.",
    "Disappointed with how the recent reorganization was communicated.",
    "Another missed deadline due to broken tooling and poor coordination.",
]


def generate_dataset(output_path: str = "data/employee_messages.csv", n_rows: int = 240) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    start_date = datetime(2026, 1, 1)
    rows = []

    for _ in range(n_rows):
        emp_id, name, dept = random.choice(EMPLOYEES)
        day_offset = random.randint(0, 180)
        msg_date = (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")

        # Give Bob Smith & Henry Brown higher negative probability to simulate flight risk
        if emp_id in ("E002", "E008"):
            pool = random.choices(
                [POSITIVE_MSGS, NEUTRAL_MSGS, NEGATIVE_MSGS],
                weights=[0.15, 0.25, 0.60],
            )[0]
        else:
            pool = random.choices(
                [POSITIVE_MSGS, NEUTRAL_MSGS, NEGATIVE_MSGS],
                weights=[0.45, 0.35, 0.20],
            )[0]

        rows.append(
            {
                "employee_id": emp_id,
                "employee_name": name,
                "department": dept,
                "date": msg_date,
                "message": random.choice(pool),
            }
        )

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows at {output_path}")


if __name__ == "__main__":
    generate_dataset()
