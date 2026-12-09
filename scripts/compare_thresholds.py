from pathlib import Path

import pandas as pd
import mlflow

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "final_evaluation"

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("EXP-11_Threshold_Comparison")

df = pd.read_csv(
    RESULTS_DIR / "validation_predictions.csv"
)

rows = []

with mlflow.start_run(
    run_name="validation_threshold_comparison"
):

    mlflow.log_param("dataset", "validation")
    mlflow.log_param("images", len(df))

    for threshold in THRESHOLDS:

        accepted = df[
            df["confidence"] >= threshold
        ]

        total = len(df)
        accepted_count = len(accepted)
        rejected_count = total - accepted_count

        correct_count = int(
            (
                accepted["true_label"]
                == accepted["predicted_label"]
            ).sum()
        )

        incorrect_count = accepted_count - correct_count

        coverage = accepted_count / total

        accepted_accuracy = (
            correct_count / accepted_count
            if accepted_count > 0
            else float("nan")
        )

        row = {
            "threshold": threshold,
            "total_images": total,
            "accepted": accepted_count,
            "rejected": rejected_count,
            "correct_accepted": correct_count,
            "incorrect_accepted": incorrect_count,
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy
        }

        rows.append(row)

        step = round(threshold * 100)

        mlflow.log_metrics({
            "coverage": coverage,
            "accepted": accepted_count,
            "rejected": rejected_count,
            "correct_accepted": correct_count,
            "incorrect_accepted": incorrect_count
        }, step=step)

        if accepted_count > 0:
            mlflow.log_metric(
                "accepted_accuracy",
                accepted_accuracy,
                step=step
            )

    results = pd.DataFrame(rows)

    output_path = (
        RESULTS_DIR / "threshold_comparison.csv"
    )

    results.to_csv(output_path, index=False)

    mlflow.log_artifact(str(output_path))

print("\n=== THRESHOLD COMPARISON ===\n")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(f"\nSaved: {output_path}")