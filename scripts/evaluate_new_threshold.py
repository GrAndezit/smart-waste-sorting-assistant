from pathlib import Path

import pandas as pd
import mlflow

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "final_evaluation"

THRESHOLD = float(
    pd.read_csv(RESULTS_DIR / "final_selected_threshold.csv")
    .iloc[0]["threshold"]
)

SPLITS = ["validation", "test", "stress"]

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("EXP-12_Final_Threshold_Evaluation")

rows = []

with mlflow.start_run(run_name="threshold_065"):

    mlflow.log_param("confidence_threshold", THRESHOLD)

    for split in SPLITS:

        df = pd.read_csv(
            RESULTS_DIR / f"{split}_predictions.csv"
        )

        accepted = df[df["confidence"] >= THRESHOLD]

        total = len(df)
        accepted_count = len(accepted)
        rejected_count = total - accepted_count

        correct = int(
            (
                accepted["true_label"]
                == accepted["predicted_label"]
            ).sum()
        )

        incorrect = accepted_count - correct

        coverage = accepted_count / total

        accepted_accuracy = (
            correct / accepted_count
            if accepted_count > 0
            else float("nan")
        )

        row = {
            "split": split,
            "threshold": THRESHOLD,
            "total_images": total,
            "accepted": accepted_count,
            "rejected": rejected_count,
            "correct_accepted": correct,
            "incorrect_accepted": incorrect,
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy
        }

        rows.append(row)

        mlflow.log_metrics({
            f"{split}_coverage": coverage,
            f"{split}_accepted": accepted_count,
            f"{split}_rejected": rejected_count,
            f"{split}_correct_accepted": correct,
            f"{split}_incorrect_accepted": incorrect
        })

        if accepted_count > 0:
            mlflow.log_metric(
                f"{split}_accepted_accuracy",
                accepted_accuracy
            )

    results = pd.DataFrame(rows)

    output_path = (
        RESULTS_DIR / "final_threshold_065.csv"
    )

    results.to_csv(output_path, index=False)

    mlflow.log_artifact(str(output_path))

print("\n=== FINAL THRESHOLD EVALUATION ===\n")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(f"\nSaved: {output_path}")
