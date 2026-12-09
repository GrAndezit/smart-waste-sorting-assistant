from pathlib import Path
import shutil
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset import create_dataloader, CLASSES
from models import EfficientNetFineTuned
from train_baseline import set_seed


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = RESULTS_DIR / "final_evaluation"

EVAL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPERIMENT_NAME = "EXP-07_Final_Model_Evaluation"

BATCH_SIZE = 32
NUM_WORKERS = 0

LABELS = list(range(len(CLASSES)))

FINAL_THRESHOLD = 0.65


# ============================================================
# SELECT FINAL MODEL
# ============================================================

def load_final_model():

    summary = pd.read_csv(
        RESULTS_DIR / "weighted_summary.csv"
    )

    best = summary.loc[
        summary["val_macro_f1"].idxmax()
    ]

    seed = int(best["seed"])

    source_path = (
        MODEL_DIR / f"weighted_seed_{seed}.pth"
    )

    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["classes"] != CLASSES:
        raise ValueError("Class order mismatch")

    if checkpoint["seed"] != seed:
        raise ValueError("Seed mismatch")

    set_seed(seed)

    model = EfficientNetFineTuned(
        num_classes=len(CLASSES),
        dropout=checkpoint["dropout"],
        pretrained=False,
        unfreeze_blocks=checkpoint["unfreeze_blocks"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    final_path = MODEL_DIR / "final_model.pth"

    shutil.copy2(source_path, final_path)

    print("\n=== SELECTED FINAL MODEL ===")
    print(f"Source: {source_path.name}")
    print(f"Seed: {seed}")
    print(f"Epoch: {checkpoint['epoch']}")

    print(
        f"Validation Macro-F1: "
        f"{checkpoint['val_macro_f1']:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{checkpoint['val_accuracy']:.4f}"
    )

    return model, checkpoint, final_path


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def predict(model, split, seed):

    loader = create_dataloader(
        split=split,
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=NUM_WORKERS,
        seed=seed
    )

    model.eval()

    all_labels = []
    all_probabilities = []

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        all_labels.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    labels = np.concatenate(all_labels)

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    print(
        f"\n{split}: "
        f"{len(labels)} images evaluated"
    )

    return {
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "confidence": confidence,
        "inference_time_seconds": elapsed
    }


# ============================================================
# CONFIDENCE THRESHOLD
# ============================================================

def select_threshold(validation):

    labels = validation["labels"]
    predictions = validation["predictions"]
    confidence = validation["confidence"]

    correct = predictions == labels

    rows = []

    for threshold in np.linspace(0.0, 1.0, 101):

        accepted = confidence >= threshold

        accepted_count = int(accepted.sum())

        coverage = accepted_count / len(labels)

        accepted_accuracy = (
            float(correct[accepted].mean())
            if accepted_count > 0
            else np.nan
        )

        rows.append({
            "threshold": float(threshold),
            "coverage": coverage,
            "accepted_count": accepted_count,
            "rejected_count": (
                len(labels) - accepted_count
            ),
            "accepted_accuracy": accepted_accuracy
        })

    df = pd.DataFrame(rows)

    # The final threshold was chosen from the recorded validation
    # comparison and evaluated separately on test and stress images.
    best = df.loc[
        np.isclose(df["threshold"], FINAL_THRESHOLD)
    ].iloc[0]

    selection_reason = "final_validation_choice"

    threshold = float(best["threshold"])

    df.to_csv(
        EVAL_DIR / "threshold_analysis.csv",
        index=False
    )

    pd.DataFrame([{
        **best.to_dict(),
        "selection_reason": selection_reason
    }]).to_csv(
        EVAL_DIR / "final_selected_threshold.csv",
        index=False
    )

    # Coverage vs accuracy plot

    valid = df.dropna(
        subset=["accepted_accuracy"]
    ).sort_values("coverage")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        valid["coverage"] * 100,
        valid["accepted_accuracy"] * 100
    )

    ax.scatter(
        best["coverage"] * 100,
        best["accepted_accuracy"] * 100,
        label=f"Selected threshold: {threshold:.2f}"
    )

    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Accuracy of accepted predictions (%)")
    ax.set_title("Validation: Coverage vs Accuracy")

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        EVAL_DIR / "coverage_vs_accuracy.png",
        dpi=200
    )

    plt.close(fig)

    print("\n=== CONFIDENCE THRESHOLD ===")
    print(f"Threshold: {threshold:.2f}")

    print(
        f"Validation coverage: "
        f"{best['coverage']:.2%}"
    )

    print(
        f"Accepted accuracy: "
        f"{best['accepted_accuracy']:.2%}"
    )

    print(f"Selection reason: {selection_reason}")

    mlflow.log_param(
        "confidence_threshold",
        threshold
    )

    mlflow.log_param(
        "threshold_selection_reason",
        selection_reason
    )

    mlflow.log_metrics({
        "threshold_validation_coverage":
            float(best["coverage"]),

        "threshold_validation_accepted_accuracy":
            float(best["accepted_accuracy"])
    })

    return threshold


# ============================================================
# EVALUATE DATASET
# ============================================================

def evaluate(data, split, threshold):

    labels = data["labels"]
    predictions = data["predictions"]
    probabilities = data["probabilities"]
    confidence = data["confidence"]

    # Standard classification metrics

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    # Per-class metrics

    report = classification_report(
        labels,
        predictions,
        labels=LABELS,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        EVAL_DIR / f"{split}_classification_report.csv"
    )

    # Confidence-based rejection

    accepted = confidence >= threshold

    accepted_count = int(accepted.sum())
    rejected_count = len(labels) - accepted_count

    coverage = accepted_count / len(labels)

    accepted_accuracy = (
        accuracy_score(
            labels[accepted],
            predictions[accepted]
        )
        if accepted_count > 0
        else np.nan
    )

    # Save individual predictions

    top3_indices = np.argsort(
        -probabilities,
        axis=1
    )[:, :3]

    rows = []

    for i in range(len(labels)):

        row = {
            "sample_index": i,

            "true_label":
                CLASSES[labels[i]],

            "predicted_label":
                CLASSES[predictions[i]],

            "confidence":
                float(confidence[i]),

            "correct":
                bool(labels[i] == predictions[i]),

            "accepted":
                bool(accepted[i]),

            "final_output":
                CLASSES[predictions[i]]
                if accepted[i]
                else "UNSURE"
        }

        for rank, class_idx in enumerate(
            top3_indices[i],
            start=1
        ):

            row[f"top{rank}_label"] = CLASSES[class_idx]

            row[f"top{rank}_confidence"] = float(
                probabilities[i, class_idx]
            )

        for class_idx, class_name in enumerate(CLASSES):

            row[f"prob_{class_name}"] = float(
                probabilities[i, class_idx]
            )

        rows.append(row)

    predictions_df = pd.DataFrame(rows)

    predictions_df.to_csv(
        EVAL_DIR / f"{split}_predictions.csv",
        index=False
    )

    # Confusion matrix

    cm = confusion_matrix(
        labels,
        predictions,
        labels=LABELS
    )

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        EVAL_DIR / f"{split}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=True
    )

    ax.set_title(
        f"{split.capitalize()} — Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        EVAL_DIR / f"{split}_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # Summary

    result = {
        "split": split,
        "images": len(labels),

        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),

        "macro_precision":
            float(report["macro avg"]["precision"]),

        "macro_recall":
            float(report["macro avg"]["recall"]),

        "confidence_threshold": threshold,

        "coverage": float(coverage),

        "accepted_count": accepted_count,
        "rejected_count": rejected_count,

        "accepted_accuracy":
            float(accepted_accuracy),

        "mean_confidence":
            float(confidence.mean()),

        "inference_time_seconds":
            data["inference_time_seconds"]
    }

    mlflow.log_metrics({
        f"{split}_{key}": float(value)
        for key, value in result.items()
        if key != "split" and np.isfinite(value)
    })

    print(f"\n=== {split.upper()} RESULTS ===")

    print(f"Images: {len(labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print(f"Threshold: {threshold:.2f}")
    print(f"Coverage: {coverage:.2%}")

    print(f"Accepted: {accepted_count}")
    print(f"Rejected: {rejected_count}")

    print(
        f"Accepted Accuracy: "
        f"{accepted_accuracy:.4f}"
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    mlflow.set_tracking_uri(
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    model, checkpoint, final_path = load_final_model()

    seed = checkpoint["seed"]

    with mlflow.start_run(
        run_name=f"final_evaluation_seed_{seed}"
    ):

        mlflow.log_params({
            "architecture": "EfficientNet-B0",

            "training_strategy":
                "partial_finetuning_with_class_weighting",

            "selected_seed": seed,
            "selected_epoch": checkpoint["epoch"],

            "source_checkpoint":
                f"weighted_seed_{seed}.pth",

            "selection_metric": "validation_macro_f1",

            "class_weighting": True,
            "augmentation": False,
            "scheduler": "None",

            "unfreeze_blocks":
                checkpoint["unfreeze_blocks"],

            "dropout":
                checkpoint["dropout"],

            "device": str(DEVICE),
            "batch_size": BATCH_SIZE
        })

        # Select threshold using validation only

        validation = predict(
            model,
            "validation",
            seed
        )

        threshold = select_threshold(
            validation
        )

        results = []

        results.append(
            evaluate(
                validation,
                "validation",
                threshold
            )
        )

        # Test and Stress are evaluated
        # only after the threshold is fixed

        for split in ["test", "stress"]:

            data = predict(
                model,
                split,
                seed
            )

            results.append(
                evaluate(
                    data,
                    split,
                    threshold
                )
            )

        summary = pd.DataFrame(results)

        summary.to_csv(
            EVAL_DIR / "evaluation_summary.csv",
            index=False
        )

        mlflow.log_artifacts(
            str(EVAL_DIR)
        )

        mlflow.log_artifact(
            str(final_path)
        )

        print("\n=== FINAL EVALUATION SUMMARY ===")

        print(
            summary.to_string(index=False)
        )

    print("\nFinal evaluation completed successfully.")


if __name__ == "__main__":
    main()
