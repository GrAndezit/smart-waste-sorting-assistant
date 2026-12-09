import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from dataset import create_dataloader, CLASSES
from models import BaselineCNN


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPERIMENT_NAME = "EXP-01_Baseline_CNN_Final"

SEEDS = [42, 123, 2026]

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
DROPOUT = 0.3

NUM_WORKERS = 0


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# TRAINING / VALIDATION EPOCH
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    predictions = []
    targets = []

    for images, labels in tqdm(
        loader,
        leave=False,
        desc="Train" if training else "Validation"
    ):

        images = images.to(
            DEVICE, non_blocking=True
        )

        labels = labels.to(
            DEVICE, non_blocking=True
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions.extend(
            outputs.argmax(dim=1).detach().cpu().tolist()
        )

        targets.extend(
            labels.detach().cpu().tolist()
        )

    return {
        "loss": total_loss / len(loader.dataset),

        "accuracy": accuracy_score(
            targets,
            predictions
        ),

        "macro_f1": f1_score(
            targets,
            predictions,
            labels=list(range(len(CLASSES))),
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# TRAIN SINGLE SEED
# ============================================================

def train(seed):

    set_seed(seed)

    train_loader = create_dataloader(
        split="train",
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=NUM_WORKERS,
        seed=seed
    )

    val_loader = create_dataloader(
        split="validation",
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=NUM_WORKERS,
        seed=seed
    )

    model = BaselineCNN(
        num_classes=len(CLASSES),
        dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1.0
    best_accuracy = 0.0
    best_epoch = 0

    history = []

    model_path = (
        MODEL_DIR / f"baseline_final__seed_{seed}.pth"
    )

    history_path = (
        RESULTS_DIR / f"baseline_final__seed_{seed}.csv"
    )

    start = time.perf_counter()

    with mlflow.start_run(
        run_name=f"baseline_final__seed_{seed}"
    ):

        # ----------------------------------------------------
        # Log experiment parameters
        # ----------------------------------------------------

        mlflow.log_params({
            "architecture": "BaselineCNN",
            "seed": seed,
            "max_epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT,
            "optimizer": "Adam",
            "augmentation": False,
            "class_weighting": False,
            "scheduler": "None",
            "image_size": 224,
            "precision": "FP32",
            "device": str(DEVICE),
            "num_workers": NUM_WORKERS,

            "train_cache": train_loader.dataset.cached,
            "validation_cache": val_loader.dataset.cached,

            "train_images": len(train_loader.dataset),
            "validation_images": len(val_loader.dataset),

            "parameters": sum(
                p.numel()
                for p in model.parameters()
            )
        })

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        try:

            for epoch in range(1, EPOCHS + 1):

                epoch_start = time.perf_counter()

                train_metrics = run_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer
                )

                val_metrics = run_epoch(
                    model,
                    val_loader,
                    criterion
                )

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

                epoch_time = (
                    time.perf_counter() - epoch_start
                )

                metrics = {
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_macro_f1": train_metrics["macro_f1"],

                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],

                    "epoch_time_seconds": epoch_time
                }

                history.append({
                    "epoch": epoch,
                    **metrics
                })

                mlflow.log_metrics(
                    metrics,
                    step=epoch
                )

                # --------------------------------------------
                # Save best model
                # --------------------------------------------

                if val_metrics["macro_f1"] > best_f1:

                    best_f1 = val_metrics["macro_f1"]
                    best_accuracy = val_metrics["accuracy"]
                    best_epoch = epoch

                    torch.save({

                        "architecture": "BaselineCNN",
                        "model_state_dict": model.state_dict(),

                        "classes": CLASSES,
                        "dropout": DROPOUT,
                        "seed": seed,
                        "epoch": epoch,

                        "val_macro_f1": best_f1,
                        "val_accuracy": best_accuracy

                    }, model_path)

                    print(
                        f"Best model saved | "
                        f"F1: {best_f1:.4f}"
                    )

                # --------------------------------------------
                # Print epoch results
                # --------------------------------------------

                print(
                    f"Seed {seed} | "
                    f"Epoch {epoch:02d}/{EPOCHS} | "
                    f"Train loss: {train_metrics['loss']:.4f} | "
                    f"Train acc: {train_metrics['accuracy']:.4f} | "
                    f"Train F1: {train_metrics['macro_f1']:.4f} | "
                    f"Val loss: {val_metrics['loss']:.4f} | "
                    f"Val acc: {val_metrics['accuracy']:.4f} | "
                    f"Val F1: {val_metrics['macro_f1']:.4f} | "
                    f"Time: {epoch_time:.2f}"
                )

                # Save history after every epoch
                pd.DataFrame(history).to_csv(
                    history_path,
                    index=False
                )

        # ----------------------------------------------------
        # Handle manual interruption
        # ----------------------------------------------------

        except KeyboardInterrupt:

            print("\nTraining interrupted by user.")

            mlflow.set_tag(
                "stop_reason",
                "manual_interruption"
            )

            if history:

                pd.DataFrame(history).to_csv(
                    history_path,
                    index=False
                )

                mlflow.log_artifact(
                    str(history_path)
                )

            if best_epoch > 0 and model_path.exists():

                mlflow.log_artifact(
                    str(model_path)
                )

            mlflow.end_run(status="KILLED")

            raise

        # ----------------------------------------------------
        # Final seed results
        # ----------------------------------------------------

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        training_time = (
            time.perf_counter() - start
        )

        mean_epoch_time = np.mean([
            row["epoch_time_seconds"]
            for row in history
        ])

        mlflow.log_metrics({

            "best_val_macro_f1": best_f1,
            "best_val_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),

            "training_time_seconds": training_time,
            "mean_epoch_time_seconds": mean_epoch_time
        })

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(history_path))

    print(f"\n=== SEED {seed} COMPLETED ===")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Epochs completed: {len(history)}")
    print(f"Mean epoch time: {mean_epoch_time:.2f}s")
    print(f"Training time: {training_time:.2f}s")

    return {

        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),

        "val_accuracy": best_accuracy,
        "val_macro_f1": best_f1,

        "training_time_seconds": training_time,
        "mean_epoch_time_seconds": mean_epoch_time
    }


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

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(f"Seeds: {SEEDS}")
    print(f"Maximum epochs: {EPOCHS}")

    results = []

    summary_path = (
        RESULTS_DIR / "baseline_final__summary.csv"
    )

    statistics_path = (
        RESULTS_DIR / "baseline_final__statistics.csv"
    )

    try:

        for seed in SEEDS:

            print(
                f"\n=== TRAINING SEED {seed} ==="
            )

            results.append(train(seed))

            # Save completed seeds immediately
            pd.DataFrame(results).to_csv(
                summary_path,
                index=False
            )

    except KeyboardInterrupt:

        print(
            "\nExperiment interrupted. "
            "Completed seed results have been preserved."
        )

        return

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    summary = df[[
        "val_accuracy",
        "val_macro_f1",
        "epochs_completed",
        "training_time_seconds",
        "mean_epoch_time_seconds"
    ]].agg(["mean", "std"])

    summary.to_csv(
        statistics_path
    )

    with mlflow.start_run(
        run_name="baseline_final__aggregate"
    ):

        mlflow.log_params({
            "architecture": "BaselineCNN",
            "number_of_seeds": len(SEEDS),
            "max_epochs": EPOCHS,
            "early_stopping": False,
        })

        mlflow.log_metrics({

            "mean_val_accuracy":
                df["val_accuracy"].mean(),

            "std_val_accuracy":
                df["val_accuracy"].std(),

            "mean_val_macro_f1":
                df["val_macro_f1"].mean(),

            "std_val_macro_f1":
                df["val_macro_f1"].std(),

            "mean_epochs_completed":
                df["epochs_completed"].mean(),

            "mean_training_time_seconds":
                df["training_time_seconds"].mean(),

            "mean_epoch_time_seconds":
                df["mean_epoch_time_seconds"].mean()
        })

        mlflow.log_artifact(
            str(summary_path)
        )

        mlflow.log_artifact(
            str(statistics_path)
        )

    print("\n=== BASELINE RESULTS ===")
    print(df.to_string(index=False))

    print("\n=== MEAN AND STANDARD DEVIATION ===")
    print(summary.to_string())

    print("\nBaseline training completed successfully.")


if __name__ == "__main__":
    main()