import time
from pathlib import Path

import mlflow
import pandas as pd
import torch
import torch.nn as nn

from dataset import create_dataloader, CLASSES
from models import EfficientNetFineTuned
from train_baseline import set_seed, run_epoch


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

EXPERIMENT_NAME = "EXP-05_EfficientNet_B0_ClassWeighting"

SEEDS = [42, 123, 2026]

EPOCHS = 30
BATCH_SIZE = 32

BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.0001

DROPOUT = 0.3
UNFREEZE_BLOCKS = 2
NUM_WORKERS = 0


def calculate_class_weights():

    metadata = pd.read_csv(
        ROOT / "data" / "metadata.csv"
    )

    train_data = metadata[
        metadata["split"] == "train"
    ]

    counts = (
        train_data["label"]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
    )

    if (counts == 0).any():
        raise ValueError(
            "Missing classes in training dataset"
        )

    weights = len(train_data) / (
        len(CLASSES) * counts
    )

    print("\n=== CLASS WEIGHTS ===")

    for label in CLASSES:
        print(
            f"{label:20s} | "
            f"Images: {counts[label]:3d} | "
            f"Weight: {weights[label]:.4f}"
        )

    return torch.tensor(
        weights.to_numpy(),
        dtype=torch.float32,
        device=DEVICE
    )

# ============================================================
# TRAIN SINGLE SEED
# ============================================================

def train(seed):

    set_seed(seed)

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Load previous checkpoint
    # --------------------------------------------------------

    frozen_path = (
        MODEL_DIR / f"frozen_seed_{seed}.pth"
    )

    if not frozen_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {frozen_path}"
        )

    checkpoint = torch.load(
        frozen_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["classes"] != CLASSES:
        raise ValueError("Checkpoint class order mismatch")

    if checkpoint["seed"] != seed:
        raise ValueError("Checkpoint seed mismatch")

    model = EfficientNetFineTuned(
        num_classes=len(CLASSES),
        dropout=DROPOUT,
        pretrained=False,
        unfreeze_blocks=UNFREEZE_BLOCKS
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    print(f"\nLoaded checkpoint: {frozen_path.name}")

    print(
        f"Initial validation F1: "
        f"{checkpoint['val_macro_f1']:.4f}"
    )

    print(
        f"Initial validation accuracy: "
        f"{checkpoint['val_accuracy']:.4f}"
    )

    # --------------------------------------------------------
    # Model parameters
    # --------------------------------------------------------

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = (
        total_params - trainable_params
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    backbone_params = [
        p for p in model.model.features.parameters()
        if p.requires_grad
    ]

    classifier_params = [
        p for p in model.model.classifier.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.Adam([
        {
            "params": backbone_params,
            "lr": BACKBONE_LR
        },
        {
            "params": classifier_params,
            "lr": CLASSIFIER_LR
        }
    ])

    class_weights = calculate_class_weights()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    val_criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Output files
    # --------------------------------------------------------

    best_f1 = -1.0
    best_accuracy = 0.0
    best_epoch = 0

    history = []

    model_path = (
        MODEL_DIR / f"weighted_seed_{seed}.pth"
    )

    history_path = (
        RESULTS_DIR / f"weighted_seed_{seed}.csv"
    )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with mlflow.start_run(
        run_name=f"weighted_seed_{seed}"
    ):

        # ----------------------------------------------------
        # Log experiment parameters
        # ----------------------------------------------------

        mlflow.log_params({
            "architecture": "EfficientNet-B0",
            "training_strategy": "partial_finetuning_with_class_weighting",
            "initial_checkpoint": frozen_path.name,

            "seed": seed,
            "max_epochs": EPOCHS,
            "batch_size": BATCH_SIZE,

            "backbone_lr": BACKBONE_LR,
            "classifier_lr": CLASSIFIER_LR,

            "unfreeze_blocks": UNFREEZE_BLOCKS,
            "batchnorm_statistics_frozen": True,

            "dropout": DROPOUT,
            "optimizer": "Adam",

            "augmentation": False,
            "class_weighting": True,
            "class_weighting_strategy": "balanced_inverse_frequency",
            "scheduler": "None",
            "early_stopping": False,

            "image_size": 224,
            "precision": "FP32",
            "device": str(DEVICE),
            "num_workers": NUM_WORKERS,

            "train_cache":
                train_loader.dataset.cached,

            "validation_cache":
                val_loader.dataset.cached,

            "train_images":
                len(train_loader.dataset),

            "validation_images":
                len(val_loader.dataset),

            "total_parameters":
                total_params,

            "trainable_parameters":
                trainable_params,

            "frozen_parameters":
                frozen_params
        })

        mlflow.log_params({
            f"class_weight_{label}": float(weight)
            for label, weight in zip(
                CLASSES,
                class_weights.cpu().tolist()
            )
        })

        mlflow.log_metrics({
            "initial_val_macro_f1":
                checkpoint["val_macro_f1"],

            "initial_val_accuracy":
                checkpoint["val_accuracy"]
        })

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        try:

            for epoch in range(1, EPOCHS + 1):

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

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
                    val_criterion
                )

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

                epoch_time = (
                    time.perf_counter() - epoch_start
                )

                metrics = {
                    "train_loss":
                        train_metrics["loss"],

                    "train_accuracy":
                        train_metrics["accuracy"],

                    "train_macro_f1":
                        train_metrics["macro_f1"],

                    "val_loss":
                        val_metrics["loss"],

                    "val_accuracy":
                        val_metrics["accuracy"],

                    "val_macro_f1":
                        val_metrics["macro_f1"],

                    "epoch_time_seconds":
                        epoch_time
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
                # Save best checkpoint
                # --------------------------------------------

                if val_metrics["macro_f1"] > best_f1:

                    best_f1 = val_metrics["macro_f1"]
                    best_accuracy = val_metrics["accuracy"]
                    best_epoch = epoch

                    torch.save({

                        "architecture": "EfficientNet-B0",
                        "training_strategy": "partial_finetuning_with_class_weighting",

                        "model_state_dict":
                            model.state_dict(),

                        "classes": CLASSES,
                        "dropout": DROPOUT,
                        "seed": seed,
                        "epoch": epoch,

                        "unfreeze_blocks": UNFREEZE_BLOCKS,

                        "backbone_lr": BACKBONE_LR,
                        "classifier_lr": CLASSIFIER_LR,

                        "val_macro_f1": best_f1,
                        "val_accuracy": best_accuracy,

                        "total_parameters":
                            total_params,

                        "trainable_parameters":
                            trainable_params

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
                    f"Time: {epoch_time:.2f}s"
                )

                # Save history after every epoch
                pd.DataFrame(history).to_csv(
                    history_path,
                    index=False
                )

        # ----------------------------------------------------
        # Manual interruption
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

        mean_epoch_time = (
            pd.DataFrame(history)[
                "epoch_time_seconds"
            ].mean()
        )

        f1_improvement = (
            best_f1 - checkpoint["val_macro_f1"]
        )

        accuracy_improvement = (
            best_accuracy - checkpoint["val_accuracy"]
        )

        mlflow.set_tag(
            "stop_reason",
            "max_epochs"
        )

        mlflow.log_metrics({

            "best_val_macro_f1": best_f1,
            "best_val_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),

            "f1_improvement": f1_improvement,
            "accuracy_improvement": accuracy_improvement,

            "training_time_seconds":
                training_time,

            "mean_epoch_time_seconds":
                mean_epoch_time
        })

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(history_path))

    print(f"\n=== SEED {seed} COMPLETED ===")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"F1 improvement: {f1_improvement:+.4f}")
    print(f"Mean epoch time: {mean_epoch_time:.2f}s")
    print(f"Training time: {training_time:.2f}s")

    return {

        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),

        "val_accuracy": best_accuracy,
        "val_macro_f1": best_f1,

        "initial_val_accuracy":
            checkpoint["val_accuracy"],

        "initial_val_macro_f1":
            checkpoint["val_macro_f1"],

        "f1_improvement": f1_improvement,
        "accuracy_improvement": accuracy_improvement,

        "training_time_seconds":
            training_time,

        "mean_epoch_time_seconds":
            mean_epoch_time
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
    print(f"Epochs per seed: {EPOCHS}")
    print(f"Unfrozen blocks: {UNFREEZE_BLOCKS}")
    print(f"Backbone LR: {BACKBONE_LR}")
    print(f"Classifier LR: {CLASSIFIER_LR}")

    results = []

    summary_path = (
        RESULTS_DIR / "weighted_summary.csv"
    )

    statistics_path = (
        RESULTS_DIR / "weighted_statistics.csv"
    )

    try:

        for seed in SEEDS:

            print(
                f"\n=== TRAINING SEED {seed} ==="
            )

            results.append(train(seed))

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
        "initial_val_accuracy",
        "initial_val_macro_f1",
        "f1_improvement",
        "accuracy_improvement",
        "epochs_completed",
        "training_time_seconds",
        "mean_epoch_time_seconds"
    ]].agg(["mean", "std"])

    summary.to_csv(
        statistics_path
    )

    with mlflow.start_run(
        run_name="weighted_aggregate"
    ):

        mlflow.log_params({
            "architecture": "EfficientNet-B0",
            "training_strategy": "partial_finetuning_with_class_weighting",

            "number_of_seeds": len(SEEDS),
            "max_epochs": EPOCHS,

            "unfreeze_blocks": UNFREEZE_BLOCKS,
            "backbone_lr": BACKBONE_LR,
            "classifier_lr": CLASSIFIER_LR,

            "early_stopping": False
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

            "mean_f1_improvement":
                df["f1_improvement"].mean(),

            "mean_accuracy_improvement":
                df["accuracy_improvement"].mean(),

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

    print("\n=== CLASS WEIGHTING RESULTS ===")
    print(df.to_string(index=False))

    print("\n=== MEAN AND STANDARD DEVIATION ===")
    print(summary.to_string())

    print("\nClass weighting completed successfully.")


if __name__ == "__main__":
    main()