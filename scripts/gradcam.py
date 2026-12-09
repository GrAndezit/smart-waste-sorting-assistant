from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import create_dataloader, CLASSES
from models import EfficientNetFineTuned
from train_baseline import set_seed


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "final_model.pth"

RESULTS_DIR = ROOT / "results" / "gradcam"

CORRECT_DIR = RESULTS_DIR / "correct"
INCORRECT_DIR = RESULTS_DIR / "incorrect"

CORRECT_DIR.mkdir(parents=True, exist_ok=True)
INCORRECT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPERIMENT_NAME = "EXP-08_GradCAM"

SEED = 42
NUM_CORRECT = 10
NUM_INCORRECT = 10
BATCH_SIZE = 32

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["classes"] != CLASSES:
        raise ValueError("Class order mismatch")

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

    print(f"Loaded model: {MODEL_PATH.name}")
    print(f"Model seed: {checkpoint['seed']}")
    print(f"Model epoch: {checkpoint['epoch']}")

    return model, checkpoint


# ============================================================
# GRAD-CAM
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None

        self.handle = target_layer.register_forward_hook(
            self.save_activations
        )

    def save_activations(self, module, inputs, output):

        self.activations = output

    def generate(self, image, target_class=None):

        self.model.eval()

        with torch.enable_grad():

            image = (
                image.unsqueeze(0)
                .to(DEVICE)
                .detach()
                .requires_grad_(True)
            )

            logits = self.model(image)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            if target_class is None:

                target_class = int(
                    probabilities.argmax(dim=1).item()
                )

            score = logits[0, target_class]

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=self.activations
            )[0]

            # Global average pooling of gradients

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            # Weighted combination of feature maps

            cam = (
                weights * self.activations
            ).sum(
                dim=1,
                keepdim=True
            )

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().detach().cpu().numpy()

            cam -= cam.min()

            cam /= cam.max() + 1e-8

            confidence = float(
                probabilities[0, target_class].item()
            )

        self.activations = None

        return cam, target_class, confidence

    def close(self):

        self.handle.remove()


# ============================================================
# COLLECT TEST PREDICTIONS
# ============================================================

@torch.inference_mode()
def collect_predictions(model):

    loader = create_dataloader(
        split="test",
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=0,
        seed=SEED
    )

    samples = []

    sample_index = 0

    for images, labels in loader:

        logits = model(images.to(DEVICE))

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predictions = (
            probabilities.max(dim=1)
        )

        predictions = predictions.cpu()
        confidence = confidence.cpu()

        for i in range(len(labels)):

            true_label = int(labels[i].item())

            predicted_label = int(
                predictions[i].item()
            )

            samples.append({

                "sample_index": sample_index,

                "image": images[i].clone(),

                "true_label": true_label,

                "predicted_label": predicted_label,

                "confidence":
                    float(confidence[i].item()),

                "correct":
                    true_label == predicted_label
            })

            sample_index += 1

    print(f"\nTotal test samples: {len(samples)}")

    return samples


# ============================================================
# SELECT EXAMPLES
# ============================================================

def select_examples(samples):

    correct = [
        sample for sample in samples
        if sample["correct"]
    ]

    incorrect = [
        sample for sample in samples
        if not sample["correct"]
    ]

    print(f"Correct predictions: {len(correct)}")
    print(f"Incorrect predictions: {len(incorrect)}")

    if len(correct) < NUM_CORRECT:
        raise ValueError("Not enough correct samples")

    if len(incorrect) < NUM_INCORRECT:
        raise ValueError("Not enough incorrect samples")

    rng = np.random.default_rng(SEED)

    correct_indices = rng.choice(
        len(correct),
        size=NUM_CORRECT,
        replace=False
    )

    incorrect_indices = rng.choice(
        len(incorrect),
        size=NUM_INCORRECT,
        replace=False
    )

    selected_correct = [
        correct[i] for i in correct_indices
    ]

    selected_incorrect = [
        incorrect[i] for i in incorrect_indices
    ]

    return selected_correct, selected_incorrect


# ============================================================
# IMAGE DENORMALIZATION
# ============================================================

def denormalize(image):

    image = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    image = image * STD + MEAN

    return np.clip(image, 0, 1)


# ============================================================
# SAVE VISUALIZATION
# ============================================================

def save_visualization(
    sample,
    cam,
    confidence,
    output_path
):

    image = denormalize(sample["image"])

    true_name = CLASSES[sample["true_label"]]

    predicted_name = CLASSES[
        sample["predicted_label"]
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4)
    )

    # Original image

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Grad-CAM heatmap

    axes[1].imshow(
        cam,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    # Overlay

    axes[2].imshow(image)

    axes[2].imshow(
        cam,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Grad-CAM Overlay")
    axes[2].axis("off")

    status = (
        "CORRECT"
        if sample["correct"]
        else "INCORRECT"
    )

    title_color = (
        "darkgreen"
        if sample["correct"]
        else "darkred"
    )

    fig.suptitle(
        f"{status} | "
        f"True: {true_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.2%}",
        fontsize=12,
        color=title_color
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# PROCESS SELECTED EXAMPLES
# ============================================================

def process_samples(
    gradcam,
    samples,
    output_dir,
    group
):

    rows = []

    for number, sample in enumerate(
        samples,
        start=1
    ):

        # Grad-CAM for predicted class

        cam, target_class, confidence = gradcam.generate(
            sample["image"],
            target_class=sample["predicted_label"]
        )

        true_name = CLASSES[sample["true_label"]]

        predicted_name = CLASSES[
            sample["predicted_label"]
        ]

        filename = (
            f"{group}_{number:02d}_"
            f"{true_name}_to_{predicted_name}.png"
        )

        output_path = output_dir / filename

        save_visualization(
            sample,
            cam,
            confidence,
            output_path
        )

        rows.append({

            "group": group,

            "sample_index":
                sample["sample_index"],

            "true_label": true_name,

            "predicted_label": predicted_name,

            "target_class": CLASSES[target_class],

            "confidence": confidence,

            "correct": sample["correct"],

            "heatmap_nonzero":
                bool(np.any(cam > 0)),

            "visualization":
                str(output_path.relative_to(ROOT))
        })

        print(
            f"{group.upper()} {number:02d} | "
            f"True: {true_name} | "
            f"Predicted: {predicted_name} | "
            f"Confidence: {confidence:.2%}"
        )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    mlflow.set_tracking_uri(
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print(f"Device: {DEVICE}")

    model, checkpoint = load_model()

    with mlflow.start_run(
        run_name="final_model_gradcam"
    ):

        mlflow.log_params({

            "architecture": "EfficientNet-B0",

            "checkpoint": MODEL_PATH.name,

            "model_seed": checkpoint["seed"],

            "model_epoch": checkpoint["epoch"],

            "dataset": "test",

            "target_layer": "features[-1]",

            "target_class": "predicted_class",

            "selection_strategy": "random",

            "selection_seed": SEED,

            "num_correct_examples": NUM_CORRECT,

            "num_incorrect_examples": NUM_INCORRECT,

            "device": str(DEVICE),

            "additional_training": False
        })

        samples = collect_predictions(model)

        selected_correct, selected_incorrect = (
            select_examples(samples)
        )

        target_layer = model.model.features[-1]

        gradcam = GradCAM(
            model,
            target_layer
        )

        try:

            correct_results = process_samples(
                gradcam,
                selected_correct,
                CORRECT_DIR,
                "correct"
            )

            incorrect_results = process_samples(
                gradcam,
                selected_incorrect,
                INCORRECT_DIR,
                "incorrect"
            )

        finally:

            gradcam.close()

        results = pd.DataFrame(
            correct_results + incorrect_results
        )

        results.to_csv(
            RESULTS_DIR / "gradcam_summary.csv",
            index=False
        )

        mlflow.log_metrics({

            "total_test_samples":
                len(samples),

            "correct_test_predictions":
                sum(s["correct"] for s in samples),

            "incorrect_test_predictions":
                sum(not s["correct"] for s in samples),

            "generated_correct_examples":
                len(correct_results),

            "generated_incorrect_examples":
                len(incorrect_results),

            "generated_visualizations":
                len(results),

            "nonzero_heatmaps":
                int(results["heatmap_nonzero"].sum())
        })

        mlflow.log_artifacts(
            str(RESULTS_DIR)
        )

    print("\n=== GRAD-CAM COMPLETED ===")
    print(f"Visualizations: {len(results)}")
    print(f"Results directory: {RESULTS_DIR}")


if __name__ == "__main__":
    main()