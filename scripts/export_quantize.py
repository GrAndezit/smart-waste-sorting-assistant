from pathlib import Path
import time
import json
import platform
import inspect

import mlflow
import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
    quantize_static
)

from onnxruntime.quantization.shape_inference import (
    quant_pre_process
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from dataset import create_dataloader, CLASSES
from models import EfficientNetFineTuned
from train_baseline import set_seed


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "final_model.pth"

ONNX_DIR = ROOT / "models" / "onnx"
RESULTS_DIR = ROOT / "results" / "deployment"

ONNX_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FP32_PATH = ONNX_DIR / "final_model_fp32.onnx"

PREPROCESSED_PATH = (
    ONNX_DIR / "final_model_preprocessed.onnx"
)

INT8_PATH = ONNX_DIR / "final_model_int8.onnx"

EXPERIMENT_NAME = "EXP-09_ONNX_Quantization"

SEED = 42

IMAGE_SIZE = 224
BATCH_SIZE = 32
OPSET_VERSION = 17

CALIBRATION_IMAGES = 200

BENCHMARK_IMAGES = 100
WARMUP_RUNS = 20

CPU_THREADS = 4

INPUT_NAME = "images"
OUTPUT_NAME = "logits"

LABELS = list(range(len(CLASSES)))

THRESHOLD_PATH = (
    ROOT / "results"
    / "final_evaluation"
    / "final_selected_threshold.csv"
)


# ============================================================
# LOAD PYTORCH MODEL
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

    model = model.cpu()
    model.eval()

    print("\n=== MODEL LOADED ===")
    print(f"Seed: {checkpoint['seed']}")
    print(f"Epoch: {checkpoint['epoch']}")

    return model, checkpoint


# ============================================================
# ONNX RUNTIME SESSION
# ============================================================

def create_session(model_path):

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


# ============================================================
# EXPORT TO ONNX
# ============================================================

def export_onnx(model):

    print("\n=== EXPORTING ONNX FP32 ===")

    dummy_input = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE
    )

    export_options = {

        "export_params": True,

        "opset_version": OPSET_VERSION,

        "do_constant_folding": True,

        "input_names": [INPUT_NAME],

        "output_names": [OUTPUT_NAME],

        "dynamic_axes": {
            INPUT_NAME: {0: "batch_size"},
            OUTPUT_NAME: {0: "batch_size"}
        }
    }

    # Compatibility with different PyTorch versions

    if "dynamo" in inspect.signature(
        torch.onnx.export
    ).parameters:

        export_options["dynamo"] = False

    with torch.no_grad():

        torch.onnx.export(
            model,
            dummy_input,
            str(FP32_PATH),
            **export_options
        )

    onnx_model = onnx.load(
        str(FP32_PATH)
    )

    onnx.checker.check_model(
        onnx_model
    )

    print("ONNX FP32 export completed.")

    print(f"Saved: {FP32_PATH}")

    return dummy_input


# ============================================================
# VERIFY FP32 EXPORT
# ============================================================

def verify_export(model, session, dummy_input):

    with torch.inference_mode():

        pytorch_output = (
            model(dummy_input)
            .cpu()
            .numpy()
        )

    onnx_output = session.run(
        [OUTPUT_NAME],
        {
            INPUT_NAME: dummy_input.numpy()
        }
    )[0]

    difference = np.abs(
        pytorch_output - onnx_output
    )

    max_difference = float(
        difference.max()
    )

    mean_difference = float(
        difference.mean()
    )

    equivalent = bool(
        np.allclose(
            pytorch_output,
            onnx_output,
            rtol=1e-3,
            atol=1e-4
        )
    )

    print("\n=== EXPORT VERIFICATION ===")

    print(f"Maximum difference: {max_difference:.8f}")

    print(f"Mean difference: {mean_difference:.8f}")

    print(f"Equivalent outputs: {equivalent}")

    mlflow.log_metrics({
        "export_max_difference": max_difference,
        "export_mean_difference": mean_difference,
        "export_equivalent": int(equivalent)
    })

    if not equivalent:

        raise RuntimeError(
            "ONNX FP32 outputs do not match PyTorch"
        )


# ============================================================
# CALIBRATION DATA
# ============================================================

def get_calibration_data():

    print("\n=== PREPARING CALIBRATION DATA ===")

    loader = create_dataloader(
        split="train",
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=0,
        seed=SEED
    )

    calibration_data = []

    for images, _ in loader:

        images = images.numpy()

        for image in images:

            calibration_data.append(
                np.ascontiguousarray(
                    image[np.newaxis, ...],
                    dtype=np.float32
                )
            )

            if len(calibration_data) >= CALIBRATION_IMAGES:
                break

        if len(calibration_data) >= CALIBRATION_IMAGES:
            break

    if len(calibration_data) < CALIBRATION_IMAGES:

        raise ValueError(
            "Not enough calibration images"
        )

    print(
        f"Calibration images: "
        f"{len(calibration_data)}"
    )

    return calibration_data


# ============================================================
# CALIBRATION READER
# ============================================================

class WasteCalibrationReader(CalibrationDataReader):

    def __init__(self, images):

        self.images = images
        self.rewind()

    def get_next(self):

        return next(
            self.iterator,
            None
        )

    def rewind(self):

        self.iterator = iter([
            {INPUT_NAME: image}
            for image in self.images
        ])


# ============================================================
# STATIC INT8 QUANTIZATION
# ============================================================

def quantize_model():

    print("\n=== ONNX PREPROCESSING ===")

    quant_pre_process(
        input_model_path=str(FP32_PATH),

        output_model_path=str(PREPROCESSED_PATH)
    )

    calibration_images = (
        get_calibration_data()
    )

    reader = WasteCalibrationReader(
        calibration_images
    )

    print("\n=== STATIC INT8 QUANTIZATION ===")

    start = time.perf_counter()

    quantize_static(

        model_input=str(PREPROCESSED_PATH),

        model_output=str(INT8_PATH),

        calibration_data_reader=reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QInt8,

        weight_type=QuantType.QInt8,

        per_channel=True,

        calibrate_method=CalibrationMethod.MinMax,

        op_types_to_quantize=[
            "Conv",
            "MatMul",
            "Gemm"
        ]
    )

    elapsed = time.perf_counter() - start

    onnx.checker.check_model(
        onnx.load(str(INT8_PATH))
    )

    mlflow.log_metric(
        "quantization_time_seconds",
        elapsed
    )

    print(f"Quantization time: {elapsed:.2f}s")
    print(f"Saved: {INT8_PATH}")


# ============================================================
# MODEL SIZE
# ============================================================

def get_size_mb(path):

    return path.stat().st_size / (1024 ** 2)


# ============================================================
# LOAD EVALUATION DATA
# ============================================================

def load_dataset(split):

    loader = create_dataloader(
        split=split,
        batch_size=BATCH_SIZE,
        augment=False,
        num_workers=0,
        seed=SEED
    )

    all_images = []
    all_labels = []

    for images, labels in loader:

        all_images.append(
            images.numpy()
        )

        all_labels.append(
            labels.numpy()
        )

    images = np.concatenate(
        all_images,
        axis=0
    ).astype(np.float32)

    labels = np.concatenate(
        all_labels
    )

    return images, labels


# ============================================================
# INFERENCE FUNCTIONS
# ============================================================

@torch.inference_mode()
def pytorch_predict(model, images):

    tensor = torch.from_numpy(images)

    return model(tensor).cpu().numpy()


def onnx_predict(session, images):

    return session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: images}
    )[0]


def softmax(logits):

    shifted = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exponentials = np.exp(shifted)

    return exponentials / exponentials.sum(
        axis=1,
        keepdims=True
    )


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    name,
    predict_fn,
    images,
    labels,
    split,
    threshold
):

    all_logits = []

    for start in range(
        0,
        len(images),
        BATCH_SIZE
    ):

        batch = images[
            start:start + BATCH_SIZE
        ]

        all_logits.append(
            predict_fn(batch)
        )

    logits = np.concatenate(
        all_logits,
        axis=0
    )

    probabilities = softmax(logits)

    predictions = probabilities.argmax(
        axis=1
    )

    confidence = probabilities.max(
        axis=1
    )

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

    accepted = confidence >= threshold

    coverage = float(
        accepted.mean()
    )

    accepted_accuracy = (
        float(
            accuracy_score(
                labels[accepted],
                predictions[accepted]
            )
        )
        if accepted.any()
        else np.nan
    )

    report = classification_report(
        labels,
        predictions,
        labels=LABELS,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR
        / f"{name}_{split}_classification_report.csv"
    )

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
        RESULTS_DIR
        / f"{name}_{split}_confusion_matrix.csv"
    )

    result = {

        "model": name,

        "split": split,

        "images": len(labels),

        "accuracy": float(accuracy),

        "macro_f1": float(macro_f1),

        "threshold": threshold,

        "coverage": coverage,

        "accepted_count": int(accepted.sum()),

        "rejected_count": int((~accepted).sum()),

        "accepted_accuracy": accepted_accuracy
    }

    print(
        f"{name} | "
        f"{split} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | "
        f"Coverage: {coverage:.2%}"
    )

    mlflow.log_metrics({
        f"{name}_{split}_{key}": float(value)

        for key, value in result.items()

        if key not in ["model", "split"]

        and np.isfinite(value)
    })

    return result, predictions


# ============================================================
# CPU LATENCY BENCHMARK
# ============================================================

def benchmark_model(
    name,
    predict_fn,
    images
):

    print(f"\nBenchmarking: {name}")

    # Warmup

    for i in range(WARMUP_RUNS):

        image = images[
            i % len(images)
        ][np.newaxis, ...]

        predict_fn(image)

    latencies = []

    # Batch size = 1

    for image in images:

        batch = image[np.newaxis, ...]

        start = time.perf_counter()

        predict_fn(batch)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

    latencies = np.array(latencies)

    result = {

        "model": name,

        "device": "CPU",

        "threads": CPU_THREADS,

        "batch_size": 1,

        "images": len(images),

        "mean_latency_ms":
            float(latencies.mean()),

        "median_latency_ms":
            float(np.median(latencies)),

        "std_latency_ms":
            float(latencies.std()),

        "p95_latency_ms":
            float(np.percentile(latencies, 95)),

        "min_latency_ms":
            float(latencies.min()),

        "max_latency_ms":
            float(latencies.max()),

        "throughput_images_per_second":
            float(1000 / latencies.mean())
    }

    pd.DataFrame({

        "image_index":
            np.arange(len(latencies)),

        "latency_ms":
            latencies

    }).to_csv(
        RESULTS_DIR / f"{name}_latency.csv",
        index=False
    )

    print(
        f"Median: "
        f"{result['median_latency_ms']:.2f} ms"
    )

    print(
        f"P95: "
        f"{result['p95_latency_ms']:.2f} ms"
    )

    mlflow.log_metrics({
        f"{name}_{key}": value

        for key, value in result.items()

        if key not in ["model", "device"]
    })

    return result


# ============================================================
# COMPARISON PLOTS
# ============================================================

def save_plots(comparison):

    metrics = [

        (
            "size_mb",
            "Model Size (MiB)",
            "model_size_comparison.png"
        ),

        (
            "median_latency_ms",
            "Median CPU Latency (ms)",
            "latency_comparison.png"
        ),

        (
            "test_accuracy",
            "Test Accuracy",
            "accuracy_comparison.png"
        ),

        (
            "test_macro_f1",
            "Test Macro-F1",
            "macro_f1_comparison.png"
        )
    ]

    for column, title, filename in metrics:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        bars = ax.bar(
            comparison["model"],
            comparison[column]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.set_title(title)
        ax.set_ylabel(title)

        if column in [
            "test_accuracy",
            "test_macro_f1"
        ]:

            ax.set_ylim(0, 1)

        else:

            ax.set_ylim(
                0,
                comparison[column].max() * 1.15
            )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / filename,
            dpi=200
        )

        plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)

    mlflow.set_tracking_uri(
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    threshold_data = pd.read_csv(
        THRESHOLD_PATH
    )

    threshold = float(
        threshold_data.iloc[0]["threshold"]
    )

    model, checkpoint = load_model()

    with mlflow.start_run(
        run_name="onnx_fp32_vs_int8"
    ):

        mlflow.log_params({

            "architecture": "EfficientNet-B0",

            "checkpoint": MODEL_PATH.name,

            "model_seed": checkpoint["seed"],

            "model_epoch": checkpoint["epoch"],

            "device": "CPU",

            "cpu_threads": CPU_THREADS,

            "opset_version": OPSET_VERSION,

            "quantization": "static",

            "quantization_format": "QDQ",

            "weight_type": "QInt8",

            "activation_type": "QInt8",

            "per_channel": True,

            "calibration_method": "MinMax",

            "calibration_split": "train",

            "calibration_images": CALIBRATION_IMAGES,

            "calibration_seed": SEED,

            "benchmark_images": BENCHMARK_IMAGES,

            "benchmark_batch_size": 1,

            "warmup_runs": WARMUP_RUNS,

            "confidence_threshold": threshold,

            "torch_version": str(torch.__version__),

            "onnx_version": onnx.__version__,

            "onnxruntime_version": ort.__version__,

            "platform": platform.platform(),

            "processor": platform.processor()
        })

        # ----------------------------------------------------
        # Export FP32
        # ----------------------------------------------------

        dummy_input = export_onnx(model)

        fp32_session = create_session(
            FP32_PATH
        )

        verify_export(
            model,
            fp32_session,
            dummy_input
        )

        # ----------------------------------------------------
        # Quantization
        # ----------------------------------------------------

        quantize_model()

        int8_session = create_session(
            INT8_PATH
        )

        # ----------------------------------------------------
        # Inference implementations
        # ----------------------------------------------------

        models = {

            "PyTorch_FP32": {
                "path": MODEL_PATH,

                "predict": lambda x:
                    pytorch_predict(model, x)
            },

            "ONNX_FP32": {
                "path": FP32_PATH,

                "predict": lambda x:
                    onnx_predict(fp32_session, x)
            },

            "ONNX_INT8": {
                "path": INT8_PATH,

                "predict": lambda x:
                    onnx_predict(int8_session, x)
            }
        }

        # ----------------------------------------------------
        # Load datasets
        # ----------------------------------------------------

        print("\n=== LOADING TEST DATA ===")

        test_images, test_labels = (
            load_dataset("test")
        )

        print(f"Test images: {len(test_images)}")

        print("\n=== LOADING STRESS DATA ===")

        stress_images, stress_labels = (
            load_dataset("stress")
        )

        print(f"Stress images: {len(stress_images)}")

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        evaluation_results = []

        all_predictions = {}

        for name, config in models.items():

            for split, images, labels in [

                (
                    "test",
                    test_images,
                    test_labels
                ),

                (
                    "stress",
                    stress_images,
                    stress_labels
                )
            ]:

                result, predictions = evaluate_model(

                    name,

                    config["predict"],

                    images,

                    labels,

                    split,

                    threshold
                )

                evaluation_results.append(
                    result
                )

                all_predictions[
                    (name, split)
                ] = predictions

        evaluation_df = pd.DataFrame(
            evaluation_results
        )

        evaluation_df.to_csv(
            RESULTS_DIR / "evaluation_comparison.csv",
            index=False
        )

        # ----------------------------------------------------
        # Prediction agreement
        # ----------------------------------------------------

        agreement_rows = []

        for split in ["test", "stress"]:

            reference = all_predictions[
                ("PyTorch_FP32", split)
            ]

            for name in [
                "ONNX_FP32",
                "ONNX_INT8"
            ]:

                agreement = float(
                    np.mean(
                        reference == all_predictions[
                            (name, split)
                        ]
                    )
                )

                agreement_rows.append({

                    "model": name,

                    "split": split,

                    "agreement_with_pytorch":
                        agreement
                })

                mlflow.log_metric(
                    f"{name}_{split}_agreement",
                    agreement
                )

        pd.DataFrame(agreement_rows).to_csv(
            RESULTS_DIR / "prediction_agreement.csv",
            index=False
        )

        # ----------------------------------------------------
        # Benchmark same 100 images
        # ----------------------------------------------------

        rng = np.random.default_rng(SEED)

        benchmark_count = min(
            BENCHMARK_IMAGES,
            len(test_images)
        )

        indices = rng.choice(
            len(test_images),
            size=benchmark_count,
            replace=False
        )

        benchmark_images = test_images[
            indices
        ]

        pd.DataFrame({

            "benchmark_index":
                np.arange(benchmark_count),

            "test_sample_index":
                indices

        }).to_csv(
            RESULTS_DIR / "benchmark_indices.csv",
            index=False
        )

        benchmark_results = []

        for name, config in models.items():

            result = benchmark_model(

                name,

                config["predict"],

                benchmark_images
            )

            benchmark_results.append(
                result
            )

        benchmark_df = pd.DataFrame(
            benchmark_results
        )

        benchmark_df.to_csv(
            RESULTS_DIR / "benchmark_summary.csv",
            index=False
        )

        # ----------------------------------------------------
        # Model comparison
        # ----------------------------------------------------

        comparison_rows = []

        for name, config in models.items():

            test_result = evaluation_df[
                (evaluation_df["model"] == name)
                & (evaluation_df["split"] == "test")
            ].iloc[0]

            stress_result = evaluation_df[
                (evaluation_df["model"] == name)
                & (evaluation_df["split"] == "stress")
            ].iloc[0]

            benchmark_result = benchmark_df[
                benchmark_df["model"] == name
            ].iloc[0]

            size_mb = get_size_mb(
                config["path"]
            )

            row = {

                "model": name,

                "size_mb": size_mb,

                "median_latency_ms":
                    benchmark_result["median_latency_ms"],

                "mean_latency_ms":
                    benchmark_result["mean_latency_ms"],

                "p95_latency_ms":
                    benchmark_result["p95_latency_ms"],

                "test_accuracy":
                    test_result["accuracy"],

                "test_macro_f1":
                    test_result["macro_f1"],

                "test_coverage":
                    test_result["coverage"],

                "test_accepted_accuracy":
                    test_result["accepted_accuracy"],

                "stress_accuracy":
                    stress_result["accuracy"],

                "stress_macro_f1":
                    stress_result["macro_f1"],

                "stress_coverage":
                    stress_result["coverage"],

                "stress_accepted_accuracy":
                    stress_result["accepted_accuracy"]
            }

            comparison_rows.append(row)

            mlflow.log_metric(
                f"{name}_size_mb",
                size_mb
            )

        comparison = pd.DataFrame(
            comparison_rows
        )

        fp32 = comparison[
            comparison["model"] == "ONNX_FP32"
        ].iloc[0]

        comparison["compression_ratio_vs_onnx_fp32"] = (
            fp32["size_mb"]
            / comparison["size_mb"]
        )

        comparison["speedup_vs_onnx_fp32"] = (
            fp32["median_latency_ms"]
            / comparison["median_latency_ms"]
        )

        comparison["macro_f1_change_vs_onnx_fp32"] = (
            comparison["test_macro_f1"]
            - fp32["test_macro_f1"]
        )

        comparison.to_csv(
            RESULTS_DIR / "deployment_comparison.csv",
            index=False
        )

        save_plots(comparison)

        # ----------------------------------------------------
        # Deployment metadata
        # ----------------------------------------------------

        metadata = {

            "architecture": "EfficientNet-B0",

            "classes": CLASSES,

            "image_size": IMAGE_SIZE,

            "input_name": INPUT_NAME,

            "output_name": OUTPUT_NAME,

            "output_type": "logits",

            "confidence_threshold": threshold,

            "normalization": {
                "mean": [0.485, 0.456, 0.406],

                "std": [0.229, 0.224, 0.225]
            },

            "fp32_model": FP32_PATH.name,

            "int8_model": INT8_PATH.name,

            "model_seed": checkpoint["seed"],

            "model_epoch": checkpoint["epoch"]
        }

        metadata_path = (
            ONNX_DIR / "model_metadata.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        # ----------------------------------------------------
        # MLflow artifacts
        # ----------------------------------------------------

        mlflow.log_artifacts(
            str(RESULTS_DIR)
        )

        mlflow.log_artifact(
            str(FP32_PATH)
        )

        mlflow.log_artifact(
            str(INT8_PATH)
        )

        mlflow.log_artifact(
            str(metadata_path)
        )

        print("\n=== DEPLOYMENT COMPARISON ===")

        print(
            comparison.to_string(index=False)
        )

    print("\nExport and quantization completed.")


if __name__ == "__main__":
    main()
