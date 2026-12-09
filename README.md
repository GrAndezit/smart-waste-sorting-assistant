# Smart Waste-Sorting Assistant

Seven-class waste classifier with a Streamlit interface. It uses EfficientNet-B0 exported to ONNX FP32, shows the top three predictions, and returns `UNSURE` when the highest softmax score is below **0.65**. This is an experimental assistant, not a disposal authority.

## Setup

Run commands from the repository root with Python 3.11:

```powershell
python -m pip install -r requirements.txt
```

The recorded environment used CUDA 12.8 PyTorch wheels for training. CPU inference runs through ONNX Runtime. The pinned versions reflect the installed environment and the ONNX MLflow run.

## Data and training

`data/metadata.csv` defines 786 training, 387 validation, 351 test, and 56 stress images across Electronics, Glass, Metal, Municipal_waste, Organic_waste, Paper, and Plastic. Main splits are assigned by collection team. The stress set is separate but shares a collection team with part of training.

Metadata and the validation cache are included; the larger training image cache is excluded from GitHub. Training also loads images directly when a cache is absent. These commands regenerate files, so run them only when intentionally rebuilding artifacts:

```powershell
python scripts/validate_dataset.py
python scripts/analyze_metadata.py
python scripts/split_dataset.py
python scripts/prepare_cache.py
```

Training uses seeds 42, 123, and 2026, a maximum of 30 epochs, batch size 32, and validation Macro-F1 for checkpoint selection. To reproduce the final model and deployment from the supplied data in a separate copy of the repository, run these commands in order (they write checkpoints, results, and MLflow runs):

```powershell
python scripts/train_frozen.py
python scripts/train_weighted.py
python scripts/evaluate_final.py
python scripts/compare_thresholds.py
python scripts/evaluate_new_threshold.py
python scripts/export_quantize.py
python -m streamlit run app.py
```

`train_weighted.py` loads the per-seed frozen checkpoints. `evaluate_final.py` selects the best weighted checkpoint, writes `models/final_model.pth` and `final_selected_threshold.csv`, and evaluates validation, test, and stress at **0.65**. `export_quantize.py` reads that threshold file and writes the ONNX models and metadata. The other recorded experiments can be reproduced with `python scripts/train_baseline.py`, `python scripts/train_finetuned.py`, `python scripts/train_augmentation.py`, and `python scripts/train_scheduler.py` after frozen training.

The selected `models/final_model.pth` is byte-identical to `models/weighted_seed_2026.pth`: EfficientNet-B0 with its last two feature blocks fine-tuned and inverse-frequency class-weighted cross-entropy. Its best validation epoch is 12 (accuracy **56.85%**, Macro-F1 **0.6016**).

## Results

Unfiltered performance is independent of the confidence threshold. At **0.65**, acceptance results from `results/final_evaluation/final_threshold_065.csv` are:

| Split | Images | Accuracy | Macro-F1 | Accepted / total | Coverage | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 387 | 56.85% | 0.6016 | 230 / 387 | 59.43% | 65.22% |
| Test | 351 | 52.71% | 0.5150 | 212 / 351 | 60.40% | 64.15% |
| Stress | 56 | 50.00% | 0.4738 | 28 / 56 | 50.00% | 71.43% |

The recorded CPU benchmark used 100 test images, batch size 1, and four threads:

| Format | Size (MiB) | Median latency (ms) | Test accuracy | Test Macro-F1 | Stress accuracy | Stress Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 15.61 | 16.73 | 52.71% | 0.5150 | 50.00% | 0.4738 |
| ONNX FP32 | 15.32 | 4.51 | 52.71% | 0.5150 | 50.00% | 0.4738 |
| ONNX INT8 | 4.60 | 13.69 | 25.07% | 0.2633 | 19.64% | 0.1465 |

The deployment benchmark's selective metrics used the former 0.75 threshold; no INT8 selective evaluation at 0.65 is recorded. ONNX FP32 is the application model. Detailed reports, confusion matrices, threshold comparisons, and latency measurements are in `results/` and `mlflow.db`.

## Evaluation and application

`evaluate_new_threshold.py` recalculates the final 0.65 acceptance table from saved predictions. To reproduce Grad-CAM visualizations::

```powershell
python scripts/gradcam.py
```

The included `selected_threshold.csv` and deployment benchmark remain historical 0.75 results. The reproduction commands above overwrite result files if run in this repository; use a separate copy to retain them.

Start the application with the included `models/onnx/final_model_fp32.onnx` and `models/onnx/model_metadata.json` (which records 0.65):

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501. The application logs inference metadata to `EXP-10_Web_Inference`. To inspect experiments:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000. See [MODEL_CARD.md](MODEL_CARD.md) for per-class metrics and limitations.
