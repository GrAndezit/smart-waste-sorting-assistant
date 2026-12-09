# Model Card: Smart Waste-Sorting Assistant

## Model and use

The selected model is ImageNet-pretrained EfficientNet-B0 with the last two feature blocks fine-tuned and inverse-frequency class-weighted cross-entropy. The checkpoint (`models/final_model.pth`) records seed **2026**, epoch **12**, dropout **0.3**, backbone learning rate **0.00001**, classifier learning rate **0.0001**, **4,016,515** total parameters, and **1,138,359** trainable parameters. Training used Adam, batch size 32, and at most 30 epochs. Images are resized to 224 × 224, converted to RGB, and normalized with ImageNet mean and standard deviation.

The app displays three class scores and returns `UNSURE` when the maximum softmax score is below **0.65**. `UNSURE` is a rejection decision, not a trained class. The model is for educational assistance, not autonomous sorting or hazardous-waste decisions.

## Data and training results

`data/metadata.csv` contains **1,580** images. The photographs are stored in class folders; each metadata row records a filename, label, collection team, main/stress subset, and SHA-256 hash. The main data is split by team: three teams contribute to training, one to validation, and one to test. The 56-image stress subset is separate but shares a team with training. The partial provenance file `additional/metadata_backup.csv` records source archives for 1,494 images. Camera settings, locations, and a label-review procedure are not recorded for the complete dataset. All 1,580 entries in `dataset_validation.csv` have unique hashes and point to existing files.

| Class | Definition | Train | Validation | Test | Stress |
|---|---|---:|---:|---:|---:|
| Electronics | Discarded electrical devices or components | 37 | 54 | 48 | 8 |
| Glass | Glass items and containers | 151 | 19 | 61 | 8 |
| Metal | Metal items and containers | 156 | 47 | 55 | 8 |
| Municipal_waste | Mixed or general waste | 149 | 75 | 15 | 8 |
| Organic_waste | Food or other biodegradable organic waste | 110 | 14 | 37 | 8 |
| Paper | Paper, cardboard, and paper packaging | 32 | 93 | 40 | 8 |
| Plastic | Plastic items and packaging | 151 | 85 | 95 | 8 |
| **Total** | | **786** | **387** | **351** | **56** |

Validation results below are **mean ± sample standard deviation over seeds 42, 123, and 2026**; training time is wall time per seed from the summary CSVs.

| Configuration | Accuracy | Macro-F1 | Training time (s) |
|---|---:|---:|---:|
| Baseline CNN | 18.17% ± 3.10% | 0.1523 ± 0.0101 | 79.93 ± 3.38 |
| Frozen EfficientNet-B0 | 54.18% ± 1.08% | 0.5657 ± 0.0076 | 61.21 ± 0.86 |
| Partial fine-tuning | 55.04% ± 1.29% | 0.5769 ± 0.0058 | 98.73 ± 5.40 |
| Augmentation | 51.08% ± 0.75% | 0.5458 ± 0.0073 | 153.19 ± 1.07 |
| Class weighting (selected) | 56.42% ± 0.54% | 0.5921 ± 0.0087 | 72.93 ± 3.80 |
| Learning-rate scheduler | 54.87% ± 0.65% | 0.5740 ± 0.0005 | 61.48 ± 1.41 |

The selected checkpoint's unfiltered validation accuracy and Macro-F1 are **56.85%** and **0.6016**. On test they are **52.71%** and **0.5150**; on stress, **50.00%** and **0.4738**. Class weighting had the highest mean validation Macro-F1 among the recorded configurations.

## Per-class performance

Unfiltered test-set precision and recall from `results/final_evaluation/test_classification_report.csv`:

| Class | Support | Precision | Recall |
|---|---:|---:|---:|
| Electronics | 48 | 67.57% | 52.08% |
| Glass | 61 | 57.38% | 57.38% |
| Metal | 55 | 41.03% | 58.18% |
| Municipal_waste | 15 | 16.67% | 53.33% |
| Organic_waste | 37 | 100.00% | 94.59% |
| Paper | 40 | 54.55% | 15.00% |
| Plastic | 95 | 54.32% | 46.32% |

The low Paper recall and Municipal_waste precision show uneven performance across classes. Full validation and stress reports and confusion matrices are in `results/final_evaluation/`.

## Confidence threshold and deployment

The validation-only comparison in `results/final_evaluation/threshold_comparison.csv` shows the coverage–accuracy trade-off:

| Threshold | Validation coverage | Accepted accuracy |
|---:|---:|---:|
| 0.50 | 85.01% | 58.66% |
| 0.55 | 74.94% | 62.07% |
| 0.60 | 68.48% | 61.89% |
| **0.65** | **59.43%** | **65.22%** |
| 0.70 | 50.39% | 64.62% |
| 0.75 | 44.70% | 68.21% |
| 0.80 | 38.50% | 67.11% |

At 0.65, coverage is 14.73 percentage points higher than at 0.75, while accepted accuracy is 2.99 points lower. The final selection is in `results/final_evaluation/final_selected_threshold.csv`. Its evaluation uses saved predictions and matches the `EXP-12_Final_Threshold_Evaluation` MLflow run; the older `selected_threshold.csv` records the historical 0.75 selection:

| Split | Accepted | Rejected | Correct accepted | Coverage | Accepted accuracy |
|---|---:|---:|---:|---:|---:|
| Validation | 230 | 157 | 150 | 59.43% | 65.22% |
| Test | 212 | 139 | 136 | 60.40% | 64.15% |
| Stress | 28 | 28 | 20 | 50.00% | 71.43% |

The threshold was compared on validation data. The test and stress sets had been evaluated in earlier experiments, so these final results are not from untouched holdouts. Accepted accuracy is correct accepted predictions divided by all accepted predictions; coverage is accepted divided by all images. A high-confidence prediction can still be wrong.

| Format | Size (MiB) | Median CPU latency (ms) | Test accuracy / Macro-F1 | Stress accuracy / Macro-F1 |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 15.61 | 16.73 | 52.71% / 0.5150 | 50.00% / 0.4738 |
| ONNX FP32 | 15.32 | 4.51 | 52.71% / 0.5150 | 50.00% / 0.4738 |
| ONNX INT8 | 4.60 | 13.69 | 25.07% / 0.2633 | 19.64% / 0.1465 |

Latency was measured on 100 test images, batch size one, four CPU threads. ONNX FP32 is deployed because INT8 reduced unfiltered performance and was slower than ONNX FP32 in this benchmark. The deployment CSVs record selective performance at **0.75**, not 0.65; INT8 selective performance at 0.65 has not been measured. `models/onnx/model_metadata.json` specifies the deployed 0.65 threshold.

## Limitations

The dataset is small and imbalanced; backgrounds, lighting, occlusion, unusual angles, and mixed-material objects may change predictions. Softmax scores are not established as calibrated probabilities. `UNSURE` does not guarantee unknown-object detection. Follow local disposal guidance. The application logs filenames, image hashes, dimensions, and prediction metadata to MLflow; uploaded image contents are not stored as MLflow artifacts. Grad-CAM examples are in `results/gradcam/`.
