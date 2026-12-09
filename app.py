from pathlib import Path
from datetime import datetime
from io import BytesIO

import json
import time
import hashlib

import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "onnx" / "final_model_fp32.onnx"

METADATA_PATH = ROOT / "models" / "onnx" / "model_metadata.json"

TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

EXPERIMENT_NAME = "EXP-10_Web_Inference"

CPU_THREADS = 4


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Smart Waste-Sorting Assistant",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ Smart Waste-Sorting Assistant")

st.write(
    "Waste classification using EfficientNet-B0 "
    "and ONNX Runtime."
)


# ============================================================
# METADATA
# ============================================================

try:
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

except Exception as error:
    st.error(f"Cannot load model metadata: {error}")
    st.stop()


CLASSES = metadata["classes"]
THRESHOLD = float(metadata["confidence_threshold"])
IMAGE_SIZE = metadata["image_size"]


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    import onnxruntime as ort

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_image(image):

    import numpy as np
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mean = np.array(
        metadata["normalization"]["mean"],
        dtype=np.float32
    )

    std = np.array(
        metadata["normalization"]["std"],
        dtype=np.float32
    )

    image = (image - mean) / std

    image = image.transpose(2, 0, 1)
    image = image[np.newaxis, ...]

    return np.ascontiguousarray(
        image,
        dtype=np.float32
    )


# ============================================================
# INFERENCE
# ============================================================

def predict(session, image):

    import numpy as np

    total_start = time.perf_counter()

    start = time.perf_counter()

    tensor = preprocess_image(image)

    preprocessing_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    logits = session.run(
        [metadata["output_name"]],
        {metadata["input_name"]: tensor}
    )[0][0]

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    if len(logits) != len(CLASSES):
        raise ValueError("Model output and class count mismatch")

    # Softmax

    logits = logits - np.max(logits)

    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid model probabilities")

    indices = np.argsort(probabilities)[::-1]

    best_index = int(indices[0])

    predicted_class = CLASSES[best_index]
    confidence = float(probabilities[best_index])

    accepted = confidence >= THRESHOLD

    top3 = [
        {
            "class": CLASSES[int(i)],
            "confidence": float(probabilities[i])
        }
        for i in indices[:3]
    ]

    all_probabilities = {
        label: float(probabilities[i])
        for i, label in enumerate(CLASSES)
    }

    return {
        "predicted_class": predicted_class,

        "final_output":
            predicted_class if accepted else "UNSURE",

        "confidence": confidence,
        "threshold": THRESHOLD,
        "accepted": accepted,
        "top3": top3,
        "probabilities": all_probabilities,
        "preprocessing_ms": preprocessing_ms,
        "inference_ms": inference_ms,

        "total_ms":
            (time.perf_counter() - total_start) * 1000,

        "timestamp":
            datetime.now().astimezone().isoformat()
    }


# ============================================================
# MLFLOW
# ============================================================

def log_prediction(result, filename, image_hash, image):

    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    run_name = datetime.now().strftime(
        "prediction_%Y%m%d_%H%M%S_%f"
    )

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.log_params({
            "architecture": "EfficientNet-B0",
            "model": MODEL_PATH.name,
            "model_seed": metadata["model_seed"],
            "model_epoch": metadata["model_epoch"],
            "runtime": "ONNX Runtime",
            "precision": "FP32",
            "device": "CPU",
            "cpu_threads": CPU_THREADS,
            "image_filename": filename,
            "image_sha256": image_hash,
            "image_width": image.width,
            "image_height": image.height,
            "predicted_class": result["predicted_class"],
            "final_output": result["final_output"],
            "confidence_threshold": THRESHOLD,
            "timestamp": result["timestamp"]
        })

        mlflow.log_metrics({
            "confidence": result["confidence"],
            "accepted": int(result["accepted"]),
            "preprocessing_ms": result["preprocessing_ms"],
            "inference_ms": result["inference_ms"],
            "total_ms": result["total_ms"]
        })

        for label, probability in result["probabilities"].items():

            mlflow.log_metric(
                f"probability_{label}",
                probability
            )

        for rank, prediction in enumerate(result["top3"], 1):

            mlflow.log_param(
                f"top{rank}_class",
                prediction["class"]
            )

            mlflow.log_metric(
                f"top{rank}_confidence",
                prediction["confidence"]
            )

        mlflow.log_dict(
            result,
            "prediction.json"
        )

        return run.info.run_id


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Model Information")

    st.write("**Architecture:** EfficientNet-B0")
    st.write("**Runtime:** ONNX Runtime")
    st.write("**Precision:** FP32")
    st.write("**Device:** CPU")

    st.write(f"**Model seed:** {metadata['model_seed']}")
    st.write(f"**Model epoch:** {metadata['model_epoch']}")

    st.write(
        f"**Input size:** {IMAGE_SIZE} x {IMAGE_SIZE}"
    )

    st.metric(
        "Confidence Threshold",
        f"{THRESHOLD:.0%}"
    )

    st.divider()

    st.subheader("Supported Categories")

    for label in CLASSES:
        st.write(label.replace("_", " "))

    st.divider()

    st.markdown(
        "[Open MLflow Dashboard](http://localhost:5000)"
    )

    st.caption(EXPERIMENT_NAME)

    st.warning(
        "Experimental model. Predictions may be incorrect."
    )


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "result": None,
    "image_hash": None,
    "run_id": None,
    "logging_error": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is None:

    for key, value in defaults.items():
        st.session_state[key] = value

    st.info("Upload an image to begin classification.")
    st.stop()


from PIL import Image, ImageOps

image_bytes = uploaded_file.getvalue()

image_hash = hashlib.sha256(image_bytes).hexdigest()

if image_hash != st.session_state.image_hash:

    st.session_state.image_hash = image_hash
    st.session_state.result = None
    st.session_state.run_id = None
    st.session_state.logging_error = None


try:

    image = Image.open(BytesIO(image_bytes))

    image = ImageOps.exif_transpose(image).convert("RGB")

except Exception as error:

    st.error(f"Invalid image: {error}")
    st.stop()


# ============================================================
# MAIN INTERFACE
# ============================================================

left, right = st.columns(2)

with left:

    st.subheader("Uploaded Image")

    st.image(
        image,
        use_container_width=True
    )

    st.caption(
        f"{uploaded_file.name} | "
        f"{image.width} x {image.height}"
    )

    classify = st.button(
        "Classify Image",
        type="primary",
        use_container_width=True
    )


# ============================================================
# CLASSIFICATION
# ============================================================

if classify:

    st.session_state.result = None
    st.session_state.run_id = None
    st.session_state.logging_error = None

    status = st.empty()

    try:

        status.info("Loading ONNX model...")

        session = load_model()

        status.info("Running inference...")

        result = predict(session, image)

        st.session_state.result = result

        status.success("Classification completed.")

    except Exception as error:

        status.error(f"Inference failed: {error}")
        st.exception(error)
        st.stop()

    # MLflow is independent of model inference

    try:

        status.info("Saving prediction to MLflow...")

        st.session_state.run_id = log_prediction(
            result,
            uploaded_file.name,
            image_hash,
            image
        )

        status.success("Prediction completed and logged.")

    except Exception as error:

        st.session_state.logging_error = str(error)

        status.warning(
            "Prediction completed, but MLflow logging failed."
        )


# ============================================================
# DISPLAY PREDICTIONS
# ============================================================

result = st.session_state.result

with right:

    st.subheader("Classification Result")

    if result is None:

        st.info("Click Classify Image.")

    else:

        if result["accepted"]:

            st.success(
                "Predicted category: "
                + result["final_output"].replace("_", " ")
            )

        else:

            st.warning("UNSURE — Low confidence prediction")

            st.write(
                "**Most likely category:** "
                + result["predicted_class"].replace("_", " ")
            )

            st.caption(
                "Try another photo with better lighting "
                "and a clearer view of the object."
            )

        st.metric(
            "Model Confidence",
            f"{result['confidence']:.2%}"
        )

        st.progress(result["confidence"])

        st.caption(
            f"Acceptance threshold: {THRESHOLD:.0%}"
        )

        st.divider()

        st.subheader("Top-3 Predictions")

        for rank, prediction in enumerate(result["top3"], 1):

            label = prediction["class"].replace("_", " ")
            confidence = prediction["confidence"]

            st.write(
                f"**{rank}. {label}** — {confidence:.2%}"
            )

            st.progress(confidence)


# ============================================================
# PERFORMANCE
# ============================================================

if result is not None:

    st.divider()

    st.subheader("Inference Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Preprocessing",
        f"{result['preprocessing_ms']:.2f} ms"
    )

    c2.metric(
        "ONNX Inference",
        f"{result['inference_ms']:.2f} ms"
    )

    c3.metric(
        "Total Processing",
        f"{result['total_ms']:.2f} ms"
    )

    st.divider()

    st.subheader("All Class Probabilities")

    sorted_probabilities = sorted(
        result["probabilities"].items(),
        key=lambda item: item[1],
        reverse=True
    )

    for label, probability in sorted_probabilities:

        st.write(
            f"{label.replace('_', ' ')} — {probability:.2%}"
        )

        st.progress(probability)

    st.divider()

    st.subheader("MLflow Tracking")

    if st.session_state.run_id:

        st.success("Prediction logged successfully.")

        st.code(st.session_state.run_id)

    elif st.session_state.logging_error:

        st.warning("MLflow logging failed.")

        st.code(st.session_state.logging_error)

    st.download_button(
        "Download Prediction JSON",
        data=json.dumps(result, indent=4),
        file_name="prediction.json",
        mime="application/json"
    )