"""PlantGuard - AI-based Crop Disease Detection App."""

from __future__ import annotations

from datetime import datetime
import io
import base64

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config
from src.treatments import get_treatment, is_healthy


# ------------------------- Page Configuration -------------------------

st.set_page_config(
    page_title="PlantGuard | Crop Disease Detection",
    page_icon="🌱",
    layout="wide",
)


# ------------------------- Styling -------------------------

st.markdown("""
<style>
    div[data-testid="stStatusWidget"] {
        visibility: hidden;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(120deg, #14532d, #22a05a);
        padding: 30px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #e8f5e9;
        font-size: 17px;
    }

    .result {
        padding: 22px;
        border-radius: 15px;
        color: white;
        margin-bottom: 18px;
    }

    .healthy {
        background: linear-gradient(120deg, #15803d, #22c55e);
    }

    .disease {
        background: linear-gradient(120deg, #b91c1c, #ef4444);
    }

    .uncertain {
        background: linear-gradient(120deg, #c2410c, #f59e0b);
    }

    .result-name {
        font-size: 25px;
        font-weight: bold;
    }

    .small-note {
        color: #64748b;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------- Model -------------------------

@st.cache_resource
def load_model():

    import tensorflow as tf
    from src.data_loader import load_class_names

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {config.MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        config.MODEL_PATH
    )

    class_names = load_class_names()

    return model, class_names


# ------------------------- Image Processing -------------------------

def preprocess_image(image: Image.Image) -> np.ndarray:

    image = image.convert("RGB")
    image = image.resize(config.IMG_SIZE)

    array = np.asarray(
        image,
        dtype=np.float32
    )

    return np.expand_dims(array, axis=0)


def pretty_name(label: str) -> str:

    return label.replace(
        "___", " - "
    ).replace("_", " ")


def get_predictions(model, class_names, image):

    batch = preprocess_image(image)

    probabilities = model.predict(
        batch,
        verbose=0
    )[0]

    order = np.argsort(probabilities)[::-1]

    results = [
        (class_names[i], float(probabilities[i]))
        for i in order[:5]
    ]

    return results


# ------------------------- Diagnosis -------------------------

def analyze_image(model, class_names, image):

    results = get_predictions(
        model,
        class_names,
        image
    )

    top_label, top_confidence = results[0]

    second_confidence = (
        results[1][1] if len(results) > 1 else 0
    )

    margin = top_confidence - second_confidence

    uncertain = (
        top_confidence < 0.50
        or margin < 0.15
    )

    treatment = get_treatment(top_label)

    return (
        results,
        top_label,
        top_confidence,
        uncertain,
        treatment
    )


# ------------------------- Report -------------------------

def create_report(
    filename,
    results,
    top_label,
    confidence,
    uncertain,
    treatment,
):

    lines = [
        "PLANTGUARD - CROP DISEASE DIAGNOSIS REPORT",
        "=" * 48,
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Image: {filename}",
        "",
        f"Diagnosis: {pretty_name(top_label)}",
        f"Confidence: {confidence * 100:.2f}%",
        f"Status: {'UNCERTAIN' if uncertain else 'PREDICTION'}",
        "",
        "TOP 5 PREDICTIONS",
        "-" * 48,
    ]

    for label, probability in results:

        lines.append(
            f"{pretty_name(label)}: "
            f"{probability * 100:.2f}%"
        )

    lines.extend([
        "",
        "TREATMENT RECOMMENDATIONS",
        "-" * 48,
        f"Summary: {treatment['summary']}",
        f"Cause: {treatment['cause']}",
        "",
        "Recommended steps:",
    ])

    for step in treatment["steps"]:

        lines.append(f"- {step}")

    lines.extend([
        "",
        "Educational guidance only. Confirm diagnosis with an",
        "agricultural specialist before taking action.",
    ])

    return "\n".join(lines)


# ------------------------- Main Interface -------------------------

st.markdown("""
<div class="hero">
    <h1>🌱 PlantGuard</h1>
    <p>
        AI-Powered Crop Disease Detection System
        <br>
        Upload a leaf image to detect possible diseases
        and receive treatment recommendations.
    </p>
</div>
""", unsafe_allow_html=True)


# ------------------------- Sidebar -------------------------

with st.sidebar:

    st.title("🌿 PlantGuard")

    st.markdown("### About the project")

    st.write(
        "PlantGuard uses deep learning and MobileNetV2 "
        "to classify plant leaf images and provide "
        "general disease management recommendations."
    )

    st.markdown("---")

    st.markdown("### How to use")

    st.write(
        "1. Upload a clear leaf image.\n"
        "2. Click Analyze Image.\n"
        "3. Review the diagnosis.\n"
        "4. Read the recommended treatment."
    )

    st.markdown("---")

    st.caption("Model: MobileNetV2")
    st.caption("Dataset: PlantVillage")
    st.caption("Supported crop: Tomato (10 classes)")


# ------------------------- Load Model -------------------------

try:

    with st.spinner("Loading AI model..."):

        model, class_names = load_model()

except Exception as error:

    st.error(
        f"Could not load the model: {error}"
    )

    st.stop()


# ------------------------- Main Columns -------------------------

left, right = st.columns(
    [1, 1],
    gap="large"
)


# ------------------------- Left Column: Upload -------------------------

with left:

    st.subheader("📤 Upload Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="plantguard_uploader"
    )

    image = None

    if uploaded_file is not None:

        if uploaded_file.size > 10 * 1024 * 1024:

            st.error(
                "Image size must be less than 10 MB."
            )

        else:

            try:

                # Read the uploaded image bytes
                raw_data = uploaded_file.getvalue()

                # Open and validate the image
                image = Image.open(
                    io.BytesIO(raw_data)
                )

                image.load()

                image = image.convert("RGB")

                # Display the uploaded image using an embedded data URI.
                # This bypasses Streamlit's normal media-serving endpoint.
                image_buffer = io.BytesIO()
                image.save(image_buffer, format="PNG")
                encoded_image = base64.b64encode(
                    image_buffer.getvalue()
                ).decode("utf-8")

                st.markdown(
                    f"""
                    <div style="margin-top: 0.5rem;">
                        <img
                            src="data:image/png;base64,{encoded_image}"
                            alt="Uploaded leaf image"
                            style="width: 400px; max-width: 100%; height: auto; border-radius: 12px;"
                        />
                        <p style="color: #64748b; font-size: 0.85rem; margin-top: 0.4rem;">
                            Uploaded leaf image
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.caption(
                    f"Image dimensions: {image.width} × {image.height}"
                )

            except Exception as error:

                image = None

                st.error(
                    f"Unable to display image: "
                    f"{type(error).__name__}: {error}"
                )

    analyze_button = st.button(
        "🔍 Analyze Image",
        type="primary",
        disabled=image is None,
        use_container_width=True,
    )


# ------------------------- Right Column: Results -------------------------

with right:

    st.subheader("🧪 Diagnosis Results")

    if analyze_button and image is not None:

        with st.spinner("Analyzing the leaf image..."):

            try:

                (
                    results,
                    label,
                    confidence,
                    uncertain,
                    treatment
                ) = analyze_image(
                    model,
                    class_names,
                    image
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

                st.stop()

        # Determine diagnosis status
        if uncertain:

            status_class = "uncertain"
            status_text = "⚠️ Uncertain Prediction"

        elif is_healthy(label):

            status_class = "healthy"
            status_text = "✅ Healthy Plant"

        else:

            status_class = "disease"
            status_text = "🦠 Possible Disease Detected"

        # Display main diagnosis
        st.markdown(
            f"""
            <div class="result {status_class}">
                <div>{status_text}</div>
                <div class="result-name">
                    {pretty_name(label)}
                </div>
                <div>
                    Confidence: {confidence * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if uncertain:

            st.warning(
                "The prediction is uncertain. Try a clearer image "
                "or consult an agricultural specialist."
            )

        # Top 5 predictions
        st.markdown("### 📊 Top 5 Predictions")

        for name, probability in results:

            st.write(
                f"**{pretty_name(name)}** — "
                f"{probability * 100:.2f}%"
            )

            st.progress(probability)

        st.markdown("---")

        # Treatment recommendations
        st.markdown("### 💊 Treatment Recommendations")

        st.info(treatment["summary"])

        st.write(
            f"**Possible cause:** {treatment['cause']}"
        )

        st.write("**Recommended actions:**")

        for step in treatment["steps"]:

            st.markdown(f"- {step}")

        # Generate diagnosis report
        report = create_report(
            uploaded_file.name,
            results,
            label,
            confidence,
            uncertain,
            treatment,
        )

        st.download_button(
            "⬇️ Download Diagnosis Report",
            data=report,
            file_name="plantguard_diagnosis.txt",
            mime="text/plain",
            use_container_width=True,
        )

    else:

        st.info(
            "Upload a leaf image, then click Analyze Image "
            "to see the diagnosis here."
        )


# ------------------------- Footer -------------------------

st.markdown("---")

st.caption(
    "PlantGuard is an educational AI project. "
    "Its predictions are limited to the classes used during training "
    "and should not replace professional agricultural diagnosis."
)