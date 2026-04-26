from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from PIL import Image

from hard_hat_detection.utils import configure_runtime_environment

configure_runtime_environment()

from ultralytics import YOLO


st.set_page_config(page_title="Hard Hat Detector", layout="wide")
st.title("Hard Hat Detector")
st.caption("Upload a construction image and run object detection with a trained YOLO model.")

default_model = Path("models/best.pt")
model_path_input = st.text_input("Model path", value=str(default_model))
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
confidence = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Input image", use_container_width=True)

    if st.button("Run detection"):
        model_path = Path(model_path_input).expanduser().resolve()
        if not model_path.exists():
            st.error(f"Model not found: {model_path}")
        else:
            model = YOLO(str(model_path))
            with NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
                image.save(tmp_file.name)
                temp_path = tmp_file.name

            result = model.predict(source=temp_path, conf=confidence, save=False, verbose=False)[0]
            annotated = result.plot()
            st.image(annotated, caption="Detected hard hats", use_container_width=True)

            boxes = result.boxes
            detected_count = 0 if boxes is None else len(boxes)
            st.success(f"Detection complete. Objects detected: {detected_count}")
