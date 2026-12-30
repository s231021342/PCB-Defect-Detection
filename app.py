
import streamlit as st
import cv2
import time
import os
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="PCB Defect Detection System",
    page_icon="🔍",
    layout="wide"
)

MODEL_PATH = "/content/drive/MyDrive/PCB_Defect_Detection_Project/results/yolov8s/weights/best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

st.title("AI-Based PCB Defect Detection System")
st.write("Automated Printed Circuit Board Defect Inspection Using Deep Learning")

st.sidebar.header("Detection Settings")
confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1,
    1.0,
    0.25,
    0.05
)

uploaded_file = st.file_uploader(
    "Upload a PCB Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original PCB Image")
        st.image(image, use_container_width=True)

    if st.button("Detect PCB Defects"):

        start_time = time.time()

        results = model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        inference_time = (time.time() - start_time) * 1000

        result = results[0]
        annotated_image = result.plot()[:, :, ::-1]

        with col2:
            st.subheader("Detection Results")
            st.image(annotated_image, use_container_width=True)

        boxes = result.boxes
        defect_count = len(boxes)

        st.subheader("Detection Summary")

        col1, col2 = st.columns(2)

        col1.metric("Total Defects Detected", defect_count)
        col2.metric("Inference Time", f"{inference_time:.2f} ms")

        if defect_count > 0:

            st.subheader("Detected Defect Details")

            defect_data = []

            for box in boxes:
                class_id = int(box.cls[0])
                defect_name = model.names[class_id]
                confidence_score = float(box.conf[0])

                defect_data.append({
                    "Defect Class": defect_name,
                    "Confidence": f"{confidence_score:.2%}"
                })

            st.dataframe(defect_data, use_container_width=True)

        else:
            st.success("No PCB defects detected!")

st.divider()
st.caption("PCB Defect Detection System | Deep Learning Project")
