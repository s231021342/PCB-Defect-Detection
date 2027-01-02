
import streamlit as st
import time
import os
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PCB Vision AI | Defect Detection",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN / APPEARANCE
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* Main heading */
.main-title {
    background: linear-gradient(120deg, #102A43, #176B87);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 5px 15px rgba(16, 42, 67, 0.12);
}

.main-title h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
    font-weight: 700;
}

.main-title p {
    color: #DCEAF3;
    font-size: 15px;
    margin-bottom: 0;
}

/* Section headings */
h2, h3 {
    color: #163A59 !important;
    font-weight: 650 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EAF1F8;
    border-right: 1px solid #D5E0EB;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(120deg, #176B87, #1C86A8);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 24px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #102A43;
    color: white;
    border: none;
}

/* Upload box */
[data-testid="stFileUploader"] {
    background-color: white;
    padding: 18px;
    border: 1px dashed #8BAFC6;
    border-radius: 12px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #DCE5EF;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(16, 42, 67, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #52677D;
}

[data-testid="stMetricValue"] {
    color: #176B87;
    font-weight: 700;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid #DCE5EF;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #DCE5EF;
    border-radius: 10px;
    overflow: hidden;
}

/* Footer */
.footer {
    text-align: center;
    color: #718096;
    font-size: 13px;
    padding: 20px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL
# --------------------------------------------------

MODEL_PATH = "best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-title">
    <h1>PCB VISION AI</h1>
    <p>AI-Based Printed Circuit Board Defect Detection and Classification</p>
    <p>Automated PCB Inspection Powered by Deep Learning</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.markdown("## ⚙️ Detection Settings")
st.sidebar.caption("Configure your inspection parameters")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1,
    1.0,
    0.25,
    0.05
)

st.sidebar.divider()

st.sidebar.markdown("### 🤖 AI Model")
st.sidebar.info("YOLOv8s")

st.sidebar.markdown("### 📁 Supported Formats")
st.sidebar.write("JPG • JPEG • PNG")

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown("## 📤 PCB Image Inspection")
st.write("Upload a PCB image to identify and classify possible defects.")

uploaded_file = st.file_uploader(
    "Choose a PCB image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("### Image Preview")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### Original PCB Image")
        st.image(image, use_container_width=True)

    if st.button("🔍 Detect PCB Defects", use_container_width=True):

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
            st.markdown("#### Detection Results")
            st.image(annotated_image, use_container_width=True)

        boxes = result.boxes
        defect_count = len(boxes)

        # ------------------------------------------
        # DETECTION SUMMARY
        # ------------------------------------------

        st.divider()
        st.markdown("## 📊 Detection Summary")

        col1, col2 = st.columns(2, gap="large")

        col1.metric(
            "Total Defects Detected",
            defect_count
        )

        col2.metric(
            "Inference Time",
            f"{inference_time:.2f} ms"
        )

        # ------------------------------------------
        # DEFECT DETAILS
        # ------------------------------------------

        if defect_count > 0:

            st.markdown("## 📋 Detected Defect Details")
            st.write("The following defects were identified in the uploaded PCB image.")

            defect_data = []

            for box in boxes:
                class_id = int(box.cls[0])
                defect_name = model.names[class_id]
                confidence_score = float(box.conf[0])

                defect_data.append({
                    "Defect Class": defect_name,
                    "Confidence": f"{confidence_score:.2%}"
                })

            st.dataframe(
                defect_data,
                width="stretch"
            )

        else:
            st.success("No PCB defects detected!")

else:
    st.info("Please upload a PCB image to begin the inspection process.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <b>PCB VISION AI</b><br>
    AI-Based PCB Defect Detection System<br>
    Deep Learning Project | 2027
</div>
""", unsafe_allow_html=True)
