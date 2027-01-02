
import streamlit as st
import time
import os
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PCB Vision AI",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# PREMIUM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #080F1C;
    color: #E5EDF7;
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4, p, label {
    color: #E5EDF7;
}

.main-header {
    background: linear-gradient(120deg, #101E35, #102F4C, #07566B);
    padding: 36px;
    border-radius: 18px;
    border: 1px solid #1B526D;
    margin-bottom: 30px;
    box-shadow: 0 8px 35px rgba(0, 180, 220, 0.08);
}

.eyebrow {
    color: #42D6E9;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.main-header h1 {
    font-size: 38px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 12px 0;
}

.main-header p {
    color: #AFC5D9;
    font-size: 15px;
}

.section-label {
    color: #46D7E8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.panel {
    background: linear-gradient(145deg, #111F32, #0D192A);
    border: 1px solid #233B55;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 16px;
}

.panel-title {
    color: #F1F7FF;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: #8FA9C1;
    font-size: 13px;
}

section[data-testid="stSidebar"] {
    background: #0B1728;
    border-right: 1px solid #1B3048;
}

section[data-testid="stSidebar"] * {
    color: #DDEAF7;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142943, #102238);
    border: 1px solid #244866;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #A7C2D8;
}

[data-testid="stMetricValue"] {
    color: #48D9E8;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(100deg, #087EAA, #16B8C5);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #0996C8, #22D4DF);
    color: white;
    border: none;
    box-shadow: 0 0 18px rgba(22, 184, 197, 0.25);
}

[data-testid="stFileUploader"] {
    background: #111F32;
    border: 1px dashed #287C9B;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stImage"] img {
    border: 1px solid #29445D;
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #29445D;
    border-radius: 10px;
}

div[data-baseweb="slider"] div[role="slider"] {
    background: #28C4D4;
}

hr {
    border-color: #233B55;
}

.footer {
    text-align: center;
    color: #718BA5;
    font-size: 12px;
    padding: 25px 0;
    letter-spacing: 1px;
}

.stAlert {
    border-radius: 12px;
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
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🔬 PCB VISION AI")
    st.caption("INTELLIGENT INSPECTION PLATFORM")

    st.divider()

    st.markdown("### ⚙️ INSPECTION SETTINGS")

    confidence = st.slider(
        "Confidence Threshold",
        0.1,
        1.0,
        0.25,
        0.05
    )

    st.divider()

    st.markdown("### 🤖 MODEL INFORMATION")

    st.info("YOLOv8s\n\nObject Detection Model")

    st.markdown("### 📁 SUPPORTED FILES")
    st.caption("JPG  •  JPEG  •  PNG")

    st.divider()

    st.caption("AI-POWERED PCB QUALITY INSPECTION")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-header">
    <div class="eyebrow">INTELLIGENT MANUFACTURING • AI INSPECTION</div>
    <h1>PCB VISION AI</h1>
    <p>Automated Printed Circuit Board Defect Detection and Classification</p>
    <p>Advanced deep learning technology for accurate and efficient PCB inspection.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.markdown('<div class="section-label">01 / IMAGE INPUT</div>',
            unsafe_allow_html=True)

st.markdown("## PCB Image Inspection")
st.markdown(
    '<p style="color:#8FA9C1;">Upload a circuit board image to begin automated defect analysis.</p>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload PCB Image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------------------------
# INSPECTION
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown('<div class="section-label">02 / VISUAL INSPECTION</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Original Image</div>
            <div class="panel-subtitle">Uploaded PCB sample</div>
        </div>
        """, unsafe_allow_html=True)

        st.image(image, use_container_width=True)

    with col2:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Detection Output</div>
            <div class="panel-subtitle">AI-generated defect annotations</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("⚡ RUN DEFECT DETECTION", use_container_width=True):

            with st.spinner("Analysing PCB image using YOLOv8s..."):

                start_time = time.time()

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                inference_time = (time.time() - start_time) * 1000

                result = results[0]
                annotated_image = result.plot()[:, :, ::-1]

            st.session_state["annotated_image"] = annotated_image
            st.session_state["defect_result"] = result
            st.session_state["inference_time"] = inference_time

    if "annotated_image" in st.session_state:
        with col2:
            st.image(
                st.session_state["annotated_image"],
                use_container_width=True
            )

        result = st.session_state["defect_result"]
        inference_time = st.session_state["inference_time"]

        boxes = result.boxes
        defect_count = len(boxes)

        # ------------------------------------------
        # SUMMARY
        # ------------------------------------------

        st.divider()

        st.markdown('<div class="section-label">03 / ANALYSIS SUMMARY</div>',
                    unsafe_allow_html=True)

        st.markdown("## Inspection Performance")

        col1, col2 = st.columns(2, gap="large")

        col1.metric(
            "TOTAL DEFECTS DETECTED",
            defect_count
        )

        col2.metric(
            "INFERENCE TIME",
            f"{inference_time:.2f} ms"
        )

        # ------------------------------------------
        # DEFECT DETAILS
        # ------------------------------------------

        if defect_count > 0:

            st.divider()

            st.markdown('<div class="section-label">04 / DEFECT CLASSIFICATION</div>',
                        unsafe_allow_html=True)

            st.markdown("## Detected Defect Details")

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
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Ready for Inspection</div>
        <div class="panel-subtitle">
            Upload a PCB image above to start the AI-powered inspection process.
        </div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    PCB VISION AI &nbsp; | &nbsp; DEEP LEARNING INSPECTION SYSTEM<br><br>
    AI-BASED PRINTED CIRCUIT BOARD DEFECT DETECTION
</div>
""", unsafe_allow_html=True)
