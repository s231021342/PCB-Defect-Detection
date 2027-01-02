
import streamlit as st
import time
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PCB Vision AI | Defect Detection",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# PREMIUM BLACK AND RED THEME
# --------------------------------------------------

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: #080808;
    color: #F5F5F5;
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* HEADER */
.main-header {
    background: linear-gradient(120deg, #080808, #270609, #550A10);
    padding: 38px;
    border-radius: 16px;
    border: 1px solid #7D151B;
    margin-bottom: 30px;
    box-shadow: 0 8px 35px rgba(229, 9, 20, 0.12);
}

.eyebrow {
    color: #FF4545;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.main-header h1 {
    color: #FFFFFF;
    font-size: 40px;
    font-weight: 800;
    margin: 12px 0;
}

.main-header p {
    color: #C5BFC0;
    font-size: 15px;
}

/* GENERAL TEXT */
h1, h2, h3, h4, p, label {
    color: #F5F5F5;
}

.section-label {
    color: #FF3434;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

/* PANELS */
.panel {
    background: linear-gradient(145deg, #191919, #101010);
    border: 1px solid #373030;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 16px;
}

.panel-title {
    color: #FFFFFF;
    font-size: 17px;
    font-weight: 700;
}

.panel-subtitle {
    color: #A7A0A0;
    font-size: 13px;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #101010;
    border-right: 1px solid #382020;
}

section[data-testid="stSidebar"] * {
    color: #F0EAEA;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #201515, #141111);
    border: 1px solid #612027;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #C7B5B5;
}

[data-testid="stMetricValue"] {
    color: #FF3434;
    font-weight: 800;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(100deg, #A80712, #E50914);
    color: #FFFFFF;
    border: 1px solid #FF3434;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #FF3434;
    color: #FFFFFF;
    border: 1px solid #FF5555;
    box-shadow: 0 0 20px rgba(229, 9, 20, 0.35);
}

/* UPLOAD AREA */
[data-testid="stFileUploader"] {
    background: #151515;
    border: 1px dashed #A52A32;
    border-radius: 14px;
    padding: 18px;
}

/* IMAGES */
[data-testid="stImage"] img {
    border: 1px solid #493030;
    border-radius: 12px;
}

/* TABLE */
[data-testid="stDataFrame"] {
    border: 1px solid #493030;
    border-radius: 10px;
}

/* SLIDER */
div[data-baseweb="slider"] div[role="slider"] {
    background: #FF3434;
}

/* DIVIDERS */
hr {
    border-color: #392020;
}

/* ALERTS */
.stAlert {
    border-radius: 12px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #817777;
    font-size: 12px;
    padding: 25px 0;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL LOADING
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
    st.caption("INTELLIGENT PCB INSPECTION")

    st.divider()

    st.markdown("### ⚙️ DETECTION SETTINGS")

    confidence = st.slider(
        "Confidence Threshold",
        0.1,
        1.0,
        0.25,
        0.05
    )

    st.divider()

    st.markdown("### 🤖 MODEL INFORMATION")
    st.info("YOLOv8s\n\nDeep Learning Object Detection")

    st.markdown("### 📁 SUPPORTED FORMATS")
    st.caption("JPG  •  JPEG  •  PNG")

    st.divider()

    st.caption("AI-POWERED QUALITY INSPECTION")

# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-header">
    <div class="eyebrow">
        INTELLIGENT MANUFACTURING • AI INSPECTION
    </div>

    <h1>PCB VISION AI</h1>

    <p>
        Automated Printed Circuit Board Defect Detection
        and Classification
    </p>

    <p>
        Advanced deep learning technology for accurate
        and efficient PCB inspection.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-label">01 / IMAGE INPUT</div>',
    unsafe_allow_html=True
)

st.markdown("## PCB Image Inspection")

st.markdown(
    '<p style="color:#A7A0A0;">Upload a circuit board image to begin automated defect analysis.</p>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload PCB Image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------------------------
# IMAGE PREVIEW AND DETECTION
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown(
        '<div class="section-label">02 / VISUAL INSPECTION</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Original Image</div>
            <div class="panel-subtitle">
                Uploaded PCB sample
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.image(image, use_container_width=True)

    with col2:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Detection Output</div>
            <div class="panel-subtitle">
                AI-generated defect annotations
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "⚡ RUN DEFECT DETECTION",
            use_container_width=True
        ):

            with st.spinner("Analysing PCB image using YOLOv8s..."):

                start_time = time.time()

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                inference_time = (
                    time.time() - start_time
                ) * 1000

                result = results[0]

                annotated_image = (
                    result.plot()[:, :, ::-1]
                )

            st.session_state["annotated_image"] = annotated_image
            st.session_state["defect_result"] = result
            st.session_state["inference_time"] = inference_time
            st.session_state["image_id"] = uploaded_file.name

    # --------------------------------------------------
    # DISPLAY DETECTION RESULTS
    # --------------------------------------------------

    if (
        "annotated_image" in st.session_state
        and st.session_state.get("image_id") == uploaded_file.name
    ):

        with col2:

            st.image(
                st.session_state["annotated_image"],
                use_container_width=True
            )

        result = st.session_state["defect_result"]

        inference_time = st.session_state["inference_time"]

        boxes = result.boxes

        defect_count = len(boxes)

        # ----------------------------------------------
        # DETECTION SUMMARY
        # ----------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-label">03 / ANALYSIS SUMMARY</div>',
            unsafe_allow_html=True
        )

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

        # ----------------------------------------------
        # DEFECT CLASSIFICATION
        # ----------------------------------------------

        if defect_count > 0:

            st.divider()

            st.markdown(
                '<div class="section-label">04 / DEFECT CLASSIFICATION</div>',
                unsafe_allow_html=True
            )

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
        <div class="panel-title">
            Ready for Inspection
        </div>

        <div class="panel-subtitle">
            Upload a PCB image above to start the
            AI-powered inspection process.
        </div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    PCB VISION AI | DEEP LEARNING INSPECTION SYSTEM
    <br><br>
    AI-BASED PRINTED CIRCUIT BOARD DEFECT DETECTION
    <br>
    2027
</div>
""", unsafe_allow_html=True)
