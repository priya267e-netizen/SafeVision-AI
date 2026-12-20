
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import tempfile
import time
import pandas as pd
import sqlite3
from datetime import datetime


# ---------------- SQLITE DATABASE ----------------

DB_PATH = Path("safevision.db")

def initialize_database():

    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            detected_at TEXT NOT NULL,
            total_objects INTEGER,
            potential_alerts INTEGER,
            average_confidence REAL,
            inference_time REAL
        )
    """)

    connection.commit()
    connection.close()

def get_detection_history():

    connection = sqlite3.connect(DB_PATH)

    try:
        df = pd.read_sql_query(
            "SELECT * FROM detection_history ORDER BY id DESC",
            connection
        )
        return df

    finally:
        connection.close()

def save_detection(
    image_name,
    total_objects,
    potential_alerts,
    average_confidence,
    inference_time
):

    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        INSERT INTO detection_history (
            image_name,
            detected_at,
            total_objects,
            potential_alerts,
            average_confidence,
            inference_time
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        image_name,
        datetime.now().isoformat(timespec="seconds"),
        total_objects,
        potential_alerts,
        average_confidence,
        inference_time
    ))

    connection.commit()
    connection.close()


# Create database and table automatically
initialize_database()

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="SafeVision AI",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F4F7FB;
    color: #1E293B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

/* Main headings */
h1, h2, h3 {
    color: #17365D !important;
}

/* Paragraph text */
p, label {
    color: #334155;
}

/* Dashboard cards */
.metric-card {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE5F0;
    box-shadow: 0 2px 8px rgba(30, 58, 90, 0.05);
}

/* Subtitle */
.subtitle {
    color: #64748B;
    font-size: 15px;
}

/* Buttons */
div.stButton > button {
    background-color: #087EA4;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 8px;
    border: none;
    padding: 10px 18px;
}

div.stButton > button:hover {
    background-color: #05617F;
    color: #FFFFFF;
}

/* Dividers */
hr {
    border-color: #DCE5F0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

MODEL_PATH = Path(
    "runs/detect/SafeVision_Results/"
    "ppe_test-2/weights/best.pt"
)

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

if not MODEL_PATH.exists():
    st.error("Trained PPE model not found.")
    st.stop()

model = load_model()

# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------

st.sidebar.title("🦺 SafeVision AI")
st.sidebar.caption("Industrial Safety Intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        
    "Overview",
    "PPE Detection",
    "Safety Alerts",
    "Performance",
    "Detection History",
    "About Project"

    ]
)

st.sidebar.divider()
st.sidebar.success("AI Model: Loaded")
st.sidebar.caption("YOLO11 | Streamlit | Python")


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.title("SafeVision AI Dashboard")

    st.markdown(
        '<p class="subtitle">Intelligent Industrial Safety Monitoring Platform</p>',
        unsafe_allow_html=True
    )

    st.divider()

    # Welcome section
    st.markdown("""
    <div style="
        background: linear-gradient(110deg, #E0F2FE, #FFFFFF);
        padding: 28px;
        border-radius: 14px;
        border: 1px solid #BAE6FD;
        margin-bottom: 25px;
    ">
        <h2 style="color:#17365D; margin-bottom:8px;">
            Welcome to SafeVision AI
        </h2>
        <p style="color:#475569; font-size:16px;">
            AI-powered computer vision for identifying personal
            protective equipment and potential safety concerns
            in industrial images.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Dashboard metrics
    total_images = len(st.session_state.history)

    total_objects = sum(
        item["total"] for item in st.session_state.history
    )

    total_alerts = sum(
        item["alerts"] for item in st.session_state.history
    )

    average_time = (
        sum(item["inference"] for item in st.session_state.history)
        / total_images
        if total_images else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Images Analysed", total_images)
    c2.metric("Objects Detected", total_objects)
    c3.metric("Potential PPE Alerts", total_alerts)
    c4.metric("Average Inference", f"{average_time:.1f} ms")

    st.divider()

    # Features
    st.subheader("Platform Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🎯 AI Detection

        - Safety helmet detection
        - Gloves and vest detection
        - Boots and goggles detection
        - Person detection
        """)

    with col2:
        st.markdown("""
        ### 📊 Safety Analytics

        - Detection summaries
        - Potential missing-PPE alerts
        - Confidence analysis
        - Model inference monitoring
        """)

    st.divider()

    # Project status
    st.subheader("System Information")

    left, right = st.columns(2)

    with left:
        st.success("AI Model: Loaded and Ready")
        st.info("Detection Engine: YOLO11")

    with right:
        st.info("Interface: Streamlit")
        st.info("Processing: CPU-based inference")

    st.caption(
        "Note: Detection metrics represent this browser session only. "
        "They are not verified compliance statistics."
    )

# ---------------- PPE DETECTION ----------------

elif page == "PPE Detection":

    st.title("PPE Detection Centre")

    st.write("Upload an image to analyse PPE using the trained AI model.")

    uploaded_file = st.file_uploader(
        "Upload industrial image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width=500
        )

        if st.button("Start AI Detection"):

            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                delete=False
            ) as temp_file:

                image.save(temp_file.name)
                image_path = temp_file.name

            with st.spinner("Analysing image..."):

                start = time.perf_counter()

                results = model.predict(
                    source=image_path,
                    imgsz=416,
                    conf=0.25,
                    save=False
                )

                inference_time = (
                    time.perf_counter() - start
                ) * 1000

            result = results[0]

            detected_image = result.plot()[:, :, ::-1]

            st.divider()
            st.subheader("AI Detection Output")

            st.image(
                detected_image,
                width="stretch"
            )

            detections = []

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                detections.append({
                    "Object": class_name,
                    "Confidence": confidence
                })

            df = pd.DataFrame(detections)

            total = len(df)

            alerts = 0

            if total > 0:
                alerts = sum(
                    name.startswith("no_")
                    for name in df["Object"]
                )

            average = (
                df["Confidence"].mean() * 100
                if total > 0 else 0
            )

            # Save detection results into SQLite
            save_detection(
                image_name=uploaded_file.name,
                total_objects=total,
                potential_alerts=alerts,
                average_confidence=average,
                inference_time=inference_time
            )

       


            st.success("Detection record saved to SQLite database!")
           
            st.subheader("Detection Summary")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Objects", total)
            c2.metric("Potential Alerts", alerts)
            c3.metric("Avg. Confidence", f"{average:.1f}%")
            c4.metric("Inference Time", f"{inference_time:.1f} ms")

            if alerts > 0:
                st.warning(
                    f"{alerts} potential missing-PPE detections "
                    "require human review."
                )
            elif total > 0:
                st.success(
                    "No missing-PPE classes detected."
                )
            else:
                st.info("No objects detected.")

            if total > 0:

                display_df = df.copy()
                display_df["Confidence"] *= 100

                st.subheader("Detection Details")

                st.dataframe(
                    display_df,
                    width="stretch"
                )

                st.subheader("Confidence Analysis")

                st.bar_chart(
                    display_df.set_index("Object")["Confidence"]
                )

            st.session_state.history.append({
                "total": total,
                "alerts": alerts,
                "inference": inference_time,
                "average": average
            })

# ---------------- SAFETY ALERTS ----------------

elif page == "Safety Alerts":

    st.title("Safety Alert Centre")

    st.write(
        "Review potential missing-PPE detections from "
        "the current application session."
    )

    if st.session_state.history:

        total_alerts = sum(
            item["alerts"] for item in st.session_state.history
        )

        st.metric("Potential Alerts", total_alerts)

        if total_alerts > 0:
            st.warning(
                "Potential missing-PPE detections were recorded. "
                "Human verification is required."
            )
        else:
            st.success("No potential missing-PPE detections recorded.")

    else:
        st.info("No detection history available yet.")

# ---------------- PERFORMANCE ----------------

elif page == "Performance":

    st.title("Model Performance")
    st.write(
        "Performance analytics based on previously saved "
        "PPE detection records from the SQLite database."
    )

    # Retrieve saved records from SQLite
    performance = get_detection_history()

    if not performance.empty:

        # Calculate performance metrics
        total_images = len(performance)

        total_objects = performance["Total Objects"].sum()

        total_alerts = performance["Potential Alerts"].sum()

        avg_inference = performance["Inference Time (ms)"].mean()

        avg_confidence = performance[
            "Average Confidence (%)"
        ].mean()

        # KPI metrics
        st.subheader("Overall Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Images Analysed",
            total_images
        )

        c2.metric(
            "Total Objects Detected",
            int(total_objects)
        )

        c3.metric(
            "Potential Safety Alerts",
            int(total_alerts)
        )

        c4, c5 = st.columns(2)

        c4.metric(
            "Average Inference Time",
            f"{avg_inference:.2f} ms"
        )

        c5.metric(
            "Average Detection Confidence",
            f"{avg_confidence:.2f}%"
        )

        st.divider()

        # Inference time chart
        st.subheader("Inference Time History")

        inference_chart = performance[
            ["ID", "Inference Time (ms)"]
        ].set_index("ID")

        st.line_chart(inference_chart)

        # Detection objects chart
        st.subheader("Detected Objects History")

        objects_chart = performance[
            ["ID", "Total Objects"]
        ].set_index("ID")

        st.bar_chart(objects_chart)

        # Potential alerts chart
        st.subheader("Potential Safety Alerts History")

        alerts_chart = performance[
            ["ID", "Potential Alerts"]
        ].set_index("ID")

        st.bar_chart(alerts_chart)

        st.divider()

        # Complete database records
        st.subheader("Complete Performance Records")

        st.dataframe(
            performance,
            width="stretch",
            hide_index=True
        )

        st.success(
            "Performance analytics loaded successfully from SQLite."
        )

    else:

        st.info(
            "No performance records available yet. "
            "Upload an image and run PPE detection first."
        )

# ---------------- ABOUT ----------------

elif page == "About Project":

    st.title("About SafeVision AI")

    st.write(
        "SafeVision AI is a computer vision prototype "
        "for industrial PPE monitoring."
    )

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - YOLO11
    - OpenCV
    - Streamlit
    - Pandas
    """)

    st.subheader("Project Scope")

    st.write(
        "The prototype analyses uploaded images to detect "
        "PPE-related objects and potential missing equipment."
    )

    st.warning(
        "This is an experimental model. Its predictions are "
        "not confirmed safety violations and require human review."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "SafeVision AI | AI-powered Industrial Safety Prototype"
)
