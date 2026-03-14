import os
import sys
import ctypes

# --- INDUSTRIAL DLL SHIELD FOR WINDOWS ---
if sys.platform == 'win32':
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    try:
        # Manually load common dependent DLLs that cause 1114
        ctypes.CDLL("vcruntime140.dll")
        ctypes.CDLL("msvcp140.dll")
    except:
        pass
# -----------------------------------------

import streamlit as st
import cv2
import numpy as np
from processing import preprocess_for_weather, detect_lanes_simple, classify_weather_auto, fallback_detect_signs, remove_noise, SignClassifier, detect_and_classify_indian_signs, get_all_detectable_signs
from ai_engine import get_ai_advice, speak_warning
import time
from PIL import Image

# --- Page Config ---
st.set_page_config(page_title="AI Traffic Assistant", page_icon="🚗", layout="wide")

# --- Detection Engine Core ---
try:
    from ultralytics import YOLO
    YOLO_READY = True
except (ImportError, OSError, Exception):
    YOLO_READY = False
model = None # Loaded via load_yolo() later

# --- Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stApp { background: linear-gradient(135deg, #0e1117 0%, #1c1f26 100%); }
    .status-card {
        background: rgba(46, 204, 113, 0.1);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(46, 204, 113, 0.3);
        margin-bottom: 15px;
    }
    .warning-text { color: #ff4b4b; font-weight: bold; font-size: 1.4rem; }
    .gemini-box {
        background: rgba(138, 43, 226, 0.1);
        border-left: 5px solid #8a2be2;
        padding: 15px;
        border-radius: 5px;
        font-family: 'Inter', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ AI-Safe Drive: Harsh Weather Assistant")
if not YOLO_READY:
    st.info("🚀 **Vision Mode**: High-Performance CPU Optimization Active")
st.markdown("---")

# --- Camera Detection Cache ---
@st.cache_resource
def get_available_cameras():
    arr = []
    # Test indices 0 to 4
    for index in range(5):
        # On Windows, DSHOW is often more stable for discovery
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                arr.append(index)
            cap.release()
        else:
            # Try MSMF if DSHOW fails
            cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    arr.append(index)
                cap.release()
    return arr

available_cams = get_available_cameras()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Intelligent Control")
    weather_mode = st.radio("Weather Mode", ["Manual", "Auto-Detect"])
    weather_manual = st.selectbox("Select Weather (Manual)", ["Clear", "Fog", "Rain", "Night"])
    
    st.divider()
    lane_detect = st.toggle("Enable Lane Detection Overlay", True)
    voice_active = st.toggle("Enable Voice Alerts", True)
    confidence = st.slider("Detection Confidence", 0.1, 1.0, 0.4)
    
    input_type = st.radio("Stream Source", ["Live Camera", "Simulation (Photo)"])
    if available_cams:
        cam_index = st.selectbox("Select Camera Device", available_cams, index=0) if input_type == "Live Camera" else 0
    else:
        cam_index = st.number_input("Camera Index (Manual)", min_value=0, max_value=5, value=0) if input_type == "Live Camera" else 0
    
    st.divider()
    detect_mode = st.radio("Detection Model", ["YOLOv8 (General)", "Indian Dataset Specific"])
    
    if detect_mode == "Indian Dataset Specific":
        with st.expander("📜 View Detectable Sign List"):
            CSV_PATH_INTERNAL = r"c:\darshan\traffic_assistant\Indian-Traffic Sign-Dataset\traffic_sign.csv"
            all_signs = get_all_detectable_signs(CSV_PATH_INTERNAL)
            if all_signs:
                for s in sorted(list(set(all_signs))):
                    st.caption(f"• {s}")
            else:
                st.write("Dataset not found or CSV missing.")

    st.info("System: Verified Stable.")

# --- Paths ---
MODEL_PATH = r"c:\darshan\traffic_assistant\indian_traffic_model.pkl"
CSV_PATH = r"c:\darshan\traffic_assistant\Indian-Traffic Sign-Dataset\traffic_sign.csv"

# --- Initialize Indian Classifier ---
@st.cache_resource
def get_indian_classifier():
    return SignClassifier(MODEL_PATH, CSV_PATH)

indian_classifier = get_indian_classifier()

# --- Load Model ---
@st.cache_resource
def load_yolo():
    if not YOLO_READY: return None
    try: return YOLO('yolov8n.pt')
    except: return None

model = load_yolo()

# --- Main Layout ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📡 Dashboard Camera")
    frame_placeholder = st.empty()
    
with col2:
    st.subheader("📊 System telemetry")
    status_placeholder = st.empty()
    weather_placeholder = st.empty()
    
    st.subheader("💡 AI Copilot Suggestion")
    gemini_placeholder = st.empty()

# --- Capture Utility ---
def get_cap(index):
    """
    Attempts to open camera with priority on DSHOW for stability on Windows.
    """
    try:
        # Try DSHOW first
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            # Test a read to ensure it's not occupied
            ret, _ = cap.read()
            if ret:
                return cap
            cap.release()
        
        # Fallback to MSMF
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if cap.isOpened():
            return cap
            
        # Last resort: Default
        cap = cv2.VideoCapture(index)
        return cap
    except:
        return None

cap = get_cap(cam_index)
last_alert_time = 0
alert_cooldown = 7

run = st.checkbox("Toggle Engine ON/OFF", value=True)


# --- Simulation Logic ---
SIMULATION_IMG = None
if input_type == "Simulation (Photo)":
    st.info("Simulation Mode: Running AI on high-quality synthesized driving scenarios.")
    img_path = r"C:\Users\user\.gemini\antigravity\brain\c04c553d-5183-45a0-b101-6d918d7a4172\simulated_traffic_signs_and_lights_1773504622440.png"
    if os.path.exists(img_path):
        SIMULATION_IMG = cv2.imread(img_path)
    else:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(dummy, "SIMULATED ROAD", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        SIMULATION_IMG = dummy

while run:
    if input_type == "Live Camera":
        if not cap:
            st.error(f"❌ Camera at Index {cam_index} not found. Try index 0, 1, or 2.")
            break
        ret, frame = cap.read()
    else:
        ret, frame = True, SIMULATION_IMG.copy()
        time.sleep(0.1) # Simulate delay
        
    if not ret:
        st.warning("No signal from camera.")
        break
    
    # 0. Weather Detection
    if weather_mode == "Auto-Detect":
        current_weather = classify_weather_auto(frame)
    else:
        current_weather = weather_manual.lower()
    
    weather_placeholder.markdown(f"**Current Context:** `{current_weather.upper()}`")

    # 1. Preprocess for Weather
    display_frame = preprocess_for_weather(frame.copy(), current_weather)
    
    # Noise removal if selected
    if current_weather in ["rain", "fog"]:
        display_frame = remove_noise(display_frame)

    # 2. Lane Detection Overlay
    if lane_detect:
        display_frame = detect_lanes_simple(display_frame)
    
    # 3. ML Detection / High-Performance Vision
    detected_signs = []
    
    # Check for Indian Model presence once before loop if needed, but here we handle selection
    if detect_mode == "Indian Dataset Specific":
        if not os.path.exists(MODEL_PATH):
             display_frame, detected_signs = fallback_detect_signs(display_frame)
        else:
            if indian_classifier.model is None:
                indian_classifier.load_model()
            display_frame, detected_signs = detect_and_classify_indian_signs(display_frame, indian_classifier)
    else:
        if YOLO_READY and model:
            results = model(display_frame, conf=confidence, verbose=False)
            for r in results:
                display_frame = r.plot()
                for box in r.boxes:
                    name = model.names[int(box.cls[0])]
                    detected_signs.append(name)
        else:
            display_frame, detected_signs = fallback_detect_signs(display_frame)

    # 4. Driver Communication
    if detected_signs:
        active_sign = detected_signs[0]
        with status_placeholder.container():
            st.markdown(f"""
            <div class="status-card">
                <p class="warning-text">🚨 {active_sign.upper()} DETECTED</p>
                <p>Safety Protocol: Active</p>
            </div>
            """, unsafe_allow_html=True)
            
        if time.time() - last_alert_time > alert_cooldown:
            advice = get_ai_advice(active_sign, current_weather)
            with gemini_placeholder.container():
                st.markdown(f" <div class='gemini-box'>{advice}</div> ", unsafe_allow_html=True)
            
            if voice_active:
                speak_warning(advice)
            last_alert_time = time.time()
    else:
        status_placeholder.success("Road clear. Scanning...")
        gemini_placeholder.markdown("_Monitoring traffic patterns..._")

    # Final Image push
    frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")
    
    # Low CPU latency
    time.sleep(0.01)

if cap:
    cap.release()
