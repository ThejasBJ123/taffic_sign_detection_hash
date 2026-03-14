import os
import ctypes
import sys

if sys.platform == 'win32':
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    try:
        ctypes.CDLL("vcruntime140.dll")
        ctypes.CDLL("msvcp140.dll")
    except:
        pass

try:
    print("--- 🔍 AI Assistant Diagnostics ---")
    import cv2
    print(f"✅ OpenCV version: {cv2.__version__}")
    from google import genai
    print("✅ Google GenAI Connected!")
    
    MODEL_PATH = r"c:\darshan\traffic_assistant\indian_traffic_model.pkl"
    if os.path.exists(MODEL_PATH):
        print(f"✅ Indian Traffic Model Found: {MODEL_PATH}")
    else:
        print("⚠️ Indian Traffic Model (.pkl) missing. Run training script.")
        
except Exception as e:
    print(f"❌ Diagnostic Error: {e}")
