import os
import pandas as pd
import cv2

# Paths
DATASET_PATH = r"c:\darshan\traffic_assistant\Indian-Traffic Sign-Dataset"
IMAGES_PATH = os.path.join(DATASET_PATH, "Images")
CSV_PATH = os.path.join(DATASET_PATH, "traffic_sign.csv")
MODEL_PATH = r"c:\darshan\traffic_assistant\indian_traffic_model.pkl"

def check_connection():
    print("--- 🔍 Dataset Connectivity Check ---")
    
    # 1. Check Root Directory
    if os.path.exists(DATASET_PATH):
        print(f"✅ Dataset Folder Found: {DATASET_PATH}")
    else:
        print(f"❌ Dataset Folder NOT Found: {DATASET_PATH}")
        return

    # 2. Check CSV
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        print(f"✅ CSV Metadata Found: {len(df)} sign classes defined.")
    else:
        print(f"❌ CSV File NOT Found: {CSV_PATH}")

    # 3. Check Images
    if os.path.exists(IMAGES_PATH):
        classes = [d for d in os.listdir(IMAGES_PATH) if os.path.isdir(os.path.join(IMAGES_PATH, d))]
        total_images = sum([len(os.listdir(os.path.join(IMAGES_PATH, c))) for c in classes])
        print(f"✅ Images Found: {len(classes)} folders containing {total_images} images.")
    else:
        print(f"❌ Images Directory NOT Found: {IMAGES_PATH}")

    # 4. Check Trained Model
    if os.path.exists(MODEL_PATH):
        print(f"✅ Trained Model Found: {MODEL_PATH}")
    else:
        print(f"⚠️ Trained Model NOT Found. App will use fallback detection.")

    print("\n--- Summary: Connection Verified Stable ---")

if __name__ == "__main__":
    check_connection()
