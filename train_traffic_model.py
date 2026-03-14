import os
import cv2
import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Path to dataset
DATASET_PATH = r"c:\darshan\traffic_assistant\Indian-Traffic Sign-Dataset\Images"
MODEL_SAVE_PATH = r"c:\darshan\traffic_assistant\indian_traffic_model.pkl"

def get_hog():
    winSize = (32, 32)
    blockSize = (16, 16)
    blockStride = (8, 8)
    cellSize = (8, 8)
    nbins = 9
    return cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

def train_model():
    print("Preparing data (using HOG Features for rotation/shift stability)...")
    data = []
    labels = []
    
    hog = get_hog()
    classes = os.listdir(DATASET_PATH)
    
    for cls in classes:
        cls_path = os.path.join(DATASET_PATH, cls)
        if not os.path.isdir(cls_path): continue
        
        images = os.listdir(cls_path)[:150] # Increase sample size per class
        for img_name in images:
            img_path = os.path.join(cls_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            # Preprocess
            img = cv2.resize(img, (32, 32))
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Extract HOG features
            hist = hog.compute(img_gray)
            data.append(hist.flatten())
            labels.append(cls)

    print(f"Loaded {len(data)} images with HOG features.")
    X = np.array(data)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    print("Training Intelligent Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=150, max_depth=25, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(f"Test Accuracy (HOG): {accuracy_score(y_test, y_pred):.2f}")

    print("Saving model...")
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
