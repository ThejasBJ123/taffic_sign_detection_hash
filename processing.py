import cv2
import numpy as np
import os
from PIL import Image

def apply_clahe(image):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve visibility
    in low light or foggy conditions.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def remove_noise(image):
    """
    Applies Median blur to remove rain/snow streaks or sensor noise.
    """
    return cv2.medianBlur(image, 5)

def dehaze_simple(image):
    """
    A simplified dehazing approximation using dark channel prior logic (basic version).
    """
    # Simple contrast boost as a proxy for dehazing if complex libs aren't available
    img_float = image.astype(np.float32) / 255.0
    # Increase saturation and contrast
    img_float = cv2.pow(img_float, 0.8) 
    return (img_float * 255).astype(np.uint8)

def preprocess_for_weather(image, weather_type="clear"):
    """
    Routes the image through different filters based on detected weather.
    """
    if weather_type == "fog":
        image = dehaze_simple(image)
        image = apply_clahe(image)
    elif weather_type in ["rain", "night"]:
        image = apply_clahe(image)
    
    return image

def detect_lanes_simple(image):
    """
    A very basic Canny-edge based lane detection overlay.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # Define ROI (lower half)
    height, width = edges.shape
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width, height),
        (width, int(height * 0.6)),
        (0, int(height * 0.6))
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    # Hough Lines - Increased threshold and minLineLength to reduce noise
    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 80, minLineLength=120, maxLineGap=150)
    
    lane_overlay = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Filter for diagonal lines (likely lanes) vs horizontal lines (furniture/noise)
            if abs(y1 - y2) > 20: 
                cv2.line(lane_overlay, (x1, y1), (x2, y2), (0, 255, 0), 4)
            
    return cv2.addWeighted(image, 0.8, lane_overlay, 1, 0)

def classify_weather_auto(image):
    """
    Heuristic-based weather estimation.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    std = np.std(gray)
    
    if brightness < 50:
        return "night"
    if std < 30: # Low contrast usually means fog
        return "fog"
    return "clear"

def detect_traffic_signals_logic(image, hsv, found_list):
    """
    Improved logic for detecting Red, Yellow, and Green traffic light signals.
    Wider ranges and smaller area thresholds for distant signals.
    """
    # Red Signal (Double range for pure red and magenta-ish red)
    lower_red1, upper_red1 = np.array([0, 50, 70]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([160, 50, 70]), np.array([179, 255, 255])
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), cv2.inRange(hsv, lower_red2, upper_red2))
    
    # Yellow Signal (Broader range for orange-yellow LEDs)
    lower_yellow, upper_yellow = np.array([15, 50, 70]), np.array([38, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Green Signal (Enhanced for cool-white/bluish-green LEDs)
    lower_green, upper_green = np.array([35, 40, 70]), np.array([100, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    def process_mask(mask, color_name, draw_color):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            # Reduced min area from 150 to 50 for distant detection
            if 50 < area < 12000:
                x, y, w, h = cv2.boundingRect(c)
                aspect_ratio = float(w)/h
                # More tolerant aspect ratio for slanted views
                if 0.5 < aspect_ratio < 1.6:
                    # Double check brightness (Value) in the center of the contour
                    roi_gray = mask[y:y+h, x:x+w]
                    # Ensure it's mostly full (blooming circle)
                    if cv2.countNonZero(roi_gray) > (area * 0.5):
                        found_list.append(f"{color_name} Signal")
                        cv2.rectangle(image, (x, y), (x+w, y+h), draw_color, 3)
                        cv2.putText(image, f"{color_name} SIGNAL", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)

    process_mask(mask_red, "RED", (0, 0, 255))
    process_mask(mask_yellow, "YELLOW", (0, 255, 255))
    process_mask(mask_green, "GREEN", (0, 255, 0))

def fallback_detect_signs(image):
    """
    High-Performance Geometry & Color Detection (Legacy Fallback).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    found = []
    
    # Detect Traffic Lights first
    detect_traffic_signals_logic(image, hsv, found)

    # Detect Signs (Red contours - tighter ranges for signs)
    l_r1, u_r1 = np.array([0, 120, 100]), np.array([10, 255, 255])
    l_r2, u_r2 = np.array([165, 120, 100]), np.array([179, 255, 255])
    mask_red_signs = cv2.bitwise_or(cv2.inRange(hsv, l_r1, u_r1), cv2.inRange(hsv, l_r2, u_r2))
    
    contours, _ = cv2.findContours(mask_red_signs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 800: continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        vertices = len(approx)
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Geometry-based fallback logic
        label = "Traffic Sign"
        if vertices == 8: label = "STOP"
        elif vertices == 3: label = "Warning"
        elif vertices > 8: label = "Regulatory"
            
        found.append(label)
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 3)
        cv2.putText(image, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
    return image, list(set(found))


class SignClassifier:
    def __init__(self, model_path, csv_path):
        self.model_path = model_path
        self.csv_path = csv_path
        self.class_names = {}
        self.model = None
        
        # Initialize HOG
        self.winSize = (32, 32)
        self.blockSize = (16, 16)
        self.blockStride = (8, 8)
        self.cellSize = (8, 8)
        self.nbins = 9
        self.hog = cv2.HOGDescriptor(self.winSize, self.blockSize, self.blockStride, self.cellSize, self.nbins)
        
        self.load_class_names()
        self.load_model()

    def load_class_names(self):
        try:
            import pandas as pd
            df = pd.read_csv(self.csv_path)
            self.class_names = {str(row['ClassId']): row['Name'] for _, row in df.iterrows()}
        except Exception as e:
            print(f"Error loading CSV: {e}")

    def load_model(self):
        if not os.path.exists(self.model_path):
            return
        
        try:
            import pickle
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print("Indian Traffic Sign Model (RF) Loaded Successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")

    def predict(self, frame, bbox):
        """
        Predicts class and returns (label, confidence).
        """
        if self.model is None:
            return None, 0.0
        
        try:
            x, y, w, h = bbox
            crop = frame[y:y+h, x:x+w]
            if crop.size == 0: return None, 0.0
            
            # HOG Based prediction
            img = cv2.resize(crop, (32, 32))
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            features = self.hog.compute(img_gray).flatten().reshape(1, -1)
            
            # Using predict_proba for confidence filtering
            probs = self.model.predict_proba(features)[0]
            class_idx = np.argmax(probs)
            confidence = probs[class_idx]
            class_id = self.model.classes_[class_idx]
            
            label = self.class_names.get(str(class_id), f"Sign-{class_id}")
            return label, confidence
        except Exception as e:
            return None, 0.0

def detect_and_classify_indian_signs(image, classifier):
    """
    State-of-the-art Hybrid detection for Indian Traffic Signs.
    Wider aspect ratios for all shapes (Triangle/Circle/Rectangle).
    Confidence filtering to avoid 'wrong' detections.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    found = []
    
    # 1. Detect Traffic Light Signals (Red/Yellow/Green)
    # These are handled separately to avoid confusion with signs.
    detect_traffic_signals_logic(image, hsv, found)

    # 2. Detect Traffic Signs from Dataset
    # Tighter masks for signs to avoid noise
    # Red (Give Way, No Entry, Speed limits)
    lr1, ur1 = np.array([0, 100, 70]), np.array([10, 255, 255])
    lr2, ur2 = np.array([160, 100, 70]), np.array([179, 255, 255])
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lr1, ur1), cv2.inRange(hsv, lr2, ur2))
    
    # Blue (Information/Parking)
    mask_blue = cv2.inRange(hsv, np.array([100, 100, 70]), np.array([130, 255, 255]))
    
    # Yellow (Cautionary signs)
    mask_yellow = cv2.inRange(hsv, np.array([15, 100, 70]), np.array([35, 255, 255]))
    
    sign_mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_blue, mask_yellow))
    contours, _ = cv2.findContours(sign_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 350 < area < 25000:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w)/h
            # Coverage for all shapes: Triangles (1.1), Circles (1.0), Rectangles (0.4-2.5)
            if 0.4 < aspect_ratio < 2.5:
                label, confidence = classifier.predict(image, (x, y, w, h))
                # Only show if confidence is reasonably high (threshold: 0.45)
                if label and confidence > 0.45:
                    found.append(label)
                    color = (0, 255, 0)
                    cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
                    # Display Label + Confidence %
                    conf_text = f"{label} ({int(confidence*100)}%)"
                    cv2.putText(image, conf_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
    return image, list(set(found))

def get_all_detectable_signs(csv_path):
    """
    Returns a list of all sign names the code can currently detect.
    """
    try:
        import pandas as pd
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            return df['Name'].tolist()
        return []
    except:
        return []
