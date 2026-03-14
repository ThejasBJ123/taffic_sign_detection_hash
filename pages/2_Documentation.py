import streamlit as st

st.set_page_config(page_title="Project Documentation", page_icon="📄")

st.title("📄 System Architecture & Documentation")

st.write("""
### 1. Overview
This system is an AI-powered Driving Assistant designed for harsh weather conditions. It integrates deep learning (YOLOv8), generative AI (Gemini), and advanced image processing.

### 2. Technical Workflow
1. **Video Capture**: OpenCV streams live feed from a dashboard camera.
2. **Auto-Weather Detection**: The system analyzes histogram variance and brightness to classify weather (Clear, Fog, Night).
3. **Preprocessing Pipeline**: 
    - **CLAHE**: Corrects uneven lighting and boosts contrast.
    - **Dehazing**: Removes particle occlusion in foggy scenarios.
4. **Sign Detection**: YOLOv8 (You Only Look Once) detects 43+ types of traffic signs.
5. **AI Reasoning**: Gemini 1.5 Flash provides situational advice based on the sign + weather context.
6. **Voice Synthesis**: gTTS converts Gemini's advice into a voice warning played via the car's speakers.

### 3. Key Technologies
- **Computer Vision**: OpenCV, Ultralytics YOLOv8.
- **Large Language Model**: Google Gemini API.
- **Frontend**: Streamlit (Reactive Framework).
- **Audio Output**: gTTS & PyGame.

### 4. Implementation Logic
- **Lane Detection**: Canny Edge detection + Region of Interest (ROI) + Hough Transform.
- **Harsh Weather**: Noise reduction using Gaussian blurs and contrast stretching.
""")

st.success("Project version 1.0.0 | Developer: Darshan AI Assistant")
