import streamlit as st
import cv2
import numpy as np
from processing import preprocess_for_weather, dehaze_simple, apply_clahe

st.set_page_config(page_title="Weather Labs", page_icon="🧪")

st.title("🧪 Harsh Weather Laboratory")
st.write("Understand how our AI enhances visibility in extreme conditions.")

uploaded_file = st.file_uploader("Upload a foggy or dark road image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Original")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
    with col2:
        st.subheader("Dehazed")
        dehazed = dehaze_simple(image)
        st.image(cv2.cvtColor(dehazed, cv2.COLOR_BGR2RGB))
        
    with col3:
        st.subheader("Final Enhanced")
        enhanced = apply_clahe(dehazed)
        st.image(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
        
    st.info("The enhancement pipeline uses CLAHE (Contrast Limited Adaptive Histogram Equalization) and dark-channel prior approximations to reconstruct visibility.")
