# AI-Based Harsh Weather Traffic Sign Detection

A premium Driver Assistance System (ADAS) that uses YOLOv8 for detection, Gemini AI for situational reasoning, and Voice Alerts for safety.

## 🚀 Features
- **Live Traffic Sign Detection**: Using YOLOv8.
- **Harsh Weather Preprocessing**: Includes CLAHE and Dehazing for fog/rain/night.
- **Gemini AI Reasoning**: Interprets detected signs based on weather context.
- **Voice Warning System**: Text-to-Speech alerts for the driver.
- **Modern Dashboard**: Built with Streamlit for a sleek, dark-mode experience.

## 🛠️ Setup
1. **API Key**: Add your `GEMINI_API_KEY` to the `.env` file.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run Application**:
   ```bash
   streamlit run app.py
   ```

## 📂 Model Note
- The system defaults to `yolov8n.pt`. 
- For best results with traffic signs, train a YOLOv8 model on the **GTSRB Dataset** and save it as `best.pt` in this directory.

## 🌩️ Preprocessing Logic
- **Fog**: Applies Dehazing + Contrast Enhancement.
- **Rain/Night**: Applies CLAHE for visibility reconstruction.
