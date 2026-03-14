from google import genai
import os
from gtts import gTTS
import pygame
from dotenv import load_dotenv
import time

load_dotenv()

# Configure Gemini using new google-genai Client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_ai_advice(sign_text, weather="foggy"):
    """
    Uses Gemini to generate a contextual driver warning.
    """
    prompt = f"""
    You are an AI Driver Assistant.
    The camera detected a traffic sign: '{sign_text}'.
    The current weather condition is: '{weather}'.
    
    Provide a very concise warning (max 15 words) that a car's voice system would say to a driver.
    """
    try:
        response = client.models.generate_content(
            model='gemini-1.5-flash',
            contents=prompt
        )
        return response.text.strip().replace('"', '')
    except Exception as e:
        return f"Caution: {sign_text} detected. Proceed with care."

def speak_warning(text):
    """
    Converts text to speech and plays it.
    """
    try:
        tts = gTTS(text=text, lang='en')
        filename = "warning.mp3"
        tts.save(filename)
        
        pygame.mixer.init()
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        
        # Non-blocking wait if needed, but for simplicity:
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        pygame.mixer.quit()
        os.remove(filename)
    except Exception as e:
        print(f"TTS Error: {e}")
