import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GEMINI_API_KEY")

print(f"--- API Key Test ---")
print(f"Key Found: {'Yes (Length: ' + str(len(key)) + ')' if key else 'No'}")

if key and key != "your_key_here":
    try:
        genai.configure(api_key=key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content("Hello, this is a connection test. Reply with 'OK'.")
        print(f"Connection Successful! Response: {response.text.strip()}")
    except Exception as e:
        print(f"Connection Failed: {e}")
else:
    print("⚠️ API Key is still the placeholder or missing.")
