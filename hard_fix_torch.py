import os
import subprocess
import sys

def run_command(command):
    print(f"Executing: {command}")
    subprocess.check_call([sys.executable, "-m", "pip"] + command.split())

try:
    print("--- 🛠️ AI Assistant: Deep Torch Fix ---")
    
    # 1. Uninstall broken torch
    print("Cleaning up old installations...")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio", "ultralytics"])
    
    # 2. Install OpenMP for Windows (Common fix for c10.dll/WinError 1114)
    print("Installing Intel OpenMP handlers...")
    run_command("install intel-openmp")
    
    # 3. Install CPU-only torch (Lighter and more stable on Windows)
    print("Installing CPU-optimized Torch ecosystem...")
    run_command("install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
    
    # 4. Re-install Ultralytics
    print("Finalizing YOLO engine...")
    run_command("install ultralytics")
    
    print("\n✅ Setup complete. Try running diagnostics.py now.")
except Exception as e:
    print(f"\n❌ Failed to fix: {e}")
