import subprocess
import sys
import time

print("Starting Streamlit server on http://localhost:8501 ...")
proc = subprocess.Popen([
    sys.executable, "-m", "streamlit", "run", "app.py",
    "--server.port", "8501",
    "--server.address", "0.0.0.0",
    "--server.headless", "true"
])
print(f"Streamlit server started with PID {proc.pid}")
try:
    proc.wait()
except KeyboardInterrupt:
    proc.terminate()
