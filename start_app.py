import subprocess
import os
import sys

print("Launching Streamlit server on 8501...")
sys.stdout.flush()

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

with open("app.log", "w", buffering=1) as f:
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "127.0.0.1", "--server.headless", "true"],
        stdout=f,
        stderr=f,
        env=env
    )
    print(f"Streamlit running with PID {proc.pid}")
    sys.stdout.flush()
    proc.wait()
