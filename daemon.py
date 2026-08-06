"""
daemon.py — Persistent Streamlit launcher.

Starts the Streamlit server in a fully detached session. Output is written
to streamlit.log in the project directory so startup errors are always visible.
"""
import os
import socket
import subprocess
import sys
import time

LOG_FILE = os.path.join(os.path.dirname(__file__), "streamlit.log")
PORT = 8501
TIMEOUT = 120  # seconds to wait for port to open


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def main() -> None:
    print(f"Launching Streamlit daemon (log → {LOG_FILE}) …")

    # Clean port first to avoid any conflicts
    try:
        pids = subprocess.check_output(["lsof", "-t", "-i", f"tcp:{PORT}"]).decode().strip().split()
        for pid in pids:
            if pid:
                print(f"Cleaning port {PORT} by killing lingering PID {pid}...")
                os.kill(int(pid), 9)
        time.sleep(1)
    except Exception:
        pass

    # Use the explicit virtual environment python executable to ensure virtual env site-packages are loaded
    venv_dir = os.path.dirname(__file__)
    python_exe = os.path.join(venv_dir, ".venv", "bin", "python")
    if not os.path.exists(python_exe):
        python_exe = os.path.join(venv_dir, ".venv 2", "bin", "python")
    if not os.path.exists(python_exe):
        python_exe = sys.executable

    cmd = [
        python_exe, "-m", "streamlit", "run", "app.py",
        "--server.port", str(PORT),
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
        "--browser.gatherUsageStats", "false"
    ]

    # Open the log file BEFORE forking; we explicitly close our copy after
    # fork so the child holds the only reference (preventing SIGHUP on exit).
    log_fh = open(LOG_FILE, "w")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=log_fh,
        start_new_session=True,   # detach from this process group
        close_fds=True,           # close all other file descriptors in child
        env=env,
    )

    # Close the parent's copy so the child is the sole owner.
    # This prevents the child from dying when daemon.py exits.
    log_fh.close()

    print(f"Streamlit daemon PID: {proc.pid}")
    print(f"Waiting up to {TIMEOUT}s for port {PORT} to open …")

    deadline = time.time() + TIMEOUT
    while time.time() < deadline:
        # Check twice to make sure it is not a transient socket state
        if _port_open(PORT):
            time.sleep(1)
            if _port_open(PORT):
                elapsed = int(TIMEOUT - (deadline - time.time()))
                print(f"✅  Streamlit is ready at http://localhost:{PORT} (started in ~{elapsed}s)")
                return
        # Check if the process died early
        if proc.poll() is not None:
            print(f"❌  Streamlit process exited with code {proc.returncode}")
            print(f"--- {LOG_FILE} ---")
            try:
                with open(LOG_FILE) as f:
                    print(f.read())
            except FileNotFoundError:
                print("(log file not found)")
            sys.exit(1)
        time.sleep(1)

    print(f"⚠️  Timed out after {TIMEOUT}s — check streamlit.log for details")
    try:
        with open(LOG_FILE) as f:
            content = f.read()
            if content:
                print(f"--- {LOG_FILE} ---")
                print(content[:2000])
    except FileNotFoundError:
        pass
    sys.exit(2)


if __name__ == "__main__":
    main()
