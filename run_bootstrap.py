import os
import sys

# Ensure site-packages from the non-synced virtual environment are in path
venv_site = os.path.join(os.path.dirname(__file__), ".venv 2.nosync", "lib", "python3.14", "site-packages")
if venv_site not in sys.path:
    sys.path.insert(0, venv_site)

import streamlit.bootstrap
from streamlit import config as _config

# Set config options programmatically to force headless CLI mode
_config.set_option("server.headless", True)
_config.set_option("server.port", 8501)
_config.set_option("server.fileWatcherType", "none")
_config.set_option("browser.gatherUsageStats", False)

print("Starting Streamlit app programmatically via bootstrap.run...")
streamlit.bootstrap.run("app.py", "", [], {})
