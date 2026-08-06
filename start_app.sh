#!/bin/zsh
# ─────────────────────────────────────────────────────────
# start_app.sh — Launch ResearchMind Streamlit App
# Double-click this file in Finder, or run:  ./start_app.sh
# ─────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║     ResearchMind — Starting Streamlit App    ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Kill any existing Streamlit on 8501
lsof -ti:8501 | xargs kill -9 2>/dev/null
sleep 1

# Select the working Python environment
PYTHON_EXE="$SCRIPT_DIR/.venv/bin/python"
if [ ! -f "$PYTHON_EXE" ] && [ -d "$SCRIPT_DIR/.venv 2" ]; then
    PYTHON_EXE="$SCRIPT_DIR/.venv 2/bin/python"
fi

# Pre-warm the Python module cache in background
"$PYTHON_EXE" -c "import streamlit" &>/dev/null &

# Start Streamlit (stays in foreground — Terminal window keeps it alive)
echo "Starting Streamlit... (takes ~5-10s on warm cache)"
echo "Once started, open:  http://localhost:8501"
echo ""
exec "$PYTHON_EXE" -m streamlit run "$SCRIPT_DIR/app.py" \
    --server.port 8501 \
    --server.headless true \
    --server.fileWatcherType none \
    --browser.gatherUsageStats false
