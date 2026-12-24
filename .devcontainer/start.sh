#!/usr/bin/env bash
set -euo pipefail

# Start the main application in the background. Codespaces forwards port 8501
# and opens it in the browser according to devcontainer.json.
if ! pgrep -af "streamlit run app.py" >/dev/null 2>&1; then
  nohup python -m streamlit run app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true \
    > /tmp/bond-date-streamlit.log 2>&1 &
fi
