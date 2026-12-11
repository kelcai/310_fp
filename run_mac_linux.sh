#!/usr/bin/env bash
# Start the Wind Tunnel Virtual Lab on macOS / Linux: bash run_mac_linux.sh
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m streamlit run app.py
