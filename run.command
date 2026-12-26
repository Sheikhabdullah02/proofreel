#!/bin/bash
# Double-click (macOS) or run ./run.command to start Video Summariser. Installs first if needed.
cd "$(dirname "$0")" || exit 1

if ! .venv/bin/python -c "import streamlit, youtube_transcript_api" >/dev/null 2>&1; then
  echo "First run: installing. This can take a few minutes..."
  bash "./install.command" --quiet || { read -r -p "Press Return to close..." _; exit 1; }
fi

echo
echo "  Starting Video Summariser at http://localhost:8501"
echo "  Your browser opens automatically. Close this window (or press Ctrl+C) to stop the app."
echo
.venv/bin/python -m streamlit run app.py
