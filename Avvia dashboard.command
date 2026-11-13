#!/bin/bash
# Doppio clic per avviare la dashboard (macOS).
cd "$(dirname "$0")" || exit 1

if [ ! -d ".venv" ]; then
    echo "Primo avvio: creo l'ambiente e installo le librerie (1-2 minuti)..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
else
    source .venv/bin/activate
fi

echo "Avvio della dashboard. Per chiuderla: Ctrl + C in questa finestra."
streamlit run app.py
