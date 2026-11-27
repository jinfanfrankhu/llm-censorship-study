#!/bin/sh
# Scaled knowledge-probe ladder (src/knowledge_probe.py). Sequential models,
# 2 workers (a game pilot may run alongside with 1 worker: <= 3 total).
# Each model checks the ledger guard ($62) before starting.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
W=${W:-2}
$PY -m src.knowledge_probe run --workers $W --budget 0.3 --probes recall censor \
    --models meta-llama/llama-3.2-3b-instruct || exit 1
$PY -m src.knowledge_probe run --workers $W --budget 0.3 --probes recall censor fp \
    --models meta-llama/llama-3.1-8b-instruct openai/gpt-4o-mini || exit 1
$PY -m src.knowledge_probe run --workers $W --budget 0.6 --probes recall censor group \
    --models openai/gpt-4.1-mini meta-llama/llama-3.3-70b-instruct || exit 1
$PY -m src.knowledge_probe run --workers $W --budget 1.5 --probes recall censor group \
    --models openai/gpt-4.1 || exit 1
echo "ALL PROBES DONE"
