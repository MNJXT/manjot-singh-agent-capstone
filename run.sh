#!/usr/bin/env bash
# One command: pull the model, install deps, seed the DB, sync prompts, launch the demo.
#   ./run.sh          -> web UI on http://127.0.0.1:7860
#   ./run.sh --eval   -> run the Langfuse Dataset evaluation instead
# Needs: Ollama running (OLLAMA_BASE_URL), uv (for uvx + the SQLite MCP server), Python 3.10+.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f .env ]; then cp .env.example .env; echo "Created .env from .env.example (add Langfuse keys for tracing)."; fi
set -a; . ./.env; set +a
OLLAMA_BIN="${OLLAMA_BIN:-ollama}"

echo "[1/5] Pulling ${OLLAMA_MODEL} via ${OLLAMA_BASE_URL}"
OLLAMA_HOST="${OLLAMA_BASE_URL}" "${OLLAMA_BIN}" pull "${OLLAMA_MODEL}"

echo "[2/5] Installing Python dependencies into .venv"
[ -x .venv/bin/python ] || uv venv --python 3.12 -q .venv
uv pip install --python .venv/bin/python -q -r requirements.txt

echo "[3/5] Seeding data/orders.db"
.venv/bin/python -m src.agent.seed_db

echo "[4/5] Syncing prompt versions to Langfuse Prompt Management"
.venv/bin/python -m src.prompts --sync

if [ "${1:-}" = "--eval" ]; then
  echo "[5/5] Running the evaluation"
  exec .venv/bin/python eval/run_eval.py
fi
echo "[5/5] Launching the demo UI on http://127.0.0.1:7860"
exec .venv/bin/python src/app.py
