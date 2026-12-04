#!/usr/bin/env bash
# One-shot setup for a rented Linux GPU box (e.g. RunPod RTX 4090), run from the repo root:
#   bash tools/cloud_setup.sh          # install Ollama, start it with an 8k context, pull models, install the package,
#                                      # record the setup, run the 3-day smoke test
# Then start the real run inside tmux so it survives closing the browser:
#   tmux new -s tsb
#   python -m tradingsimbench run configs/local_5day.json --models configs/models_local_small.json
#   (detach with Ctrl-b then d; reattach later with: tmux attach -t tsb)
set -euo pipefail

if ! command -v ollama >/dev/null; then
  apt-get update -qq && apt-get install -y -qq zstd >/dev/null 2>&1 || true   # needed by the Ollama installer
  curl -fsSL https://ollama.com/install.sh | sh
fi
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)

if ! curl -s localhost:11434/api/version >/dev/null; then
  OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > ollama.log 2>&1 &
  for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 1; done
fi
curl -s localhost:11434/api/version; echo

ollama pull gemma4:e4b
ollama pull qwen3.5:4b

python3 -m pip install -q -e ".[dev]"
python3 -m tradingsimbench ping gemma4 --models configs/models_local_small.json --reasoning
python3 -m tradingsimbench env-info --out results/local/env_info.json
python3 -m tradingsimbench run configs/smoke_local_small.json --models configs/models_local_small.json
echo
echo "Setup done. Check ollama.log shows the GPU (look for 'CUDA'), then start the real run in tmux (see the top of this file)."
