#!/bin/bash
# server.sh <slots> <command ...> : a temporary second Ollama at 127.0.0.1:11500 that takes this many requests at once. Needs free graphics cards.
# EACH=1: one on every card, at 11500 and 11502. FAST=1: llama-server picks tokens on the card and doesn't keep old prompts.
exec 9>/tmp/ollama-bench.lock; flock 9        # one at a time
SLOTS=$1; shift; IMAGE=$(docker inspect ollama --format '{{.Image}}'); MODELS=$(docker inspect ollama --format '{{range .Mounts}}{{if eq .Destination "/root/.ollama/models"}}{{.Source}}{{end}}{{end}}')
end(){ docker rm -f ollama-bench ollama-bench2 >/dev/null 2>&1; }; trap end EXIT; trap 'exit 1' INT TERM; end
up(){ docker run -d --name $1 --gpus $2 -p 127.0.0.1:$3:11434 -v "$MODELS":/root/.ollama/models:ro -e OLLAMA_NOPRUNE=1 -e OLLAMA_NUM_PARALLEL="$SLOTS" -e OLLAMA_MAX_LOADED_MODELS=1 ${FAST:+-e LLAMA_ARG_CACHE_RAM=0 -e LLAMA_ARG_CTX_CHECKPOINTS=0 -e LLAMA_ARG_BACKEND_SAMPLING=1} "$IMAGE" >/dev/null || exit 1; for _ in $(seq 60); do curl -sf 127.0.0.1:$3/api/version >/dev/null && break; sleep .5; done; }
if [ -n "$EACH" ]; then up ollama-bench device=0 11500; up ollama-bench2 device=1 11502; else up ollama-bench all 11500; fi
"$@" 9>&-
