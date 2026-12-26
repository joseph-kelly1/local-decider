#!/bin/bash
# ../deberta/borrow.sh "$PWD/bench.sh" <round:server slots:requests at once> ...
# Runs each round against a second, temporary Ollama, so the settings of the usual one stay as they are. It reads the same models
# and cannot change them.
cd "$(dirname "$0")"; IMAGE=$(docker inspect ollama --format '{{.Image}}'); MODELS=$(docker inspect ollama --format '{{range .Mounts}}{{if eq .Destination "/root/.ollama/models"}}{{.Source}}{{end}}{{end}}')
end(){ docker rm -f ollama-bench >/dev/null 2>&1; }; trap end EXIT; trap 'exit 1' INT TERM
for r in "$@"; do IFS=: read -r name slots at <<<"$r"; end
  docker run -d --name ollama-bench --gpus all -p 127.0.0.1:11500:11434 -v "$MODELS":/root/.ollama/models:ro -e OLLAMA_NOPRUNE=1 -e OLLAMA_NUM_PARALLEL="$slots" -e OLLAMA_MAX_LOADED_MODELS=1 "$IMAGE" >/dev/null || exit 1
  for _ in $(seq 60); do curl -sf 127.0.0.1:11500/api/version >/dev/null && break; sleep .5; done
  python3 bench.py http://127.0.0.1:11500 "$at" "$name" || echo "$name FAILED"
  docker logs ollama-bench 2>&1 | grep 'starting llama-server' | tail -1 | grep -o -- '-c [0-9]* -np [0-9]*'
  docker logs ollama-bench > "data/$name.server.log" 2>&1
done
