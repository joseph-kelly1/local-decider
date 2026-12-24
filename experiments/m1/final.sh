#!/bin/bash
# final.sh <pinned Ollama model> <its context size> : the results in the README, then one run the way a user would do it,
# with a model pinned in Ollama that must be back afterwards.
cd "$(dirname "$0")"; . ./env.sh; URL=$(python3 -c 'from local_decider.teacher import find_ollama; print(find_ollama())')
pin(){ curl -s -o /dev/null -m 1800 "$URL/api/generate" -d "{\"model\":\"$1\",\"keep_alive\":-1,\"options\":{\"num_ctx\":$2}}"; }
loaded(){ curl -s "$URL/api/ps" | python3 -c 'import sys,json; print([(m["name"],m.get("context_length"),m["expires_at"][:4]) for m in json.load(sys.stdin)["models"]])'; }
trap 'loaded | grep -q "$1" || pin "$1" "$2"; echo "$(date +%T) loaded in Ollama: $(loaded)"' EXIT
C="Sort voice assistant commands into alarms, calendar, email, lists, music, news, smart home, takeaway, transport and weather."
S="Tell me if a text message is spam."
B="Sort messages from bank customers by what they want help with: $(python3 -c "import json;print(', '.join(json.load(open('../m0/data/plan.json'))))")."
./queue.sh 1 "final-commands|quick|commands|1|$C" "final-spam|quick|spam|1|$S" "final-bank|quick|bank|1|$B" "final-formality|quick|formality|1|Rate how formal a piece of writing is." \
  "final-commands-2|quick|commands|2|$C" "final-spam-2|quick|spam|2|$S"
pin "$1" "$2"; echo "$(date +%T) before the last run: $(loaded)"
python3 -m local_decider make "For each restaurant review, say whether it is mainly about food, service or price, and whether the customer is angry." --name final-reviews > data/final-reviews.log 2>&1
echo "$(date +%T) LAST RUN exit $?"
