#!/bin/bash
# Waits for the first queue, tries short descriptions on both GPUs, then repeats the quick runs with the balanced sets.
cd "$(dirname "$0")"; . ./env.sh
until grep -q "QUEUE FINISHED" data/queue1.log || ! pgrep -f queue.sh >/dev/null; do sleep 5; done
curl -s -o /dev/null -X POST "$(python3 -c 'from local_decider.teacher import find_ollama; print(find_ollama())')/api/generate" -d '{"model":"gemma4:26b-a4b","keep_alive":0}'; sleep 5
python3 short.py bank-full bank names 0 > data/short_names.log 2>&1 & python3 short.py bank-full bank mixed 1 > data/short_mixed.log 2>&1 & wait
echo "$(date +%T) SHORT FINISHED"; tail -qn1 data/short_names.log data/short_mixed.log
exec ./queue.sh 1 "spam-quick-v2|quick|spam|Tell me if a text message is spam." "commands-quick-v2|quick|commands|Sort voice assistant commands into alarms, calendar, email, lists, music, news, smart home, takeaway, transport and weather." "formality-quick-v2|quick|formality|Rate how formal a piece of writing is." "spam-full|full|spam|Tell me if a text message is spam."
