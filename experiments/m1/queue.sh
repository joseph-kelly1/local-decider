#!/bin/bash
# queue.sh <gpu for checks> "<name|mode|human set|seed|sentence>" ... : makes each project, then checks it against people's labels.
# A failed job is reported and the next one still runs. Repeating the command continues where it stopped.
cd "$(dirname "$0")"; . ./env.sh; G=$1; shift
for job in "$@"; do
  IFS='|' read -r name mode human seed sentence <<<"$job"
  python3 -m local_decider make "$sentence" --name "$name" --mode "$mode" --seed "$seed" --always-train --no-restore > "data/$name.log" 2>&1 || { echo "$(date +%T) FAILED $name: $(tail -1 "data/$name.log")"; continue; }
  python3 check.py "$name" "$human" "$G" > "data/$name.check.log" 2>&1 && echo "$(date +%T) DONE $name" || echo "$(date +%T) CHECK FAILED $name: $(tail -1 "data/$name.check.log")"
done
echo "$(date +%T) QUEUE FINISHED"
