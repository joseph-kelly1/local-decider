#!/bin/bash
# kept.sh <folder of the version before> <seed> [task ...] : the final check, the old and the new app in turn on tasks that nothing was tried on
cd "$(dirname "$0")"; NOW=$PWD; . ../m1/env.sh; OLD=$1; SEED=$2; shift 2
[ -d "$OLD/experiments/niche" ] || { echo "no version before in $OLD"; exit 1; }
for t in "${@:-dnd bikes brewing photo garden outdoors steam}"; do for t in $t; do
  for way in before after; do
    [ $way = before ] && cd "$OLD/experiments/niche" || cd "$NOW"
    PYTHONPATH= python3 run.py $t kept-$way seed=$SEED 2>&1
  done
done; done
