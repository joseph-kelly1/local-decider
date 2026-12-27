#!/bin/bash
# jobs.sh <jobs.json> : trains every job of the list, half on each card, and loads Gemma again afterwards
cd "$(dirname "$0")"; . ../m1/env.sh; export LOCAL_DECIDER_ENGINE
[ -n "$2" ] || exec ../deberta/borrow.sh bash "$PWD/jobs.sh" "$1" go
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g $LOCAL_DECIDER_ENGINE train.py $1 $g 2 2>/dev/null & done; wait
