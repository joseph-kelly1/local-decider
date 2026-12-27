#!/bin/bash
# old.sh <folder of the version before> <seed> : the three older tests with the old and the new app in turn, to see that nothing got worse
cd "$(dirname "$0")/../speed"; NOW=$PWD; . ../m1/env.sh
[ -d "$1/experiments/speed" ] || { echo "no version before in $1"; exit 1; }
for t in comments complaints asks; do for way in before after; do
  [ $way = before ] && cd "$1/experiments/speed" || cd "$NOW"
  PYTHONPATH= python3 app.py $t gemma4:26b-a4b-it-qat niche-$way-$t-$2 seed=$2 2>&1 | grep -vE "looked at|written [0-9]"
done; done
