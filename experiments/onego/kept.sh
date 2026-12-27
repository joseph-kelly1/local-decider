#!/bin/bash
# Full runs of the app on the six KEPT subjects with 450 and 900 examples. The app frees and refills the graphics cards by itself.
cd "$(dirname "$0")/../niche"; . ../m1/env.sh; K=dnd,bikes,brewing,photo,garden,outdoors
python3 run.py $K kept-900 seed=1 n=900
python3 run.py $K kept-after seed=2 n=450
python3 run.py $K kept-900 seed=2 n=900
