#!/bin/bash
# gpu.sh <card> <script.py> <arguments ...> : run one of these scripts in the engine's own Python
cd "$(dirname "$0")"; . ../m1/env.sh; export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; shift; exec $LOCAL_DECIDER_ENGINE -u "$@"
