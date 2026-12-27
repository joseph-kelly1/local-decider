#!/bin/bash
# speed.sh <env dir> <name> : trains on 80 examples and reports seconds per example and the loss
cd "$(dirname "$0")/kev"; P=$PWD/../$1/bin; [ -x "$P/gcc" ] && export CC=$P/gcc PATH=$P:$PATH
export CUDA_VISIBLE_DEVICES=${GPU:-1} PYTHONUNBUFFERED=1; rm -rf ../runs/speed_$2
head -80 ../data/train_300.jsonl > ../data/speed80.jsonl
"$P/python" -m kev.train --data ../data/speed80.jsonl --base Qwen/Qwen3.5-0.8B-Base --init_from jaredpalmer/kev-0.8b --epochs 2 --lr 2e-5 --batch 2 --accum 4 --checkpointing 1 --dtype fp32 --device cuda --seed 1 --out ../runs/speed_$2 > ../runs_speed_$2.log 2>&1
grep -aE 'step [0-9]+/|Error|saved' ../runs_speed_$2.log | tail -3 | cut -c1-200
