#!/bin/bash
# fast.sh <gpu> <run name> <data file> <lr> <seed> <epochs> <checkpointing> : trains in venv-fast (flash-linear-attention)
cd "$(dirname "$0")/kev"; P=$PWD/../venv-fast/bin; export CC=$P/gcc PATH=$P:$PATH CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
"$P/python" -m kev.train --data ../$3 --base Qwen/Qwen3.5-0.8B-Base --init_from jaredpalmer/kev-0.8b --epochs $6 --lr $4 --batch 2 --accum 4 --checkpointing $7 --dtype fp32 --device cuda --seed $5 --out ../runs/$2 > ../runs_$2.log 2>&1
