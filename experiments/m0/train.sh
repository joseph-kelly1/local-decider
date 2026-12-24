#!/bin/bash
# waits for the teacher, frees the GPUs, trains, scores on the TUNING set only
cd "$(dirname "$0")"
while pgrep -f 'teacher.py' >/dev/null || [ ! -f data/teacher_exam.json ]; do sleep 3; pgrep -f teacher.py >/dev/null || { sleep 8; [ -f data/teacher_exam.json ] || pgrep -f teacher.py >/dev/null || { echo "teacher stopped early"; exit 1; }; }; done
python3 build.py full || exit 1
docker exec ollama ollama stop gemma4:26b-a4b; sleep 8
one(){ # gpu name data lr
 cd kev; export CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
 S=$(date +%s); uv run --extra serve python -m kev.train --data ../data/$3 --base Qwen/Qwen3.5-0.8B-Base --init_from jaredpalmer/kev-0.8b --epochs 2 --lr $4 --batch 2 --accum 4 --checkpointing 1 --dtype fp32 --device cuda --seed 1 --out ../runs/$2 > ../runs_$2.log 2>&1; echo "$2 train exit $? $(( $(date +%s)-S ))s"
 uv run --extra serve python -m kev.benchmark --run ../runs/$2 --data ../data/tune.jsonl --out ../out/tune_$2 --device cuda > ../bench_$2.log 2>&1; echo "$2 tuned-scored exit $?"; cd ..; }
mkdir -p runs out
( one 0 all_lr2e5 train_all.jsonl 2e-5 ) & ( one 1 n300_lr2e5 train_300.jsonl 2e-5; one 1 all_lr6e5 train_all.jsonl 6e-5 ) & wait
echo TRAINING-DONE
