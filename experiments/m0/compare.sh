#!/bin/bash
# compare.sh : trains and scores the Opus round, plus a second Gemma seed, on two GPUs; reloads the Ollama model at the end
cd "$(dirname "$0")"; export TOP=$PWD
[ -n "$RELOAD" ] && trap 'docker exec ollama ollama run "$RELOAD" --keepalive=-1s "" >/dev/null 2>&1; echo "ollama reloaded"' EXIT
bench(){ (cd kev; P=$TOP/venv-fast/bin; export CC=$P/gcc PATH=$P:$PATH CUDA_VISIBLE_DEVICES=$1; $P/python -m kev.benchmark --run $2 --data ../$3 --out ../out/$4 --device cuda > ../bench_$4.log 2>&1; echo "$(date +%T) score $4 exit $?"); }
one(){ S=$(date +%s); ./fast.sh $1 $2 $3 $4 $5 2 0; echo "$(date +%T) train $2 exit $? $(( $(date +%s)-S ))s"; bench $1 ../runs/$2 $6/tune.jsonl tune_$2; bench $1 ../runs/$2 $6/exam_desc.jsonl exam_$2; }
( one 0 opus_s1 data/opus/train_all.jsonl 6e-5 1 data/opus; bench 0 jaredpalmer/kev-0.8b data/opus/exam_desc.jsonl base_desc_opus; one 0 opus_n300 data/opus/train_300.jsonl 2e-5 1 data/opus ) &
( one 1 opus_s2 data/opus/train_all.jsonl 6e-5 2 data/opus; one 1 gemma_s2 data/train_all.jsonl 6e-5 2 data ) &
wait; echo COMPARE-DONE
