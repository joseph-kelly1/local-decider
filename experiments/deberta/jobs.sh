#!/bin/bash
# jobs.sh "<arguments for compare.py>" ... : run them all, one per card at a time. Start it with borrow.sh.
cd "$(dirname "$0")"; . ../m1/env.sh; mkdir -p data; Q=$(mktemp); printf '%s\n' "$@" > "$Q"
work(){ while :; do j=$(flock "$Q.lock" sh -c "head -n1 '$Q'; sed -i 1d '$Q'"); [ -z "$j" ] && break; set -- $j; s=$1; shift; python3 compare.py "$s" "$G" "$@"; done; }
for G in $(nvidia-smi --query-gpu=index --format=csv,noheader); do G=$G work & done; wait
