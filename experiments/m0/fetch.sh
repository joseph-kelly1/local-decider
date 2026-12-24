#!/bin/bash
# Downloads what the experiment needs: Kev at a pinned commit and the CLINC150 dataset (CC BY 3.0).
set -e; cd "$(dirname "$0")"; mkdir -p data
[ -d kev ] || git clone --filter=blob:limit=300k https://github.com/jaredpalmer/kev kev
git -C kev checkout -q c81e69a95987f5bc66e42914492c4e1da675b98e
(cd kev && uv sync --extra serve)
B=https://raw.githubusercontent.com/clinc/oos-eval/master
curl -fsSL $B/data/data_full.json -o data/clinc.json
curl -fsSL $B/data/domains.json -o data/clinc_domains.json
