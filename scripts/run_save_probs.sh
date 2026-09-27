#!/usr/bin/env bash
# 重跑外層測試並存機率（GRU / Transformer × 128 / 256 × 30 詞 / 100 詞）。log: outputs/final/probs/*.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
mkdir -p outputs/final/probs
{ for v in demo30 all100; do for n in gru transformer; do for h in 128 256; do echo "$v $n $h"; done; done; done
} | xargs -P 4 -L 1 sh -c 'nice -n 10 $PY scripts/save_probs.py --vocab $0 --net $1 --hidden $2 > outputs/final/probs/$0_$1_h$2.log 2>&1 || echo "FAILED $0 $1 $2"'
echo "[$(date +%T)] all done"
