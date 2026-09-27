#!/usr/bin/env bash
# GRU 不預訓練（a2d，巢狀選 hidden 128/256，5 折 × 3 seed + 官方切分）。log: outputs/pipeline_gru_nopt.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
{ for v in demo30 all100; do echo "--vocab $v --feat a2d --hidden 128 256 --official --no-pretrain"; done
} | xargs -P 2 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] all done"
