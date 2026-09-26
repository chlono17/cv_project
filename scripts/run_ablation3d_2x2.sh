#!/usr/bin/env bash
# 補齊 2×2（角度有/無 z × 有/無手腕深度）：a2d h128、a2db h128/h256。log: outputs/pipeline_ablation3d_2x2.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
echo "[$(date +%T)] pretrain start"
{
  echo "--strict --feat a2d --hidden 128 --tag a2d_h128e60"
  for h in 128 256; do echo "--strict --feat a2db --hidden $h --tag a2db_h${h}e60"; done
  echo "--feat a2d --hidden 128 --name rest_a2d_h128e60"
  for h in 128 256; do echo "--feat a2db --hidden $h --name rest_a2db_h${h}e60"; done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/pretrain_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/pretrain.py --epochs 60 $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] finetune start"
{
  for v in demo30 all100; do
    echo "--vocab $v --feat a2d --hidden 128 --official"
    echo "--vocab $v --feat a2db --hidden 128 256 --official"
  done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] all done"
