#!/usr/bin/env bash
# 3D 消融：預訓練（比劃者獨立 7 組 + 官方切分用一般版 9 個）→ 微調 10 個工作 → 彙整。log: outputs/pipeline_ablation3d.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
mkdir -p outputs/ablation3d/logs
echo "[$(date +%T)] pretrain start"
{
  for f in a b ab; do for h in 128 256; do echo "--strict --feat $f --hidden $h --tag ${f}_h${h}e60"; done; done
  echo "--strict --feat a2d --hidden 256 --tag a2d_h256e60"
  for f in 2d a b ab; do for h in 128 256; do echo "--feat $f --hidden $h --name rest_${f}_h${h}e60"; done; done
  echo "--feat a2d --hidden 256 --name rest_a2d_h256e60"
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/pretrain_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/pretrain.py --epochs 60 $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] pretrain done"
echo "[$(date +%T)] finetune start"
{
  for v in demo30 all100; do
    for f in 2d a b ab; do echo "--vocab $v --feat $f --hidden 128 256 --official"; done
    echo "--vocab $v --feat a2d --hidden 256 --official"
  done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] finetune done"
$PY scripts/ablation3d.py --summary
echo "[$(date +%T)] all done"
