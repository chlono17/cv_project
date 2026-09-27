#!/usr/bin/env bash
# Transformer（Roh et al. 2024 架構）：比劃者獨立預訓練 d_model 128/256 + 官方用一般版 → 微調（巢狀、官方）；
# 同時在 CPU 跑 RF/SVM（同一組特徵）。log: outputs/pipeline_transformer.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
mkdir -p outputs/final
nice -n 10 $PY scripts/rfsvm_a2d.py > outputs/final/rfsvm.log 2>&1 &
RF=$!
echo "[$(date +%T)] transformer pretrain start"
{ for h in 128 256; do
    echo "--strict --net transformer --lr 1e-3 --feat a2d --hidden $h --tag a2d_tf${h}e60"
    echo "--net transformer --lr 1e-3 --feat a2d --hidden $h --name rest_a2d_tf${h}e60"
  done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/pretrain_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/pretrain.py --epochs 60 $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] transformer finetune start"
{ for v in demo30 all100; do echo "--vocab $v --feat a2d --net transformer --hidden 128 256 --official"; done
} | xargs -P 2 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
wait $RF
echo "[$(date +%T)] all done"
