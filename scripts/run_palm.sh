#!/usr/bin/env bash
# 掌寬特徵：等 2×2 跑完 → 預訓練（strict + 官方用一般版）→ 微調。log: outputs/pipeline_palm.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0 PY
while kill -0 1133562 2>/dev/null; do sleep 30; done
echo "[$(date +%T)] pretrain start"
{ for f in p a2dp; do echo "--strict --feat $f --hidden 256 --tag ${f}_h256e60"; echo "--feat $f --hidden 256 --name rest_${f}_h256e60"; done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/pretrain_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/pretrain.py --epochs 60 $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] finetune start"
{ for v in demo30 all100; do for f in p a2dp; do echo "--vocab $v --feat $f --hidden 256 --official"; done; done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=outputs/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] all done"
