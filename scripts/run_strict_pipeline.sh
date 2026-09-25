#!/usr/bin/env bash
# 比劃者獨立的預訓練（10 個檔）→ 微調 → 彙整。log 在 outputs/pipeline_strict.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0
echo "[$(date +%T)] strict pretrain start"
nice -n 10 $PY scripts/pretrain.py --epochs 60 --strict
echo "[$(date +%T)] finetune start"
nice -n 10 $PY scripts/improve_cv.py --variant A_local_aug_pt_strict > outputs/improve/logs/A_local_aug_pt_strict.log 2>&1
echo "[$(date +%T)] finetune done"
$PY scripts/improve_cv.py --summary
