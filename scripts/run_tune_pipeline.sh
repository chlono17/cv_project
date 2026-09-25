#!/usr/bin/env bash
# 比劃者獨立版預訓練調參（3 組平行）＋原設定重跑以存逐支預測 → 微調（4 組平行）→ 彙整 → 逐詞分析。
# log 在 outputs/pipeline_tune.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0
echo "[$(date +%T)] strict pretrain start (3 configs in parallel)"
pids=()
for cfg in "150 128 h128e150" "60 256 h256e60" "150 256 h256e150"; do
  set -- $cfg
  nice -n 10 $PY scripts/pretrain.py --strict --epochs $1 --hidden $2 --tag $3 > outputs/pretrain_$3.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done   # 任一個失敗就停（set -e）
echo "[$(date +%T)] pretrain done"
grep -h "val top1" outputs/pretrain_h*.log | sed 's/^/  /'
echo "[$(date +%T)] finetune start"
pids=()
for v in A_local_aug_pt_strict A_local_aug_pt_strict_h128e150 A_local_aug_pt_strict_h256e60 A_local_aug_pt_strict_h256e150; do
  nice -n 10 $PY scripts/improve_cv.py --variant $v > outputs/improve/logs/$v.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[$(date +%T)] finetune done"
$PY scripts/improve_cv.py --summary
for v in A_local_aug_pt_strict A_local_aug_pt_strict_h128e150 A_local_aug_pt_strict_h256e60 A_local_aug_pt_strict_h256e150; do
  $PY scripts/analyze_preds.py --variant $v > outputs/improve/analysis/$v.txt 2>&1
done
echo "[$(date +%T)] all done"
