#!/usr/bin/env bash
# 等 WLASL2000 抽取結束 → 預訓練 → 兩種微調設定（平行）→ 彙整。log 在 outputs/pipeline_pretrain.log
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export CUDA_VISIBLE_DEVICES=0
while pgrep -u "$USER" -f "extract_keypoints.py --videos data/meta/wlasl2000_rest_videos.txt" >/dev/null; do sleep 30; done
echo "[$(date +%T)] extraction done: $(ls data/keypoints/*.npz | wc -l) npz"
[ -f data/keypoints/_failures.txt ] && echo "failures: $(wc -l < data/keypoints/_failures.txt)"
echo "[$(date +%T)] pretrain start"
nice -n 10 $PY scripts/pretrain.py --epochs 60
for v in A_local_aug_pt A_local_aug_pt_full; do
  nice -n 10 $PY scripts/improve_cv.py --variant $v > outputs/improve/logs/$v.log 2>&1 &
done
wait
echo "[$(date +%T)] finetune done"
$PY scripts/improve_cv.py --summary
