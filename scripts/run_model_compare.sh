#!/usr/bin/env bash
# 六種模型 × 預訓練 / 不預訓練（2026-10-29 登記）：結果全部寫到 ASLCV_OUT（預設 outputs/model_compare_<日期>），不覆蓋原結果。
# 1) BiLSTM、1D-CNN 預訓練（比劃者獨立 + 官方切分用一般版，設定同 GRU），存在 $ASLCV_OUT/pretrain；
#    BiGRU、Transformer 沿用 models/pretrain 既有的預訓練檔（與原實驗相同）
# 2) 四種神經網路 × 預訓練 / 不預訓練 × 30 / 100 詞微調（巢狀、官方）；同時 CPU 跑 RF、SVM
# 3) 彙整 model_compare.py、參數量與延遲 model_size.py
# 用法：bash scripts/run_model_compare.sh [輸出資料夾，相對 repo 根目錄]
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export ASLCV_OUT=${1:-outputs/model_compare_$(date +%Y%m%d)}
export CUDA_VISIBLE_DEVICES=0 PY
mkdir -p $ASLCV_OUT/ablation3d/logs $ASLCV_OUT/final $ASLCV_OUT/pretrain/logs
echo "[$(date +%T)] start → $ASLCV_OUT"
{ nice -n 10 $PY scripts/rfsvm_a2d.py > $ASLCV_OUT/final/rfsvm.log 2>&1
  nice -n 10 $PY scripts/svm_nested.py > $ASLCV_OUT/final/svm_nested.log 2>&1; } &
SK=$!
echo "[$(date +%T)] pretrain lstm / cnn"
{ for n in lstm cnn; do for h in 128 256; do
    echo "--strict --net $n --feat a2d --hidden $h --tag a2d_${n}${h}e60"
    echo "--net $n --feat a2d --hidden $h --name rest_a2d_${n}${h}e60"
  done; done
} | xargs -P 4 -I{} sh -c 'args="{}"; log=$ASLCV_OUT/pretrain/logs/pretrain_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/pretrain.py --epochs 60 --out-dir $ASLCV_OUT/pretrain $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] finetune"
{ for v in demo30 all100; do for n in gru lstm cnn transformer; do
    echo "--vocab $v --feat a2d --net $n --hidden 128 256 --official"
    echo "--vocab $v --feat a2d --net $n --hidden 128 256 --official --no-pretrain"
  done; done
} | xargs -P 6 -I{} sh -c 'args="{}"; log=$ASLCV_OUT/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
wait $SK
echo "[$(date +%T)] compare"
$PY scripts/model_compare.py > $ASLCV_OUT/final/model_compare.txt 2>&1
CUDA_VISIBLE_DEVICES= $PY scripts/model_size.py > $ASLCV_OUT/final/model_size.log 2>&1
echo "[$(date +%T)] all done"
