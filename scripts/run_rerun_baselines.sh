#!/usr/bin/env bash
# 重跑分類器比較（E2：GRU 不預訓練、GRU、Transformer、RF、SVM、GRU + Transformer 機率平均），
# 流程與參數和原本完全相同，沿用 models/pretrain 既有的預訓練檔；結果寫到 ASLCV_OUT（預設 outputs/rerun_<日期>），不覆蓋原結果。
# 用法：bash scripts/run_rerun_baselines.sh [輸出資料夾，相對 repo 根目錄]
set -e
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export ASLCV_OUT=${1:-outputs/rerun_$(date +%Y%m%d)}
export CUDA_VISIBLE_DEVICES=0 PY
mkdir -p $ASLCV_OUT/ablation3d/logs $ASLCV_OUT/final/probs
echo "[$(date +%T)] start → $ASLCV_OUT"
{ nice -n 10 $PY scripts/rfsvm_a2d.py > $ASLCV_OUT/final/rfsvm.log 2>&1
  nice -n 10 $PY scripts/svm_nested.py > $ASLCV_OUT/final/svm_nested.log 2>&1; } &
SK=$!
{ for v in demo30 all100; do
    echo "--vocab $v --feat a2d --hidden 128 256 --official"
    echo "--vocab $v --feat a2d --net transformer --hidden 128 256 --official"
    echo "--vocab $v --feat a2d --hidden 128 256 --official --no-pretrain"
  done
} | xargs -P 6 -I{} sh -c 'args="{}"; log=$ASLCV_OUT/ablation3d/logs/ft_$(echo $args | tr -c "a-z0-9_" "_").log; nice -n 10 $PY scripts/ablation3d.py $args > $log 2>&1 || { echo "FAILED: $args"; exit 255; }'
echo "[$(date +%T)] finetune done; save probs"
{ for v in demo30 all100; do for n in gru transformer; do for h in 128 256; do echo "$v $n $h"; done; done; done
} | xargs -P 4 -L 1 sh -c 'nice -n 10 $PY scripts/save_probs.py --vocab $0 --net $1 --hidden $2 > $ASLCV_OUT/final/probs/$0_$1_h$2.log 2>&1 || echo "FAILED $0 $1 $2"'
wait $SK
echo "[$(date +%T)] compare"
$PY scripts/final_compare.py > $ASLCV_OUT/final/compare.txt 2>&1
$PY scripts/ensemble_compare.py > $ASLCV_OUT/final/ensemble.txt 2>&1
echo "[$(date +%T)] all done"
