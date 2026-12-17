#!/usr/bin/env bash
# MS-ASL train／val 資料準備：下載裁切 → 抽關鍵點（登記見 STATUS.md「MS-ASL 資料擴充（30 詞）」）。
# 可中斷後重跑（已完成的片段與關鍵點會跳過）。不做任何訓練或預測，不用 GPU。
#   cd /home/chuyi/cv_project && setsid nohup bash scripts/msasl_trainval_prep.sh > outputs/v2_msasl/logs/prep.log 2>&1 &
# 需要：yt-dlp、yt-dlp-ejs 0.8.0（aslcv 環境）、deno（~/local/bin）、ffmpeg（~/local/msasl_bin，指向 brainrot 環境的 ffmpeg）
set -u
cd "$(dirname "$0")/.."
PY=~/.conda/envs/aslcv/bin/python
export PATH="$HOME/local/bin:$HOME/local/msasl_bin:$PATH"
LOG=outputs/v2_msasl/logs
mkdir -p "$LOG"
echo "開始 $(date '+%F %T')"
for s in train val; do
  nice "$PY" -u scripts/msasl_download.py --msasl-dir data/msasl/MS-ASL/MS-ASL --wlasl data/meta/WLASL_v0.3.json \
    --log "data/msasl/pilot_trainval/$s/pilot_log.csv" --split "$s" --out "data/msasl/trainval/$s" > "$LOG/download_$s.log" 2>&1
  echo "下載 $s 結束 rc=$? $(date '+%F %T')：$(grep -E '^成功' "$LOG/download_$s.log")"
done
for s in train val; do
  nice "$PY" -u scripts/msasl_extract.py --split "$s" > "$LOG/extract_$s.log" 2>&1
  echo "抽關鍵點 $s 結束 rc=$? $(date '+%F %T')：$(tail -1 "$LOG/extract_$s.log")"
done
echo "全部結束 $(date '+%F %T')"
