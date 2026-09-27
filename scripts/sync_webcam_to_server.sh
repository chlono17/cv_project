#!/usr/bin/env bash
# 在筆電上執行：把自錄的 webcam 資料（原始影片 .mp4、時間戳、log/order/rejects.csv）與筆電離線抽的關鍵點同步回伺服器。
# data/ 已在 .gitignore，錄製資料（有人臉）不進 git，只用這支腳本搬。
#   bash scripts/sync_webcam_to_server.sh
set -euo pipefail
SERVER="${SERVER:-at}"  # ~/.ssh/config 的別名
REMOTE="${REMOTE:-cv_project}"
cd "$(dirname "$0")/.."
[ -d data/webcam ] || { echo "沒有 data/webcam/，還沒錄製？"; exit 1; }
ssh "$SERVER" "mkdir -p $REMOTE/data/webcam $REMOTE/data/webcam_laptop"
# 不加 --delete：伺服器上既有的錄製不會因筆電刪檔而消失；錄到一半的暫存檔（*.tmp.mp4）不傳
rsync -av --human-readable --exclude '*.tmp.mp4' data/webcam/ "$SERVER:$REMOTE/data/webcam/"
# 筆電離線抽的關鍵點（scripts/extract_webcam_local.py），有才傳
[ -d data/webcam_laptop ] && rsync -av --human-readable data/webcam_laptop/ "$SERVER:$REMOTE/data/webcam_laptop/"
echo "已同步到 $SERVER:$REMOTE/data/webcam/（與 data/webcam_laptop/）"
