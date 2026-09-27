#!/usr/bin/env bash
# 在筆電上執行：把伺服器上的成果備份到筆電（約 2.8 GB，之後只傳有變動的部分）。
# 包含：data/ 的關鍵點與中介資料、outputs/、預訓練權重、部署模型。不含 WLASL 原始影片（data/raw，可從 HF 重新下載）。
#   bash scripts/backup_to_laptop.sh
# 環境變數：SERVER（預設 at，~/.ssh/config 的別名）、BACKUP（預設 ~/cv_project_backup）
set -euo pipefail
SERVER="${SERVER:-at}"  # ~/.ssh/config 的別名
REMOTE="${REMOTE:-cv_project}"
BACKUP="${BACKUP:-$HOME/cv_project_backup}"
mkdir -p "$BACKUP/data" "$BACKUP/models"

# -a 保留時間與符號連結（models/pretrain/strict_2d_* 是連結）；不加 --delete，伺服器刪掉的檔案筆電仍保留
rsync -av --human-readable \
  "$SERVER:$REMOTE/data/keypoints" "$SERVER:$REMOTE/data/meta" "$SERVER:$REMOTE/data/samples" \
  "$SERVER:$REMOTE/data/reference" "$BACKUP/data/"                  # 關鍵點 581 MB、meta 15 MB、範例 9 MB、參考 41 MB
rsync -av --human-readable "$SERVER:$REMOTE/outputs" "$SERVER:$REMOTE/STATUS.md" "$BACKUP/"          # 結果約 6 MB
rsync -av --human-readable "$SERVER:$REMOTE/models/pretrain" "$SERVER:$REMOTE/models/final" "$BACKUP/models/"   # 2.1 GB + 8 MB
echo "備份完成：$BACKUP（$(du -sh "$BACKUP" | cut -f1)）。WLASL 資料為 C-UDA 授權，僅限專案成員使用。"
