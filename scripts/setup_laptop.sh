#!/usr/bin/env bash
# 筆電（macOS）安裝腳本：建 Python 環境、從伺服器複製程式／部署模型／30 詞參考影片，最後跑錄製工具的自我檢查。
#
# 第一次使用（在筆電的終端機）：
#   scp chuyi@cguhpc2:~/cv_project/scripts/setup_laptop.sh ~/
#   bash ~/setup_laptop.sh
# 可用環境變數覆寫：SERVER（預設 chuyi@cguhpc2；連不到就換成你 ssh 用的位址）、DEST（預設 ~/cv_project）、ENV（預設 aslcv）
set -euo pipefail
SERVER="${SERVER:-chuyi@cguhpc2}"
REMOTE="${REMOTE:-cv_project}"          # 伺服器上的專案路徑（相對家目錄）
DEST="${DEST:-$HOME/cv_project}"
ENV="${ENV:-aslcv}"

[ "$(uname)" = "Darwin" ] || echo "注意：這支腳本是為 macOS 寫的，其他系統請自行調整。"
mkdir -p "$DEST"

echo "== 1/4 從 $SERVER 複製程式、MediaPipe 模型、部署模型、參考影片 → $DEST"
# 程式與設定（與 git 追蹤的檔案相同範圍）
rsync -av "$SERVER:$REMOTE/src" "$SERVER:$REMOTE/scripts" "$SERVER:$REMOTE/requirements-laptop.txt" \
      "$SERVER:$REMOTE/STATUS.md" "$SERVER:$REMOTE/.gitignore" "$DEST/"
mkdir -p "$DEST/models" "$DEST/data"
rsync -av "$SERVER:$REMOTE/models/mediapipe" "$SERVER:$REMOTE/models/final" "$DEST/models/"   # 17 MB + 8 MB
rsync -av "$SERVER:$REMOTE/data/reference" "$DEST/data/"                                      # 22 MB，WLASL（C-UDA，限專案成員）

echo "== 2/4 建 Python 3.11 環境 $ENV"
if command -v conda >/dev/null 2>&1; then
  conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11
  PY="$(conda run -n "$ENV" which python)"
else
  command -v python3.11 >/dev/null 2>&1 || { echo "找不到 conda 或 python3.11；請先裝 Miniconda（或 brew install python@3.11）"; exit 1; }
  [ -d "$DEST/.venv" ] || python3.11 -m venv "$DEST/.venv"
  PY="$DEST/.venv/bin/python"
fi
echo "python: $PY"

echo "== 3/4 安裝套件（requirements-laptop.txt：mediapipe 1.0.1、有視窗的 opencv-python、torch）"
"$PY" -m pip install -U pip
"$PY" -m pip install -r "$DEST/requirements-laptop.txt"

echo "== 4/4 錄製工具自我檢查（會開一下攝影機與預覽視窗）"
echo "   若攝影機讀不到：系統設定 → 隱私權與安全性 → 相機，允許「終端機」（或你用的 App）後重跑這一步。"
cd "$DEST" && "$PY" scripts/webcam_record.py --self-check

cat <<EOF

完成。之後的指令（在 $DEST 下執行；conda 環境先 conda activate $ENV）：
  python scripts/webcam_record.py --signer chuyi --session A --reps 5   # 錄 30 詞 × 5 次（session A）
  python scripts/webcam_eval.py --signer chuyi --session A              # 用部署 GRU 量 webcam 準確率
  python scripts/bench_latency.py                                       # 量 MacBook Air 每個詞推論一次的延遲
  bash scripts/sync_webcam_to_server.sh                                 # 錄完把 data/webcam/ 同步回伺服器
  bash scripts/backup_to_laptop.sh                                      # 把伺服器上的成果備份到筆電
EOF
