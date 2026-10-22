#!/usr/bin/env bash
# 由 .claude/settings.json 的 SessionStart hook 在每次 session 啟動／恢復時執行，依所在位置做不同的事：
#   1. 伺服器 cguhpc2 上的工作目錄本身（/home/chuyi/cv_project）：什麼都不做
#   2. cguhpc2 的自架環境 runner 開的 session（repo 另外 clone 在 ~/claude-runner/base/ 底下）：
#      把 data/、models/pretrain、models/final、outputs/ 連結到 /home/chuyi/cv_project 的實際資料夾（資料不進 git，也不複製），
#      Python 用既有的 conda 環境 ~/.conda/envs/aslcv，不安裝任何套件
#   3. Anthropic 的雲端環境（CLAUDE_CODE_REMOTE=true，沒有資料、沒有 GPU）：安裝 requirements-cloud.txt
# 任何步驟失敗都不擋 session 啟動。
MAIN=/home/chuyi/cv_project
DIR="${CLAUDE_PROJECT_DIR:-$PWD}"
cd "$DIR" || exit 0

if [ "$(cd "$DIR" && pwd -P)" = "$MAIN" ]; then
  exit 0
fi

if [ -d "$MAIN/data" ]; then
  mkdir -p models .git/info  # runner 的 clone 沒有 .git/info/，排除規則要先建資料夾才寫得進去
  for p in data outputs models/pretrain models/final; do
    if [ ! -e "$p" ]; then ln -s "$MAIN/$p" "$p" && echo "cloud_setup: $p → $MAIN/$p"; fi
    # 連結本身不是資料夾，.gitignore 的 data/ 規則不會套用，另外在這份 clone 的 .git/info/exclude 排除
    grep -qx "/$p" .git/info/exclude 2>/dev/null || echo "/$p" >> .git/info/exclude
  done
  echo "cloud_setup: cguhpc2 自架 session。Python 用 ~/.conda/envs/aslcv/bin/python；GPU 一律 CUDA_VISIBLE_DEVICES=0；"
  echo "cloud_setup: data/、models/、outputs/ 是連到 $MAIN 的實際資料夾，刪改會直接影響原始資料；程式改動在這份 clone，push 後伺服器那份要 git pull"
  exit 0
fi

if [ "$CLAUDE_CODE_REMOTE" = "true" ]; then
  python3 -m pip install -q -r requirements-cloud.txt || echo "cloud_setup: 套件安裝失敗（不影響 session 啟動）"
  echo "cloud_setup: Anthropic 雲端環境，沒有 data/、models/、GPU；只做程式修改、單元測試（python tests/test_sentence.py）與文件"
fi
exit 0
