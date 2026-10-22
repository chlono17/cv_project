#!/usr/bin/env bash
# Claude Code 雲端 session 啟動時由 .claude/settings.json 的 SessionStart hook 執行；本機與伺服器上直接結束（CLAUDE_CODE_REMOTE 只在雲端是 true）
if [ "$CLAUDE_CODE_REMOTE" != "true" ]; then exit 0; fi
cd "$CLAUDE_PROJECT_DIR" || exit 0
python3 -m pip install -q -r requirements-cloud.txt || echo "cloud_setup: 套件安裝失敗（不影響 session 啟動）"
echo "cloud_setup: 雲端環境沒有 data/、models/、GPU；只做程式修改、單元測試（python tests/test_sentence.py）與文件"
exit 0
