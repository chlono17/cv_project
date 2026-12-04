# cv_project：基於關鍵點的 ASL 孤立詞辨識與 LLM 組句（電腦視覺課程期末專題）

使用者以繁體中文溝通；回覆用繁體中文。專題重點是電腦視覺，LLM 只是輔助（只負責把確認後的詞序列造句）。
**目前的完整狀況、每一個決定的理由與時間都在 `STATUS.md`，動手前先讀相關段落；結論以 STATUS.md 為準。**
**寫報告、做簡報或設計時，先讀 `docs/report_draft.md`（期末報告草稿）與 `docs/INDEX.md`（文件索引）。**

## 環境
- 伺服器（cguhpc2，共用）：訓練與評估都在這裡。conda env `~/.conda/envs/aslcv`；GPU 一律 `CUDA_VISIBLE_DEVICES=0`（GPU 1 被別的服務佔用），長時間工作加 `nice`；
  用 GPU 前先看 `nvidia-smi`，有人在用就等。Ollama 在使用者帳號下手動 `ollama serve`，只聽 127.0.0.1，用完卸載模型（keep_alive 0）並關掉
- 筆電（MacBook Air M1）：demo 用。**不是 git repo**，用 rsync 從伺服器同步（ssh 別名 `at`），不要用 `--delete`；mediapipe 固定 1.0.0
- cguhpc2 自架環境（Claude app 選 cguhpc2 的環境，runner 在 `~/claude-runner`）：session 在 `~/claude-runner/base/` 底下另外 clone 一份 repo；
  啟動時 `scripts/cloud_setup.sh` 會把 `data/`、`models/pretrain`、`models/final`、`outputs/` 連結到 `/home/chuyi/cv_project` 的實際資料夾。
  這些是**原始資料，不可刪改**；Python 用 `~/.conda/envs/aslcv/bin/python`。程式改動 commit 並 push 到 GitHub，伺服器那份再 `git pull`
- Anthropic 雲端環境：只有程式碼，**沒有 `data/`、`models/`、`outputs/`，也沒有 GPU**。只能改程式、跑單元測試（`python tests/test_sentence.py`）、寫文件；
  需要資料或模型的事交給伺服器

## 不能違反的規則
- 資料授權：WLASL 為 C-UDA，只限學術用途、只給專案成員；ASL Citizen 不可下載或散布（含衍生的關鍵點）；webcam 錄影有人臉。
  `data/`、`models/`、`outputs/` **永遠不進 git、不上傳到任何外部服務**
- 辨識系統已凍結（2026-09-27 19:40:55 CST）：參考影片、部署模型、決策規則都不改；session B 是最終測試，**不可拿來調整任何東西**
- LLM §7.2 評估集 `docs/llm_eval_set.csv` 與檢查程式 `src/aslcv/sentence.py` 一起以 sha256 鎖定（見 STATUS.md）：正式評估前任何模型／prompt 都不可跑評估集；
  prompt 只能依 dev 集（`docs/llm_dev_set.csv`）調整；改檢查程式要記成事後變更，所有比較過的模型都要重跑
- 決策規則要在看結果之前登記並 commit；做了偏離登記的事，要在 STATUS.md 寫清楚時間與原因

## 回報方式
- 先講白話結論，術語要解釋、數字要翻成意思；一張表；寫出不確定性（樣本小時不說「沒有差異」，而是「這個樣本量無法判斷」）；最後最多一個需要使用者決定的問題
- 失敗或跳過的步驟照實說

## 程式
- `src/aslcv/`：keypoints（MediaPipe）、preprocess（特徵，最終用 `a2d`）、augment、data（詞表 DEMO30）、models（GRU、Transformer）、live（錄影／demo 共用）、sentence（LLM 規則與檢查）
- `scripts/`：各實驗與工具，每支檔案開頭有用途說明
- commit 訊息結尾加 Co-Authored-By 行（依 Claude Code 的設定）
