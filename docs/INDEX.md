# 文件索引

更新：2026-12-04。給組員與 Claude（含 Claude Design 做報告／簡報時）找文件用。
**要做期末報告或簡報，先讀 [`docs/report_draft.md`](report_draft.md)**；數字與決策有疑問時以 [`STATUS.md`](../STATUS.md) 為準。

## 先讀這幾份

| 文件 | 用途 | 狀態 |
|---|---|---|
| [`docs/report_draft.md`](report_draft.md) | **期末報告草稿**：摘要、資料、方法、實驗設計、辨識結果、webcam session B、MS-ASL、限制 | 前半完成（C1）；後半（手勢、一步 vs 兩步、LLM 正式評估、demo）待 C4 |
| [`docs/report_materials.md`](report_materials.md) | **12/04 之後的新結果整理**（詞彙規模、速度、YOLO 人工真值、v2-2000、v2-MSASL、手勢、lattice）：寫報告後半用 | 2026-12-21 |
| [`STATUS.md`](../STATUS.md) | 完整進度、所有實驗結果、每個決定的理由與時間；**結論以這份為準** | 持續更新 |
| [`README.md`](../README.md) | 專題介紹（依 10/16 proposal 改寫）、結果摘要、分工與待辦 | 持續更新 |
| [`CLAUDE.md`](../CLAUDE.md) | 給 Claude Code 的規則：環境、資料授權、凍結規則、回報方式 | |

報告繳交日：**2026-12-24**。

## 報告各章節對應的來源

| 報告內容 | 草稿位置 | STATUS.md 原始章節 |
|---|---|---|
| 資料（WLASL、webcam、MS-ASL） | 第 3 節 | 「Pilot 數字」「30 詞干擾詞的挑法」「Webcam 集的性質與資料角色」「MS-ASL 外部測試：事先登記」 |
| 方法（關鍵點、前處理、模型、預訓練） | 第 4 節 | 「3D 特徵的定義與限制」「Transformer」「預訓練結果」「凍結點」 |
| 交叉驗證結果、分類器比較 | 第 6.1～6.6 節 | 「3D 收尾」「分類器最終比較」「GRU + Transformer 機率平均」「錯誤分析」 |
| webcam session A／B | 第 6.7 節 | 「Webcam session A 評估」「Webcam session B：最終測試」「最終測試的信賴區間」 |
| MS-ASL 外部測試 | 第 6.8 節 | 「MS-ASL 外部測試」→「結果」 |
| 手勢操作、自動切段 | 待 C4 | 「A1 手勢操作」「A1-2 自動切段」；另見 [`docs/gesture_report.md`](gesture_report.md) |
| LLM 組句 | 待 C4 | 「LLM 模型比較的決策規則」「§7.2 評估集鎖定」「dev 集比較結果」 |

## docs/ 其他檔案

| 檔案 | 用途 | 注意 |
|---|---|---|
| [`gesture_report.md`](gesture_report.md) | A1 手勢操作的實作與誤觸率、自動切段結果（2026-12-01） | 報告後半的素材 |
| [`gesture_recording_guide.md`](gesture_recording_guide.md) | 控制手勢錄製步驟（筆電） | |
| [`recording_guide.md`](recording_guide.md) | 組員錄 webcam 測試集的步驟 | |
| [`reference_choices.csv`](reference_choices.csv) | 人工挑選的參考影片與理由 | 凍結點的一部分，不可改 |
| [`llm_dev_set.csv`](llm_dev_set.csv) | LLM dev 集（20 句），prompt 只能依這份調整 | |
| [`llm_dev_judge_en.csv`](llm_dev_judge_en.csv)、[`llm_dev_judge_zh.csv`](llm_dev_judge_zh.csv) | dev 集的英文／繁中判分 | |
| [`llm_air_judge.csv`](llm_air_judge.csv) | 筆電 qwen3.5:4b 輸出的判分表（S1，2026-12-04 填完） | |
| [`llm_eval_set.csv`](llm_eval_set.csv) | §7.2 正式評估集（30 組），以 sha256 鎖定 | **正式評估前任何模型都不可跑** |
| [`crowd_summary.md`](crowd_summary.md) | **補充資料蒐集辦法（手機錄製網頁）**：流程、截圖、隱私設計、驗證到哪裡、限制；給報告與簡報引用 | 2026-12-22 |
| [`crowd_browser_demo.md`](crowd_browser_demo.md) | 在自己電腦上展示手機錄製網頁，含可直接貼給瀏覽器版 Claude 的 prompt | 2026-12-22 |
| [`crowd_guide.md`](crowd_guide.md) | 手機錄製試辦版的操作說明（開伺服器、錄製、審核、訓練候選模型） | 報告之外的試辦；規則見 STATUS.md「手機錄製試辦版：事先登記」 |
| [`crowd_package_readme.md`](crowd_package_readme.md) | 給組員的錄製網頁最小可執行包（`asl_crowd_demo.zip`）的 README：使用規則、啟動、手機錄製、上傳流程、審核 | 2026-12-23；包的內容與重新打包注意事項見文件開頭 |
| [`llm_eval_sequences.csv`](llm_eval_sequences.csv) | 早期的評估詞序列（5 句 demo） | 舊檔，正式評估用 `llm_eval_set.csv` |

## 還沒合併進 master 的分支（2026-12-04）

| 分支 | 內容 |
|---|---|
| `claude/eager-goldberg-rjgufn` | S1 筆電 LLM 判分結果（意思對 20/20，566c21e 成立）、S2 demo 預設改 qwen3.5:4b + 改良 prompt；接在 `claude/gesture-g1-plan` 之後並已合併 master，**合併這一條即可**（gesture-g1-plan 會一起進去） |
| `claude/gesture-g1-plan` | 一步／兩步確認、握拳、X1／X2／X7／X8 的登記與結果（含筆電 LLM 延遲）、G1 錄製紀錄、`docs/llm_air_judge.csv`（筆電輸出判分表） |
| `claude/blissful-fermat-hx4dad` | README 的 MS-ASL 段落；內容已包含在 `claude/ms-asl-evaluation-setup-36k8m7`，不需要再合併 |

## 不在 git 裡的東西

`data/`、`models/`、`outputs/` 只在伺服器（cguhpc2 的 `/home/chuyi/cv_project`）與筆電；依資料授權**永遠不進 git、不上傳外部服務**。
報告與簡報只能引用彙總數字，不可放影片、關鍵點或有人臉的畫面截圖（使用前先問組員）。
