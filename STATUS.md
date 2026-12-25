# cv_project 現況

基於關鍵點的 ASL 孤立詞辨識與 LLM 組句（電腦視覺期末專題）
更新時間：2026-09-27 13:35　最新 commit：`093f086`（僅本機 git，沒有遠端）
講解文件（給組員）：https://claude.ai/artifact/CZzV5sLUv8wtgKYPGiEjeN（需先從 Share 分享）
**期末報告草稿：`docs/report_draft.md`；文件索引：`docs/INDEX.md`（2026-12-04 新增）。做報告或簡報先讀這兩份。**

## 命名對照（2026-12-20 加；之後一律用這兩個名稱）

現在有兩個不同的「v2」，容易混淆：

| 名稱 | 是什麼 | 相關段落 |
|---|---|---|
| **v2-2000** | 2000 詞模型（WLASL 全部詞，詞彙規模實驗訓練的模型），與它的 webcam 隨機 50 詞驗證；demo 用 `--model-set v2` | 「v2-A 詞彙規模」「v2 webcam 驗證：事先登記」 |
| **v2-MSASL** | 加入 MS-ASL 訓練資料的 30 詞候選模型（設定與 v1 相同，只多了資料） | 「MS-ASL 資料擴充（30 詞）：事先登記」與其結果 |

- **v1** = 9/27 凍結的部署模型（30 詞），demo 預設用它；v2-2000、v2-MSASL 都不改 v1
- 舊段落的文字是歷史紀錄，**沒有改寫**；只在上表兩個主要段落的標題後面加了括號標示

## 一句話現況

Transformer 比劃者獨立預訓練進行中（約 14:30 完成，接著微調與巢狀選模）；RF/SVM（a2d 特徵）已完成；錄製工具、部署模型、webcam 評估與延遲腳本已就緒，等筆電上錄製。GRU 正式成績（固定 a2d）：30 詞 75.8 ± 0.3%、100 詞 66.5 ± 0.5%。

## 程式架構

```
cv_project/
├── src/aslcv/                  （keypoints.py 的 Extractor 與 preprocess.py 訓練、demo 共用）
│   ├── keypoints.py            ✅ 抽取核心（見上）
│   ├── preprocess.py           ✅ 裁休息幀、長寬比校正、肩中心/肩寬正規化、補值、依時間重取樣（L=32）
│   │                              🆕 Pose 點組合（upper9 / arms6）、手形特徵（hand_local）
│   ├── augment.py              🆕 ✅ 資料增強：左右鏡像、旋轉/縮放/錯切、時間裁切與抽幀、雜訊、模擬漏抓
│   ├── data.py                 ✅ 載入資料集、DEMO30 詞表（20 個干擾詞為暫定）、signer 分組 k-fold、官方切分
│   │                              🆕 load_augmented：每支影片預先產生 k 個增強版本
│   └── models.py               ✅ RF、SVM、雙向 GRU，統一 fit/scores 介面；🆕 GRU 可吃增強版本
├── scripts/
│   ├── extract_keypoints.py    ✅ 平行抽取影片關鍵點，可中斷後續跑
│   ├── detection_report.py     ✅ 各影片、各詞的偵測率報告
│   ├── baseline_cv.py          ✅ 基線實驗網格，結果逐列寫入，可續跑
│   ├── improve_cv.py           ✅ 改進實驗，每個設定一個 csv，可平行、可續跑；含預訓練微調設定
│   ├── pretrain.py             🆕 ✅ 在 WLASL100 以外的詞上預訓練；--strict = 每折排除測試比劃者
│   ├── run_pretrain_pipeline.sh  🆕 ✅ 等抽取完 → 預訓練 → 微調 → 彙整
│   ├── run_strict_pipeline.sh    🆕 ✅ 比劃者獨立版的預訓練 → 微調 → 彙整
│   ├── run_tune_pipeline.sh      🆕 ✅ 預訓練調參（GRU 大小 × 訓練長度）→ 微調 → 逐詞分析
│   ├── analyze_preds.py        🆕 ✅ 逐詞準確率、最常被搞混的詞對
│   └── webcam_record.py        🆕 🚧 筆電 webcam 錄製工具（已寫好，尚未在筆電上測試）
├── models/mediapipe/           ✅ 固定版本的 .task 模型檔（筆電必須用同一份）
├── models/pretrain/            🆕 預訓練權重（不進 git）：一般版 1 個；strict/ 與 strict_<設定>/ 各 10 個
├── data/                       （不進 git）
│   ├── keypoints/              581 MB，11,880 個 .npz（WLASL100 的 1,007 支 + 預訓練用的 10,873 支）
│   ├── samples/                範例影片（10 個 demo 核心詞各 1 支）
│   │   ├── original/           原始影片
│   │   ├── overlay/            疊上 MediaPipe 關鍵點（橘黃 = Left slot、藍 = Right slot、灰 = 上半身）
│   │   └── samples.csv         每支的詞、signer、解析度、偵測率
│   ├── meta/
│   │   ├── WLASL_v0.3.json     官方標註
│   │   ├── wlasl100.csv        2,038 列：video_id、詞、label、切分、signer_id、in_hf
│   │   ├── wlasl2000_hf.csv    已下載的 11,880 支（含 in_wlasl100 欄）
│   │   ├── wlasl*_videos*.txt  抽取用影片清單
│   │   ├── missing.txt         🆕 缺失影片 ID（WLASL2000，9,203 支），上傳 Google Form 用
│   │   └── missing_wlasl100.txt  🆕 只有 WLASL100 的缺失（1,031 支）
│   └── raw/hf_wlasl/           5.1 GB 原始影片（未打包，取得方式見下）
├── outputs/                    偵測率報告、baseline_*.csv；improve/<設定>.csv、improve/logs/
│                                  improve/preds/（逐支影片預測）、improve/analysis/（逐詞分析）、improve/archive/
├── requirements.txt            鎖定版本（伺服器）
├── requirements-laptop.txt     🆕 筆電用（有視窗的 OpenCV、一般版 torch）
└── STATUS.md                   本檔
```

### `.npz` 格式（每支影片一個）

| 欄位 | 形狀 | 說明 |
|---|---|---|
| `hands` | (T, 2, 21, 3) | slot 0 = MediaPipe 標為 Left 的手，slot 1 = Right；x、y 為影像正規化座標；沒偵測到為 NaN |
| `hand_score` | (T, 2) | handedness 信心，沒偵測到為 0 |
| `pose` | (T, 33, 4) | x、y、z、visibility；沒偵測到為 NaN |
| `fps` | 純量 | 影片幀率 |
| `size` | (2,) | 寬、高 |

讀取：`z = np.load("data/keypoints/<video_id>.npz")`；label、切分、signer 請用 `video_id` 對照 `data/meta/wlasl100.csv`。

## 執行環境

- 主機：cguhpc2（AMD EPYC 48 核、188 GB RAM、RTX 4000 Ada 20GB；另有一張 T400 被系統程式佔用，請設 `CUDA_VISIBLE_DEVICES=0`）
- conda 環境 `aslcv`：Python 3.11、mediapipe 1.0.1、torch 2.14 (cu126)，其他套件見 `requirements.txt`
- 筆電（Mac Apple Silicon）請裝相同版本的 mediapipe 1.0.1；torch 裝一般版即可

## Pilot 數字（2026-09-24）

- 1,007 支影片、65,342 幀；抽取 16 worker 約 4 分鐘
- 至少偵測到一隻手：66%（各影片平均）；兩隻手都偵測到：27%；Pose：99.7%
- 漏抓集中在影片頭尾的休息幀：依時間十等分為 0.26 → 0.46 → 0.77 → 0.93 → 0.97 → 0.97 → 0.89 → 0.68 → 0.43 → 0.26
- 官方 JSON 對這 1,007 支都是 `frame_start=1, frame_end=-1`，需自行依手的出現區段裁掉休息幀
- 比劃者 64 人，前 5 人佔 43%（signer 11 一人 163 支），GroupKFold 各折會不平均
- 最難偵測的詞：city、purple、pink、brown、eat、need（詳見 `outputs/detection_per_gloss.csv`）

## 基線結果（signer 分組 5-fold，top-1 / top-3 %）

| 詞彙 | 特徵 | 正規化 | GRU | RF | SVM |
|---|---|---|---|---|---|
| 全 100 詞 | Hands | 開 | **56.9** / 73.0 | 39.8 / 61.3 | 31.0 / 48.5 |
| 全 100 詞 | Hands+Pose | 開 | 47.8 / 66.8 | 39.6 / 61.0 | 29.3 / 45.4 |
| 30 詞 | Hands | 開 | **69.7** / 83.6 | 51.8 / 71.8 | 43.6 / 64.5 |
| 30 詞 | Hands+Pose | 開 | 58.0 / 77.7 | 53.3 / 73.3 | 41.2 / 63.3 |

- 正規化關掉時每個組合都變差：RF 掉 16~18 點、SVM 掉 10~13 點、GRU 掉 1~9 點；各折標準差約 4~10 點
- 加 Pose 反而讓 GRU 變差，原因未確認（推測是臉部點帶入比劃者特徵）
- 官方切分（僅供參考）：全 100 詞 GRU 61~63%
- 左右手 slot 依 MediaPipe 的 handedness 標籤；MediaPipe 假設輸入是翻轉過的自拍畫面，而 WLASL 與 webcam 原始畫面都沒翻，所以標籤不一定等於比劃者真正的左右手。重點是兩邊一致：送進 MediaPipe 與存檔的畫面都不可翻轉，只有預覽可以（2026-09-27 已驗證錄製工具符合）

## 改進實驗（GRU、正規化開、signer 分組 5-fold × 3 seed）

| 設定 | 說明 | top-1 | top-3 |
|---|---|---|---|
| A_local | Hands + 手形特徵 | **69.0** ± 0.7 | 83.2 |
| A | Hands（基線，重跑 3 seed） | 68.0 ± 0.8 | 83.3 |
| A_local_aug | Hands + 手形 + 增強 | 67.7 ± 1.3 | 83.9 |
| Barms_local_aug | Hands + 肩肘腕 + 手形 + 增強 | 66.7 ± 1.2 | 83.6 |
| A_aug | Hands + 增強 | 66.6 ± 0.4 | **84.7** |
| Bupper_local_aug | Hands + 含臉部 Pose + 手形 + 增強 | 65.9 ± 0.5 | 84.3 |
| Barms | Hands + 肩肘腕 | 63.7 ± 1.6 | 81.1 |

± 為 3 個 seed 的標準差。上表為 30 詞；全 100 詞如下：

| 設定 | top-1 | top-3 |
|---|---|---|
| A_local_aug | **59.0** ± 1.8 | 76.7 |
| A_aug | 58.4 ± 1.2 | 76.7 |
| Bupper_local_aug | 57.9 ± 0.3 | **76.8** |
| A_local | 57.8 ± 0.7 | 74.6 |
| Barms_local_aug | 57.7 ± 0.3 | 76.5 |
| A | 57.2 ± 2.0 | 73.8 |
| Barms | 52.6 ± 0.1 | 70.3 |

完整數字：`outputs/improve/summary.csv`

- 只用肩肘腕（63.7）比含臉部點的舊版 B（58.0）好，臉部點確實有害，但 Pose 整體仍不如只用手
- 30 詞：增強讓 top-3 小幅上升、top-1 小幅下降；手形特徵差異在 seed 誤差內
- 全 100 詞：增強有效（top-1 +1~2、top-3 +3）；加了增強後 Pose 不再扣分
- 所有改進的幅度都小，推測瓶頸是資料量（每詞 3~16 支、64 位比劃者）

## 預訓練結果（GRU、雙手 + 手形 + 增強，signer 分組 5-fold × 3 seed）

| 設定 | 100 詞 top-1 | 100 詞 top-3 | 30 詞 top-1 | 30 詞 top-3 |
|---|---|---|---|---|
| 從頭訓練（A_local_aug） | 59.0 ± 1.8 | 76.7 | 67.7 ± 1.3 | 83.9 |
| 一般版預訓練（A_local_aug_pt，encoder 0.3 倍學習率） | 68.3 ± 0.6 | 83.7 | 75.1 ± 0.5 | 90.2 |
| 一般版預訓練（A_local_aug_pt_full，相同學習率） | 67.5 ± 0.3 | 83.0 | 74.8 ± 1.0 | 89.6 |
| 比劃者獨立版，GRU 128、預訓練 60 epoch（A_local_aug_pt_strict） | 61.6 ± 0.5 | 79.5 | 72.1 ± 0.8 | 88.6 |
| 比劃者獨立版，GRU 128、150 epoch（_h128e150） | 62.3 ± 0.2 | 79.5 | 70.5 ± 0.9 | 87.7 |
| **比劃者獨立版，GRU 256、60 epoch（_h256e60），目前最好** | **65.1** ± 0.6 | **81.1** | **74.8** ± 0.9 | **89.3** |
| 比劃者獨立版，GRU 256、150 epoch（_h256e150） | 63.1 ± 1.0 | 81.0 | 72.0 ± 1.0 | 89.2 |

- 預訓練池：10,873 支、1,892 詞、77 位比劃者；一般版驗證 top-1 23.8%、top-5 56.6%，訓練 26 秒
- 一般版的測試影片 99~100% 其比劃者出現在預訓練資料（比別的詞）→ 成績偏高；strict 版每折排除測試比劃者重新預訓練（10 個模型，各約 20 秒）
- strict 版的預訓練資料少了 12~28%，「認得這個人」與「資料變少」兩個因素無法完全分開
- 調參：GRU 256 比 128 好（100 詞 +3.5、30 詞 +2.7）；預訓練 150 epoch 反而比 60 差（推測太貼合預訓練的詞）
- 重跑原設定得到完全相同的數字，實驗可重現（舊結果保留在 `outputs/improve/archive/`）
- 30 詞最好 74.8% / 89.3%，距 75% / 90% 只差 0.2 / 0.7 點，在 seed 誤差（±0.9）內

## 逐詞分析（A_local_aug_pt_strict_h256e60，30 詞）

- 核心詞平均 top-1 69.2%、top-3 83.4%；干擾詞 78.4%、92.7% → demo 句子用的詞反而最難
- 核心詞 top-1：pizza 33%、what 50%、need 56%、go 67%、mother 73%、want 74%、doctor 80%、school 85%、like 87%、who 88%
- 常見混淆：want→what（26%）、tell→who（30%）、pizza→candy / yes（各 17%）、what→before（19%）
- 5 個 demo 句子全部認對（各詞相乘）：只看第一名 21~50%；每詞都在前三名 52~69% → 要重選句子並走前三名 + LLM 模式
- 完整結果：`outputs/improve/analysis/`

## 各階段進度

| 階段 | 狀態 |
|---|---|
| 環境與資料下載 | ✅ 完成 |
| 關鍵點抽取（Hands + Pose） | ✅ 1,007 / 1,007 |
| 偵測率 pilot | ✅ 完成 |
| 前處理（肩寬正規化、裁掉休息幀、補值、依時間重取樣） | ✅ 完成 |
| 30 詞 demo 子集選詞（20 個干擾詞） | 🚧 暫定版，見 `src/aslcv/data.py` |
| 分類器基線（RF/SVM、GRU）+ signer 分組 CV | ✅ 完成（144 組） |
| 資料增強、手形特徵、Pose 扣分原因 | ✅ 完成 |
| WLASL2000 關鍵點抽取（預訓練用） | ✅ 10,873 / 10,873 |
| 預訓練 + 微調（一般版、比劃者獨立版、調參） | ✅ 完成 |
| 錯誤分析 | ✅ 逐詞準確率、混淆矩陣圖、ASL-LEX 對照；疑問詞（皺眉）假說只記錄未驗證 |
| 3D 消融（2×2、手腕深度、掌寬、診斷圖）+ 巢狀選模 | ✅ 收尾：只有手指角度穩定有幫助；GRU 正式成績固定 a2d |
| 缺失影片清單（Google Form） | ✅ 已產生 `data/meta/missing.txt`，待上傳 |
| Transformer（Roh et al. 2024 架構） | 🚧 預訓練中 |
| GRU 不預訓練（分開模型與預訓練的貢獻） | 🚧 執行中 |
| RF（a2d）/ SVM（a2d，內層驗證選 C、gamma） | RF ✅；SVM 🚧 重跑中 |
| LLM 組句：挑詞模擬（v1、v2） | ✅ 用真實辨識預測模擬 5 個 demo 句子 × 40 次：LLM 自己挑詞不會比辨識第一名準（最好 32~36% vs 36%），造句這一步可靠（95~99% 合規） |
| LLM 組句：demo 流程 | ✅ `scripts/demo.py` 已寫（見「Demo 設計」）：詞由辨識 + 比劃者按 1/2/3 確認，LLM 只造句；畫面標出改選的詞、顯示第一名猜對幾次；待筆電實測 |
| LLM 造句規則（README §7.1） | ✅ `src/aslcv/sentence.py`：可補主詞、時態、冠詞、介係詞、助動詞，接受詞形變化；5 句 demo × 3 模型全部通過（1 次重試），What do you want?、Who is going to school? 不會被擋；已知限制：擋不住語氣改變（NEED DOCTOR → Do you need a doctor?） |
| LLM 組句：README §7.2 評估（30 組手寫詞序列 + 參考句；詞涵蓋率、內容詞違規率、人工通順度 1~5；top-1 vs top-3 A/B） | ⏳ 未做 |
| LLM 模型試比（§7.4：Gemma 3 4B、Qwen2.5-7B、Qwen3.5-9B；zh-TW 正確性；筆電每句 ≤ 3 秒） | ⏳ 未做（模擬只用了伺服器現有的 qwen2:7b、mistral:7b、qwen2.5:14b） |
| webcam 錄製（session A） | 🚧 工具就緒並已驗證畫面未翻轉；待筆電錄 30 詞 × 5 次 |
| demo 程式 | ⏳ 未開始（需在筆電上做，伺服器沒有攝影機） |

## Git 狀態

- 分支 `master`；GitHub 私人 repo 待建立（SSH 金鑰 chlono17 已可連線）
- 最近 commit：`005b08b` Pretraining tuning + per-gloss analysis；`98633a1` Ignore pretrained checkpoints；`7f3857f` Strict pretraining；`f8d812e` WLASL2000 pretraining + webcam recorder（共 8 個）
- 未 commit：只有 `STATUS.md`（檢查用，不 commit）

## 取得原始影片（未包含在壓縮檔中）

```python
from huggingface_hub import snapshot_download
snapshot_download("Voxel51/WLASL", repo_type="dataset", local_dir="data/raw/hf_wlasl",
                  ignore_patterns=["frames.json", "*.gif"])
```

WLASL 授權為 C-UDA，僅限學術用途，請勿分享到專案成員以外。

## LLM 組句模擬（2026-09-26，`scripts/llm_sim.py`，結果在 `outputs/llm_sim/`）

5 個 demo 句子 × 40 次，候選來自 A_local_aug_pt_strict_h256e60 的真實測試預測（只給排序、沒給信心分數）：

| 模型 | 只用第一名整句全對 | 上限（正確詞都在前三名） | LLM 從前三名挑，整句全對 | 重試率 | 自己加內容詞 |
|---|---|---|---|---|---|
| qwen2:7b | 36% | 63% | 17% | 28% | 48% |
| mistral:7b-instruct | 36% | 63% | 18% | 77% | 14% |
| qwen2.5:14b | 36% | 63% | 17% | 24% | 37% |

- 讓 LLM 自由從前三名挑，反而比只用第一名差一半；第一名本來就對時，LLM 只保留 25~38%
- 典型錯誤：把 WANT 換成 WHAT 以造出問句、加入沒比的詞（dinner、dog）
- 結論：不能讓 LLM 自己挑詞；要改成「辨識分數 + 語言模型分數」的組合，或由使用者從前三名點選

## LLM 組句模擬 v2（2026-09-26，`scripts/llm_sim2.py`，結果 `outputs/llm_sim/v2_*`）

修正 v1：中性提示詞、挑詞與造句拆成兩步、可選擇附上辨識機率。同一批 200 次試驗（5 句 × 40）。

| 模型 | 只給排序 | 附機率 | 附機率時保留正確第一名 | 修正第 2、3 名 |
|---|---|---|---|---|
| qwen2:7b | 2% | 32% | 89% | 15% |
| mistral:7b-instruct | 3% | 10% | 45% | 25% |
| qwen2.5:14b | 6% | 28% | 81% | 35% |
| （參考）只用第一名 | 36% | | | |
| （參考）上限 | 63% | | | |

- 信心分數是關鍵（沒給分數時 LLM 幾乎不理排序）；提示詞與格式修正後，無效回覆降到 0~23%
- 只在第一名機率 < 0.2~0.5 時才讓 LLM 挑：36~37%，與只用第一名相同 → LLM 修對的和改錯的一樣多
- 造句這一步表現好：95~99% 合規，自己加詞表詞 1~10%，每句 0.4~0.8 秒（伺服器 GPU）
- 結論：語言上下文無法分辨這些候選（例如 WANT／WHAT 都通順），LLM 只適合造句；挑詞交給辨識第一名 + 使用者點選

## 錯誤分析（2026-09-26，`scripts/error_analysis.py`）

- 混淆矩陣：`outputs/figures/confusion_demo30.png`；詞對與 ASL-LEX 特徵：`outputs/error_analysis/pairs_*.csv`
- ASL-LEX 2.0（`data/meta/asllex/`，CC BY-NC）：30 詞全部對到條目，其中 11 個用第一個變體；100 詞對到 98 個（forget、short 沒有）
- 30 詞最常混淆的 20 組詞對，特徵相同的比例（對照：所有詞對隨機配對）：主要位置 50%（31%）、動作 62%（47%）、單雙手類型 50%（40%）、手形 15%（5%）
- 解讀：模型靠「手在哪、怎麼動」分詞，手形細節分得差；TELL／WHO 只差拇指（1 vs L 手形）
- 更正（2026-09-26）：WANT／WHAT 在 ASL-LEX 這 5 個欄位相同，但 Movement 欄位只記路徑形狀（Straight），不記方向。實際上 WANT 是往身體拉回＋手指彎成爪形，WHAT 是往前、往兩側＋疑問表情，移動方向不同；WANT 的「拉回」主要在深度方向，2D 座標看不清楚 → 這是 3D 消融 (b) 要驗證的
- 限制：只有 20 組詞對、11 個詞用變體對應、很多動作欄位是空值

## 3D 消融 + 巢狀選模 + 官方切分（2026-09-26，`scripts/ablation3d.py`，結果 `outputs/ablation3d/summary_*.csv`）

特徵（皆以 2D 雙手+手形為底，比劃者獨立預訓練，5 折 × 3 seed，% mean ± sd）：

| 特徵 | 100 詞 h128 | 100 詞 h256 | 30 詞 h128 | 30 詞 h256 |
|---|---|---|---|---|
| 2D | 61.6 ± 0.5 | 65.1 ± 0.6 | 72.1 ± 0.8 | 74.8 ± 0.9 |
| +a 手指角度＋掌心法向量（含 z） | 66.1 ± 0.6 | 66.8 ± 0.4 | 74.3 ± 0.9 | 76.5 ± 0.8 |
| +a 對照：同樣角度但 z=0 | — | 67.6 ± 0.3 | — | 77.1 ± 0.0 |
| +b 手腕相對肩膀的深度 | 61.4 ± 0.6 | 64.4 ± 0.8 | 72.5 ± 0.2 | 72.9 ± 0.4 |
| +a+b | 66.1 ± 0.1 | 68.9 ± 0.2 | 75.5 ± 0.7 | 79.1 ± 2.4 |

- 巢狀選模（內層驗證選設定、外層測試報告）：100 詞 66.6 ± 0.6（top-3 83.6）；30 詞 76.8 ± 1.9（top-3 91.7）；多半選到 ab
- 官方切分（HF 副本 test 只有 100 支）：100 詞最高 73.0 ± 1.0（ab h256），2D h256 72.7 ± 1.2
- 詞對錯誤（每 seed）：shirt→thursday 4.0 → 0（有角度特徵就消失）；want→what 2.3~4.3，各組都沒改善
- 限制：內層驗證的比劃者有出現在預訓練資料；ab 的提升無法歸因（b 單獨無效、a 的 z 無貢獻，缺 a2d+b 對照）

### 3D 特徵的定義與限制（2026-09-27 補充）

- 手指角度：每根手指「手腕→MCP→PIP→DIP→指尖」鏈上中間 3 個關節的夾角（arccos 後 ÷ π），每手 15 個
- 掌心法向量：外積 (p5 − p0) × (p17 − p0)，正規化成單位向量（p0 手腕、p5 食指 MCP、p17 小指 MCP），不是平面擬合
- **z = 0 時（a2d、a2db、a2dp）**：兩個向量都在影像平面上，外積只剩 z 分量 → 法向量恆為 (0, 0, ±1)，只剩 1 位元資訊：
  食指和小指在影像上的左右順序（手掌朝鏡頭或背向鏡頭，搭配左右手）；手指角度則變成投影到影像平面的 2D 角度
- 有 z 時用 MediaPipe normalized z（相對手腕的深度、與 x 同尺度）；world landmarks 沒有存，這輪不重抽
- 手腕深度 (b)：(Pose 手腕 z − 兩肩 z 平均) × 寬高比 ÷ 肩寬
- 掌寬：|p5 − p17|（2D，已以肩寬為單位）；手指彎曲不影響，手掌轉向時變窄

### 30 詞干擾詞的挑法

- 2026-09-24 與基線一起定下（commit d18e943），當時還沒有任何辨識結果
- 依據：提案候選詞中影片數 ≥ 7 的，加上 WLASL100 裡影片數與比劃者人數最多、可用於造句的詞；偵測率有看過但未作為條件
- 沒有依辨識結果挑，但挑的是影片最多的詞 → 30 詞的數字會比隨機 30 詞偏樂觀
- 逐詞分析建議換掉 PIZZA 等難認的詞，目前**尚未更換**；若之後依辨識結果換詞，報告需註明

### 官方切分的文獻對照（WLASL100 top-1，均為官方切分）

| 方法 | top-1 | 備註 |
|---|---|---|
| Pose-GRU（WLASL 論文） | 46.5% | |
| Pose-TGCN（WLASL 論文） | 55.4% | |
| SPOTER（2022） | 63.2% | |
| Roh 等人 2024（MediaPipe Holistic + Transformer） | 76% → 83% | 加正規化與增強後 83% |
| 本專題（GRU，a+b，h256） | 73.0 ± 1.0% | test 只有 HF 副本的 100 支（官方 258 支）；訓練只有 907 支；**多用了其他 1,892 詞、10,873 支影片的預訓練**，文獻方法未必有 |

### 錯誤分析假說（只記錄，未驗證）

- 3D 特徵後仍剩下的兩組主要混淆 WANT→WHAT、TELL→WHO，被猜成的都是疑問詞（WHAT、WHO）
- ASL 的 wh 疑問詞通常搭配皺眉等臉部標記；目前特徵完全不含臉，可能是模型只能靠手、分不開的原因之一

### 3D 收尾：2×2 + 掌寬 + 配對比較（2026-09-27，`outputs/ablation3d/summary_paired.csv`）

配對比較 = 同一（外層折、seed）兩設定 top-1 相減，15 組中幾組變好、平均差（點）。GRU 256：

| 比較 | 100 詞 變好 / 平均差 | 30 詞 變好 / 平均差 |
|---|---|---|
| 2D → 加角度（z=0） | 13/15，+2.5 | 11/15，+2.3 |
| 角度 z=0 → 有 z（無手腕深度） | 5/15，−0.8 | 5/15，−0.6 |
| 加手腕深度（角度 z=0） | 5/15，+0.3 | 7/15，+0.7 |
| 加手腕深度（角度有 z） | 11/15，+2.1 | 9/15，+2.6 |
| 角度（z=0）→ 再加掌寬 | 2/15，−1.6 | 6/15，−0.1 |

- 唯一穩定的進步是「手指角度」本身；z、手腕深度、掌寬都**沒有偵測到穩定的幫助**（ab 的組合效果只在有 z 時出現，z=0 時消失）
- 解讀限制：同一折的 3 個 seed 用同一批訓練／測試影片，彼此不獨立，真正獨立的只有 5 折；
  比差值標準差（2~5 點）更小的效果，這個設計分不出來 → 「沒偵測到」不等於「沒有效果」
- 診斷圖（`outputs/figures/depth_palm_diagnosis.png`）：手腕深度 AUC 0.56 / 0.67（分不開）；掌寬 AUC 0.81（WANT/WHAT）、0.72（TELL/WHO）；
  加入掌寬後，整體 top-1 與 WANT→WHAT 錯誤數都沒有改善
- WANT→WHAT、TELL→WHO 的錯誤數在所有設定都沒有下降；SHIRT→THURSDAY 加角度後 4.0 → 0~0.7
- 觀察（數量小，只是觀察）：30 詞 GRU 256 加任何特徵後，WANT→WHAT 從 2.3 次／seed 增加到 3.3~4.0 次；
  兩個詞起手都是掌心朝上的 5 手形，角度特徵可能讓兩者更像
- 巢狀選模（候選含全部設定，a2d 對照組除外）：100 詞 66.6 ± 0.7（top-3 83.7）；30 詞 76.2 ± 1.3（top-3 91.4）
  - 每折選到的設定：「角度有 z + 手腕深度」(ab) 佔 30 詞 73%、100 詞 40%（15 組中）→ 因 ab 的效果不穩定，改成固定特徵
- **GRU 正式成績**：固定「2D + 角度（z=0）」(a2d)，只用內層驗證選 GRU 大小（128/256）：
  100 詞 66.5 ± 0.5（top-3 83.8）；30 詞 75.8 ± 0.3（top-3 92.9）。± 為 3 個 seed 的標準差
- 限制：a2d 這組特徵本身是用 GRU 在同一批外層測試折上比較後選出來的（不是內層驗證選的），正式成績仍略偏樂觀；
  之後的 Transformer、RF/SVM 也沿用這組特徵，這個限制同樣適用
- 3D 到此收尾；不重抽 world landmarks

## Transformer（進行中，2026-09-27）

- 架構出處：Roh, Lee, Hwang, Cho & Park (2024), *Preprocessing Mediapipe Keypoints with Keypoint Reconstruction and
  Anchors for Isolated Sign Language Recognition*, LREC-COLING 2024 SLTAT Workshop, §4.3（https://aclanthology.org/2024.signlang-1.36.pdf）
- 照論文：只用 encoder、4 層 vanilla Transformer encoder、可學習的位置編碼、串接 class token、對 class token 接線性層
- 論文沒寫、事先固定（未調）：heads 4、前饋 4 × d_model、dropout 0.1、pre-LN、每幀一個 token；d_model ∈ {128, 256} 由內層驗證選
- 與論文不同：訓練沿用本專題 GRU 的設定（AdamW + OneCycle、label smoothing 0.1、微調 100 epoch、encoder 學習率 0.3 倍），
  學習率預訓練 1e-3、微調 5e-4；論文是 Adam、固定 1e-5、200 epoch、batch 4
- 特徵與流程與 GRU 相同：a2d（2D + 角度 z=0）、比劃者獨立預訓練（1,892 詞）、同一套巢狀選模與 5 折配對比較
- RF/SVM 用同一組 a2d 特徵重跑（`scripts/rfsvm_a2d.py`，無預訓練、無增強）

## 錄製與 webcam 評估工具（2026-09-27）

- 共用模組 `src/aslcv/live.py`：攝影機 + MediaPipe、Segment、存檔、鏡像預覽、播放參考影片（錄製與 demo 共用）
- `scripts/webcam_record.py`：每個詞先播 `data/reference/<gloss>.mp4`，空白鍵開始/結束，p 重播、r 重錄、n 跳過、q 離開
- `scripts/make_reference.py`：每詞挑一支參考影片（寬 ≥ 480 優先、偵測率最高；只看畫質與偵測率），清單 `data/reference/reference.csv`
- `scripts/train_final.py` → `models/final/gru_demo30_a2d.pt`：30 詞全部影片、a2d、GRU 256（內層驗證平均 71.5% > 128 的 70.8%）、一般版預訓練
  → 看過全部 WLASL 影片，只能用自錄資料評估
- `scripts/webcam_eval.py`：評估 `data/webcam/<signer>/session<k>/*.npz`，輸出 `outputs/webcam/`
- `scripts/bench_latency.py`：每個詞推論一次的延遲（preprocess + 分類器，CPU / MPS）與 MediaPipe 每幀時間
  - 伺服器 CPU（4 執行緒，共用主機，僅供參考）：preprocess 1.8 ms；GRU 256 5.8 ms；Transformer 128 1.6 ms、256 3.0 ms；MediaPipe 每幀 80 ms

### RF/SVM（a2d 特徵，signer 5 折 × 3 seed；官方切分）

| 模型 | 30 詞 5 折 | 30 詞官方 | 100 詞 5 折 | 100 詞官方 |
|---|---|---|---|---|
| RF | 70.0 ± 0.8 | 72.5 ± 3.4 | 58.1 ± 0.4 | 61.3 ± 1.2 |
| SVM | 58.0 | 61.8 | 47.2 | 52.0 |

## Demo 設計（2026-09-27 定案，程式尚未寫；共用 `src/aslcv/live.py`）

模擬顯示 LLM 自己從前三名挑詞不可靠（v1 17%、v2 最好 32%，都低於辨識第一名的 36%），所以**詞一律由辨識結果 + 比劃者確認決定，LLM 不挑詞**。

1. 比劃者按空白鍵開始／結束一個詞 → MediaPipe → preprocess → GRU → 前三名與機率
2. 畫面列出前三名：`1 WANT 62%　2 WHAT 20%　3 FAMILY 4%`
   - 一般模式：預設選第 1 名，比劃者按 Enter（或 1）確認；按 2 / 3 改選；按 r 重比這個詞
   - 退路模式（webcam 準確率不夠時）：一定要按 1 / 2 / 3 明確選一個才進下一個詞；三個都不對就按 r 重比
3. 全部詞確認後按 s → 把確認好的詞序列（例如 WANT PIZZA）送 LLM，只做造句（README §7.1）：可補主詞、時態、冠詞、
   介係詞、助動詞，接受詞形變化；不可換詞或加內容詞。程式逐字檢查，不合就重試一次，仍不合就直接顯示詞序列
   畫面：改選過的詞標橘色加 *，並顯示「第一名猜對 X / N」
4. 顯示英文句子（加分：繁體中文翻譯），同時保留確認過的詞序列，讓觀眾看得出哪部分是辨識、哪部分是 LLM 補的
5. 現場退路（提案 §8）：事先錄好的 demo 影片；重播模式（把存好的 .npz 餵進同一流程）

「前三名 + LLM」的意思因此改為：**前三名由比劃者確認，確認後才交給 LLM 造句**；不是讓 LLM 從前三名挑。

## 分類器最終比較（2026-09-27，`scripts/final_compare.py` → `outputs/final/compare_*.csv`）

同一組特徵 a2d、同一套 signer 5 折與巢狀流程（深度模型用內層驗證選大小）。% mean ± sd（3 seed）。

| 模型 | 30 詞 top-1 | 30 詞 top-3 | 100 詞 top-1 | 100 詞 top-3 | 官方 100 詞 | 微調每折秒數（100 詞） |
|---|---|---|---|---|---|---|
| GRU（預訓練） | 75.8 ± 0.3 | 92.9 | 66.5 ± 0.5 | 83.8 | 71.3 ± 0.6 | 20.9 |
| GRU（不預訓練） | 70.7 ± 1.6 | 87.5 | 61.9 ± 0.4 | 80.2 | 66.3 ± 1.2 | 27.1 |
| Transformer（預訓練，Roh 架構） | 76.9 ± 1.7 | 89.5 | **71.9** ± 1.1 | 85.3 | 69.0 ± 1.0 | 32.2 |
| RF | 70.0 ± 0.8 | 86.1 | 58.1 ± 0.4 | 75.2 | 61.3 ± 1.2 | 3.9 |
| SVM（內層選 C、gamma） | 62.7 | 82.1 | 49.8 | 66.4 | 55.0 | — |

5 折配對（每折取 3 seed 平均）。措辭（2026-09-27 改）：5/5 折同向 =「穩定較好」、4/5 =「多數折較好」、其餘 =「沒有一致的差異」；
5/5 時雙尾符號檢定 p ≈ 0.06，是 5 個獨立折能給的最強證據，很難用運氣解釋；4/5 時 p ≈ 0.38。

| 比較 | 30 詞：平均差、幾折同向 | 100 詞：平均差、幾折同向 |
|---|---|---|
| Transformer − GRU | +1.1，3/5 → 沒有一致的差異 | +5.4，5/5 → Transformer 穩定較好 |
| GRU − GRU 不預訓練（預訓練的貢獻） | +5.1，5/5 → 穩定較好 | +4.6，5/5 → 穩定較好 |
| GRU 不預訓練 − RF（模型的貢獻） | +0.8，3/5 → 沒有一致的差異 | +3.8，4/5 → 多數折較好 |
| GRU − RF | +5.9，4/5 → 多數折較好 | +8.4，4/5 → 多數折較好 |
| RF − SVM | +7.3，5/5 → 穩定較好 | +8.3，5/5 → 穩定較好 |
- 預訓練時間（每個模型、GPU 共用下）：GRU 256 約 41 秒；Transformer 128 約 53 秒、256 約 76 秒；每種設定 × 10 折模型
- SVM 輸入已標準化（StandardScaler 在訓練資料上 fit）；內層選到多為 C=100、gamma=0.1/特徵數；調參前 58.0 / 47.2
- 限制：特徵組合 a2d 是用 GRU 在同一批外層測試折上選出來的（對 GRU 有利）；Transformer 的論文未載超參數為事先固定；
  官方切分 test 只有 100 支，Transformer 在官方切分上反而略低於 GRU，屬這個小樣本的波動範圍
- 例（100 詞，h256）：PIZZA GRU 6% → TF 28%、DEAF 61% → 88%；但 PINK 85% → 44%、WANT 81% → 59%

## GRU + Transformer 機率平均、核心詞逐詞結果（2026-09-27，`scripts/ensemble_compare.py` → `outputs/final/ensemble_paired.csv`、`core_words.csv`）

- 機率重跑（`scripts/save_probs.py`）與原結果逐折核對，第一名完全一致
- 機率平均 = 兩者 softmax 相加除以 2（各自用巢狀選到的大小，不另外調權重）

| | 30 詞 top-1 | 100 詞 top-1 |
|---|---|---|
| GRU | 75.8 ± 0.3 | 66.5 ± 0.5 |
| Transformer | 76.9 ± 1.7 | 71.9 ± 1.1 |
| 機率平均 | 80.5 ± 0.4 | 73.6 ± 0.9 |

- 機率平均 − GRU：30 詞 +4.7、100 詞 +7.1，都是 5/5 → 機率平均穩定較好（p ≈ 0.06）
- 機率平均 − Transformer：30 詞 +3.6、100 詞 +1.7，都是 4/5 → 機率平均多數折較好（p ≈ 0.38）
- 核心詞（30 詞模型，top-1 / top-3 %）：GRU want 56/100、pizza 25/61、what 78/89、need 50/78、doctor 73/93、mother 85/97、like 90/100、who 71/93、go 69/73、school 78/96；
  Transformer 與機率平均見 `core_words.csv`（機率平均：want 70、pizza 36、need 67、doctor 87、school 89）
- 注意：這裡的 GRU 逐詞數字是巢狀選模版本，與之前「GRU 256 單一設定」的逐詞表（pizza 33%、want 74%…）不同，兩者都只有 6~15 支影片，單詞數字波動大

## Webcam 評估的決策規則（2026-09-27，在評估 session A 之前定下並 commit）

1. 模型：預設用 **GRU + Transformer 機率平均**；只有 webcam 上某個單一模型的 30 詞 top-1 比機率平均**高 5 點以上**才換成它
2. 門檻：30 詞 webcam top-1 **≥ 60%**。沒過 → 先看偵測失敗率（log.csv 的 hand_detect、各段偵測率）→ 再用 session A 微調、另錄 session B 測試
3. PIZZA、GO：webcam 5 次裡「前三名命中」**不到 3 次**，就把 demo 句子裡的這個詞換掉（換詞需在報告註明是依辨識結果）
4. 這些規則在看到 session A 結果之前寫定；評估時照規則判斷，不事後調整
5. 補充（2026-09-27，仍在評估前）：**主要結果用伺服器 mediapipe 1.0.1 從原始錄影 .mp4 重抽的關鍵點**，規則 1~3 只套用在主要結果；
   筆電版本改成錄完後用存下的影片在筆電上離線抽（`scripts/extract_webcam_local.py` → data/webcam_laptop/），另外比一次
   （`webcam_eval.py --source both`，並列出兩者第一名一致率）
6. 版本（2026-09-27）：筆電 mediapipe **1.0.0**、伺服器 **1.0.1**（兩邊用同一份 .task 模型檔）。
   訓練資料與主要結果都是伺服器 1.0.1 抽的，所以主要結果不受版本差影響；「即時 vs 重抽」的比較同時反映版本差與影片重新壓縮，無法分開
7. 錄製順序：5 輪，每輪 30 詞打亂（種子由 signer + session 決定，存成 order.csv）；**每一段開始前都自動播參考影片**（2026-09-27 改）

## PIZZA、GO 失敗影片調查（2026-09-27，`outputs/error_analysis/pizza_go_videos.csv`、`outputs/figures/contact_{pizza,go}.jpg`）

「所有模型、所有 seed 都不在前三名」= 30 詞 GRU/Transformer × 128/256 × 3 seed，共 12 次預測全部失敗。

- GO（15 支）：4 支全部失敗，**都是 signer 10**，兩手都偵測到的比例 0.00（單手）；縮圖看起來是單手在臉部附近，
  不像常見的雙手 GO；signer 10 另外 3 支雙手 GO 與其他 8 支都 12 次全在前三名 → 可能是變體或標註錯誤（未確認）
- PIZZA（12 支）：只有 42962 全部失敗，且**它正是錄製工具的參考影片**；另有 69431、42967 幾乎全失敗（8%）
  縮圖大致分兩群（嘴邊附近約 6 支、胸前約 6 支），兩群都有好有壞，看不出單一「正確」比法；42962 手的位置特別高、偏向肩膀
- 偵測失敗不是主因：全部失敗的影片手部偵測率 0.73~1.00
- 起訖幀：官方標註對這些影片都是整支影片；我們依「偵測到手」裁頭尾，手垂在腰邊但仍在畫面內時休息幀不會被裁掉
  （42962 首尾兩格就是）；很多認對的影片也有這個情況，不是 PIZZA/GO 特有
- 參考影片：GO 的 24946 是常見雙手比法；PIZZA 的 42962 不具代表性（當初依畫質與偵測率挑，不看比法）
- 以上比法判斷來自 200 px 縮圖，屬初步判讀，需懂 ASL 的人看影片確認

## 參考影片檢查（2026-09-27）

- PIZZA：`data/reference/pizza_grid.mp4` = 12 支 PIZZA 同時播放（4 × 3，只標影片編號、不標辨識結果、不畫骨架），
  由使用者依比法挑選參考影片（原參考 42962 在所有模型都不在前三名，當初依畫質與偵測率挑）
- 其他詞（`scripts/reference_outliers.py` → `outputs/error_analysis/reference_outliers.csv`）：只用關鍵點距離，不用辨識結果；
  距離 = a2d 特徵逐幀歐氏距離平均，並取「鏡像後」的較小值（左撇子）；離群分數 = 到同詞其他影片距離的中位數
  - **參考影片是同詞中最離群的**：SCHOOL（49597，z = 2.51）、HELP（27207，2.00）、LIKE（33270，1.78）、TIME（58499，1.11）
  - PIZZA 參考 42962 依關鍵點距離並不離群（12 支中第 5，z = 0.42）→ 它認不出來無法用「動作差很多」解釋
  - GO 最離群的是 24952（signer 10 的 4 支之一，z = 2.72），與失敗影片調查一致；GO 參考 24946 不離群（15 支中第 14）
  - 限制：每詞只有 6~16 支影片，高維距離的離群判斷只能當篩選，最後仍需人看

## GO 的 signer 10 影片（24960、24961、24962、24952）

- 主要結果照樣保留這 4 支（訓練與測試都用），報告中註明它們在所有模型都不在前三名、看起來是不同比法或標註錯誤
- **敏感度分析**（只在評估時排除這 4 支，模型仍用它們訓練；不是主要結果）：
  30 詞 GRU 75.8 → 76.7、Transformer 76.9 → 77.8、機率平均 80.5 → 81.5；100 詞各 +0.3 → 結論不變

## README §7.2 LLM 評估（準備中）

- `docs/llm_eval_sequences.csv`：詞序列 + 參考句（目前 5 句 demo，需補到 30 組）
- `scripts/llm_eval.py`：替每組 × 每個候選模型產生句子，輸出 `outputs/llm_eval/scoring_sheet.csv`
  - 自動欄位：句子、是否通過 §7.1 規則、重試次數、延遲、缺詞、多出的詞
  - 人工欄位：通順度（1~5）、**意思對不對**（對/錯；例：Mother is like pizza.、NEED DOCTOR → Do you need a doctor? 都算錯）、zh-TW
- demo 用的 LLM 選法：先比「意思對」的比例，再比通順度平均；且筆電每句 ≤ 3 秒

### 參考影片更換（2026-09-27，使用者依比法挑選，未看辨識結果；`docs/reference_choices.csv`）

| 詞 | 新參考 | 原參考 | 理由 |
|---|---|---|---|
| PIZZA | 42958 | 42962 | 12 支裡 7 支是用手指在空中畫 Z；這支在胸前比、手形清楚；原本的是同比法但手舉到肩膀高 |
| SCHOOL | 69455 | 49597 | 標準的拍手動作，高度在胸口下方，跟多數影片一致；原本的手舉得比較高、比較往前 |
| HELP | 69364 | 27207 | 拇指朝上的拳頭放在另一手掌心往上抬，跟多數影片一致；原本的先從肩膀旁大幅揮下、身體側轉 |
| LIKE | 69389 | 33270 | 手先貼胸口再往外拉、中指和拇指捏合，10 支裡 8 支這樣；原本的手甩到側邊、表情皺眉，較像「不喜歡」 |
| TIME | 69511 | 58499 | 食指點另一手的手腕、前臂橫在身體前面，8 支裡 6 支這樣；原本的手臂伸到側邊 |

- 格子影片：`data/reference/{pizza,school,help,like,time}_grid.mp4`（`scripts/make_grid.py`，只標影片編號）
- `scripts/make_reference.py` 現在以 `docs/reference_choices.csv` 的人工選擇優先，其餘 25 詞仍為自動挑選（畫質與偵測率）
- 事後檢查（選完才算，未用於挑選）：新參考在同詞中的關鍵點離群名次 PIZZA 3/12（z 1.06）、SCHOOL 3/9（0.28）、TIME 4/8（0.23）、
  LIKE 7/10（−0.64）、HELP 12/14（−0.92）→ 都不再是最離群的一支
- session A 錄製使用更換後的參考影片

## Webcam 集的性質與資料角色（2026-09-27，在錄製 session A 之前定下）

- **錄製者是不會手語的組員，照參考影片模仿**，不是母語或流利的手語使用者。webcam 結果代表「新手照著參考影片比」的情境，
  不能解讀成對 ASL 使用者的辨識率；參考影片的比法（`docs/reference_choices.csv`）會直接影響結果
- 資料角色：
  - **session A = 驗證**：用來選模型、決定換詞（決策規則 1~3）、必要時微調
  - **session B 與其他組員 = 最終測試**：只評估，不拿來訓練、微調或做任何選擇
- 部署模型（`models/final/*.pt`）**訓練時排除 30 支參考影片**（310 支訓練），因為錄製者會照它們模仿；
  重訓後 sha256：GRU `2a3bb741…`、Transformer `69e48b97…`（排除清單存在模型檔的 `excluded_reference_videos`）
- log.csv 新增 camera 欄（--camera 的值），記錄用哪個鏡頭

## ASL Citizen 能否當外部測試集（2026-09-27 調查，未下載）

| 項目 | 內容 |
|---|---|
| 規模 | 83,399 支影片、2,731 個詞、52 位錄製者（49 位 Deaf、3 位重聽） |
| 詞彙來源 | ASL-LEX（每支影片對應一個 ASL-LEX 條目） |
| 錄製方式 | 群眾外包、各自用 webcam 在日常環境錄（接近我們的 demo 情境） |
| 官方切分 | 依錄製者分：train 35 人 / 40,154 支、val 6 人 / 10,304 支、**test 11 人 / 32,941 支**（test 的人不在 train） |
| 檔案 | 單一 zip，**45.9 GB**（HEAD 請求得知，2025-02-17 更新） |
| 授權 | Microsoft Research License Terms：**僅限非商業研究**；**不可散布資料或修改後的資料**；個資僅限授權用途、用完需銷毀；使用即視為同意 |

- 30 詞是否都有：詞彙是 ASL-LEX 的 2,731 個條目，我們的 30 詞都能對到 ASL-LEX（其中 11 個對到的是變體，如 what_1），
  所以**很可能都有**，但 ASL Citizen 收的是哪個變體、與 WLASL 的比法是否相同，要看 zip 裡的切分清單才能確認（未確認）
- 若採用：只用它的 test（11 位未見過的錄製者），依變體對應 30 詞；關鍵點與衍生資料也屬「修改後的資料」，不可放上 GitHub 或分享給組員以外
- 論文：Desai et al. (2023), *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition*（arXiv:2304.05934）

## 作廢：chuyi session A（2026-09-27 17:10～18:00 錄製）

- **作廢，不評估、不拿來做任何決定或訓練**；伺服器上的檔案移到 `data/webcam_invalid/chuyi_sessionA_0927/`
  （伺服器上只有 9 段的 .mp4 + .npz，沒有 log.csv / order.csv，同步可能中斷；筆電那份 35 段已移到筆電的 data/webcam_invalid/）
- 作廢時伺服器上**沒有跑過任何評估**（outputs/webcam/ 為空、沒有重抽快取），所以沒有結果需要作廢
- 原因：
  1. 錄的時候還沒練習
  2. 第 2 輪起沒有播參考影片，不知道要比什麼
  3. 前 33 段沒有記錄用的是哪個鏡頭
- 之後的 session A 重新錄；session 名稱沿用 A（舊資料已移出 data/webcam/，不會混在一起）

## 錄製工具改版（2026-09-27，作廢事件後）

- 每一段開始前都自動播參考影片（每一輪都播）；播完畫面中央顯示大字的詞與「press SPACE to start, press again when done」；p 可重播
- 品質檢查：短於 1 秒、或預覽中偵測到手的幀不到 20% 的片段**不存**，畫面提示重錄，記在 rejects.csv
- 原始影片以鏡頭原本的幀率存（背景執行緒逐幀寫入，約 30 fps），每幀時間戳存 `<stem>_ts.npy`；MediaPipe 只用來畫預覽、算偵測率，跑不及就跳幀
- 錄製時不再存關鍵點；伺服器從 .mp4 重抽（主要結果），筆電版錄完後用 `scripts/extract_webcam_local.py` 離線抽
- log.csv 欄位：file, gloss, rep, frames, seconds, fps（實際）, preview_frames, hand_detect, time, camera
- demo（scripts/demo.py）仍用即時抽的關鍵點，不受影響

## Webcam session A 評估（2026-09-27，驗證用；依事先 commit 的決策規則）

- 資料：chuyi、1 號鏡頭、150 段（5 輪 × 30 詞）、實錄 30 fps、每段中位數 2.7 秒、預覽偵測率中位數 0.66、被拒 0 段
- 主要結果（伺服器 mediapipe 1.0.1 從 .mp4 重抽）：

| 模型 | top-1 | top-3 |
|---|---|---|
| GRU | 72.7% | 88.0% |
| Transformer | 70.0% | 88.7% |
| **機率平均** | **74.7%** | **93.3%** |

- 對照（筆電 mediapipe 1.0.0 離線抽）：GRU 73.3%、Transformer 71.3%、機率平均 78.0%；與主要結果第一名一致率 93~97%
- 決策規則：1) 沒有單一模型高 5 點以上 → **維持機率平均**；2) 74.7% ≥ 60% → **通過門檻**；3) PIZZA 前三名 4/5、GO 5/5 → **都保留**
- 規則沒有涵蓋、需要決定的問題：**WHAT 5/5 都被認成 BASKETBALL**（機率 0.73~0.81，三種模型都一樣）；NEED 4/5 被認成 DEAF（NEED 在前三名 5/5）
- 與資料集 CV（30 詞機率平均 80.5%）相比低 5.8 點；注意 session A 已用於決策，之後 session B 才是最終測試
- 逐段結果：`outputs/webcam/eval_chuyi_A.csv`

### session A 補充（2026-09-27）

- 畫面方向：原始錄影未翻轉（衣服上的 AIR 為正）；評估的伺服器重抽與筆電離線抽都直接讀這支 .mp4；
  整條流程只在錄製預覽（live.py draw_preview）與參考影片播放（play_reference）做鏡像，只影響顯示
- 更正：先前的 `outputs/figures/what_compare.mp4` 只翻轉了自錄片段、參考影片沒翻，會讓人誤以為左右手用反；已改成全部原始畫面重做
- 使用者檢查：自錄 WHAT 與參考影片（62966）是同一種比法（一手立掌，另一手食指先舉高再往下劃過掌心），左右手相同，不像 BASKETBALL
- 下一步：`data/reference/what_grid.mp4`（12 支 WHAT，只標編號）供使用者依比法判斷參考影片是否為少數比法；決定前不改 demo 句子
- 筆電 1.0.0 vs 伺服器 1.0.1（同一批 .mp4）：幀數 100% 相同；手部偵測率都是 0.713；兩邊都偵測到的點平均座標差 0.0015（畫面比例）；
  第一名一致率 GRU 97%、Transformer 93%、機率平均 96%

### WHAT 參考影片更換（最後一次用 session A 做的調整）

- 使用者看完 `what_grid.mp4`（依比法，未看辨識結果）：12 支裡 7 支是兩手張開、掌心朝上在胸前往兩側攤開
  （62964、62965、62968、62970、62975、62987、69531）；4 支是一手食指劃過另一手掌心（62966、62979、62988、66769）；
  62967 看不清楚、偏向食指那種 → 原參考 62966 是少數比法
- 參考影片換成 **69531**：屬多數的攤手比法、正面清楚，與 SCHOOL、LIKE、TIME 的參考影片同一系列坐姿正面拍攝，最接近筆電錄影（`docs/reference_choices.csv`）
- session A 裡照舊參考影片錄的 what_1～5（.mp4、_ts.npy、伺服器重抽與筆電離線抽的 .npz，共 20 個檔）移到
  `data/webcam_invalid/chuyi_sessionA_what_oldref/`，保留紀錄、不算進 session A；log.csv 裡 WHAT 的舊紀錄保留，以新錄的為準
- 部署模型依「排除參考影片」的規則重訓（排除清單改為含 69531、不含 62966；各 310 支）：
  GRU sha256 `29da7170…`、Transformer `328dba68…`
  - 注意：session A 其他 29 詞的評估是用重訓前的模型（`2a3bb741…`、`69e48b97…`）；重新評估只做 WHAT

## 凍結點（2026-09-27 19:40:55 CST）

以下自此固定，**session B 與其他組員的資料不再拿來做任何修改**（只做最終評估）：
- 參考影片：`data/reference/reference.csv`（30 支；人工選擇見 `docs/reference_choices.csv`，含 PIZZA、SCHOOL、HELP、LIKE、TIME、WHAT）
- 部署模型：`models/final/gru_demo30_a2d.pt`（`29da7170…`）、`models/final/transformer_demo30_a2d.pt`（`328dba68…`），預設用兩者機率平均
- 決策規則：「Webcam 評估的決策規則」一節（commit 5cc01fd 起，後續只補充主要結果來源與版本說明）
- 特徵 a2d、前處理、LLM 造句規則（src/aslcv/sentence.py）、demo 流程
- 唯一尚待完成的 session A 項目：照新參考影片重錄 WHAT 5 次，只重新評估 WHAT，並檢查 WHAT 與 WANT 是否互相認錯

### 補登（2026-09-27 19:51:09 CST，在同步與評估新的 WHAT 之前；伺服器上尚無新 WHAT 檔案）

1. **demo 句子備案規則**：新的 WHAT 在 5 次裡「前三名命中」不到 3 次（與 PIZZA、GO 同一條標準），
   demo 就把 WHAT WANT 換成 **WHO WANT PIZZA**（Who wants pizza?，已確認通過 §7.1 造句規則）。
   只影響 demo 句子，不影響 session B 對 30 個詞的評估
2. **session A 全部 150 段用凍結後的最終模型重新評估一次**（GRU `29da7170…`、Transformer `328dba68…`、機率平均），
   只用來報告，讓驗證集的數字都來自同一組模型；**已經做的決定（模型、門檻、PIZZA/GO 保留）不因此改變**

### session A 最終報告（凍結後的最終模型，全部 150 段；新 WHAT 於 19:53~19:54 錄製，晚於 19:51 的備案規則登記）

| 模型 | top-1 | top-3 |
|---|---|---|
| GRU | 76.7% | 92.7% |
| Transformer | 74.0% | 92.7% |
| **機率平均** | **78.0%** | **96.7%** |

- 筆電 1.0.0 離線抽：GRU 78.0%、Transformer 75.3%、機率平均 81.3%；第一名一致率 94~96%
- **新 WHAT：5/5 第一名正確（機率平均，機率 0.53~0.73）**，前三名 5/5 → 依備案規則 **demo 保留 WHAT WANT**
- WHAT ↔ WANT：機率平均 0 次互相認錯；GRU 有 2 次 WANT→WHAT；WANT 的第二名常是 WHAT（例 want_1：WANT 0.43、WHAT 0.30）
- 與重訓前模型的 session A（機率平均 74.7%）相比 +3.3 點，恰好等於 WHAT 從 0/5 變 5/5（5/150）；其餘 145 段的正確數不變
- 規則 1~3 的判斷與先前相同（機率平均、通過 60%、PIZZA 4/5 與 GO 5/5 保留）；本次只是報告，不重新套用
- 仍需注意：NEED 常被認成 DEAF、PIZZA 第一名 0/5（前三名 4/5，靠 demo 確認步驟）、DOG → CANDY 5/5（DOG 不在 demo 句子）

## Webcam session B：最終測試（2026-09-27 19:57~20:12 錄製，晚於凍結點；凍結後的模型與規則，未做任何調整）

- 資料：chuyi、1 號鏡頭、150 段（5 輪 × 30 詞）、30 fps、每段中位數 2.3 秒、預覽偵測率中位數 0.69、被拒 2 段（太短，已重錄）

| 模型 | top-1 | top-3 |
|---|---|---|
| GRU | 77.3% | 91.3% |
| Transformer | 74.7% | 90.0% |
| **機率平均（部署設定）** | **76.7%** | **94.0%** |

- 對照：筆電 1.0.0 離線抽，機率平均 77.3% / 94.0%；第一名一致率 96~97%
- 與 session A（78.0% / 96.7%）相比：top-1 −1.3 點；與資料集 signer 5 折（30 詞機率平均 80.5%）相比 −3.8 點
- 核心詞（機率平均，第一名 / 前三名，各 5 次）：WANT 5/5、WHAT 4/5、LIKE 5/5、MOTHER 5/5、DOCTOR 4/4、WHO 2/5、GO 2/5、
  PIZZA 0/3、SCHOOL 0/5、**NEED 1/1**
- WHAT ↔ WANT：0 次互相認錯
- 最終測試發現（**依凍結規則，不據此修改任何設定**）：NEED 4/5 被認成 DEAF 且不在前三名 → demo 的 NEED DOCTOR 需要靠重比；
  SCHOOL 5/5 被認成 DOCTOR（前三名 5/5）；DOG → CANDY 5/5
- 限制：錄製者只有一位（非手語使用者，照參考影片模仿），session A、B 是同一個人；結果代表「新手照參考影片比」的情境
- 逐段結果：`outputs/webcam/eval_chuyi_B.csv`

## demo 句子更換：NEED DOCTOR（2026-09-27 20:52:54 CST 登記條件，尚未挑選）

- 凍結的是**辨識系統**（參考影片、模型、決策規則）。demo 句子不影響 session B 的 30 詞評估，所以 **76.7% / 94.0% 照原樣報告**
- 更換原因（**最終測試後的事後調整**，報告中註明）：NEED 在 session B 前三名只中 1/5（4 次認成 DEAF）；NEED 的結果照樣留在逐詞表與錯誤分析
- 挑選條件（在列出候選之前定下）：
  1. 保留原句的作用：兩個詞「動詞 + 名詞」，由 LLM 補主詞和冠詞（原句 NEED DOCTOR → I need a doctor.）
  2. 只用 session A 與 session B **兩次第一名都至少 4/5** 的詞（部署設定：機率平均；主要結果：伺服器重抽）
  3. 句子要能通過 §7.1 造句規則（src/aslcv/sentence.py）

### 符合條件的候選句（依上面條件；A/B 第一名都 ≥ 4/5 的詞共 20 個，DOCTOR 為 3/5、4/5 不符合）

用伺服器上三個 LLM（qwen2.5:14b、qwen2:7b、mistral:7b）各試一次，看是否補主詞與冠詞（原句作用）：

| 候選 | 補主詞 | 補冠詞 | 例句 |
|---|---|---|---|
| **WANT COMPUTER** | 3/3 | 3/3 | I want a computer. / You want a computer. |
| WANT DRINK | 3/3 | 1/3 | I want a drink.（另兩個模型寫成 You want to drink.） |
| HELP MAN | 0/3 | 2/3 | Help the man. |
| WANT CANDY、LIKE BASKETBALL、EAT CANDY、PLAY BASKETBALL | 2~3/3 | 0/3 | 名詞本身不加冠詞（I like basketball.） |

- 多數需要重試一次：第一次常寫成問句（Do you want a computer?），被「沒有疑問詞不可問句」擋下
- 主詞由 LLM 猜（I / You 不一定），與原句相同
- **註（2026-09-27 補）**：這張表**不是用部署設定跑的**（部署是 qwen2.5:7b，表中是 qwen2.5:14b、qwen2:7b、mistral:7b），
  且「補主詞 3/3」把 You 也算成有補主詞。部署設定實際輸出是 You want the computer.，不是 README §3.2 期望的 I want a computer.（見下方 demo LLM）

### NEED 錯誤分析（只分析、不修改；`outputs/figures/need_compare.mp4`、`data/reference/need_grid.mp4`）

- 結果（最終模型，機率平均）：session A 第一名 1/5、前三名 4/5；session B 第一名 1/5、前三名 1/5；兩次的第一名多是 DEAF
- 比法：A、B 的錄影到參考影片的關鍵點距離相近（平均 10.1 vs 10.8；各有一段偏離：A3、B1），且都遠小於 WLASL NEED 影片彼此的距離（中位數 19.9）
  → 兩次都有照著參考影片比，差別不在比法
- ~~差別在速度：B 每段平均 1.81 秒，A 2.49 秒（短 27%）~~ → **已由下方「NEED 分析改寫」取代**：27% 是整段片長（含前後停頓），
  改用手出現的時間後差距小很多，速度最多是次要因素
- 模型本身的弱點：NEED 是 30 詞中訓練影片最少的（6 支），資料集 CV 的第一名也只有 67%
- 參考影片 37884：依關鍵點距離是 NEED 6 支中**最不離群**的一支（6/6，z −1.35）；是否為多數比法由使用者看 need_grid.mp4 確認

### 95% 信賴區間（Wilson，150 段）

- session B：top-1 76.7%，[69.3%, 82.7%]（約 ±7 點）；top-3 94.0%，[89.0%, 96.8%]
- session A：top-1 78.0%，[70.7%, 83.9%]；top-3 96.7%，[92.4%, 98.6%]
- ~~session A 與資料集都落在 session B 的區間內 → 沒有明顯落差~~ **作廢**：這不是差異檢定；見下方「最終測試的信賴區間」的差值區間
- 限制：區間假設 150 段彼此獨立；實際上是同一個人、同一組詞重複錄，段落之間相關，真正的不確定性比這個區間更大

## 凍結後的變更：demo 句子 NEED DOCTOR → WANT COMPUTER（2026-09-27 21:28:26 CST）

- **這次選擇用到了 session B（最終測試）的逐詞結果**，所以 demo 只是展示，**不能當辨識率的證據**；辨識率以 session B 的 76.7% / 94.0% 為準（不受影響）
- 原因：NEED 在 session B 前三名只中 1/5（4 次認成 DEAF），低於 PIZZA/GO 用的保留門檻（< 3/5）；
  DOCTOR 在 session A 第一名 3/5，不符合 df554ca 登記的替換條件（A、B 第一名都 ≥ 4/5），所以整句換掉
- 候選清單：WANT COMPUTER、WANT DRINK、HELP MAN、WANT CANDY、LIKE BASKETBALL、EAT CANDY、LIKE FAMILY、PLAY BASKETBALL（見上方表格）
- 選擇理由：WANT COMPUTER 是**唯一 3 個 LLM 都補了主詞與冠詞**的候選（I want a computer.），保留原句「補主詞＋冠詞」的角色
- 報告的核心詞統計**維持原本登記的 10 個詞**（want、pizza、what、need、doctor、mother、like、who、go、school），COMPUTER 不換進去；
  `src/aslcv/data.py` 的 DEMO_CORE 不變
- README.md 的 demo 句子已更新並註明原本是 NEED DOCTOR；提案文件（不在 repo 內）需另外同步

### demo LLM（部署設定：qwen2.5:7b、temperature 0、`scripts/bench_llm.py`；伺服器 GPU 上的時間，僅供參考）

temperature = 0，每句輸出固定，各跑 1 次。第一次就通過 4/5、重試後通過 1/5、退回顯示詞序列 0/5：

| 詞序列 | 實際輸出 | 備註 |
|---|---|---|
| WANT PIZZA | I want pizza | |
| WHAT WANT | What want? | 通過 §7.1 規則，但**文法不通**（應為 What do you want?）→ 人工評分「意思對不對」應記錯 |
| WANT COMPUTER | Do you want the computer? ✗ → You want the computer. | 第一次是問句被擋，重試通過 |
| MOTHER LIKE PIZZA | My mother likes pizza | |
| WHO GO SCHOOL | Who goes to school? | |

- 延遲（伺服器）：第一次呼叫（含載入模型）2.55 秒；暖機後每句 0.51~1.16 秒（含重試）；MacBook Air 需另外量
- LLM 規則不改

### NEED 分析改寫（只分析、不修改；`scripts/need_analysis.py` → `outputs/error_analysis/need_*.csv`，全部用伺服器 1.0.1 關鍵點）

- 速度：27% 是整段片長（含前後停頓）。改用**手出現的時間**（B 相對 A，每詞 5 次中位數）：
  - log 的 seconds × hand_detect：NEED −20%、MOTHER −28%、WANT −16%；30 詞中位數 −9%
  - 伺服器關鍵點（偵測到手的幀數 ÷ fps）：NEED −15%、MOTHER −28%、WANT −6%；30 詞中位數 −7%
  - （使用者用筆電關鍵點算的是 NEED −15%、MOTHER −16%、WANT −15%、30 詞 −10%；取法不同，方向一致）
  - MOTHER、WANT 在 B 縮短得跟 NEED 一樣多甚至更多，仍是 5/5 → **速度最多是次要因素**
- 高度（肩寬正規化，0 = 肩線，負 = 較高；偵測到較多的那隻手，有偵測到的幀的中位數）：

| | 手腕 | 食指尖 |
|---|---|---|
| NEED 參考 37884 | +0.27 | +0.01 |
| 錄製者 NEED（A / B） | +0.06 / +0.09 | **−0.40 / −0.37** |
| WLASL NEED 全部 6 支 | 中位數 +0.23（+0.13 ~ +0.53） | 中位數 +0.22（−0.17 ~ +0.79） |
| 錄製者 DEAF（A / B） | +0.06 / +0.09 | −0.41 / −0.41 |
| DEAF 參考 14885 | −0.02 | −0.55 |
| WLASL DEAF 全部 11 支 | 中位數 +0.04（−0.07 ~ +0.24） | 中位數 −0.44（−0.60 ~ −0.34） |

  - 伺服器關鍵點與使用者的數字（筆電 1.0.0；參考影片用 MediaPipe 0.10.14 Holistic）一致到 ±0.06 以內
  - **錄製者 NEED 的食指尖（−0.40 / −0.37）比 WLASL 所有 NEED 影片都高（最高 −0.17），落在 WLASL DEAF 的範圍（−0.60 ~ −0.34）**
- 依特徵群拆開的距離（錄製者 NEED 到 NEED 類 / DEAF 類；deaf − need < 0 = 較像 DEAF）：
  位置 −0.77 / −0.52、**手形（hand_local）−2.01 / −2.54**、角度 −0.61 / −0.85（A / B）
  → ~~三群都偏向 DEAF，手形偏最多，其次是位置~~ **作廢**（2026-09-27）：各群單位不同（hand_local 以掌長為單位、約 1/4 肩寬；角度是弧度），
  維度數也不同，−2.0 跟 −0.5 不能比大小。只能說三群各自都偏向 DEAF，不能排誰比較重要
- ~~主因是手舉太高~~ **作廢**：在反事實測試之前沒有證據；改寫為「位置和手形兩個因素」，不給權重
- **反事實測試**（`scripts/need_counterfactual.py` → `outputs/error_analysis/need_counterfactual.csv`）：
  把 10 段錄製者 NEED 的兩隻手整體往下移，讓食指尖中位數 = WLASL NEED 的中位數（+0.22）；只動肩膀正規化的座標
  （hand_local 與角度不受平移影響），用部署模型（機率平均）重新分類：

| | 移動前 | 移動後 |
|---|---|---|
| 第一名是 NEED | 2 / 10（A5、B1） | 1 / 10（A5；B1 變成 DOG） |
| 原本錯、移動後變成 NEED | — | **0 / 8** |
| 前三名含 NEED | 5 / 10 | 3 / 10 |
| P(DEAF) 中位數 | 0.48 | **0.06** |
| P(NEED) 中位數 | 0.05 | 0.08 |
| 第一名 | DEAF 7、NEED 2、CANDY 1 | NO 5、DOG 2、NEED 1、GO 1、TELL 1 |

  - 高度是模型認成 DEAF 的原因：高度對齊後 DEAF 幾乎消失（10 段全部 ≤ 0.11）
  - 但高度對齊**不會讓它變成 NEED**：沒有一段翻成 NEED，改成 NO、DOG 等；所以除了高度，手形／動作也跟 WLASL NEED 不同
  - 結論：**位置和手形兩個因素**都有；這個測試只說明「只改高度不夠」，不能給兩者的權重
  - 限制：整體平移只改高度，沒改動作幅度；10 段、一位錄製者
- 錄製條件：session B 的筆電角度與 A 不同（背景不同，同一支 1 號鏡頭）；B 的 150 段在約 15 分鐘內錄完（19:57~20:12）

### 最終測試的信賴區間（session B，機率平均；`scripts/bootstrap_ci.py` → `outputs/webcam/ci_session_B.csv`）

| | 點估計 | 以詞為單位的 bootstrap（30 詞有放回抽 10,000 次） | Wilson（150 段視為獨立） |
|---|---|---|---|
| top-1 | 76.7% | [64.0%, 88.0%] | [69.3%, 82.7%] |
| top-3 | 94.0% | [86.7%, 99.3%] | [89.0%, 96.8%] |

- ~~session A（78.0%）與資料集 signer 5 折（80.5%）都在兩種區間內 → 沒有明顯落差~~ **作廢**（2026-09-27）：點估計落在區間內不是差異檢定；
  區間寬約 24 點，10 點左右的落差本來就看不出來。改用下面的差值
- 兩種區間各自回答的問題：**Wilson** = 「同一個人、同樣這 30 個詞，再錄一次」；**詞 bootstrap** = 「換一組類似的 30 個詞」。
  **兩者都不涵蓋其他比劃者**
- 差值（`outputs/webcam/ci_diff_B_minus_A.csv`）：

| | session A | session B | B − A | B − A 的 95% 區間（詞配對 bootstrap） |
|---|---|---|---|---|
| top-1 | 78.0% | 76.7% | −1.3 點 | [−9.3, +5.3]（B 較好 7 詞、A 較好 6 詞） |
| top-3 | 96.7% | 94.0% | −2.7 點 | [−8.0, +1.3]（B 較好 2 詞、A 較好 4 詞） |

  - B − A：區間包含 0，**這個樣本量無法判斷兩次 session 是否真的有落差**；落差若有，大約在 A 高 9 點到 B 高 5 點之間
  - B − 交叉驗證（top-1）：76.7% − 80.5% = **差 −3.8 點，這個樣本量無法判斷是否真的有落差**。
    交叉驗證是 WLASL 的其他比劃者，跟 B 沒有共同的抽樣單位可以配對，所以只寫差值、不算區間

### 組員錄製說明（2026-09-27 21:28:26 CST）

- 新增 `docs/recording_guide.md`，加入一句：「**手的高度也要跟參考影片一樣**（所有詞都適用）」，加入時間 2026-09-27 21:28:26 CST

## LLM 模型比較的決策規則（2026-09-27 22:56:11 CST 登記，在跑任何比較之前）

- 比較組：qwen3.8:27b（上限參考；thinking 關、開各一組）、qwen3.5:4b（輕量候選；thinking 關）、qwen2.5:7b（現行部署，只當基準）；
  每組都跑現行 prompt 與改良 prompt；先 temperature 0 跑 1 次（demo 設定），再用各模型官方建議的取樣參數跑 3 次看穩定度
- **規則**：改良 prompt 後，qwen3.5:4b 在 dev 集「意思對」的句數，與 qwen3.8:27b 最好的那組差距 **≤ 1 句**，
  且 MacBook Air 暖機後延遲（含重試）**≤ 3 秒** → demo 用 qwen3.5:4b 在筆電本機跑；
  差距 > 1 句 → 下一步先試 qwen3.5:9b，還不行再考慮伺服器
- prompt 只依 dev 集的結果調整；§7.2 評估集鎖住，最後只跑一次
- 伺服器上跑 qwen3.8:27b 前先看 nvidia-smi，GPU 有人用就等；跑完用 keep_alive 0 卸載

## LLM：凍結後的變更計畫（2026-09-27 登記，辨識系統凍結不變、§7.1 檢查規則不變）

- 背景：部署設定（qwen2.5:7b）把 WHAT WANT 寫成 What want?、WANT COMPUTER 寫成 You want the computer.，
  跟 README §3.2 期望的 What do you want? / I want a computer. 不符。§7.2 還沒跑，所以改 LLM 不影響已報告的辨識數字
- 順序：先寫 §7.2 評估集（30 組）並鎖定（sha256 記在本節）→ 再寫 dev 集 → 改良 prompt → 在 dev 集比模型 → 依 566c21e 的規則選 →
  記錄選定的 prompt 與模型 → 評估集正式跑一次，產生人工評分表（題目打亂）。**正式評估前，任何模型／prompt 都不跑評估集**
- **README §7.2 原本的 top-3 模式（LLM 從每個位置的前三名挑詞）沒有做**：demo 改成人工確認每個詞，LLM 只拿確認後的詞序列造句
- **README §7.4 變更**：原本用 §7.2 評估集選模型、候選 Gemma 3 4B / Qwen2.5-7B / Qwen3.5-9B、推論引擎在 Ollama 與 oMLX 之間選 →
  改成用 **dev 集**選模型、候選 qwen3.8:27b（上限參考）/ qwen3.5:4b / qwen2.5:7b（基準）、引擎固定 **Ollama**
- **推論引擎：伺服器與筆電都用 Ollama，伺服器不裝 vLLM**。理由：vLLM 預設先佔約 90% VRAM，對共用 GPU 不友善；
  單人、一次一句的使用情境下，vLLM 的速度優勢（批次吞吐量）用不到
- 伺服器 Ollama 現況（2026-09-27 查，只讀、沒改設定）：
  - 不是系統服務：沒有 systemd unit（系統層、使用者層都沒有）；binary 在 `~/local/bin/ollama`（使用者帳號 chuyi，client 0.13.5）
  - 平常沒有在跑；需要時用使用者帳號手動 `CUDA_VISIBLE_DEVICES=0 nohup ~/local/bin/ollama serve`，用完關掉
  - OLLAMA_HOST：shell 環境與 ~/.bashrc、~/.profile、/etc/environment 都沒設 → 預設 127.0.0.1:11434
  - `ss -ltn`：目前沒有程式在 11434 監聽（啟動時依預設只聽 127.0.0.1）
  - 伺服器模式（--llm-url、3 秒沒回應退回筆電模型）還沒實作；只有依規則選到伺服器時才做，Ollama 維持只聽 127.0.0.1

### §7.1 檢查程式 bug 修正（2026-09-27，在跑任何 dev 集比較之前；之後所有模型都用這一版）

- bug：縮寫沒展開，`don't` 被拆成 `don`，算成多出來的詞（例：No, I don't want candy. 被擋）。§7.1 允許補助動詞，don't 就是 do not
- 修正：`src/aslcv/sentence.py` 的 `expand()` 在拆字前先展開縮寫（n't → not、can't / cannot → can not、won't → will not、
  'm / 're / 'll / 've / 'd、it's / he's / what's 等 → is；其餘的 's 視為所有格保留，例如 mother's）
- **規則本身沒變**：允許補的詞、不可換詞、沒疑問詞不可問句都跟原本一樣；單元測試 `tests/test_sentence.py`
  （`python tests/test_sentence.py`）同時檢查縮寫會通過，以及原本該擋的句子仍然會擋
- 之前記錄的 LLM 輸出都沒有縮寫，已報告的通過／重試數字不受影響

### 伺服器 Ollama 升級 0.13.5 → 0.34.4（2026-09-27，使用者同意）

- 只動使用者帳號底下的 `~/local`，沒用 root，不影響其他使用者
- 來源：Ollama 官方 GitHub release v0.34.4 的 `ollama-linux-amd64.tar.zst`；sha256 `c238986e61d40c0cc5f4a9b9e40b9eea104350b77efa34741fc134e105cb9533`，
  與官方 `sha256sum.txt` 及 GitHub 標示的 digest 一致
- 舊版完整保留在 `~/local/ollama-0.13.5/`（bin + lib，可單獨執行），`~/local/bin/ollama-0.13.5` 指向它。
  換回：把 `~/local/ollama-0.13.5/bin/ollama`、`lib/ollama` 複製回 `~/local/bin/`、`~/local/lib/`
- OLLAMA_HOST 仍未設定；啟動後 `ss -ltn` 只有 `127.0.0.1:11434`。要用時才 `ollama serve`，跑完就關
- 空間：/home 剩 9.0 TB；下載 qwen3.5:4b、qwen3.8:27b 前 ~/.ollama 為 22 GB

### §7.1 規則補充：虛主詞 there（2026-09-27 23:59:30 CST，在任何模型跑 dev 集或評估集之前）

- 加入允許補的主詞：`there`（There is no time.）。理由：評估集的期望答案寫正確的英文，不遷就檢查程式（跟 don't 同一原則）；
  這裡的 there 是虛主詞，跟 It is time 的 it 同類，屬於 §7.1 可以補的「主詞」，不帶進任何內容，**不算放寬「不可以補內容詞」**
- 單元測試：There is no time.、There's no time. 通過；There is no big time.（加內容詞）、Is there time?（沒疑問詞的問句）仍然擋
- 已知限制：檢查程式分不出虛主詞 there 和地點副詞 there（I go there.），後者也會通過

## §7.2 評估集鎖定（2026-09-27 23:59:30 CST）

- 檔案 `docs/llm_eval_set.csv`：30 組，sha256 **`36f69576ead90023dcc251f0f9b620e2cfbd3936a71965351bde50f44ca72ec6`**
- 檢查程式版本：commit **`5a1b6e6`**（`src/aslcv/sentence.py`，含縮寫展開與虛主詞 there）；30 組所有期望英文都通過這一版
- 題型：無主詞陳述 6、疑問詞問句 6、第三人稱主詞 6、時間詞 2、否定／肯定 4、一詞多義 3、ASL 語序 3；
  只用 30 詞、長度 2~4、不含 5 句 demo（也不含 NEED DOCTOR）
- 評估集與檢查程式**一起鎖定**：正式評估前任何模型／prompt 都不跑這 30 組；之後若再改檢查程式，
  記成事後變更，而且所有比較過的模型都要用新版重跑

## LLM dev 集與改良 prompt（2026-09-28，評估集鎖定之後）

- `docs/llm_dev_set.csv`：20 組 = 5 句 demo + 15 組（無主詞陳述 2、疑問詞問句 3、第三人稱主詞 3、時間詞 1、否定／肯定 2、一詞多義 1、ASL 語序 3），
  跟評估集沒有重複；期望英文都通過檢查程式 5a1b6e6
- 改良 prompt `sentence.SYSTEM_V2`（第一版，跑任何比較之前 commit）：只放通用規則（保留每個詞、手語語序轉英文語序、
  沒疑問詞一定是陳述句、陳述句沒主詞用 I、疑問句補助動詞且沒主詞用 you、不可照抄詞序列、zh_tw 只用繁體）；
  3 個例句 HELP FAMILY、MAN PLAY WHAT、LATER WALK DOG 不取自評估集、demo 或 dev 集，也不是它們的子序列
- 輸出：Ollama structured output `{"en", "zh_tw"}`，一次呼叫出兩種語言；§7.1 檢查只套在 en；en 只是照抄詞序列加標點（What want?）也算不合、重試一次
- 現行 prompt（`sentence.SYSTEM`）照原樣跑，只輸出英文，所以現行 prompt 那幾組沒有繁中欄位
- **繁體字判斷**：OpenCC s2t，轉換後有變 → 含簡體字；**例外：「台」**。s2t 會把「台」轉成「臺」，但「台」是台灣的標準寫法
  （一台電腦），不是簡體字。其他被 s2t 改到的字都列出來人工確認
- 比較腳本 `scripts/llm_compare.py`（只讀 dev 集）：組別與取樣參數見腳本開頭；num_ctx 在 thinking 關時為 2048、開時為 4096，所有模型用同一設定；
  qwen2.5:7b 的取樣參數用 Qwen2.5 官方 generation_config（temperature 0.7、top_p 0.8、top_k 20、repetition_penalty 1.05）

### dev 集比較結果（2026-09-28，`scripts/llm_compare.py` → `outputs/llm_compare/runs.csv`；評分 `scripts/llm_score.py` → `summary.csv`）

伺服器 RTX 4000 Ada，Ollama 0.34.4；每組第一次呼叫後 `/api/ps` 都是 **GPU 比例 1.0**（全部在 GPU，沒有落到 CPU）。
dev 集 20 句；t0 = temperature 0 跑 1 次（demo 設定）；取樣 = 官方建議參數跑 3 次（seed 1、2、3）。
延遲 = 伺服器端每句的時間（含重試），不含每組第一句（第一句含載入模型）。

| 模型 | thinking | prompt | 意思對 t0 | 文法對 t0 | 繁中對 t0 | 重試 t0 | 退回 t0 | 意思對 取樣 | 繁中對 取樣 | 延遲中位數 / 最大（秒） |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8:27b | 關 | 現行 | 17 | 18 | — | 1 | 1 | 18/19/18 | — | 0.56 / 1.32 |
| qwen3.8:27b | 關 | 改良 | 19 | 19 | 18 | 1 | 1 | 19/20/20 | 19/19/19 | 1.10 / 1.83 |
| qwen3.8:27b | 開 | 現行 | 19 | 20 | — | 1 | 0 | 18/19/19 | — | 6.46 / 45.87 |
| qwen3.8:27b | 開 | 改良 | **20** | 20 | 20 | 1 | 0 | 20/20/20 | 20/20/19 | 6.39 / 30.08 |
| qwen3.5:4b | 關 | 現行 | 9 | 10 | — | 7 | 0 | 9/9/9 | — | 0.20 / 6.83 |
| qwen3.5:4b | 關 | 改良 | **19** | 19 | 19 | 1 | 1 | 19/19/19 | 16/19/15 | 0.35 / 0.69 |
| qwen2.5:7b（現行部署） | — | 現行 | 12 | 12 | — | 4 | 2 | 12/12/12 | — | 0.16 / 0.38 |
| qwen2.5:7b | — | 改良 | 17 | 18 | 15 | 2 | 2 | 17/17/17 | 13/10/14 | 0.34 / 0.70 |

- 現行 prompt 只輸出英文，所以沒有繁中欄位
- 評分：en 跟期望英文的任一版本相同 → 自動算對；其餘由 Claude 逐句判斷，記在 `docs/llm_dev_judge_en.csv`、`docs/llm_dev_judge_zh.csv`（含理由）。原則：
  只照抄詞序列（或只換詞序、沒補任何詞）→ 意思、文法都錯；沒主詞的陳述句寫成 You 或命令句 → 意思錯；否定消失、主詞換人 → 意思錯；
  繁中加進原本沒有的內容（喝酒、喝水、買）或意思跑掉（「走」變成離開、「後來」變成過去）→ 錯
- **繁體字判斷改用 OpenCC s2tw（簡體 → 台灣標準繁體），不用 s2t**：s2t 會把台灣標準字轉成異體字（吃→喫、床→牀、群→羣），
  用 s2t 會把「吃」全部誤報成簡體（原本各組 3~5 句）。s2tw 仍會把「台」轉成「臺」，所以「台」列為例外。
  改用之後，被抓到的都是真的簡體字：学、欢，全部出自 qwen2.5:7b
- qwen3.8:27b（thinking 開、改良）跟 qwen3.5:4b（改良）在 t0 答案不同的 9 句中，8 句只差用字（誰去上學／誰去學校、那隻狗／狗狗、
  My family／The family），兩邊都判對；真正有差的只有 NO LIKE APPLE（下一點）
- **NO LIKE APPLE：qwen3.5:4b 退回詞序列，是檢查程式造成的**：它兩次都寫 `I do not like apples.`（正確的英文），
  但 §7.1 要求每個詞都要出現，"not" 不算 NO 的詞形變化，所以被擋。qwen3.8:27b thinking 開重試時改寫成 `I like no apples.`（不自然但合文法，判對）才過。
  qwen2.5:7b 寫 I don't like apples. 同樣被擋。檢查程式已跟評估集一起鎖定（5a1b6e6），**沒改**，等使用者決定
- 566c21e 規則的第一個條件：qwen3.5:4b 改良 19 句，qwen3.8:27b 最好的那組 20 句，差 1 句（≤ 1）→ **成立**；
  第二個條件（MacBook Air 暖機後延遲 ≤ 3 秒）還沒量
- 中斷事件：第一次跑 qwen3.5:4b 時，輸出被 `head` 截斷，腳本在第 29 句停下；續跑時接著寫，前 29 句沿用
  （程式碼、參數都一樣）。中斷留下的模型佔著 GPU 0（3.9 GB），腳本在等 GPU，由 Claude 手動卸載；腳本已改成等 GPU 前先卸載自己載入的模型

### 依 dev 集結果做的檢查程式變更：NO 可以由 no 或 not 滿足（2026-09-28 00:44:09 CST，檢查程式 commit `82ec50d`）

- 原因：dev 集的 NO LIKE APPLE，qwen3.5:4b 兩次都寫 `I do not like apples.`（正確的英文，保留了 NO 的意思），qwen2.5:7b 寫 `I don't like apples.`，
  都因為「每個詞都要出現」被擋（not 不算 NO 的詞形變化）。檢查程式的目的是確保每個手語詞都沒被丟掉；不改的話，
  評估集和 demo 遇到最自然的否定句都會被擋，量到的是檢查程式的缺陷，不是 LLM 的能力（跟 don't 同一原則）
- 做法：縮寫展開後，NO 可以由 no 或 not 滿足。單元測試：NO LIKE APPLE 的 I do not like apples. / I don't like apples. 通過、I like apples. 擋；
  NO WANT CANDY 的 I do not want. 仍擋（缺 CANDY）
- 已知限制（原本規則就有，這次沒改）：not 是允許補的助動詞，所以詞序列裡沒有 NO 也能加否定（LIKE APPLE → I do not like apples. 會通過）
- 這次變更發生在評估集被任何模型跑過之前，所以可以改；dev 集 8 組全部用新版重跑（見下方）
- dev 集的 NO LIKE APPLE 跟著加收 I don't like apples. / I do not like apples.

### §7.2 評估集重新鎖定（2026-09-28 00:44:09 CST）

- 改了什麼：NO WANT CANDY 加收 I don't want candy. / I do not want candy.；NO TIME 加收 I don't have time. / I do not have time.
  原因：同上，這兩種是最自然的否定句；評估集仍未被任何模型跑過
- 新的 sha256 **`ca7ce05910581fbbb2d35f7ece075db3618f214d95b6d9942274aee38efd5b84`**（取代 36f69576…）；檢查程式 **`82ec50d`**，30 組所有期望英文都通過。兩者一起鎖定，規則同前
- 改良 prompt 的例句檢查：跟 dev 集、評估集都沒有相同或子序列的關係，所以 dev 分數都算數。最接近的是：
  例句 LATER WALK DOG ↔ dev WALK LATER（共用 WALK、LATER）、↔ 評估集 DOG PLAY LATER（共用 DOG、LATER）。
  WALK LATER 的 dev 結果另外列出「不含這句」的分數

### dev 集重跑（2026-09-28，檢查程式 82ec50d；**重跑**，不是用舊記錄重新判分）

8 組全部重跑（取代上面「dev 集比較結果」的表；舊結果保留在 `outputs/llm_compare/runs_checker_5a1b6e6.csv`）。
這次每次呼叫的時間都記在 runs.csv 的 calls 欄。每組都是 GPU 比例 1.0。

| 模型 | thinking | prompt | 意思對 t0 | 文法對 t0 | 繁中對 t0 | 重試 t0 | 退回 t0 | 意思對 取樣 | 繁中對 取樣 | 延遲中位數 / 最大（秒） |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8:27b | 關 | 現行 | 18 | 19 | — | 0 | 0 | 18/19/18 | — | 0.56 / 0.73 |
| qwen3.8:27b | 關 | 改良 | 20 | 20 | 19 | 0 | 0 | 20/20/20 | 20/19/19 | 1.09 / 1.19 |
| qwen3.8:27b | 開 | 現行 | 20 | 20 | — | 0 | 0 | 19/19/19 | — | 6.47 / 23.79 |
| qwen3.8:27b | 開 | 改良 | **20** | 20 | 20 | 0 | 0 | 20/20/20 | 20/20/19 | 6.40 / 18.30 |
| qwen3.5:4b | 關 | 現行 | 9 | 10 | — | 7 | 0 | 9/10/10 | — | 0.20 / 0.48 |
| qwen3.5:4b | 關 | 改良 | **20** | 20 | 20 | 0 | 0 | 20/20/20 | 17/20/16 | 0.35 / 0.41 |
| qwen2.5:7b（現行部署） | — | 現行 | 13 | 13 | — | 3 | 1 | 13/13/13 | — | 0.16 / 0.37 |
| qwen2.5:7b | — | 改良 | 18 | 19 | 16 | 1 | 1 | 18/18/18 | 14/11/15 | 0.34 / 0.66 |

- t0 的輸出跟第一次跑完全一樣（temperature 0、seed 0 可重現），差別只在 NO LIKE APPLE 的 I do not like apples. / I don't like apples. 現在會通過
- qwen3.5:4b（改良）與 qwen3.8:27b（thinking 開、改良）在 t0 都是 20/20；答案不同的 9 句兩邊都判對，只差用字
  （誰去上學／誰去學校、那隻狗／狗狗、My family／The family、I don't／I do not）
- 不含 WALK LATER（跟例句 LATER WALK DOG 相近）：qwen3.5:4b 改良 19/19、qwen3.8:27b 最好的一組 19/19，結論不變
- qwen3.5:4b 用取樣參數時繁中較不穩（17/20/16），英文 3 次都 20；demo 用 temperature 0
- 566c21e 規則第一個條件：差距 0 句（≤ 1）→ **成立**；第二個條件（MacBook Air 暖機後 ≤ 3 秒）待量

## MS-ASL 外部測試：事先登記（2026-11-19 撰寫；登記時間以本節的 commit 時間為準，在任何評估之前）

說明：下面的連結檢查、下載與裁切檢查（2026-11-19）都在本節 commit 之前完成；這些步驟只處理資料，**沒有執行任何模型預測**，評估方式也在看到任何結果之前寫定。

目的：用另一個資料集、沒看過的比劃者，測試**已凍結的部署系統**換人後的表現，補足 webcam 只有 1 位錄製者的限制。
這是純粹的外部測試：**結果不用來修改任何設定**（模型、特徵、前處理、參考影片、demo 句子都維持 2026-09-27 凍結點的版本）。

### 資料

- 來源：MS-ASL（Microsoft，2019），授權 C-UDA（與 WLASL 相同，只限學術／電腦分析用途）
  - 影片放在 `data/msasl/`，**不進 git、不上傳外部服務**；只把程式（`scripts/msasl_pilot.py`、`scripts/msasl_download.py`）commit
- 範圍：官方 **test 切分**、DEMO30 的 30 個詞（30 個詞在 MS-ASL 都有對應類別）
  - 官方切分本身是比劃者獨立（train 165 人／val 37 人／test 20 人，已確認三組沒有重疊）
- 排除與 WLASL 重複的片段：與 WLASL 來自同一支 YouTube 影片、且為同一個詞的片段一律排除（test 切分 30 詞：209 → 170 段）
  - 限制：WLASL 約 80% 的影片不是 YouTube 來源（signingsavvy、handspeak 等），這部分的重複無法比對
- 連結檢查（2026-11-19，`msasl_pilot.py`，只檢查不下載；學校網路，沒有出現被 YouTube 阻擋的錯誤）：
  - 來源影片 54 / 92 可用（59%），片段 **112 / 170 可用（66%）**；失敗原因：私人影片 24 支、已刪除或下架 14 支
  - 比劃者 **9 / 15 人**有可用片段，而且每位比劃者不是全部可用就是全部失敗
  - 112 段中比劃者 26 佔 64 段（57%），34 佔 19 段，101 佔 13 段，其餘 6 人共 16 段
  - drink、tell 沒有任何可用片段（實際涵蓋 28 個詞）；candy、later 各只有 1 段
  - 逐段結果：`data/msasl/pilot_log.csv`
- 下載：`msasl_download.py` 只下載標註的起訖秒數，依標註的比劃者方框裁切（寬高取偶數），畫面最高 720p，不含聲音

### 處理與模型（全部沿用凍結點）

- 關鍵點：在伺服器用 mediapipe 1.0.1 從裁好的片段抽取（與 webcam 主要結果 `reextract` 相同），不另做翻轉
- 前處理：a2d，與訓練和 webcam 評估相同的 `preprocess`，不改任何參數
- 模型：部署模型 GRU `29da7170…`、Transformer `328dba68…`，**主要結果用兩者機率平均**；GRU、Transformer 單獨的數字只列出參考
- 輸出仍是 30 類（含 drink、tell），不因為測試資料缺少這兩個詞而縮小候選範圍

### 評估方式

- 主要指標：機率平均的 **top-1 與 top-3**
- 同時報告三種彙總，不只挑其中一種：
  1. 全部片段合併（每段權重相同；會被比劃者 26 主導）
  2. **各比劃者分開**的準確率（至少列出 26、34、101；片段少於 5 段的比劃者合併成「其他」並註明人數）
  3. **各比劃者平均**（先算每人的準確率再平均，每人權重相同）
- 不確定性：95% 信賴區間用**以比劃者為單位的 bootstrap**（重抽比劃者，10,000 次）；只有 9 人，區間會很寬，照實報告
- 另外列出：逐詞準確率、常見混淆、全部幀都偵測不到手的片段數
- 與 webcam session B（76.7% / 94.0%）、資料集 signer 5 折（30 詞 80.5%）只做描述性比較，不做顯著性檢定

### 納入與排除（在看結果之前定下）

- 下載或裁切失敗的片段：排除，列出數量與原因
- 全部幀都偵測不到手的片段：**不排除**，照常預測並計入準確率，另外列出數量
- 評估前允許的唯一檢查：人工抽看裁切後的片段（**不看任何預測結果**），確認手沒有被裁掉；
  若發現裁切太緊，只能加大裁切邊界並重新裁切**全部**片段，且要在本節補記時間與原因

### 補記：加大裁切邊界（2026-11-19，在任何評估之前）

- 第一次下載的 112 段全部成功，長度與標註相符（差距 < 0.03 秒），最短 22 幀
- 人工抽看每段中間一幀（**未跑任何預測**）：多數裁切良好，但比劃者 34 的部分片段（basketball、man、mother 等）
  畫面過窄、手接近左右邊緣；比劃者 245 的 play、mother，以及比劃者 26 的 walk、like，手接近畫面下緣
- 依本節「納入與排除」允許的唯一調整：標註方框**左右與上方各擴大 10%、下方擴大 20%**（超出畫面則截到邊緣），
  **全部 112 段重新下載裁切**（`msasl_download.py --pad 0.10 --pad-bottom 0.20`，輸出 `data/msasl/clips_pad10_20/`），
  評估只用這一版；第一版（`data/msasl/clips/`）不使用
- 許多片段燒錄了寫有答案的字幕；模型只用關鍵點座標、不看像素，不影響評估
- 資料處理偏離：為了裁切檢查，第一版與加大邊界後的片段曾上傳到 Claude 檢查；另外曾透過 Gmail（自動轉存 Google 雲端硬碟，僅本人可存取）把片段傳給自己，下載到桌機後刪除。這些都與「不上傳外部服務」的規則不符，記錄於此；之後檢查只用本機產生的縮圖（`clips_pad10_20_check/`）

### 補記：伺服器重新下載（2026-11-29，在任何評估之前）

- 在 cguhpc2 以 Claude Code 自架 session（chuyi 帳號）執行，程式為 commit 23a7b47，事先通知 chuYi
- 標註檔：Microsoft 官方 `MS-ASL.zip`（2019-08 版），解壓於 `data/msasl/MS-ASL/MS-ASL/`；WLASL 用既有的 `data/meta/WLASL_v0.3.json`
  - 驗算：test 切分 30 詞 209 段 → 排除 WLASL 重複後 170 段、92 支影片、15 位比劃者，與本節登記相同
- 指令：`msasl_download.py --msasl-dir data/msasl/MS-ASL/MS-ASL --wlasl data/meta/WLASL_v0.3.json --log data/msasl/pilot_log.csv --out data/msasl`（邊界用預設 0.10／0.20）
- 環境：yt-dlp 2026.11.23（pip 裝進 aslcv，只多這一個套件）；ffmpeg 8.1.1 借用 `brainrot` 環境的執行檔（執行時臨時加進 PATH，不改環境）
- 第一次執行 110/112 成功：`FBimL8-ND3E` eat（217.084 秒）、`5LuS-TTg7rA` need（35.202 秒）在 yt-dlp 交給 ffmpeg 讀取 YouTube 串流時失敗（ffmpeg exit code 8），
  沒有出現 YouTube 阻擋訊息；同參數手動重試 7 次全部成功，判斷為偶發讀取錯誤（原錯誤只留最後一行，具體原因無法完全確認）。
  經使用者同意，**以原指令重跑**（程式跳過已存在的片段，只補這 2 段），最終 **112/112、9 位比劃者**，每位比劃者段數與登記相同；
  112 段長度皆與標註相符（差距 < 0.1 秒），最短 22 幀
- 縮圖 `clips_pad10_20_check/` 已產生，本次未人工檢視

### 結果（2026-11-29 04:32:31～04:44:41 CST，`outputs/msasl/summary_test.txt`、`eval_test.csv`）

- 試跑：`--dry-run --n 5`（隨機權重），流程完整跑完、無錯誤；輸出在 `outputs/msasl_dryrun/`、`data/msasl_kp_dryrun/`，**不是結果，不可引用**
- 執行偏離（正式評估第一次中斷）：04:11 第一次執行時，同一個指令因操作失誤被啟動兩次（04:11:14、04:12:58），
  兩個程序同時寫同一個關鍵點快取，導致快取檔損毀，04:23 第一個程序讀檔失敗（`zlib.error`）中斷，第二個程序被手動停止。
  報表只在全部片段處理完後才輸出，**兩者都沒有產生或顯示任何結果**（`outputs/msasl/` 未建立）。經使用者同意，刪除整個 `data/msasl_kp/` 後**只重跑一次**，即以下結果；程式與設定都沒有改
- sha256 檢查通過（GRU `29da7170…`、Transformer `328dba68…`）；mediapipe 1.0.1
- 資料：112 段、9 位比劃者、28 個詞；排除 0 段；全部幀都偵測不到手 0 段；每段偵測到手的幀比例中位數 0.96

主要結果（top-1 / top-3 %，[ ] 為以比劃者為單位的 bootstrap 95% 信賴區間，10,000 次）：

| 模型 | 全部片段 top-1 | 全部片段 top-3 | 各比劃者平均 top-1 | 各比劃者平均 top-3 |
|---|---|---|---|---|
| **機率平均（主要）** | **78.6 [75.0, 89.1]** | **89.3 [85.1, 98.7]** | **83.6 [72.3, 93.9]** | **94.0 [86.0, 99.4]** |
| GRU（參考） | 77.7 [68.1, 83.6] | 88.4 [83.3, 97.5] | 68.6 [46.2, 87.8] | 82.9 [60.1, 98.3] |
| Transformer（參考） | 75.9 [74.0, 85.7] | 85.7 [81.8, 98.4] | 86.0 [77.5, 94.4] | 92.0 [83.7, 98.1] |

- 各比劃者（機率平均，top-1 / top-3）：26：75.0 / 84.4（64 段）、34：84.2 / 94.7（19 段）、101：76.9 / 100（13 段）、138：100 / 100（6 段）、
  其他 5 人合併 80.0 / 90.0（10 段：245 3 段、90 3 段、29 2 段、132 1 段、9 1 段）
- 逐詞較低：need 12% / 50%（8 段）、eat 25% / 75%（4）、pizza 33% / 33%（3）、dog 50% / 50%（4）、doctor 57% / 100%（7）；其餘詞多為 67% 以上
- 常見混淆：need → deaf 3、need → no 2、dog → go 2
- 描述性對照（不做檢定）：webcam session B（1 人）76.7 / 94.0；資料集 signer 5 折（30 詞）top-1 80.5
- 解讀注意：
  - 全部片段的點估計靠近區間下緣，是因為比劃者 26 佔 57% 且準確率較低，重抽時少抽到 26 的樣本準確率會偏高；區間是比劃者層級的不確定性，只有 9 人，很寬
  - 結果主要代表比劃者 26；其他 6 人合計只有 16 段，個別比劃者的數字（例如 100%）樣本極小，無法判斷
  - 依登記，結果只報告，不據此修改任何設定

### 已知限制（報告時要寫）

- 有效比劃者只有 9 人，且主要是 3 人；結果主要代表比劃者 26
- MS-ASL 與 WLASL 的比劃者編號互不相通，**無法確認 MS-ASL 的比劃者是否也出現在 WLASL 訓練資料中**
- MS-ASL 多為 360p 的 YouTube 影片，背景、光線、鏡頭距離都比 webcam 更多樣，畫質也較低
- 比劃方式的變體（例如 WHAT 有多種比法）未經人工查核

### 待辦

- [x] 組員確認是否下載（YouTube 使用條款的風險由組員共同決定）：全組決議以 MS-ASL 作為資料補充
- [x] 下載 112 段（2026-11-19，在組員的電腦上，112/112 成功，9 位比劃者）
- [x] 把 `data/msasl/clips_pad10_20/` 與 `clips_pad10_20.csv` 放到伺服器（或在伺服器上用 `msasl_download.py` 重新下載；若重新下載的段數不是 112，要在本節補記）：2026-11-29 在伺服器重新下載，112/112（見「補記：伺服器重新下載」）
- [x] 寫 `scripts/msasl_eval.py`（沿用 `webcam_eval.py` 的模型載入與預測邏輯，輸出 `outputs/msasl/eval_test.csv`；`--dry-run` 用隨機權重試跑，不產生正式結果）
- [x] 依本節的評估方式跑一次並記錄結果：2026-11-29（見「結果」；第一次執行因重複啟動中斷、未產生結果，已記錄）

## A1 手勢操作：事先登記（2026-12-01 02:35 CST 撰寫；登記時間以本節的 commit 時間為準，在寫任何手勢程式、看任何結果之前）

目的：demo 時比劃者不碰鍵盤，用手勢選前三名、確認、重比、送出句子。**辨識系統（模型、前處理、參考影片、決策規則）完全不動**，
手勢只是在辨識結果之外加的操作介面；鍵盤操作保留。
本次只做不需要新影片的部分（使用者今晚無法錄影）：規則、程式、合成資料單元測試、用現有手語資料量「誤觸率」。
**手勢本身的辨識率要等筆電錄影，現在沒有數字。**

### 座標與基本量

- 輸入：MediaPipe 手部 21 點（與 `src/aslcv/keypoints.py` 同一份，slot 0/1），送進 MediaPipe 的畫面不翻轉（與辨識相同）
- 先做長寬比校正：x × 寬、y × 高（像素），只用 2D；z 不用（雜訊大）
- 掌長 `palm` = 手腕(0) 到中指根(9) 的距離，所有門檻都用掌長的倍數，與離鏡頭遠近無關
- 影像 y 向下，「往上」= y 變小

### 每一幀的靜態判斷（每隻手分開算）

- 四指（食、中、無名、小指）伸直／彎曲：`r = 指尖到手腕距離 / 指根到手腕距離`
  - `r ≥ 1.5` 伸直，`r ≤ 1.2` 彎曲，中間 = 不確定（該幀這隻手不判任何手勢）
- 拇指伸直：拇指尖(4) 到食指根(5) 距離 ≥ 0.8 掌長；≤ 0.5 掌長為收起；中間不確定
- 1 根手指 ONE：只有食指伸直，其餘三指彎曲（拇指不管）
- 2 根手指 TWO：食指＋中指伸直，無名指、小指彎曲，拇指收起
- 3 根手指 THREE：食＋中＋無名伸直、小指彎曲（拇指不管）；或 ASL 的 3（拇指＋食＋中伸直、無名、小指彎曲）
- ONE/TWO/THREE 另外要求伸直的手指**朝上**：每根伸直手指的指尖比指根高 ≥ 0.5 掌長（排除往前、往旁邊指的手語）
- 比讚 THUMB：四指都彎曲、拇指伸直，且拇指尖比拇指根(2) 高 ≥ 0.5 掌長
- 兩隻手判出不同手勢 → 該幀算 NONE
- 雙手合掌 PRAYER（兩隻手都要偵測到）：兩手掌心（0、5、9、13、17 的平均）距離 ≤ 0.8 平均掌長、
  兩中指尖距離 ≤ 0.6 平均掌長、每隻手至少 3 指伸直、兩隻手中指尖都高於各自手腕

### 時間上的觸發條件

- 靜態手勢（ONE、TWO、THREE、THUMB、PRAYER）：**連續 0.5 秒**（依實際幀率換算幀數 N，30 fps = 15 幀）每一幀都判成同一個手勢，
  而且這段時間手腕（PRAYER 用兩手中點）的 x、y 範圍都 ≤ 0.6 掌長（手要停住；手語多半在動）
- 搖手 WAVE：最近 1.5 秒內，同一隻手
  - 至少 80% 的幀有偵測到這隻手，其中至少 60% 的幀是張開的手（四指中 ≥ 3 指伸直）
  - 手腕 x 的方向反轉（每次擺動幅度 ≥ 0.5 掌長才算，用遲滯判斷）≥ 3 次，也就是約一個半來回
- 不應期：觸發後要先看到 NONE（或沒偵測到手）連續 0.3 秒，才能再觸發下一次，避免一個讚被算成兩次

### 狀態機（「辨識中」一律當手語）

| 狀態 | 進入方式 | 解讀哪些手勢 |
|---|---|---|
| 辨識中（錄一個詞） | 空白鍵開始 | **全部不解讀**，一律當手語 |
| 等待確認（畫面有前三名） | 空白鍵結束、辨識完成 | ONE/TWO/THREE = 選第幾名（只反白，不確認）；THUMB = 確認反白的那個（一般模式預設第 1 名；退路模式一定要先用手指選）；WAVE = 都不對、重比 |
| 閒置（詞與詞之間） | 確認或重比之後 | 只解讀 PRAYER = 送出造句（至少有 1 個確認的詞）|

- 選擇與確認分兩步（手指只反白、讚才確認），一個誤觸不會直接改掉結果
- 進入「等待確認」或「閒置」後先等 0.5 秒才開始解讀（讓比劃者把手放下）
- 詞的開始與結束仍用空白鍵（本次不做自動切段）

### 誤觸率評估（用現有手語資料，不需要新影片）

- 問題：如果比劃者在系統解讀手勢的狀態下比手語（或手語的動作被當成控制手勢），會不會誤觸？
- 資料（都是手語、沒有任何控制手勢，所以任何觸發都算誤觸）：
  1. **webcam**（`data/webcam_reextract/`，session A + B 共 300 段，1 位比劃者 = demo 的人，伺服器 mediapipe 1.0.1 關鍵點）——主要
  2. MS-ASL test（`data/msasl_kp/clips_pad10_20/`，112 段、9 位比劃者）
  3. WLASL（`data/keypoints/`，全部 11,880 段，含預訓練用的詞，多位比劃者）
- 指標：
  - 逐幀：每個靜態手勢被判出的幀比例
  - 逐段（主要）：把整段手語當成在「等待確認／閒置」狀態下發生，依上面的觸發條件，**至少觸發一次**的片段比例，分手勢列出
  - 95% 信賴區間用 Wilson（以片段為單位；同一比劃者的片段不獨立，區間偏窄，照實註明）；列出誤觸最多的詞
- 解讀：這是**偏悲觀的上限**——實際 demo 在等待確認時比劃者通常是把手放下，不會比手語；而且片段開頭結尾有放手的過程
- 敏感度分析（只描述，不用來選參數）：穩定時間 0.3 / 0.5 / 0.8 秒、拿掉「手要停住」條件、拿掉「手指朝上」條件
- 本節所有門檻在看結果之前定下；**看到誤觸結果後不改門檻**。之後若要調整門檻，只能依筆電錄的手勢影片（dev），
  改了要在這裡記成事後變更，並用改過的門檻重跑全部誤觸率
- 已知風險（現在無法驗證）：雙手合掌時兩手互相遮擋，MediaPipe 可能只抓到一隻手或把兩隻都標成同一邊，PRAYER 可能抓不到；
  搖手太快時關鍵點可能掉幀

### 結果（2026-12-01，`scripts/gesture_false_trigger.py` → `outputs/gesture/summary.txt`、`summary.csv`、`clips_*.csv`；報告 `docs/gesture_report.md`）

- 程式：`src/aslcv/gesture.py`（規則、觸發、狀態機）、`tests/test_gesture.py`（合成關鍵點 10 組測試，全過）、
  `scripts/demo.py --gestures`（選用；不加時行為不變；只在伺服器做了無畫面煙霧測試，**未在筆電實測**）
- 誤觸率（登記門檻，至少觸發一次的片段比例，Wilson 95%）：

| 資料 | 任何控制動作 | 讚或搖手 | 搖手 | 合掌 |
|---|---|---|---|---|
| webcam 300 段／1 人 | 14.3% [10.8, 18.8] | 11.7% [8.5, 15.8] | 10.7% | 0/300 |
| MS-ASL 112 段／9 人 | 25.0% [17.9, 33.8] | 12.5% [7.6, 19.9] | 12.5% | 0/112 |
| WLASL 11,880 段／78 人 | 15.4% [14.7, 16.0] | 9.5% [9.0, 10.0] | 8.8% | 6/11,880 |

- 主要誤觸是搖手：demo 詞 COMPUTER 10/10、WHAT 8/10、WANT 6/10（webcam）；其次 1 根手指（DEAF 5/10）
- 偏悲觀上限（假設在等待確認時比手語）；Wilson 區間把片段當獨立，偏窄（WLASL 各比劃者 0~40%）
- **手勢辨識率：待筆電錄影，沒有數字**；依登記，看到結果後沒有改任何門檻，之後要調只能依錄影的 dev 資料
- 執行偏離（照實記錄）：
  - 02:35 跑完 webcam、MS-ASL 後，執行環境換了 runner，未推送的三個程式檔遺失，中斷到 22:36。
  - 依原內容重建三個檔案，重跑後 webcam、MS-ASL 的結果與 02:35 逐列相同，才接著跑 WLASL。
  - 單元測試在第一次執行前修了 3 處測試本身的預期錯誤，規則程式沒改。
  - 本節標題寫「02:35 撰寫」，實際 commit 時間是 02:33:05。

## A1-2 自動切段：事先登記（登記時間以本節的 commit 時間為準，在寫切段程式、看任何切段結果之前）

目的：詞的開始／結束不用再按空白鍵，demo 完全不碰鍵盤（使用者 2026-12-01 決定）。**辨識系統不動**：模型、`preprocess`（含它自己的頭尾休息幀裁切）都照凍結點；
切段只決定「哪些幀送進 preprocess」。鍵盤操作保留，`--auto-segment` 為選用旗標。

### 規則（`src/aslcv/segment.py`，依實際幀率換算幀數）

- 「活動幀」= 至少偵測到一隻手。與凍結的 `preprocess` 裁休息幀用的條件相同（`present.any`），所以模型看到的輸入與按鍵切段同一種
- 待命（armed）：進入「閒置」後，要先連續 **0.5 秒**沒有活動幀才開放開始（手要先放下；剛比完讚、剛確認的手不會直接變成下一個詞）
- 開始：待命後連續活動 **0.15 秒** → 開始錄一段，並把開始前 **0.3 秒**的幀一起放進這段
- 結束：連續 **0.6 秒**沒有活動幀 → 這段結束（手放下 0.6 秒後才出結果，這是設計上的延遲）；或長度到 **6 秒**強制結束
- 太短：第一個到最後一個活動幀相距不到 **0.3 秒** → 丟掉，回到閒置（不算一個詞）
- 結束後照舊：送進凍結的模型 → 前三名 → 「等待確認」（等待確認時不切段，手勢規則照 A1）

### 對 A1 狀態機的變更（事後變更，在看任何切段結果之前）

- 原 A1 登記：「辨識中」一律當手語、不解讀任何手勢。但雙手合掌（送出）一定要把手舉起來，自動切段下一舉手就會進入辨識中，合掌永遠送不出去
- 改為：自動切段的辨識中，**只解讀 PRAYER**（條件與 A1 相同：連續 0.5 秒、手停住）；觸發時丟掉這一段，若已有確認的詞就送出造句，沒有就只是丟掉
- 其他手勢在辨識中仍一律當手語；按鍵切段（不加 `--auto-segment`）時行為與 A1 登記相同
- 依 A1 結果，PRAYER 在手語上的誤觸率很低（WLASL 6 / 11,880、webcam 0 / 300），這裡會再量一次「手語被合掌吃掉」的比例

### 離線評估（現有 webcam 錄影，不需要新影片；**只評估，不用結果調任何參數**）

- 資料：`data/webcam_reextract/chuyi/` session A（驗證）與 session B（最終測試）各 150 段；兩個都只評估、分開報告。
  依 STATUS 的資料角色，session B 不可拿來調整，本節任何門檻都不依 A 或 B 的結果修改；之後要調只能依新的筆電錄影（dev）
- 次要：MS-ASL 112 段（片段是依標註剪好的，開頭結尾休息很少，只描述）
- 模擬：每段前面補 1.0 秒、後面補 1.5 秒「沒有手」的幀（模擬手放下的待命與結束），從閒置狀態逐幀餵進切段器
- 主要指標（每段）：
  1. 切段結果：**剛好一段**（正確）／**沒切到**（0 段）／**切成兩段以上**（只用第一段，後面的會被當成等待確認時的動作）
  2. 用「第一個有效段」送進凍結模型（機率平均，部署設定；GRU 單獨也列）的 top-1 / top-3，與同一段按鍵切段（原始片段）的 top-1 / top-3 並列；
     沒切到的算錯
  3. 第一名與按鍵切段不同的段數（兩個方向分開數）
  4. 被 PRAYER 丟掉的段數
- 先做檢查：原始片段用同一份程式重算的機率平均要等於已登記的數字（session A 78.0% / 96.7%、B 76.7% / 94.0%），不相等就停止
- 只做描述性比較，不做顯著性檢定（150 段、1 人）
- 已知限制（離線測不到）：真實 demo 裡手放在桌上或身體前面仍被偵測到、旁人入鏡、抓臉等日常動作的誤啟動，要用筆電錄影量

### 結果（2026-12-01 23:02 CST，`scripts/segment_eval.py` → `outputs/segment/summary.txt`、`eval_*.csv`；報告 `docs/gesture_report.md` 後半）

- 程式：`src/aslcv/segment.py`、`tests/test_segment.py`（6 組，全過）、`demo.py --auto-segment`（選用；無畫面整合測試通過，**未在筆電實測**）；
  `GestureTracker` 加 `only` 參數（自動切段錄製中只看 PRAYER）
- 檢查：原始片段重算的機率平均與登記相同（A 78.0/96.7、B 76.7/94.0、MS-ASL 78.6/89.3），sha256 為凍結點

| 資料 | 剛好一段 | 按鍵 top-1/top-3 | 自動 top-1/top-3 | 第一名改變 |
|---|---|---|---|---|
| session A | 150/150 | 78.0 / 96.7 | 78.7 / 96.0 | 1（錯→對） |
| session B | 149/150 | 76.7 / 94.0 | 76.0 / 94.0 | 1（對→錯） |
| MS-ASL | 112/112 | 78.6 / 89.3 | 78.6 / 89.3 | 1（對錯不變） |

- 唯一沒切好：session B `like_5`，錄影開頭手還舉著 0.37 秒 → 切成兩段。太短丟掉 0 段，被合掌丟掉 0 段
- 依登記，看到結果後沒有改任何參數；session B 只評估
- 限制：片段本來就是按鍵切好的（頭尾手都放下），只測了「在片段裡找得到詞」；真實 demo 的誤啟動要筆電錄影
- 評估前修正：切段器開始前緩衝少留一幀（浮點誤差，程式 bug）、兩處測試預期錯誤；demo 錄製中按空白鍵會當掉的 bug

## demo 改用機率平均：事先登記（登記時間以本節的 commit 時間為準，在改程式之前）

- 發現：凍結點（2026-09-27 19:40:55）寫明部署模型「**預設用兩者機率平均**」，webcam 最終測試（session B 76.7% / 94.0%）、MS-ASL、A1-2 自動切段評估也都用機率平均；
  但 `scripts/demo.py` 是凍結點之前（commit `d899968`，2026-09-27 14:34）寫的，`--model` 預設只載入 GRU，從來沒有照凍結點的部署設定跑。使用者 2026-12-02 決定改正
- 性質：讓 demo 程式符合**已凍結的**部署設定，不是改辨識系統——模型檔、前處理、詞表、平均方式都不變
- 改法：
  - `demo.py` 預設載入 `models/final/gru_demo30_a2d.pt` 與 `transformer_demo30_a2d.pt`，先檢查 sha256 等於凍結點（`29da7170…`、`328dba68…`），不同就停止
  - 各自 softmax 後取平均（與 `webcam_eval.py`、`msasl_eval.py` 同一種算法），再排出前三名
  - `--model <檔案>` 保留為選用：指定時只用那一個模型（備案、除錯用），畫面標出用的是哪一種
- 驗證（不看新結果做任何選擇；預期必須完全相同）：
  1. 用 demo 的預測函式，對 `data/webcam_reextract` session A、B 各 150 段重算，**每一段的前三名與機率**都要和 `outputs/webcam/eval_chuyi_{A,B}.csv` 的機率平均列相同（機率到小數兩位）；
     整體要等於登記的 78.0% / 96.7%、76.7% / 94.0%。不同就停止、找原因，不改模型
  2. 伺服器 CPU 量每個詞的推論時間（只用 GRU vs 機率平均，各 300 段），只描述；筆電上的時間要另外量
  3. 無畫面整合測試（假攝影機，與 A1-2 相同做法）走完一句

### 結果（2026-12-02，`scripts/demo_ensemble_check.py` → `outputs/demo_check/summary.txt`）

- `demo.py` 預設改為 GRU + Transformer 機率平均（啟動時檢查 sha256，不同就停止；已用錯誤雜湊測過會停止）；`--model <檔案>` 為選用的單一模型
- 逐段檢查通過：session A、B 各 **150/150 段前三名與機率完全相同**；top-1 / top-3 = 78.0 / 96.7、76.7 / 94.0，與登記相同
- 推論時間（伺服器 CPU 4 執行緒，每個詞）：只用 GRU 中位數 12.5 ms → 機率平均 18.6 ms（多約 6 ms）；筆電要另外量，但與 MediaPipe 每幀約 80 ms 相比很小
- 無畫面整合測試：機率平均把 session A `want_1` 認成 WANT（與 webcam 評估記錄相同），只用 GRU 時是 WHAT（與舊 demo 相同）；不加任何旗標時行為不變
- 意義：demo 從現在起與所有已報告的數字（webcam 最終測試、MS-ASL、自動切段）用同一種辨識設定；之前的 demo 只用 GRU（session B GRU 77.3 / 91.3）

## 控制手勢錄製計畫（2026-12-02 登記，在錄製之前；步驟見 `docs/gesture_recording_guide.md`）

- **G1 = dev**：6 種控制手勢 × 10 次（round 1~6 平常、7~8 離鏡頭遠一點、9~10 換手）+ 10 段日常動作（`idle`）；
  可以看結果、調整手勢門檻，調整要記成事後變更並重跑 A1 誤觸率
- **G2 = 測試**：手勢門檻定案之後才錄，只評估、不調整
- 另外在筆電上用 `demo.py --gestures --auto-segment` 實際走 3 句 × 2 次，人工記錄有沒有走完、誤觸、認不出
- 錄製工具沿用 `webcam_record.py`（`--words one two three thumb wave prayer` / `idle`、`--no-reference`），輸出 `data/webcam/chuyi/sessionG1/`

## X3 控制手勢錄製計畫（G1）：修訂登記（2026-12-03；登記時間以本節的 commit 時間為準，在錄製 G1 之前）

取代上一節「控制手勢錄製計畫（2026-12-02）」中 G1 的鏡頭、手勢種類、次數與每輪條件；資料角色不變。G1 尚未錄製，沒有看過任何手勢資料，所以這是錄製前的計畫變更，不是看結果後的變更。

- **鏡頭：筆電內建鏡頭 `--camera 0`**（不是 session B 用的 1 號）。G1、G2、X7 demo 實測全部用這顆
  - 偏離 `docs/gesture_recording_guide.md`（寫 `--camera 1`）。原因：demo 現場用內建鏡頭，手勢門檻要用 demo 的鏡頭調
  - 錄製說明本次沒有改（之後第二階段一起更新）；**這次錄 G1 以本節的指令為準**
  - **更正（2026-12-03，G1 錄完後由使用者告知）**：這台筆電的內建鏡頭是 **`--camera 1`**，登記時把編號寫成 0，意思不變（就是內建鏡頭）。
    G1 實際用 1 號錄（`log.csv` 的 camera 欄全部是 1）；本節與「A1 擴充」X7 一節的 `--camera 0` 都應讀作 `--camera 1`，G1idle、G2、X7 都用 1 號。
    session A、B 的 `log.csv` camera 欄也都是 1，所以上面「不是 session B 用的 1 號」「偏離錄製說明（寫 `--camera 1`）」兩句不成立：
    編號與 session A／B 相同（是否同一顆實體鏡頭，取決於當時有沒有接外接鏡頭，這裡無法從資料確認）
- **手勢：one two three thumb wave prayer fist，7 種 × 20 次**（session G1）
  - fist（握拳：五指都彎、拇指收起）先錄起來；要不要真的加「握拳刪除上一個詞」之後再決定，不加就不使用這些片段
- **每輪條件**（畫面上方的 `round k/20`）：
  - round 1~12：平常的位置與慣用手
  - round 13~16：往後坐 30~50 公分（離鏡頭遠一點）
  - round 17~20：換另一隻手（prayer 照常雙手）
- **日常動作 idle：10 段**，動作清單照 `docs/gesture_recording_guide.md` 第 2 節
  - 放在**另一個 session `G1idle`**：`webcam_record.py` 的順序檔 `order.csv` 是每個 session 資料夾一份，第一次執行時就固定了詞表，
    同一個 session 第二次用 `--words idle` 會沿用手勢的順序檔、錄不到 idle（舊說明也有這個問題）。G1idle 的角色與 G1 相同（dev）
- **角色不變**：G1（含 G1idle）= dev，可以看結果、調門檻，調了要記成事後變更並重跑誤觸率；G2 = 測試，門檻定案後才錄，只評估、不調整
- 錄之前先確認筆電上**沒有** `data/webcam/chuyi/sessionG1/`（若有舊的 `order.csv`，會沿用舊的 6 種 × 10 次順序）

指令（筆電；其餘做法照錄製說明：手先放下 → 空白鍵開始 → 做手勢停住約 1.5 秒（搖手左右揮約 2 秒；握拳停住約 2 秒）→ 手放下 → 空白鍵結束）：

```bash
python scripts/webcam_record.py --signer chuyi --session G1 --words one two three thumb wave prayer fist --reps 20 --no-reference --camera 0
```

```bash
python scripts/webcam_record.py --signer chuyi --session G1idle --words idle --reps 10 --no-reference --camera 0
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1idle
```

```bash
bash scripts/sync_webcam_to_server.sh
```

## A1 擴充：一步／兩步確認、握拳、X1／X2／X5／X7／X8：事先登記（2026-12-03；登記時間以本節的 commit 時間為準，在改程式、跑任何新評估之前）

前提：辨識系統（模型、前處理、參考影片、決策規則）不動；A1 已登記的手勢規則與門檻不動（要改只能依 G1，記成事後變更）。
**資料角色**：webcam session B 是最終測試，本節任何決定都**不使用 B**；B 的數字只列出來。

### 一步／兩步確認（兩種都做，`demo.py --steps 1|2`，預設維持 2 = A1 已登記的行為）

- 兩步（現行）：等待確認時 1/2/3 根手指只反白，比讚確認反白的那個（沒反白 = 第 1 名；退路模式一定要先反白）
- 一步：1/2/3 根手指直接確認第 1/2/3 名；比讚 = 確認第 1 名（退路模式下比讚無效，一定要用手指）
- 兩種模式的搖手（重比）、合掌（送出）、手勢門檻、穩定時間都相同
- **預設模式的決定規則**：下面兩個條件**都成立**用一步，否則用兩步
  1. X1：session A 上，一步「沒比劃卻被加了詞」的片段比例 − 兩步的比例 **< 5 個百分點**
  2. X7：10 次實測（每種模式）合計，一步的最終錯詞數 **≤** 兩步
- **照實註明**：A1 已經看過各手勢的誤觸次數（webcam A+B 合計 1 根手指 7、2 根 1、讚 3），兩種模式只差在手指手勢，
  所以條件 1 的結果大致可以預期；實際的決定因素是條件 2（X7）

### X1：一步／兩步的離線誤觸（`scripts/gesture_steps_trigger.py`，不載入辨識模型）

- 資料與 A1 相同：webcam session A（150 段，**用來決定**）、session B（150 段，只列出）、MS-ASL 112 段、WLASL 11,880 段（只描述）
- 模擬：每段從頭到尾都當成在「等待確認」狀態（偏悲觀上限，與 A1 相同；不加 0.5 秒的等待），逐幀餵進 `ControlState`（A1 門檻），
  看第一個「結束等待」的動作：**加了詞**（確認）、**丟掉**（重比）、或都沒有；兩步模式下的反白不算結束
- 指標：加了詞的片段比例、丟掉的片段比例（Wilson 95% 區間；片段不獨立，區間偏窄）；兩種模式並列

### ✊ 握拳 = 刪除上一個詞（`--fist`，選用；要不要正式採用由使用者決定，X2 的條件是必要條件）

- 判斷（每隻手）：四指都彎曲（A1 的 `r ≤ 1.2`，沒有不確定的手指）且拇指收起（拇指尖到食指根 ≤ 0.5 掌長）；不要求朝向
- 觸發：連續 **1.0 秒**、手停住（手腕範圍 ≤ 0.6 掌長，與 A1 相同）；不應期與 A1 相同
- 有效狀態：**閒置**（詞與詞之間，且至少有 1 個確認的詞）。只在閒置狀態才計算握拳，等待確認時的判斷與 A1 完全相同（不會因為一隻手握拳而讓另一隻手的 1 根手指判不出來）
- 自動切段（`--auto-segment`）：手一舉起就開始錄，閒置時看不到握拳；所以錄詞時也解讀握拳（與合掌相同：觸發時丟掉這一段並刪除上一個詞）
- 鍵盤 `d` 照常可用

### X2：握拳在手語上的誤觸率（同一支 `gesture_steps_trigger.py`）

- 資料同 X1；指標：至少觸發一次握拳的片段比例（Wilson）、逐幀判成握拳的比例、誤觸最多的詞
- **決定只用 session A、MS-ASL、WLASL**（session B 只列出）：
  - 閒置狀態（按鍵切段）可以用：三者的片段比例都 **≤ 5%**
  - 自動切段的錄詞中可以用：三者都 **≤ 2%**（錄詞時一定在比手語，條件較嚴）
  - 不符合的話，對應的模式下不用握拳（只用鍵盤 `d`）；門檻要調只能依 G1，記成事後變更並重跑

### 畫面（不影響任何判斷）

- 按住進度圈：目前持續的靜態手勢、而且在目前狀態有效時，在那隻手旁邊畫圓圈，依「已持續時間 / 需要時間」填滿，旁邊寫手勢意思
- 手指變色：等待確認與閒置狀態下，每根手指依 `finger_states` 上色（伸直綠、彎曲灰、不確定黃）
- 手勢說明：右上角只列出目前狀態有效的手勢

### X7：實際走 demo，一步 vs 兩步（筆電內建鏡頭 `--camera 0`，按鍵切段）

- 句子：5 個 demo 句（WANT PIZZA、WHAT WANT、WANT COMPUTER、MOTHER LIKE PIZZA、WHO GO SCHOOL），每種模式各走 2 輪，共 20 次
- 順序：第 1 輪每句先一步再兩步，第 2 輪每句先兩步再一步
- 開始／結束比詞用空白鍵（兩種模式相同）；確認、重比、刪除、送出都用手勢；`--fist` 依 X2 結果決定開或關，兩種模式相同
- `demo.py --log <檔案> --target "<句子>"` 自動記錄事件（時間、狀態、手勢、動作、前三名、確認的詞、送出的詞序列）
- 指標：**最終錯詞數**（送出的詞序列與目標的編輯距離，加總 10 次；決定規則條件 2）、每個詞從出現前三名到確認的秒數（中位數）、重比與刪除次數、碰鍵盤次數（除空白鍵外）
- 只有 1 人、每種模式 10 次：時間差距若很小，照實寫「這個樣本量無法判斷」

### X5：規則式 vs 小分類器（第四階段做；本節先登記，在看 G1 任何結果之前）

- 範圍：單手靜態手勢 ONE、TWO、THREE、THUMB、FIST 與 NONE；搖手、合掌維持規則式
- 訓練：只用 G1 與 G1idle。手勢片段取中間 50% 的幀、有偵測到手的才用（兩隻手都有時取手腕較高的那隻），標籤 = 片段的手勢；G1idle 有手的幀全部標 NONE
- 特徵：21 點的 2D 座標（長寬比校正後）減手腕、除以掌長，共 42 維
- 模型：kNN（k = 5，特徵標準化）與 MLP（sklearn，1 層 64 個神經元，其餘預設，random_state 0）；**兩者都報告，不調超參數、不挑其中一個**
- 使用方式：取代單幀的 `hand_gesture`，其餘（穩定時間、手停住、不應期、狀態機）不變
- 評估：G2 每段第一個觸發是否等於標籤（7 種手勢 + idle）；手語誤觸率用 session A、MS-ASL、WLASL（B 只列出）；與規則式（X4 調整後的門檻）並列，只做描述性比較

### X8：筆電延遲與記憶體（用 Ollama 量，9/27 登記的引擎；不是 oMLX）

- 量：qwen3.5:4b 暖機後每句延遲（含重試，dev 集 20 句）、整套 demo 的記憶體、MediaPipe 幀率
- **demo.py 預設 LLM 現在不改**（仍是 qwen2.5:7b）：566c21e 的規則還差「MacBook Air 暖機後 ≤ 3 秒」；X8 通過才改成 qwen3.5:4b，沒通過照 566c21e 的下一步

### 程式與檢查（2026-12-03，commit `8c62046`，在跑 X1／X2 之前）

- `src/aslcv/gesture.py`：`FIST`（只在 `fist=True` 時判斷，穩定 1.0 秒）、`ControlState(steps=1|2, fist=)`、進度 `progress()`、有效手勢 `valid()`
- `scripts/demo.py`：`--steps 1|2`（預設 2）、`--fist`、`--log`／`--target`（X7 事件記錄）；畫面加進度圈、手指變色、右上角有效手勢說明；
  `d` 鍵與握拳共用 `delete_last()`；**預設 LLM 沒改**（仍 qwen2.5:7b，等 X8）
- `scripts/gesture_steps_trigger.py`：X1、X2；`docs/gesture_recording_guide.md` 改版（內建鏡頭、7 種 × 20、G1idle、X7 順序表、X8 指令）
- 檢查：
  - 舊的 `gesture_false_trigger.py` 用新程式重跑 webcam、MS-ASL、WLASL，`clips_*.csv` 與 12/1 的輸出**逐列相同**（A1 登記的結果不受影響）
  - 單元測試 `test_gesture.py`（新增握拳、一步、進度 2 組，共 12 組）、`test_segment.py`、`test_sentence.py` 全過
  - 無畫面整合測試（假攝影機、假時鐘；session A 的 want_1、pizza_1 關鍵點 + 合成手勢）：一步、兩步各走完「比詞 → 手指／讚確認 → 握拳刪除 → 合掌送出」，
    事件記錄正確；兩段的前三名與機率和 `eval_chuyi_A.csv` 的機率平均列相同（want 0.43／what 0.30、candy 0.17／pizza 0.15）
- 已知、未處理：demo.py 造句用的是現行 prompt（`make_sentence`），dev 集比較選出的是改良 prompt（`make_sentence_v2`）；X8 通過、改 qwen3.5:4b 時要一起改

### X1／X2 結果（2026-12-03 16:04:24～16:04:59，`scripts/gesture_steps_trigger.py` → `outputs/gesture_steps/summary.txt`、`summary.csv`、`clips_*.csv`）

偏悲觀上限（假設在等待確認時比手語）；Wilson 區間把片段當獨立，偏窄。

| 資料 | 一步：加了詞 | 兩步：加了詞 | 搖手丟掉（兩種相同） | 握拳誤觸 |
|---|---|---|---|---|
| **webcam session A（決定用）** | 4.0% [1.9, 8.5]（6/150） | 1.3% [0.4, 4.7]（2/150） | 12.0% | 2.7% [1.0, 6.7]（4/150） |
| MS-ASL 112 段／9 人 | **12.5%** [7.6, 19.9] | 0.0% [0, 3.3] | 12.5% | 0.9%（1/112） |
| WLASL 11,880 段／78 人 | **6.6%** [6.2, 7.1] | 0.7% [0.6, 0.9] | 8.8% | 0.5%（59） |
| webcam session B（只列出） | 3.3% | 0.7% | 9.3% | 4.0% |

- **X1 條件 1：成立**（session A 一步 − 兩步 = 2.67 個百分點 < 5）；條件 2 等 X7
  - 照實註明：在其他比劃者上差距較大（MS-ASL 12.5 個百分點、WLASL 5.9 個百分點），一步在「換人」時加錯詞的風險明顯較高；依登記只用 session A 決定，這點只描述、報告時要寫
  - 一步加了詞最多的詞：session A deaf 3/5、help 2/5；MS-ASL deaf 5/6
- **X2 握拳**（A 2.67%、MS-ASL 0.89%、WLASL 0.50%）：
  - 閒置（按鍵切段）可以用（都 ≤ 5%）：**是**
  - 自動切段錄詞中可以用（都 ≤ 2%）：**否**（session A 2.67% 超過）→ 自動切段時不用握拳，只用鍵盤 `d`
  - 誤觸最多的詞：session A yes 2/5（YES 本身就是握拳）、doctor、work 各 1/5
  - 要不要正式採用握拳由使用者決定；X7 依此決定兩種模式都開或都關
- 依登記套用 X2 結果（不是調整）：`demo.py` 自動切段錄詞中只看合掌、不解讀握拳（`--fist` 只在按鍵切段的閒置狀態有效）
- **D1：採用握拳刪除，只在按鍵切段的閒置狀態有效**（使用者決定，2026-12-04；依 X2，自動切段錄詞中不用握拳，只用鍵盤 `d`）

## X8：筆電 LLM 延遲結果，與筆電／伺服器輸出核對（2026-12-03）

### 筆電執行（使用者回報；`outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv`，已 rsync 到伺服器，檔案時間 16:06:42）

- 2026-12-03 約 16:07，MacBook Air 上 Ollama（Apple Metal 後端）：`bench_llm.py --model qwen3.5:4b --prompt improved --think off --dev --tag air`
  - 晚於 X8 登記（`f0b0003`，15:59:23），X8 的指標是「dev 集 20 句暖機後每句延遲（含重試）」
- **X8 LLM 延遲：dev 20 句暖機後每句 1.36～2.20 秒，全部 ≤ 3 秒；重試 0、退回 0** → 566c21e 的第二個條件（暖機後 ≤ 3 秒）**成立**
- 不在登記指標內、照實記錄：bench 開頭 demo 五句的暖機段，WHAT WANT 有一次 3.57 秒（同一句在 dev 段 1.37 秒）；第一次呼叫（含載入模型）8.28 秒
- X8 其餘兩項（整套 demo 記憶體、MediaPipe 幀率）還沒量

### 為什麼要核對

筆電（Metal）與伺服器（CUDA）的 Ollama 底層都是 llama.cpp，但浮點運算不同，temperature 0 也不保證一字不差。
566c21e 第一個條件（qwen3.5:4b 意思對 19 句，與最好的 20 句差 ≤ 1）是 9/28 用**伺服器**的輸出判的；demo 與 E5 實際用的是**筆電**的輸出。

### 核對規則（**看過筆電輸出之後才登記**）

- 照實註明：筆電 20 句的輸出，使用者與 Claude（另一個對話，使用者貼上整段輸出）在登記前都已看過；已知 WALK LATER 在筆電上是「我後來會走路」
  （伺服器 9/28 為「我稍後會走路」）。所以本規則不是盲的；判分原則與門檻都沿用 9/28 與 566c21e，不另訂新門檻
- 比對：`bench_llm.py --compare` 把筆電每句的 en、zh_tw 與 `runs.csv` 同模型、同 prompt、同 thinking 的 t0 比較，產生判分表 `docs/llm_air_judge.csv`
  - en 與 zh_tw 都相同 → 沿用 9/28 的判分（`scored.csv`）
  - 有不同 → 由**組員**照 9/28 的同一套原則逐句判（意思、文法、繁中，寫理由），填進判分表；原則見「dev 集比較結果」一節
    （只照抄詞序列 → 錯；主詞換人、否定消失 → 意思錯；繁中加內容或意思跑掉，例如「後來」變成過去 → 錯）
- 判定：筆電的「意思對」句數代入 566c21e 第一個條件，**≥ 19 句**（與 qwen3.8:27b 最好的 20 句差 ≤ 1）→ 成立；不到 19 句 → 照 566c21e 的下一步（先試 qwen3.5:9b）
- 不論結果，demo 與 E5 正式評估以**筆電上的實際輸出**為準；E5 在哪一邊跑要在跑之前寫明
- `demo.py` 預設 LLM 改 qwen3.5:4b（連同改良 prompt）要等這個核對成立才改；這是看過筆電輸出後加上的條件，照實註明

### 比對結果與判分表（2026-12-03 約 16:17，`bench_llm.py --compare … --judge docs/llm_air_judge.csv`）

- 輸出完全相同 **15 / 20**；不同 5 句：WHO WANT PIZZA、WHAT DOG EAT、WALK LATER 只有繁中不同（英文相同）；NO LIKE APPLE、WORK LATER 英文與繁中都不同
  - NO LIKE APPLE：筆電 `No, I do not like apple.`／伺服器 `I do not like apples.`；WORK LATER：筆電 `I work later.`／伺服器 `I will work later.`
- 規則細節的修正（看過上面的差異清單後、任何判分之前）：登記寫「en 與 zh_tw 都相同才沿用」，改成**逐欄沿用**——與 9/28 相同，意思、文法只看英文，繁中只看 zh_tw；
  英文相同 → 意思、文法沿用 9/28，zh_tw 相同 → 繁中沿用。所以 WALK LATER 的「意思對」沿用 9/28（英文相同），「我後來會走路」只影響繁中
- 判分表 `docs/llm_air_judge.csv`：待組員判 **7 欄**（NO LIKE APPLE、WORK LATER 的意思與文法；5 句的繁中）
- 照實註明：沿用的意思對有 18 句，判定門檻是 ≥ 19，**結果取決於 NO LIKE APPLE、WORK LATER 兩句的判分**；判分的組員會知道這一點，判分理由要寫清楚

### 判分結果（2026-12-04 約 13:50，組員判；`docs/llm_air_judge.csv` 7 欄填完）

- 做法：Claude 先列出每一格在 9/28 判分（`docs/llm_dev_judge_en.csv`、`llm_dev_judge_zh.csv`）裡相同或幾乎相同的前例，組員看過後決定**全部照前例**判
  - NO LIKE APPLE `No, I do not like apple.`：意思 1、文法 0（9/28 同一句同判：apple 缺複數或冠詞）
  - WORK LATER `I work later.`：意思 1、文法 1（9/28 `I work later` 判「口語可接受」）
  - 繁中：誰想要披薩？ 1、那個狗狗吃什麼？ 1、不，我不喜歡蘋果。 1；我後來會走路。 0、我後來工作。 0（9/28 前例：後來 = 過去）
- 照實註明：9/28 的前例是 Claude 判的，這次是組員沿用同一套標準；WORK LATER 少了未來式，是表中最寬鬆的一格（改判意思錯則 19 句，結論不變）
- **筆電 qwen3.5:4b（改良 prompt、thinking 關）：意思對 20 / 20、文法對 19 / 20、繁中對 18 / 20**
- **566c21e 第一個條件：20 ≥ 19 → 成立**；第二個條件（暖機後 ≤ 3 秒）X8 已成立 → 下一步 S2：`demo.py` 預設 LLM 改 qwen3.5:4b（連同改良 prompt）
- 繁中兩句錯都是「後來」被當成「稍後」用，demo 時繁中翻譯可能出現這種時態錯誤

### S2：demo 預設 LLM 改成 qwen3.5:4b + 改良 prompt（2026-12-04 約 14:10）

- 依據：566c21e 兩個條件都成立（上面的判分結果、X8 延遲）；照登記的下一步改，沒有另訂規則
- `scripts/demo.py`：`--llm-model` 預設 `qwen3.5:4b`，新增 `--prompt`（預設 `improved` = `make_sentence_v2`）；
  設定與判分時相同：thinking 關、temperature 0、seed 0、num_ctx 2048（= `bench_llm.py --think off`）
  - 備案：`--llm-model qwen2.5:7b --prompt current`（舊的部署設定，只出英文）
  - 畫面英文下面加一行繁中，同時印在終端機；英文沒通過 §7.1 檢查（退回詞序列）時不顯示繁中。
    中文直接用 `cv2.putText`：OpenCV 5 的執行檔內建 WenQuanYi Micro Hei 字型（伺服器系統上沒有這個字型檔，畫得出來）
  - `--log` 的 meta 多記 `prompt`
- 伺服器核對（Ollama 0.34.4，GPU 0，用完卸載並關閉）：用 demo 的 `send()` 跑 dev 集 20 句（dev 集可用，不是評估集），
  英文與繁中跟 9/28 伺服器 t0（`runs.csv`）**20 / 20 一字不差** → demo 確實用的是判過分的設定；暖機後每句 0.34～0.48 秒
  - Ollama 關掉時顯示 `[LLM unavailable] WANT`，不顯示繁中；`--prompt current` 也跑得通
  - 截圖檢查畫面：英文、繁中兩行都完整顯示
- 沒驗證的：筆電上的 webcam 實際操作（伺服器沒有攝影機、OpenCV 是 headless）；筆電的 opencv-python 5.0.0.93 預期也內建同一個字型，要在筆電確認繁中顯示正常

### G1 錄製紀錄（使用者回報，2026-12-03）

- 7 種 × 20 = 140 段，16:16～16:23 錄製（晚於 X3 修訂登記 15:57:13 與 A1 擴充登記 15:59:23）；內建鏡頭 `--camera 1`
- 被拒 4 段，已重錄；fist_1 重錄過，`log.csv` 以 16:16:38 那一列為準
- G1idle、G2、X7 尚未錄；G1 尚未同步到伺服器（同步後核對 `log.csv` 段數、時間與上面的回報）

### S3：G1 同步後核對（2026-12-04，伺服器；只核對資料完整性與錄製條件，**沒有跑任何手勢判斷**）

- 檔案：`data/webcam/chuyi/sessionG1/` 140 段 .mp4 + 140 個 `_ts.npy`；`data/webcam_laptop/chuyi/sessionG1/` 140 個 .npz（`version.txt`：mediapipe 1.0.0）
- `log.csv` 141 列：fist_1 有兩列（16:11:41 第一次、16:16:38 重錄），以 16:16:38 為準 → 去重後 **140 段 = 7 種 × 20 次，每種 rep 1~20 各一次**；`order.csv` 140 列，與 X3 相同
- 有效錄製時間 **16:16:38～16:23:07**（與回報相符），晚於 X3 修訂登記 15:57:13 與 A1 擴充登記 15:59:23；被覆蓋的 fist_1 第一次（16:11:41）也晚於兩個登記
- camera 全部 1、fps 30；每段 1.13～2.73 秒（中位數 1.87）；錄製預覽偵測率 0.200～（中位數 0.321），沒有低於拒收門檻 0.20 的段
- `rejects.csv` 4 段（one 11、three 16、fist 16、fist 17，都是偵測不到手），各在 2~3 秒內重錄 → 與回報「被拒 4 段，已重錄」相符
- 幀數：每一段 `log.csv`、.mp4、`_ts.npy`、筆電 .npz 四者一致；沒有任何一段全部幀都偵測不到手
- 筆電 .npz 的檔案時間是 12/4 **15:58:22～16:03:24**（rsync 保留筆電時間；.mp4 時間與 `log.csv` 逐秒一致，所以筆電時鐘可信），與回報的 16:05~16:10 差約 7 分鐘，不影響資料
- 偵測到手的幀比例（筆電 .npz，每段中位數）各手勢 0.36～0.44：每段約有一半以上是手放下的幀
- **X3 每輪條件無法從資料確認、且看起來沒有照做**（只用關鍵點的手大小與左右標記，沒有看手勢判斷）：
  - round 13~16（往後坐 30~50 公分）：單手片段的掌長中位數 104.5 px，round 1~12 為 108.9 px，只小約 4%
  - round 17~20（換另一隻手）：24 段單手片段全部和 round 1~12 一樣被標成同一邊（slot 1），沒有任何一段換邊
  - 待使用者確認實際做法；在確認之前，G1 的「遠距離」「換手」兩種條件不分開報告
- 其他：`data/webcam/chuyi/` 下另有 sessionC（9/29，3 段：candy、deaf、who）與 sessionD（10/1，4 段：before、man、work、yes），STATUS.md 沒有記錄，本次未使用

### S3 回覆與更正（使用者，2026-12-04 約 16:20）

- **G1 第 13~20 輪沒有照 X3 計畫錄**：沒有往後坐、沒有換手；140 段全部是平常位置、慣用手（與 S3 從關鍵點看到的一致）
- 偏離 X3 修訂登記的每輪條件；原因：錄製時沒有照條件做。G1 已錄的資料不改、不重錄
- **更正**：筆電抽 G1 關鍵點的時間是 **12/4 15:58～16:03**（以檔案時間為準）；使用者先前回報的 16:05~16:10 是錯的

## G1b 補錄計畫：事先登記（2026-12-04；登記時間以本節的 commit 時間為準，在看任何 G1 手勢判斷結果之前、錄 G1b 之前）

到本節 commit 為止，沒有對 G1 跑過任何手勢判斷（S3 只核對了檔案、幀數、偵測率、手的大小與左右標記）。

- **新 session `G1b`**，角色同 G1 = **dev**（可以看結果、調門檻；調了要記成事後變更並重跑誤觸率）
  - 另開 session 的原因同 G1idle：`order.csv` 每個 session 資料夾一份，沿用 G1 會錄到 G1 的順序
- 鏡頭：內建鏡頭 **`--camera 1`**
- 手勢：one two three thumb wave prayer fist，**7 種 × 8 輪 = 56 段**
  - **round 1~4：往後坐 30~50 公分**（離鏡頭遠一點）
  - **round 5~8：換另一隻手**（prayer 照常雙手）
  - 其餘做法同 G1：手先放下 → 空白鍵開始 → 做手勢停住約 1.5 秒（搖手左右揮約 2 秒；握拳停住約 2 秒）→ 手放下 → 空白鍵結束
- **分析時的條件分組（取代 X3 的每輪條件）**：
  - G1 的 140 段全部當成「平常條件」
  - 「遠距離」只用 G1b round 1~4；「換手」只用 G1b round 5~8
- 錄之前先確認筆電上沒有 `data/webcam/chuyi/sessionG1b/`
- 錄完後先核對（同 S3）：段數、時間晚於本節 commit、camera 欄、幀數一致；並用手的大小與左右標記確認兩種條件真的有做到
- G1idle 照 X3 的計畫（`--camera 1`、10 段），不受本節影響

指令（筆電）：

```bash
python scripts/webcam_record.py --signer chuyi --session G1b --words one two three thumb wave prayer fist --reps 8 --no-reference --camera 1
```

```bash
python scripts/webcam_record.py --signer chuyi --session G1idle --words idle --reps 10 --no-reference --camera 1
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1b
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1idle
```

```bash
bash scripts/sync_webcam_to_server.sh
```

## X8：筆電辨識速度（使用者回報，2026-12-04 16:25，MacBook Air，`bench_latency.py --video data/reference/want.mp4`）

- MediaPipe Hand + Pose：每幀 **39.7 ms**（約 25.2 fps；51 幀的離線影片，不是 demo 現場的攝影機幀率）
- preprocess：0.99 ms
- 分類器（每個詞一次）：CPU GRU 256 **2.36 ms**、Transformer 128 **1.08 ms**、Transformer 256 2.45 ms；
  MPS 都比較慢（GRU 19.10、Transformer 128 4.21、256 5.71 ms）→ demo 用 CPU（`demo.py`／`webcam_eval.load_model` 本來就載到 CPU，程式不用改）
- 意思：部署設定（GRU 256 + Transformer 128 機率平均）每個詞的分類約 2.36 + 1.08 + 0.99 ≈ 4.4 ms，遠小於 MediaPipe 的一幀；速度瓶頸在 MediaPipe
- X8 尚未量：整套 demo 的記憶體、demo 現場的攝影機幀率（下次開鏡頭時量）

## X10 學習曲線：事先登記（D3，使用者 2026-12-04 決定要做；登記時間以本節的 commit 時間為準，在寫程式、跑任何訓練之前）

**性質：分析用。訓練出的模型不存、不部署；凍結的辨識系統（部署模型、前處理、參考影片、決策規則）完全不動。** 只用 WLASL 資料集，不碰 webcam（session B 是最終測試）與 MS-ASL。

問題（README P7）：只用一部分訓練影片重訓，準確率是不是還在上升？如果到 100% 還在明顯上升，補影片（P10）可能有幫助；已經平了，補影片效益低。

### 設計

- 流程：照正式比較用的 `scripts/ablation3d.py`——同一套 signer 5 折（`signer_folds(seed=0)`）、a2d、10 個增強版本、
  從**比劃者獨立預訓練**（`models/pretrain/strict_a2d_*`，每個外層折排除該折測試比劃者）微調，微調設定不變
- 模型大小**固定為部署的大小**：GRU 256、Transformer 128（不做內層選大小，所以 100% 的數字會和巢狀選模的 75.8／76.9／80.5 不同）
- 比例：每個外層折的訓練影片取 **25%、50%、75%、100%**
  - 每個詞分開抽（每詞取 `max(1, round(比例 × 該詞影片數))`），**巢狀**：同一個 seed 下 25% ⊂ 50% ⊂ 75% ⊂ 100%
  - 增強版本跟著原影片一起取；測試折不變（每個比例都用同一個完整的外層測試折）
- seed：0、1、2（同時決定抽樣與訓練的亂數）；5 折 × 3 seed × 4 比例 × 2 模型
- 詞彙：**demo30（主要）**、all100（次要）
- 注意：預訓練資料（WLASL 其他詞）**沒有**跟著減少；所以曲線回答的是「同樣的預訓練下，30／100 詞本身的影片多寡」

### 評估

- 每個（比例、seed、外層折）：GRU、Transformer、**機率平均**（兩者 softmax 平均，主要）的 top-1、top-3
- 報告：各比例的平均 ± 標準差（3 seed），以及每折（3 seed 平均）的數字
- **判斷「還在上升」**（主要：demo30、機率平均 top-1，75% → 100%，5 個外層折配對，每折取 3 seed 平均；措辭沿用 9/27 的規則）：
  - 5/5 折 100% 較高 → 「還在上升」
  - 4/5 → 「多數折還在上升」
  - 其餘 → 「看不出還在上升（這個樣本量無法判斷是否已經平了）」
  - 同時列出平均差；50% → 100%、25% → 50% 也用同樣方式列出，只描述
- 先做檢查：100% 的 GRU 256、Transformer 128 外層 top-1（3 seed × 5 折平均）要與 `outputs/ablation3d/demo30_a2d.csv`、`demo30_a2d_tf.csv`
  同大小的外層結果（77.1%、77.4%）相差 ≤ 1.0 點；超過就停下來找原因，不報告曲線
- 只描述，不做其他顯著性檢定；all100 的結果同樣列出，但結論以 demo30 為準

### 執行

- 新程式 `scripts/learning_curve.py`（重用 `ablation3d.py` 的預訓練路徑與微調設定），輸出 `outputs/learning_curve/`（不進 git）
- 伺服器 GPU 0（先看 `nvidia-smi`，有人用就等）、`nice`；模型只在記憶體裡評估，不寫檔

### X10 結果（2026-12-04 16:32～17:22 CST，`scripts/learning_curve.py` → `outputs/learning_curve/summary.txt`、`runs.csv`）

- 檢查通過：100% 的外層 top-1 與 ablation3d 既有結果相同（GRU 256 77.1 vs 77.1、Transformer 128 77.4 vs 77.4，差 0.0）；全部 240 組（2 詞彙 × 4 比例 × 3 seed × 5 折 × GRU／Transformer）跑完、沒有錯誤
- 機率平均 top-1／top-3（%，3 seed 平均 ± 標準差；每折訓練影片數為約數）：

| 訓練影片比例 | demo30（每折約 70／144／209／272 支） | all100（每折約 213／427／615／806 支） |
|---|---|---|
| 25% | 61.0 ± 1.5 ／ 80.6 | 48.8 ± 2.4 ／ 66.9 |
| 50% | 73.1 ± 0.2 ／ 88.5 | 62.9 ± 1.3 ／ 79.7 |
| 75% | 77.9 ± 0.6 ／ 92.5 | 68.9 ± 0.8 ／ 83.8 |
| 100% | 79.8 ± 1.2 ／ 93.3 | 72.7 ± 0.5 ／ 86.2 |

- **主要判斷（demo30、機率平均 top-1、75% → 100%）：平均 +2.0 點，4/5 折較高 → 「多數折還在上升」**（每折 −0.5、+3.9、+1.0、+2.0、+3.5）
- 描述：demo30 每多 25% 影片的增加量 +12.1 → +4.8 → +2.0（變小，但還沒看到平）；all100 為 +14.1 → +5.9 → +3.8，75% → 100% 是 5/5 折較高
- GRU、Transformer 單獨的曲線形狀相同（見 summary.txt）；100% 的機率平均 79.8 與巢狀選模的 80.5 不同，是因為這裡固定部署的大小（登記時已說明）
- 解讀限制：只到現有資料量（100%），**不能外推**「補多少影片會多幾點」；預訓練資料沒有跟著減少；5 折 × 3 seed，seed 間標準差約 0.2～2.4 點
- 依登記：分析用，模型沒有存檔、沒有部署，凍結系統不變

## demo 語音輸出 `--speak`（2026-12-10，使用者要求）

- 新增 `src/aslcv/speech.py` 與 `demo.py --speak`：LLM 造好句子後，用 macOS 內建的 `say` 在背景念出來（先英文 `--en-voice`，預設 Samantha；再繁中 `--zh-voice`，預設 Meijia）
- **預設關閉**；不改辨識（凍結點不動）、不改 LLM 的輸出與檢查程式（`sentence.py` 未改，§7.2 的 sha256 鎖定不受影響）：只念 `send()` 已經決定好的 `st.sentence`、`st.zh`
- LLM 連不到（`[LLM unavailable] …`）時不念；新句子送出時先停掉還沒念完的舊句子；找不到 `say` 時自動停用；指定的聲音沒裝時改用系統預設聲音
- X7 的記錄檔格式不變（meta 列沒有加欄位）；X7 照登記不加 `--speak`
- 單元測試 `tests/test_speech.py`（4 組，用假的播放函式，不需要 `say`）；`test_gesture.py`、`test_segment.py`、`test_sentence.py` 照舊全過
- 筆電上還沒實際聽過：要在筆電確認兩個聲音都有（`say -v '?' | grep -E 'Samantha|Meijia'`）

## 雙手食指交叉 ✖ = 重比：事先登記（2026-12-10，使用者決定；在改程式、補錄、跑任何評估之前）

- 理由：使用者 12/10 試 demo 時搖手多次沒反應，認為動態手勢太難；改提供一個靜態的「三個都不對、重比」手勢
- 名稱 `CROSS`；**選用**（`demo.py --cross`），不加時所有判斷與 A1／A1 擴充登記完全相同（X1、X2、G1 的既有結果不受影響）
- 有效狀態：**只在等待確認時**（與搖手相同）；動作 = 重比（與搖手、`r` 鍵相同）。**搖手與 `r` 鍵保留**當備案
- 判斷（單幀）：兩隻手都偵測到；每隻手都是「食指伸直、中／無名／小指彎曲」（拇指不管、不要求手指朝上）；
  兩隻食指的線段（指根 5 → 指尖 8，2D 像素座標）相交
- 觸發：沿用靜態手勢的規則——連續 0.5 秒（`HOLD_S`）穩定、兩手腕中點的範圍 ≤ 0.6 掌長（`STILL`），含不應期
- 優先順序：`--cross` 開啟且在等待確認時，先判斷交叉；**兩隻手都是「食指伸直」但沒有交叉 → 當成 NONE**
  （避免一步模式在交叉成形前就誤選第 1 名）。合掌的判斷在交叉之前、不變
- 資料（皆由使用者以內建鏡頭 `--camera 1` 錄）：
  - **G1c**（dev，可看可調，調了記成事後變更）：`cross` × 20；round 1~12 平常位置、13~16 往後坐 30~50 公分、17~20 換兩手上下（哪一隻手在前）
  - 誤觸：沿用 G1idle（日常動作）；另外 G1 的 one（單手比 1）不可觸發 CROSS
  - G2（測試）要加入 `cross`，只評估、不調整
- 指標：G1c 漏抓率（Wilson 95% CI）；G1idle 誤觸次數；G1c 中「交叉成形前先觸發 1/2/3/讚」的比例（一步、兩步各算）
- 已知風險：兩手重疊時 MediaPipe 可能偵測不到其中一隻手或關鍵點跳動 → 漏抓率可能偏高；若 G1c 漏抓率過高，依 G1c 調整或維持搖手為主

### 程式（2026-12-10，在登記 `3220938` 之後、補錄 G1c 之前）

- `src/aslcv/gesture.py`：`CROSS`、`index_only()`、`is_cross()`；`frame_gesture(..., cross=)`、`GestureTracker(cross=)`、`ControlState(cross=)`
  （交叉只在等待確認判斷，動作 = 重比）；`cross=False` 時判斷與 A1／A1 擴充完全相同
- `scripts/demo.py --cross`：畫面右上角加說明「cross index fingers = none correct, sign again」；X7 記錄檔格式不變
- 單元測試 `tests/test_cross.py` 8 組（合成手）：交叉判斷、遠近、不加 `--cross` 時行為不變、兩手比 1 沒交叉 = NONE、
  一步模式先分開比 1 再交叉不會先確認第 1 名、只在等待確認有效、合掌不受影響；其他測試照舊全過
- 還沒在真實 webcam 資料上看過；G1c 補錄指令見 `docs/gesture_recording_guide.md`

## S3：G1b、G1idle 同步後核對（2026-12-10，伺服器；`scripts/gesture_s3_check.py`；只核對資料完整性與錄製條件，**沒有跑任何手勢判斷**）

- 檔案：`data/webcam/chuyi/sessionG1b/` 56 段 .mp4 + 56 個 `_ts.npy`，`sessionG1idle/` 10 + 10；`data/webcam_laptop/chuyi/` 對應 56、10 個 .npz（mediapipe 1.0.0）
- `log.csv`：G1b 56 列、沒有重複 = **7 種 × 8 輪，每種 rep 1~8 各一次**；G1idle 10 列 = rep 1~10；`order.csv` 56、10 列
- 錄製時間：G1b **12/10 14:40:09～14:43:11**、G1idle **14:46:22～14:47:20**，都晚於 G1b 登記的 commit（`c72ff21`，12/4 16:20:50）；筆電 .npz 檔案時間 14:48:55～14:51:21
- camera 全部 1；fps 30，只有 G1b prayer_1（27.6）、fist_1（29.1）略低；每段 G1b 1.17～3.47 秒（中位數 2.10）、G1idle 1.63～5.17 秒（中位數 2.48）
- 錄製預覽偵測率最低 G1b 0.224、G1idle 0.225，都不低於拒收門檻 0.20；`rejects.csv`：G1b 0 段，G1idle 4 段（idle 2 兩次、idle 6、idle 10，都是偵測不到手，各已重錄）
- 幀數：每一段 `log.csv`、.mp4、`_ts.npy`、筆電 .npz 四者一致；沒有任何一段全部幀都偵測不到手
- **遠距離（round 1~4）：有做到**。單手片段（prayer 以外）的掌長中位數 76.0 px，G1（平常）106.7 px，小約 29%；每種手勢都變小（−12%～−30%，prayer −8%）
  - round 5~8 的掌長中位數也是 76.5 px：**換手的那 4 輪也是坐在遠處錄的**，所以「換手」與「遠距離」兩個條件混在一起
- **換手（round 5~8）：資料上看不出有換手**。三種獨立的訊號都顯示 round 5~8 用的是和 G1 同一隻手：
  - MediaPipe 左右標記：24 段單手片段全部是 slot 1（與 G1 的 120 段相同）
  - pose 手腕：24 段都是 16 號手腕（與 G1 的 120 段相同）比較高，也就是舉起來的是同一隻手
  - 手的位置：24 段都在兩肩中點的同一側（x 差中位數 −0.158；G1 −0.161）
  - 待使用者確認實際做法；在確認之前，「換手」條件不報告
- G1idle 10 段齊全；內容（做了哪些日常動作）無法從資料確認

### S3（G1b）回覆（使用者，2026-12-10）

- **G1b 第 5~8 輪沒有換手**：仍用慣用手，坐在遠處錄（與 S3 從關鍵點看到的一致）。偏離 G1b 登記的每輪條件；原因：錄製時沒有照條件做。已錄的資料不改、不重錄
- **分析時的條件分組（取代 G1b 登記的分組）**：「平常」= G1 140 段；「遠距離」= G1b 全部 56 段（round 1~8 都是遠處、慣用手）；
  **「換手」條件不做、不報告**（G1、G1b 都沒有換手的資料）
- 限制：控制手勢只有慣用手的資料，用另一隻手比時認不認得出來，目前沒有資料可以回答

## S4（X4）手勢門檻調整：事先登記（2026-12-10；登記時間以本節的 commit 時間為準，在對 G1／G1b／G1idle 跑任何手勢判斷之前）

到本節 commit 為止，沒有對 G1、G1b、G1idle 跑過任何手勢判斷（S3 只核對了檔案、幀數、偵測率、手的大小、左右標記、pose 手腕）。
辨識系統（模型、前處理、參考影片、決策規則）不動；session B 與之後的 G2 都不參與任何決定。

### 資料與條件

- dev：**平常** = G1 140 段（7 種 × 20）、**遠距離** = G1b 56 段（7 種 × 8）、**日常動作** = G1idle 10 段；換手不做（見 S3 回覆）
- 關鍵點用筆電抽的 `data/webcam_laptop/chuyi/session*/`（mediapipe 1.0.0，與 demo 相同）

### 模擬方式（每段獨立，從第 1 幀開始，不加進入狀態後的 0.5 秒等待，與 X1 相同）

- one、two、three、thumb、wave：當成在**等待確認**，`GestureTracker(fist=False)`（= `ControlState` 在等待確認時的設定）
- prayer、fist：當成在**閒置**，`GestureTracker(fist=True)`（= 加 `--fist` 時閒置的設定）
- 每段看**第一個觸發**：等於標籤 = **認出**；是別的手勢 = **認錯**；整段都沒有觸發 = **漏掉**
  - 不限制「該狀態有效的手勢」：例如閒置時觸發了 ONE 也算認錯（偏嚴格，因為追蹤器會因此進入不應期）
- 觸發時間：從第一個偵測到手的幀到觸發的秒數（只描述）
- G1idle：每段同時跑等待確認與閒置兩種設定，任何觸發都算**誤觸**

### 指標

- 主要：每種手勢的認出比例，平常、遠距離分開列，也列合併（每種 28 段）；全部 196 段合計的認出段數
- 次要：認錯段數、漏掉段數、觸發時間中位數；G1idle 誤觸段數（只有 10 段，只描述）

### 要不要調（決定規則）

- **不調**：7 種手勢合併後的認出比例**都 ≥ 26/28（約 93%）**，而且 196 段合計認錯 ≤ 2 段 → 門檻維持登記值，定案
- 否則依下面的候選表調整

### 候選門檻（一次只改一個，其餘維持登記值；候選值事先列出，不加其他值）

| 參數 | 登記值 | 候選值 |
|---|---|---|
| `HOLD_S`（靜態手勢穩定秒數） | 0.5 | 0.3、0.4、0.6 |
| `STILL`（手停住，掌長倍數） | 0.6 | 0.8、1.0 |
| `UP`（手指朝上，掌長倍數） | 0.5 | 0.3、0.4 |
| `EXT`（四指伸直） | 1.5 | 1.4 |
| `CURL`（四指彎曲） | 1.2 | 1.3 |
| `THUMB_EXT`（拇指伸直） | 0.8 | 0.7 |
| `THUMB_IN`（拇指收起） | 0.5 | 0.6 |
| `PRAYER_CENTER` | 0.8 | 1.0、1.2 |
| `PRAYER_TIP` | 0.6 | 0.8、1.0 |
| `WAVE_AMP`（搖手幅度） | 0.5 | 0.3、0.4 |
| `WAVE_REV`（搖手反轉次數） | 3 | 2 |
| `WAVE_DET`（搖手偵測比例） | 0.8 | 0.6 |
| `WAVE_OPEN`（搖手張開比例） | 0.6 | 0.4 |
| `FIST_HOLD_S`（握拳穩定秒數） | 1.0 | 0.7 |

### 選擇程序

1. 每個候選值在 196 段上算認出段數與認錯段數；**比登記值多認出 ≥ 2 段、且認錯沒有增加**的才算「有改善」。同一參數有多個有改善的值時，取認出最多的；平手取最接近登記值的
2. 有改善的候選再算手語誤觸（與 A1、X2 同一批資料：webcam session A、MS-ASL 112 段、WLASL 11,880 段；session B 只列出）：
   - 等待確認的「任何控制動作」比例（A1 的指標）：三者都**比登記值增加 ≤ 2.0 個百分點**
   - 閒置的合掌比例：三者都增加 ≤ 1.0 個百分點
   - 握拳（只限 `FIST_HOLD_S`、`CURL`、`THUMB_IN` 等影響握拳的參數）：三者都仍 ≤ 5%（X2 閒置可用的條件）
   - G1idle 誤觸段數不比登記值多
   - 不符合任何一條 → 這個候選淘汰
3. 通過的候選依「多認出的段數」由多到少依序加入（貪婪）：每加一個就重算 196 段與上面所有限制，認出段數沒有比上一步多或違反限制就不加
4. 最後的組合 = 新門檻；只有登記值通過就維持登記值
5. 候選值都不改善時照實寫「在候選範圍內調不出來」，門檻維持登記值，並寫出失敗的主要原因（只描述）

### 定案之後

- 新門檻寫進 `src/aslcv/gesture.py`，記成**事後變更**（依 G1／G1b 調整），`tests/test_gesture.py` 要通過
- 用新門檻重跑 `scripts/gesture_false_trigger.py`（A1 誤觸率）與 `scripts/gesture_steps_trigger.py`（X1、X2）：只報告新數字；
  若 X2 判定改變（握拳在閒置可不可以用），照實寫，D1 由使用者重新決定
- 之後才可以錄 G2（測試，只評估、不調整）；X7 也用定案的門檻

### 限制（事先寫明）

- 只有 1 人、只有慣用手；遠距離每種只有 8 段；G1idle 只有 10 段
- dev 上挑出的門檻在 dev 上的數字偏樂觀，真正的辨識率要看 G2
- 程式：`scripts/gesture_tune.py`，輸出 `outputs/gesture_tune/`（不進 git）

### S4 結果（2026-12-10 15:27:56～15:29:33，`scripts/gesture_tune.py`（commit `d6b5f1c`）→ `outputs/gesture_tune/summary.txt`、`dev_*.csv`、`sign_*.csv`）

- 檢查：登記值的手語誤觸與 A1／X2 相同（WLASL 等待 15.38%、MS-ASL 25.00%、webcam A 16.00% + B 12.67% = A+B 14.33%；握拳 A 2.67%、MS-ASL 0.89%、WLASL 0.50%）
- **登記值在 dev 上：196 段只認出 48 段（24%）**，認錯 0、漏掉 148；G1idle 誤觸 0/10

| 手勢 | 平常 /20 | 遠距離 /8 | 合併 /28 |
|---|---|---|---|
| one | 6 | 7 | 13 |
| two | 10 | 6 | 16 |
| three | 7 | 8 | 15 |
| thumb | 1 | 0 | 1 |
| wave | 0 | 0 | 0 |
| prayer | 1 | 1 | 2 |
| fist | 0 | 1 | 1 |

- 依登記判定「要調」；候選一次改一個：有改善的 HOLD_S 0.3（+48）、0.4（+36）、STILL 0.8（+20）、1.0（+30）、CURL 1.3（+2）、THUMB_EXT 0.7（+3）、WAVE_DET 0.6（+3）
  - 手語誤觸限制淘汰：HOLD_S 0.3（webcam A 等待 +10.67pp 等）、STILL 1.0（webcam A +4.00pp）、WAVE_DET 0.6（WLASL +3.22pp、MS-ASL +2.68pp、G1idle 誤觸 2）
  - 程式只對每個參數取最好的一個值去檢查限制，所以 HOLD_S 0.4、STILL 0.8 沒有檢查（同一參數取認出最多的，是登記的做法）
  - 通過：CURL 1.3、THUMB_EXT 0.7；貪婪合併兩者都加入
- **依登記程序的結果：CURL 1.3 + THUMB_EXT 0.7**，認出 54/196（只有 thumb 從 1 → 7/28 有變），手語誤觸 webcam A 等待 18.00%、MS-ASL 25.89%、WLASL 16.36%
- **失敗的主要原因（只描述，看過結果之後的診斷）：錄的手勢比規則需要的時間短，而且合掌時 MediaPipe 大多只抓到一隻手**
  - 每段「手連續出現在畫面」的最長時間中位數只有 0.67～0.73 秒（one、two、three、thumb、fist），wave、prayer 0.93 秒，含舉手和放下手；
    錄製說明是「停住約 1.5 秒（搖手約 2 秒、握拳約 2 秒）」
  - 靜態手勢要穩定 0.5 秒且手停住，扣掉舉手、放手後常常不夠；握拳要 1.0 秒，幾乎不可能
  - 搖手要 1.5 秒的視窗裡 80% 的幀有手，手只出現約 0.9 秒，**規則上就不可能觸發**
  - 合掌：兩手同時被偵測到的幀，每段中位數只有 10.5 幀；大部分時間 MediaPipe 只抓到一隻手（A1 報告已列為風險）
  - 這些都不是候選表裡的參數能解決的，所以除了 thumb，候選值幾乎沒有作用
- **暫停**：依登記，下一步是把 CURL 1.3、THUMB_EXT 0.7 寫進 `gesture.py`，再重跑 A1、X1、X2。這一步還沒做，因為主要問題不在這兩個參數上，先讓使用者決定接下來怎麼處理
  （例如重錄較長的手勢，或重新登記規則本身的改法）。G2 在門檻定案之前不錄

## G1L 慢速手勢補錄 + S4 重跑：事先登記（2026-12-14，使用者決定；登記時間以本節的 commit 時間為準，在錄 G1L 之前）

使用者看過 S4 結果（登記值 48/196，主因是手勢錄得太短）後決定：重錄較慢的手勢，再依 S4 登記的程序重跑。
**S4 第一次的結果（CURL 1.3 + THUMB_EXT 0.7）不採用、沒有寫進 `gesture.py`**；重跑的起點仍是 A1 登記值。

### G1L 錄製（dev，可以看結果、調門檻；調了要記成事後變更）

- 新 session **`G1L`**，內建鏡頭 **`--camera 1`**；one two three thumb wave prayer fist，**7 種 × 10 輪 = 70 段**
- 每段：手先放下 → 空白鍵開始 → 比好手勢後**停住 2 秒**（**搖手連續揮 3 秒**；**握拳停住 2 秒**）→ 手放下 → 空白鍵結束
  - 建議心裡默數「一千零一、一千零二」；不開 demo、不看進度圈（錄製工具沒有進度圈）
- **round 1~7：平常位置、慣用手；round 8~10：往後坐 30~50 公分**（慣用手）；畫面上方的 `round k/10` 會顯示第幾輪
- CROSS 不在 G1L 裡（已有 G1c）；換手不做
- 錄之前先確認筆電上**沒有** `data/webcam/chuyi/sessionG1L/`

指令（筆電）：

```bash
ls data/webcam/chuyi/sessionG1L
```

```bash
python scripts/webcam_record.py --signer chuyi --session G1L --words one two three thumb wave prayer fist --reps 10 --no-reference --camera 1
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1L
```

```bash
bash scripts/sync_webcam_to_server.sh
```

### 錄完後核對（同 S3，`scripts/gesture_s3_check.py` 加上 G1L；不跑手勢判斷）

- 段數 70、每種 rep 1~10 各一次；時間晚於本節 commit；camera 1；四種檔案幀數一致
- **時間條件**：每段「手連續出現」的最長時間，每種手勢的中位數要 ≥ 2.0 秒（wave ≥ 3.0 秒）；未達到的照實記錄，仍照下面的程序跑，結果註明
- **遠距離**：round 8~10 的掌長中位數要比 round 1~7 小（G1b 約小 29%）；看不出來的話照實記錄，遠距離不分開報告

### S4 重跑（程序、候選表、限制都與「S4（X4）手勢門檻調整：事先登記」相同，只換資料與段數門檻）

- **決定只用 G1L**：平常 = round 1~7（49 段）、遠距離 = round 8~10（21 段），合併 70 段；誤觸仍用 G1idle 10 段與手語資料（webcam A、MS-ASL、WLASL；B 只列出）
- G1、G1b（短手勢）**只列出、不參與決定**：使用者說「必要時加上 G1、G1b」，這裡事先定為「一律列出、不用來決定」，避免看完結果再選資料
- 不調：7 種手勢**每種都 ≥ 9/10**，而且 70 段合計認錯 ≤ 1 → 維持 A1 登記值
- 有改善：比登記值**多認出 ≥ 2 段（70 段中）**、認錯沒有增加；其餘（候選值、手語誤觸限制、G1idle、貪婪合併）照原登記
- 程式：`scripts/gesture_tune.py` 加上選擇資料的參數，預設照舊；先用新程式在 G1／G1b 上重跑，確認得到與 12/10 相同的數字（48/196、54/196），才跑 G1L
  （12/10 之後 `gesture.py` 加了 CROSS，`cross=False` 時判斷應不變，這一步順便確認）

### 合掌的追加檢查

- 在 G1L 的 prayer 10 段裡，算「手出現的幀中，兩隻手都偵測到的比例」
- **每段中位數 < 50% → 判定「合掌多半只抓到一隻手」**：不論 S4 結果如何，另外提出送出手勢的替代方案（另行登記、由使用者決定；本節不決定替代方案）

### 定案之後（同原登記）

- 新門檻寫進 `gesture.py`（事後變更），重跑 A1、X1、X2；之後才錄 G2、跑 X7

### G1L 錄製回報與決定（使用者，2026-12-14）

- 錄製：12/14 16:08:09～16:15:38，`--camera 1`，70 段，影片與關鍵點各 70；被拒 2 次已重錄（wave 第 1 輪沒偵測到手、two 第 4 輪太短）；已同步到伺服器
- 筆電上的粗估（段落長度 × 預覽偵測比例，中位數；**不是登記的核對**）：手在畫面 one 1.4、two 1.6、three 1.6、thumb 1.6、wave 1.9、prayer 1.6、fist 1.4 秒；段落總長 2.1～2.6 秒。
  wave 的段落總長不到 3 秒，所以 wave 的時間條件（≥ 3.0 秒）不可能達到；其他 6 種以關鍵點核對為準
- **決定（16:24，在跑任何手勢判斷之前）：照登記，用 G1L 跑 S4，不補錄**；時間條件沒達到的部分照實註明
- 核對程式：`python scripts/gesture_s3_check.py --g1l`（commit `31f26f9`），在 cguhpc2 跑

### G1L 錄完後核對結果（cguhpc2，2026-12-14 16:24，使用者回報；`gesture_s3_check.py --g1l`，commit `31f26f9`）

- 完整性全部通過：70 段、每種 rep 1~10 各一次、全部晚於 16:03:39、camera 1、四種檔案幀數一致、沒有全無手的段
- **時間條件 7 種都未達到**（手連續出現的最長時間，每種中位數）：one 1.50、two 1.65、three 1.70、thumb 1.73、wave 1.97、prayer 1.71、fist 1.48 秒
  （門檻 2.0，wave 3.0）。照登記：照實記錄，S4 仍照程序跑，結果註明「G1L 手勢比登記要求的短」。比 G1（約 0.7～0.9 秒）長很多
- **遠距離看不出來**：round 8~10 掌長沒有變小（單手 +1%，只有 thumb −18%）→ 看不出有往後坐；照登記，G1L **不分開報告遠距離**，70 段合併
- **合掌**：兩手同時偵測到的比例，每段中位數 71%（r2 0%、r3 5%）→ 未達「多半只抓到一隻手」（< 50%），不另外提替代方案

### S4 重跑（G1L）的程式（2026-12-14）

- `scripts/gesture_tune.py` 加 `--dev G1L`：用 G1L 70 段（不分平常／遠距離）＋ G1idle 決定；不調 = 每種 ≥ 9/10 且認錯 ≤ 1；其餘照原登記。
  G1、G1b 只列出（登記值與最後的門檻）。預設 `--dev G1G1b` 與 12/10 相同；`--out` 已有檔案時停止，不覆蓋舊結果
- 先用新程式以預設設定重跑，確認得到 12/10 的 48/196 與 54/196（CURL 1.3 + THUMB_EXT 0.7），才跑 G1L

## 照實記錄（使用者告知，2026-12-14）

1. **X7 run01（12/10）是門檻定案之前跑的，結果亂掉，算練習，不列入 X7 結果**。X7 在手勢門檻定案之後**從 run01 重新開始**。
   正式開始前，先把筆電上舊的 `outputs/x7/run01_*` 改名（例如加上 `practice_` 前綴），避免被新的 run01 覆蓋
2. **違反資料不上傳的規則**：12/3～12/14 之間，為了核對，曾把 `data/webcam/` 的 `log.csv`、`rejects.csv`（G1、G1b、G1idle、G1c）
   與 `outputs/x7/run01_step1.csv` 複製到 Claude 雲端環境讀取。內容只有段名、幀數、時間、鏡頭編號，**沒有影片和關鍵點**。
   這違反「`data/`、`outputs/` 不上傳到任何外部服務」的規則；**副本已刪除**（使用者確認）。今後核對一律在 cguhpc2 的 session 裡做
3. **筆電 `models/final` 是舊版模型，不是凍結版**（使用者告知，2026-12-14）
   - 發現：12/10 約 15:15 第一次跑 X7 run01 時，`demo.py` 啟動的 sha256 檢查擋下（`models/final/gru_demo30_a2d.pt` 與凍結點 `29da7170…` 不同，停止）
   - 舊檔：GRU `184eaf88…`、Transformer `4a91c6d3…`，檔案時間 9/27 13:30、14:31。STATUS.md 沒有記錄這兩個雜湊值
     （9/27 記錄過的是排除參考影片後的 `2a3bb741…`／`69e48b97…`，以及凍結點的 `29da7170…`／`328dba68…`），
     推測是排除參考影片之前的最早版本，**無法確認**
   - 處理：約 15:20 把舊檔備份到筆電 `models/final_pre_what_0927/`（資料夾名稱取得不精確，照原樣保留），
     再從伺服器 `rsync at:cv_project/models/final`，`shasum` 確認為 `29da7170…`、`328dba68…`。**現在筆電用的是凍結版**
   - 用舊模型跑過的：10/28～10/29 筆電上的 demo（`outputs/demo_runs/`）；12/3 `webcam_record.py --self-check` 的「部署模型推論」。
     這些都**不是登記過的評估**，STATUS.md、報告草稿都沒有引用 `outputs/demo_runs/` 的結果；若之後要引用，必須註明是舊模型
   - 不受影響：X7 run01 是換成凍結版之後才跑成功的（且已作廢、算練習）；X8 `bench_latency`（12/4）量延遲，與權重數值無關
     （前提是舊版與凍結版架構相同，未逐一確認）；`bench_llm` 不用辨識模型；G1、G1b、G1idle、G1c 只有錄影與抽關鍵點
   - 所有登記過的辨識評估（webcam session A／B、MS-ASL、A1-2 自動切段等）都在伺服器上用凍結版跑，不受影響

### S4 重跑（G1L）結果與定案（2026-12-14，使用者在 cguhpc2 執行；`outputs/gesture_tune_recheck_1214/`、`outputs/gesture_tune_g1l/summary.txt`）

- **第 1 步重現通過**：新程式以預設（G1＋G1b）重跑，數字與 12/10 完全相同（登記值 48/196 → CURL 1.3 + THUMB_EXT 0.7、54/196，手語誤觸相同；差別只有排版）
  → 12/10 之後加的 CROSS 在 `cross=False` 時不影響判斷
- **G1L（70 段）登記值：48/70**，認錯 1（three 被認成 prayer 1 次）、漏掉 21；G1idle 誤觸 0/10

| 手勢 | 登記值 /10 | 定案後 /10 |
|---|---|---|
| one | 10 | 10 |
| two | 9 | 9 |
| three | 9 | 9 |
| thumb | 2 | **5** |
| wave | 1 | 1 |
| prayer | 8 | 8 |
| fist | 9 | 9 |

- 判定「要調」（thumb 2、wave 1、prayer 8 低於 9/10；認錯 1）
- 有改善：CURL 1.3（+3）、WAVE_AMP 0.3（+8）、WAVE_AMP 0.4（+5）、WAVE_REV 2（+3）
  - 淘汰：WAVE_AMP 0.3（MS-ASL 等待 +8.04pp、WLASL +4.75pp、G1idle 誤觸 1）、WAVE_REV 2（webcam A +3.33pp、MS-ASL +8.04pp、WLASL +4.48pp）
  - 通過：CURL 1.3（webcam A 等待 16.67%、MS-ASL 25.00%、WLASL 16.04%、握拳 ≤ 0.60%）
- **定案：CURL 1.2 → 1.3（其餘維持 A1 登記值）**，G1L 51/70、認錯 1、G1idle 0/10；G1／G1b 只列出：50/196
- **限制（照實寫）**：
  - **WAVE_AMP 0.4（+5、G1idle 0）沒有檢查手語誤觸**：登記的程序是同一參數只取認出最多的值（0.3）去檢查，0.3 被淘汰後不再看 0.4。
    所以「搖手在候選範圍內調不出來」只對 0.3 成立，0.4 是否能通過限制**不知道**；依登記不補檢查、不採用
  - G1L 的手勢比登記要求的短（手連續出現中位數 1.5～1.7 秒，wave 2.0 秒；要求 2 秒、wave 3 秒），遠距離看不出有做到，所以 70 段合併、不分條件
  - dev 上選的門檻在 dev 上的數字偏樂觀；只有 1 人、慣用手；真正的辨識率要看 G2
  - 搖手 1/10：照現在的規則，搖手幾乎觸發不了，重比要靠雙手食指交叉（`--cross`）或鍵盤 `r`

### 定案之後的重跑（2026-12-14 16:36～16:38，commit `d6f07bc`：`gesture.py` CURL 1.3）

- `gesture.py`：`CURL = 1.3`（註明事後變更）；單元測試 5 支全部通過（gesture、cross、segment、sentence、speech）
- `gesture_tune.py` 的「登記值」改成寫死的 A1 值（原本從 `gesture.py` 讀，改了 CURL 之後就重現不了）；
  用改好的程式重跑 G1L，`summary.txt` 與使用者跑的 `outputs/gesture_tune_g1l/summary.txt` **逐字相同**
- **A1 誤觸率**（`gesture_false_trigger.py --out outputs/gesture_curl13/`；舊結果 `outputs/gesture/` 保留）：

| 資料 | 任何控制動作（舊 → 新） | 有後果的（讚、搖手） | 合掌（閒置） |
|---|---|---|---|
| webcam A+B 300 段 | 14.33% → **15.67%** | 11.67% → 12.67% | 0% → 0% |
| MS-ASL 112 段 | 25.00% → 25.00% | 12.50% → 12.50% | 0% → 0% |
| WLASL 11,880 段 | 15.4% → **16.04%** | 9.5% → 9.57% | 0.05% → 0.05% |

  - 增加來自讚（webcam 3 → 6 段、WLASL 0.82%）與 1 根手指（webcam 7 → 8 段）：彎曲門檻放寬後，四指比較容易被判成「彎曲」
- **X1、X2**（`gesture_steps_trigger.py --out outputs/gesture_steps_curl13/`；舊結果 `outputs/gesture_steps/` 保留）：
  - X1：session A 一步加了詞 4.67%（舊 4.00%）、兩步 1.33%（不變）→ 差 3.33 個百分點 < 5，**條件 1 仍成立**；MS-ASL 一步 12.50%、WLASL 7.28%（舊 6.6%）
  - X2 握拳：webcam A 2.67%、MS-ASL 0.89%、WLASL 0.60%（舊 0.50%）→ 閒置可以用：**是**；自動切段錄詞中可以用：**否**（與 12/3 相同）
  - **判定都沒有改變**：D1（握拳只在按鍵切段的閒置有效）不受影響
  - session B 只列出：一步 5.33%、兩步 2.67%、握拳 4.00%

## G1c：雙手食指交叉分析（依 `3220938` 登記；2026-12-14 16:37，`scripts/gesture_cross_eval.py`（commit `ae3d7f1`）→ `outputs/gesture_cross/`）

- 資料：G1c 20 段（12/10 15:46:50 起錄，晚於登記 15:40:00 與程式 15:41:38；camera 1；`rejects.csv` 0 段）；門檻 = 定案後（CURL 1.3）
- 模擬：每段當成在等待確認、加 `--cross`，從第 1 幀開始、不加 0.5 秒等待（與 X1、S4 相同）
- **漏抓 4/20 = 20%**（Wilson 95% [8%, 42%]）；抓到時從第 1 幀起算的觸發時間中位數 1.02 秒
  - 平常（round 1~12）8/12、遠距離（13~16）4/4、換上下（17~20）4/4
  - 漏抓：cross_1、cross_2、cross_7（兩手同時偵測到的幀 84～93%，但整段沒有觸發）、cross_11（兩手只有 13%，先觸發了 one）。前 3 段的原因**沒有診斷**
  - G1c 的錄製條件（遠距離、換上下）沒有做 S3 式的核對，條件分組只依輪次
- **交叉成形前先觸發 1/2/3/讚：1/20**（cross_11，先觸發 one）
  - 一步模式：直接加了詞 1/20；兩步模式：讚確認 0/20、1/2/3 只反白 1/20
- **誤觸**：G1idle 0/10；**G1 的 one（單手比 1）0/20（符合登記「不可觸發」）**；G1b one 0/8、G1L one 0/10（只列出）
- 只描述（**未登記**）：手語在等待確認加 `--cross` 時觸發 CROSS：webcam A 0/150、MS-ASL 0/112、WLASL 13/11,880（0.11%，最多是 PLUS 6 段——PLUS 本身就是兩隻食指交叉）；session B 0/150
- 登記寫「若 G1c 漏抓率過高，依 G1c 調整或維持搖手為主」，但沒有定義「過高」。這次**沒有調整**；
  對照搖手在 G1L 只認出 1/10，交叉 16/20 是目前比較可用的重比手勢（兩者資料不同、各只有 1 人，這只是描述）
- 限制：20 段、1 人；dev 資料，真正的漏抓率要看 G2（G2 要加入 `cross`）

## X7 補登記：兩種模式都加 `--cross`（2026-12-14，使用者決定；登記時間以本節的 commit 時間為準，在正式跑 X7 run01 之前）

- 原因：S4（G1L）搖手只認出 1/10，照現在的規則搖手幾乎觸發不了重比；G1c 交叉抓到 16/20
- **X7 一步、兩步兩種模式都加 `--cross`**：三個都不對 = 雙手食指交叉或 `r` 鍵；搖手照常可用。兩種模式也都加 `--fist`（D1）
- 指令：

```bash
python scripts/demo.py --gestures --steps 1 --fist --cross --camera 1 --log outputs/x7/run<N>_step1.csv --target "<句子>"
```

```bash
python scripts/demo.py --gestures --steps 2 --fist --cross --camera 1 --log outputs/x7/run<N>_step2.csv --target "<句子>"
```

- 門檻：S4 定案版（`gesture.py` `CURL = 1.3`）；筆電要先同步到含 commit `d6f07bc` 的程式
- **其他照原登記**（「A1 擴充」X7 一節）：5 個 demo 句 × 2 輪 × 2 種模式 = 20 次、順序表、按鍵切段、指標、決定規則條件 2（一步的最終錯詞數 ≤ 兩步）都不變
- 註明：G1c 的「交叉成形前先觸發 1/20」（先觸發 one）在**一步模式會直接誤加一個詞**，兩步模式只會反白。
  X7 的最終錯詞數會反映這一點（一步模式可能因此多錯詞或多一次刪除），這是一步模式的代價之一，不另外扣除
- 記錄檔：`demo.py` 的 meta 列加上 `cross=`（只多記一個欄位，不影響任何判斷），用來確認每次都有開 `--cross`；
  記錄檔的「重比」只記 `gesture` 或 `key`，**分不出是交叉還是搖手**，報告時照實寫
- run 編號：12/10 的 run01 是練習（見「照實記錄」第 1 點），筆電上的舊檔已改名為 `practice_`（使用者確認中）；正式 X7 從 run01 開始
- 筆電作業步驟同步更新：`docs/gesture_recording_guide.md` 第 4 節

## X7 練習階段與引導程式：補登記（2026-12-14，使用者要求；在任何正式 X7 run 之前）

- 理由：使用者不是每個詞都熟，要回頭對照句子與指令容易出錯；比錯若是因為不會比，會干擾一步／兩步的比較
- **練習階段**（不記錄、不算 X7）：正式 run01 之前，用 `scripts/x7_run.py --practice` 依序看 9 個詞
  （WANT、PIZZA、WHAT、COMPUTER、MOTHER、LIKE、WHO、GO、SCHOOL）的參考影片並照著比幾次；不開 demo
- **引導程式** `scripts/x7_run.py`：照原登記的順序表逐次執行，每次開 demo 前先
  (1) 在終端機顯示第幾次、句子、模式與該模式的操作（一步／兩步不同處標出）；
  (2) 依序播放這句每個詞的參考影片（可重看），按 Enter 才開 demo
- 引導程式執行的 demo 指令與 12/14 X7 補登記**完全相同**（`--gestures --steps 1|2 --fist --cross --camera 1 --log outputs/x7/runNN_stepK.csv --target "<句子>"`）；
  20 次、順序、指標、決定規則都不變；已有的記錄檔不覆蓋（跳過）
- 每次結束後由引導程式詢問備註，存到 `outputs/x7/notes.csv`（取代手寫記事本）
- 每次開 demo 前都看一次參考影片，等於每句之前都有提示；這對一步、兩步兩種模式相同，不影響兩者的比較，報告照實寫

## v2-A 詞彙規模（WLASL100→300→1000→2000）：事先登記（夜間自動執行，使用者 2026-12-15 01:46 同意；登記時間以本節的 commit 時間為準，在寫訓練程式、跑任何訓練或評估之前）

**性質：v2 分析。v1（凍結的部署模型、`models/pretrain`、`models/final`、`data/reference`、session B、決策規則）完全不動；不跑 session B、不跑 `docs/llm_eval_set.csv`。**
新模型存 `/home/chuyi/cv_project/models/v2/vocab_scale/`，輸出 `/home/chuyi/cv_project/outputs/vocab_scale/`（都不進 git）。test 只用在最後報告，不依 test 結果調任何設定。

### 登記內容（照抄使用者同意的 prompt §6 A）
- 階梯：官方 WLASL100、300、1000、2000（扣掉缺片，報告時註明不是完整 benchmark）
- 模型：與 v1 相同的 a2d 特徵、GRU 256、Transformer 128，兩者 softmax 平均；超參數沿用 scripts/train_final.py 與 STATUS.md 記載的 v1 設定，找不到明確設定的寫進登記並標「本次訂定」
- 預訓練：300、1000、2000 不用原預訓練（原預訓練用的是 100 詞以外的詞，和這些詞重疊）；100 跑兩組：不預訓練、沿用 models/pretrain（和 v1 對照）
- 切分：官方 train/val/test；val 只用於 early stopping；只在 test 報告
- 指標：per-instance top-1/5/10、per-class top-1、每個詞的 test 準確率；多個 seed 時報平均與範圍，只有 1 個 seed 時註明
- 可驗證詞：官方 test ≥1、train ≥3、≥2 位 signer，且在已訓練的最大一階 test 上前 5 名命中；資料不夠的詞列為「資料上無法驗證」並寫原因
- 動作幅度：每支影片手腕（左右手取較大）每幀位移總和 ÷ 肩寬，每詞取中位數；分析動作幅度與每詞準確率的關係（Spearman 相關，以及分五組的準確率），也看影片數分組的準確率
- 執行順序（時間不夠從後面放棄）：時間估計（WLASL100 上 GRU、Transformer 各 1 epoch，只量秒數）→ 100 不預訓練 seed 0 → 300 seed 0 → 1000 seed 0 → 2000 seed 0 →
  100 原預訓練 seed 0 → 100、300 不預訓練 seed 1、2 與 100 原預訓練 seed 1、2 → 1000、2000 seed 1、2

### 細節（v1 沒有明確設定、或與 v1 不同之處）
- **詞表與影片**：WLASL_v0.3.json 的詞順序前 N 個（官方子集定義）；影片 = `data/meta/wlasl2000_hf.csv` 中有關鍵點檔 `data/keypoints/<id>.npz` 的（缺片見 `data/meta/missing.txt`）；切分、signer 用官方欄位
- **特徵與增強**：`FEATURE_SETS["a2d"]`、32 幀；每支影片 10 個增強版本（同 v1 `load_augmented` 的演算法，增強亂數 seed 0，所有 seed 共用）
- **不預訓練**（100、300、1000、2000）：`TorchModel` 預設值 = 150 epoch、lr 1e-3、batch 32、AdamW（weight decay 1e-2）、OneCycle、label smoothing 0.1；
  GRU hidden 256、2 層；Transformer d_model 128、4 層（= v1 `ablation3d.py --no-pretrain` 的路徑）。
  v1 只跑過 GRU 不預訓練，**Transformer 不預訓練沿用同一路徑（lr 1e-3、150 epoch）：本次訂定**
- **100 原預訓練**：`models/pretrain/rest_a2d_h256e60.pt`、`rest_a2d_tf128e60.pt`（v1 官方切分用的一般版），微調 encoder 0.3 倍學習率、100 epoch、Transformer lr 5e-4（同 v1）
- **early stopping（本次訂定）**：v1 是固定 epoch、官方切分用 train+val 一起訓練；這次只用 train 訓練，每個 epoch 結束在 val 上算 top-1（同分取 val loss 較低者），
  保留 val 最好的那個 epoch 的權重；OneCycle 排程仍以上面的最大 epoch 數計算，不提早中止。
  因此 100 詞原預訓練的數字和 v1 官方切分（71.3／69.0，train+val 訓練、固定 epoch）**不能直接比**，報告時註明
- **seed**：seed 決定初始化與 batch 順序（同 v1）；機率平均 = 兩個模型各自 val 最佳權重的 softmax 相加除以 2，不另調權重
- **指標**：只在官方 test（有關鍵點的影片）上算。per-instance top-1/5/10；per-class top-1 = 有 test 影片的詞，各詞 test 準確率的平均；
  每個詞的 test 準確率另存 csv。主要看機率平均，GRU、Transformer 單獨也列
- **可驗證詞（「前 5 名命中」的定義：本次訂定）**：在已訓練的最大一階（seed 0，機率平均）上，該詞的 test 影片有 ≥ 50% 在前 5 名（只有 1 支時必須命中）。
  資料條件（test ≥1、train ≥3、全部可用影片中 ≥2 位 signer）不符的詞列為「資料上無法驗證」並寫原因；資料條件符合但前 5 名未過的另列「模型未命中」
- **動作幅度（本次訂定的細節）**：手腕用 **Pose 的左右手腕（landmark 15、16）**，不用 Hands 的手腕點——快速動作時 Hands 常漏抓，用它會讓大動作詞的幅度被低估，
  而這正是要研究的情況（Pose 偵測率 99.7%）；座標乘回長寬比（x × 寬／高），裁掉頭尾休息幀（同 `preprocess` 的 trim：手出現區段前後各 2 幀），
  Pose 缺的幀線性補值；每隻手算相鄰幀位移的總和，兩手取較大，除以肩寬（整段肩寬中位數）。每詞取全部可用影片（不分切分）的中位數
- **幅度與影片數分析**：用已訓練的最大一階（有多個 seed 時另列 seed 平均）、機率平均；有 test 影片的詞：
  Spearman（詞的幅度 vs 詞的 test 準確率，列 ρ、n、p 值只供描述）；依幅度五等分，各組合併的 per-instance test top-1；
  依可用影片數分組（1、2、3–4、5–9、≥10 支）各組的 per-instance test top-1
- 檢查：train 與 test 的 video_id 不重疊；100 原預訓練的預訓練詞與 100 詞不重疊（v1 已確認），結果異常高時再查 signer 重疊並照實寫
- 每支模型存 `models/v2/vocab_scale/<階>_<pt|nopt>_<gru|tf>_seed<k>.pt`（state_dict、arch、mu/sd、詞表、最佳 epoch）

### v2-A 結果（2026-12-15 03:02～04:44 CST，`scripts/vocab_scale.py` → `outputs/vocab_scale/summary.txt`、`summary_ladder.csv`、`runs.csv`；夜間佇列 `scripts/overnight_queue.py`）

- **一句話**：詞越多越難認——機率平均 top-1 從 100 詞 68% 降到 2000 詞 33%；但 top-10 在 2000 詞仍有 75%（正確答案多半在前 10 名內）。
  動作幅度和每詞準確率幾乎無關（ρ ≈ 0.05）；影片少（3–4 支）的詞明顯較差。
- 全部依登記執行：每階 3 個 seed（0、1、2）都跑完，沒有失敗、沒有重跑、沒有 OOM；模型 30 個存在 `models/v2/vocab_scale/`

| 階（官方子集，扣缺片） | 訓練／test 支數 | 機率平均 top-1（3 seed 平均，範圍） | top-5 | top-10 | per-class top-1 | GRU top-1 | Transformer top-1 |
|---|---|---|---|---|---|---|---|
| WLASL100 不預訓練 | 744／100 | 68.3（67.0–69.0） | 87.7 | 91.7 | 71.0 | 64.3 | 63.3 |
| WLASL100 原預訓練 | 744／100 | 69.7（65.0–72.0） | 91.3 | 93.0 | 72.8 | 68.7 | 66.3 |
| WLASL300 | 1,877／316 | 58.3（57.9–58.9） | 81.1 | 87.1 | 61.3 | 53.0 | 58.2 |
| WLASL1000 | 4,955／935 | 45.1（44.3–46.6） | 72.6 | 80.8 | 46.7 | 38.2 | 44.9 |
| WLASL2000 | 8,243／1,404 | 33.0（32.7–33.5） | 66.5 | 75.1 | 33.8 | 24.7 | 34.0 |

- 不預訓練時，詞越多 Transformer 相對 GRU 越好（100 詞 −1.0、2000 詞 +9.3 點）；機率平均在 300 詞以上和 Transformer 單獨差不多
- 100 詞原預訓練 vs 不預訓練：+1.4 點，但 test 只有 100 支、seed 間差到 7 點 → **這個樣本量無法判斷**預訓練有沒有幫助
- 和 v1 官方切分（GRU 71.3、Transformer 69.0）不能直接比：這次 val 只用來挑 epoch、沒有拿來訓練（登記時已說明）
- **文獻對照**（文獻用完整資料，這裡只有 49～56% 的影片，只能大略對照）：SPOTER 100 詞 63.2% vs 68.3%；SPOTER 300 詞 43.8% vs 58.3%；
  Pose-TGCN 2000 詞 top-10 約 62.6% vs 75.1%。數字偏高，依登記檢查外洩（下一點）；另一個可能是缺掉的影片本身比較難（例如解析度差、已下架的來源），這個無法從現有資料判斷
- **外洩檢查**（`scripts/vocab_leak_check.py` → `leak_test_dup.csv`、`leak_summary.txt`）：train/test 的 video_id 不重疊；
  test 影片與某支 train 影片**同一個來源 url 且同一個詞**的：100 詞 1 支、300 詞 2、1000 詞 2、2000 詞 4，排除後 top-1 變化 ≤ 0.3 點 → 不是成績偏高的原因。
  另外發現 test 與 train **關鍵點完全相同但標成不同詞**的影片（2000 詞 122 支）：同一支來源影片被標成多個詞、HF 版沒有依 frame_start/end 裁切，屬標註雜訊，會讓成績偏低（排除同 url 全部後 2000 詞 33.0 → 36.4）
- **可驗證詞**（WLASL2000，seed 0 機率平均；`verifiable_words_2000.csv`）：可驗證 778 詞、模型未命中 268、資料上無法驗證 954
  （原因可重複：test 0 支 820、train < 3 支 206、signer < 2 位 15）。WLASL100 內：可驗證 64、未命中 7、資料不足 29。
  demo 核心詞：go、who、like、doctor、pizza、want 可驗證；what 未命中（前 5 名 1/3）；mother、school、need 官方 test 沒有可用影片
- **動作幅度 vs 每詞準確率**（WLASL2000，有 test 的 1,180 詞）：Spearman ρ = 0.046（seed 0）／0.055（3 seed 平均），接近 0 → 大動作的詞**沒有**比較難。
  幅度五等分（小→大）top-1：29.2、28.6、38.1、31.4、37.7%（每組 265～291 支 test，95% CI 寬約 ±5 點），最大組並不比最小組差
- **影片數 vs 準確率**：可用影片 3–4 支的詞 18.5%（130 支 test，CI 12.7–26.0%）、5–9 支 34.3%（1,133 支）、≥10 支 36.8%（136 支）；2 支的只有 5 支 test、全錯。
  影片太少的詞明顯較差，和 X10 學習曲線「還在上升」一致
- **偏離與補充**：(1) 增強亂數改成每支影片各自一條（seed 0 + video_id），才能平行產生，演算法不變；
  (2) 佇列的輕量模式判斷原本會把 session 自己的監控指令當成 agents.py，使用者程式 02:44 結束但佇列 02:59 才開工（02:54 修正，commit `bcd4771`）；
  (3) worktree 放在 `/home/chuyi/overnight_1215_worktrees/`（不在 runner 的 session 資料夾，避免 session 結束被清掉）；
  (4) 外洩檢查是額外補做的（依 prompt §10「結果異常時檢查外洩」），不改登記的指標

## v2-B YOLO 能不能救回 MediaPipe 掉幀：事先登記（夜間自動執行，使用者 2026-12-15 01:46 同意；登記時間以本節的 commit 時間為準，在任何訓練或評估之前）

**性質：v2 分析。v1（凍結的部署模型、`models/pretrain`、`models/final`、`data/reference`、session B、決策規則）完全不動；不改 aslcv 環境。**
YOLO 用另建的 conda 環境 `~/.conda/envs/aslcv-yolo`；模型存 `/home/chuyi/cv_project/models/yolo/`，輸出 `/home/chuyi/cv_project/outputs/yolo_eval/`，
Hand Keypoints 資料集在 `/home/chuyi/datasets/hand-keypoints/`（都不進 git、不上傳；不開 W&B、Hugging Face、Ultralytics Platform/HUB）。

### 登記內容（照抄使用者同意的 prompt §6 B）
- 不做「YOLO 直接辨識手語」（YOLO 一次看一張圖，手語是時間序列），只在報告中說明原因
- 模型：Ultralytics YOLO26n-pose，從官方 pose 權重開始，在 Hand Keypoints 資料集上訓練，imgsz 640；訓練最晚 07:00 結束（用 Ultralytics 的 time 參數，或依第一個 epoch 的時間推算 epochs）；驗證集只用來選最後的權重。時間有剩才訓練 YOLO26s-pose
- 評估影片：依 A 線的動作幅度定義，從 WLASL100 選幅度最大的 10 個詞（一定包含 pizza；pizza 不在 WLASL100 就額外加入）和幅度最小的 10 個詞，每詞最多 5 支影片。需要原始影片；找不到 WLASL 原始影片就改用 data/reference 的影片（只讀）並註明
- MediaPipe：照 v1 設定（src/aslcv/keypoints.py），在 aslcv 環境跑
- 指標 1 掉幀救回率：某隻手在第 t 幀 MediaPipe 沒抓到，但前、後 2 幀內都有抓到 → 視為「手應該在」，用前後幀內插手腕位置；YOLO 在該幀有偵測、且手腕點距內插位置 ≤ 1 個手掌長（手腕到中指根部，取前後幀平均）→ 算救回。報告救回率與 95% Wilson 信賴區間、樣本數
- 指標 2 動作模糊耐受度：從 MediaPipe 雙手都抓到的幀抽樣，沿手的移動方向加合成動作模糊（核長 0、9、17、25、33 像素），比較兩者偵測率隨模糊下降的情形；關鍵點誤差以手掌長正規化，參考答案是各自在未模糊幀的結果
- 指標 3 一致性：兩者都抓到的幀上，YOLO 與 MediaPipe 21 點的中位誤差（手掌長正規化）
- 指標 4 速度：只在 GPU 0 完全沒有工作時量（第一次完全空閒時，最晚 08:30～08:45），batch 1、暖機 20 幀、量 200 幀，GPU 與 CPU 各一次
- 判定（事先寫死）：救回率 ≥ 50% 且信賴區間下界 ≥ 30%，同時一致性中位誤差 ≤ 0.2 手掌長 →「值得在 v2 用 YOLO 補關鍵點」；救回率信賴區間上界 < 30% →「不值得」；其他 →「無法判斷，需要人工標註」
- 人工標註今晚不做：抽 200 幀（掉幀、快速、模糊、正常各 50），存清單並寫一支本機標註小工具，等使用者白天標

### 細節（本次訂定）
- **環境隔離**：Ultralytics 設定檔用 `YOLO_CONFIG_DIR=/home/chuyi/cv_project/models/yolo/config`（不寫使用者家目錄的全域設定），裝完立刻 `yolo settings sync=False`；
  datasets_dir、runs_dir、weights_dir 都設到上面的位置。安裝前後各存一次 aslcv 的 `pip freeze`，有任何不同就停止 B 線
- **訓練**：`yolo26n-pose.pt` → `hand-keypoints.yaml`（Ultralytics 官方，21 點，點的順序與 MediaPipe 相同）；imgsz 640；其餘超參數用 Ultralytics 預設；
  `time` = 開始時距 07:00 的小時數減 10 分鐘（含驗證與存檔的餘裕）；workers ≤ 8；GPU 記憶體不足時 batch 減半重試一次；
  最後權重 = Ultralytics 依驗證集 fitness 選的 `best.pt`（驗證集只做這件事）。
  **已知偏誤**：Hand Keypoints 的標註本身是用 MediaPipe 產生的，YOLO 學的是「MediaPipe 會怎麼標」：指標 3（一致性）對 YOLO 有利，
  且 MediaPipe 抓不到的手（快速、模糊）在訓練資料裡可能本來就少——這正是要測的，報告照實寫
- **評估影片**：詞的幅度用 A 線定義（Pose 手腕、裁休息幀、÷ 肩寬、每支影片兩手取大、每詞取中位數），在 WLASL100 全部可用影片上算；
  幅度最大 10 詞（pizza 不在其中就加成第 11 個）、最小 10 詞；每詞取有原始影片（`data/raw/hf_wlasl`，只讀）且有關鍵點的影片，依 video_id 排序取前 5 支（不看任何偵測結果）
- **MediaPipe**：用 `src/aslcv/keypoints.py` 的 `Extractor`（VIDEO 模式，同 v1）在 aslcv 環境對評估影片重跑，與 `data/keypoints/` 既有檔核對；
  若到時仍是輕量模式不能跑 MediaPipe，改用 `data/keypoints/` 既有的同設定輸出並註明
- **YOLO 推論**：每幀單獨推論，imgsz 640、conf 0.25（Ultralytics 預設）；有框就算「有偵測」，手腕 = 第 0 點，不看點的信心值
- **指標 1 細節**：手的身分用 MediaPipe 的 slot（Left／Right 標籤）；「前、後 2 幀內」= t−1 或 t−2 有抓到、且 t+1 或 t+2 有抓到，各取離 t 最近的一幀做線性內插；
  手掌長用這兩幀的像素長度平均；該幀任一個 YOLO 框的手腕點在 1 個手掌長內就算救回。全部影片的全部幀都算（不裁休息幀）。
  另外分列大幅度組、小幅度組、pizza
- **指標 2 細節**：每支影片從 MediaPipe（VIDEO 模式）雙手都抓到的幀中隨機抽最多 3 幀（seed 0）；移動方向 = 兩手中位移較大那隻手的手腕從 t−1 到 t+1 的方向
  （位移 < 1 像素時用水平方向）；模糊 = 該方向長度 k 的線性核、整張圖卷積。每張圖都單獨偵測：MediaPipe 用同一個模型檔的 IMAGE 模式（`num_hands=2`，
  獨立的單張圖不適合用帶追蹤的 VIDEO 模式），YOLO 同上。偵測率 = 抓到的手數（最多 2）／2，列 Wilson 信賴區間與樣本數；
  關鍵點誤差 = 與自己在 k=0 結果配對（手腕最近）後 21 點距離的中位數 ÷ 自己 k=0 的手掌長，只算 k=0 有抓到的手
- **指標 3 細節**：影片幀上 MediaPipe（VIDEO 模式）有抓到的每隻手，配對該幀手腕最近的 YOLO 框；21 點距離的中位數 ÷ MediaPipe 手掌長；
  報告全部手的中位數、四分位距與樣本數
- **指標 4 細節**：GPU 0 沒有任何程序時才量（量之前看 `nvidia-smi`）；用評估影片的幀；YOLO GPU、YOLO CPU（torch 執行緒 8）、MediaPipe CPU（Hands、Hands+Pose，VIDEO 模式同部署）；
  batch 1、暖機 20 幀、量 200 幀，列每幀毫秒的中位數與平均。若訓練好的權重還沒有，就先用官方 `yolo26n-pose.pt`（架構相同，只差輸出點數）量並註明，有空閒時再用訓練後權重量一次
- **判定用的數字**：指標 1 的全部掉幀（不分組）救回率與 Wilson 95% 信賴區間、指標 3 的全部中位誤差；大／小幅度組、pizza 只描述。
  有 YOLO26s 時以 YOLO26n 為主要判定（登記的主要模型），26s 只描述
- **人工標註清單**：掉幀（指標 1 的實例）、快速（MediaPipe 手腕每幀位移最大的幀）、模糊（Laplacian 變異數最低的幀）、正常（雙手都抓到、位移與模糊都在中位數附近）各 50 幀，
  seed 0 抽樣、每支影片每類最多 2 幀；幀圖與清單存 `outputs/yolo_eval/annotate/`（有人臉，不進 git）；本機標註工具 `scripts/annotate_hands.py`

### v2-B 結果（2026-12-15，`scripts/yolo_metrics.py` → `outputs/yolo_eval/n640/summary.txt`、`metric1_instances.csv`、`metric2.csv`、`metric3_hands.csv`；速度 `outputs/yolo_eval/speed.csv`）

- **一句話：依登記規則判定「不值得」在 v2 用 YOLO 補關鍵點。** MediaPipe 漏抓的幀，YOLO 只救回 9.9%（30/302，95% CI 7.0–13.8%，上界 < 30%）。
  而且 YOLO 在這些手語影片上連 MediaPipe 抓得到的手都只抓到約三分之一，模糊時也掉得比 MediaPipe 更快
- 時間軸：GPU 0 在 02:44 空出（使用者 agents.py 結束），佇列 02:59 開工（佇列判斷 bug 晚了 15 分鐘，見 v2-A 結果的偏離）；
  YOLO26n-pose 訓練 03:01～06:51（time 參數 3.82 小時，70 epoch）；推論與指標 06:52～06:55；速度量測 02:59 與 06:55
- 訓練結果（Hand Keypoints 驗證集，只用來選 best.pt）：框 mAP50-95 0.893、關鍵點 mAP50-95 0.796
- 評估影片：WLASL100 幅度最大 10 詞 + pizza（pizza 幅度 2.16，不在最大 10 詞內，依登記加成第 11 個）、最小 10 詞，每詞 5 支，共 105 支（全部有原始影片，不需要用 `data/reference`）。
  MediaPipe 在 aslcv 環境用 `keypoints.py` 重跑，與 `data/keypoints/` 核對：幀數全部相同、偵測有無一致 98.3～100%（平均 99.98%）

| 指標 | 結果 | 樣本數 |
|---|---|---|
| 1 掉幀救回率（全部，判定用） | **9.9%**（95% CI 7.0–13.8%） | 302 個掉幀（79 支影片） |
| 　大幅度組／小幅度組／pizza | 9.5%（6.2–14.4）／10.8%（6.1–18.3）／12.5%（2.2–47.1） | 200／102／8 |
| 　該幀 YOLO 有任何偵測 | 25.2%（20.6–30.4%） | 302 |
| 3 一致性：21 點中位誤差（手掌長，判定用） | **0.303**（四分位 0.168–0.657）；手腕 0.235 | 1,894 隻手‧幀 |
| 　大幅度組／小幅度組／pizza | 0.220／0.350／0.203 | 707／1,187／50 |
| 　MediaPipe 抓到的手中 YOLO 也抓到 | 32.7%（31.5–33.9%） | 5,795 |
| 2 偵測率，模糊核長 0／9／17／25／33 | MediaPipe 91.9／75.0／59.0／48.8／41.3%；YOLO 27.3／16.9／12.2／8.4／5.5% | 每格 344 隻手（172 幀） |
| 2 關鍵點誤差（對自己未模糊的結果） | MediaPipe 0.058／0.087／0.113／0.138；YOLO 0.041／0.066／0.098／0.096 | 只算有抓到的手 |
| 4 速度（batch 1、每幀中位數 ms） | YOLO26n GPU 7.8、CPU 34.6；MediaPipe Hands 39.4、Hands+Pose 77.3（06:55，訓練後權重） | 200 幀 |
| 4 速度（第一次，官方權重） | YOLO26n GPU 8.2、CPU 34.0；MediaPipe Hands 29.7、Hands+Pose 53.4（02:59） | 200 幀 |

- 判定：救回率 CI 上界 13.8% < 30% → **「不值得」**（一致性 0.303 也超過 0.2 的門檻）
- 為什麼這麼差（檢查過、不是程式錯誤；只描述，沒有改任何設定）：各解析度的影片都一樣低（288×192 到 1920×1080，YOLO 每支影片平均每幀 0～0.53 個框、整體 0.32 個；MediaPipe 整體每幀 0.90 隻手，含頭尾休息幀），
  有偵測時信心中位數只有 0.45。最可能是**資料差異**：Hand Keypoints 多是手部近拍，WLASL 是上半身、手小且常和臉、身體重疊。
  指標 2 也一樣：有抓到時 YOLO 的點和自己一致，但模糊後抓到的比例掉得比 MediaPipe 快
- 對「pizza 這類大動作詞難認」的意義：(1) A 線的幅度定義下 pizza 其實**不是大動作詞**（2.16，WLASL100 中偏小）；
  (2) 大幅度組的掉幀救回率和小幅度組一樣低（9.5% vs 10.8%），YOLO 救不回快速動作的掉幀；
  (3) A 線 2000 詞上動作幅度和每詞準確率幾乎無關（ρ ≈ 0.05）。所以 pizza 難認比較不像是「動作大、關鍵點掉了」，要從別的方向找原因（例如手形、和 candy／yes 的相似）
- 不做「YOLO 直接辨識手語」：YOLO 一次只看一張圖，手語的意思在連續的動作裡（例如 want 和 what 手形相近、靠動作區分），單張圖無法表達時間序列
- **沒做的**：YOLO26s-pose（登記 26n 的 time 用到 06:50，26s 來不及在 07:00 前訓練，佇列依規則標「未執行」）；人工標註（依登記今晚不做）
- 人工標註清單已備好：`outputs/yolo_eval/annotate/frames.csv` 與 200 張幀圖（掉幀、快速、模糊、正常各 50；有人臉，不進 git）；
  工具 `scripts/annotate_hands.py`（本機視窗：點手腕、再點中指根部；Enter 存、0 沒有手、x 看不清楚）。
  依判定規則，結果已經是「不值得」而不是「無法判斷」，標註不是必要的；要不要標由使用者決定
- **偏離與補充**：(1) 模糊測試的 MediaPipe 用 IMAGE 模式（登記時已寫）；(2) 模糊圖的「模糊」類標註幀用手腕附近的 Laplacian 變異數相對同一支影片的中位數來挑（影片畫質差很多）；
  (3) 指標 3 的配對是一對一貪婪配對（手腕最近的先配），避免兩隻 MediaPipe 手配到同一個 YOLO 框；
  (4) 速度量測時伺服器 CPU 負載約 31～35（其他使用者的程式），CPU 數字兩次差到 30～45%，只能當大概；GPU 量測前 GPU 0 沒有任何程序；
  (5) 06:55 指標出來之前，曾用訓練中途的權重在 3 支影片上測試程式能不能跑完（暫存資料夾、沒看數字、已刪除）
- aslcv 環境：安裝 aslcv-yolo 前後 pip freeze 完全相同（`outputs/yolo_eval/aslcv_freeze_before.txt`、`aslcv_freeze_after.txt`）；
  Ultralytics 設定在 `models/yolo/config`（sync=False、整合功能全關），沒有上傳任何東西

## webcam 稽核：大動作詞在 webcam 上是否比較難（2026-12-15，`scripts/webcam_audit.py` → `outputs/webcam_audit/summary.txt`、`words.csv`、`clips.csv`）

**性質：探索性分析，沒有事先登記；只讀檔、只用 CPU，不改任何模型或設定。** 資料只用 session A（驗證集，伺服器 mediapipe 1.0.1 重抽的 150 段），
不用 session B（最終測試）；X7 只有詞序列記錄、伺服器上也還沒有，所以沒用。v1 凍結模型（sha256 核對）重算的名次與 `eval_chuyi_A.csv` 150/150 段相同。

- **量測上的發現**：夜間 v2-A 的幅度定義（Pose 手腕、缺的幀補值）**不適合 webcam**：筆電畫面只到胸口，沒在比的手放在畫面外時，
  MediaPipe Pose 仍會外推一個會晃的手腕位置，幅度被灌大（例 TELL：webcam 6.58 vs WLASL 0.64）。
  另做「看得見的手腕」版（Pose visibility ≥ 0.5、在畫面內、只累加相鄰兩幀都看得見的位移），兩種都列，以它為主
- **使用者比得比較大、比較快嗎？看不出來，反而比較小、比較慢**：看得見版的幅度比（webcam ÷ WLASL，每詞中位數）30 詞中位數 0.67、只有 5/30 詞 > 1；
  速度比中位數 0.50、1/30 詞 > 1。限制：webcam 畫面較窄，手舉起前、放下後的路徑在畫面外看不到，會讓 webcam 偏小，兩邊不完全可比
- 偵測與切段：裁切後至少一隻手的偵測率中位數 0.93；偵測到的手貼到畫面邊緣（2% 內）的幀平均 7%；
  第一幀就有手（開頭可能切到）8/150 段、最後一幀還有手 12/150 段（DOG 各 3/5 段）
- **每詞 top-1 與各因素**（Spearman，bootstrap 95% CI，30 詞；**CI 都很寬，不能說沒有關係**）：
  webcam 幅度 +0.12（−0.25～+0.44）、WLASL 幅度 +0.01（−0.34～+0.35）、速度比 −0.10（−0.46～+0.29）、手部偵測率 −0.19（−0.55～+0.20）、
  手貼邊 +0.20（−0.24～+0.60）、開頭可能切到 −0.36（−0.66～+0.03）、雙手偵測率 +0.34（+0.00～+0.62，雙手詞較好認）。
  這個樣本量下，**沒有證據顯示大動作或快動作的詞在 webcam 上比較難**
- **PIZZA**（top-1 0/5、前三名 4/5，最常被認成 NO）：資料支持的可能原因只有一個——**手常跑到畫面邊緣**：
  偵測到的手貼邊的幀 22%、主手 Pose 手腕在畫面外 21%，**兩項都是 30 詞中最高**；偵測率 0.91（第 5 低）。
  它的動作並不大（看得見版幅度比 0.70，30 詞中第 20 小）、也不快（速度比 0.79），開頭結尾都沒切到。
  「手跑出畫面 → 關鍵點不完整」是可能原因，但 30 詞、每詞 5 段只能描述，不能確認因果；手形相似（P 手形 vs NO、CANDY）也沒有排除

## v2-B 人工標註搬到筆電（2026-12-15）

- `scripts/annotate_hands.py` 改成筆電只要 opencv-python 就能跑（只用標準函式庫 + cv2），視窗自動縮放（原圖 288×192～1920×1080）
- **盲標**：`--pack` 把 200 張圖改成匿名編號 a001～a200、順序打亂（seed 0），放到 `outputs/yolo_eval/annotation/`（images/、frames_blind.csv）；
  分類對照表 `outputs/yolo_eval/annotate/key.csv` 只留在伺服器，標的人看不出哪張是 MediaPipe 掉幀，也看不到任何模型結果
- 標完後在伺服器跑 `scripts/yolo_gt_eval.py --tag n640`（已寫好、**尚未執行**）：每個模型的真值偵測率、手腕誤差、多報，
  以及掉幀類「手真的在嗎」與「真值版救回率」
- 單元測試 `tests/test_annotate.py`（盲標打包、存檔與接續）
- 同步（**在筆電上執行**；`at` 是筆電上連到伺服器的 ssh 別名，使用者 2026-12-15 更正）：
  - 拿到筆電：`rsync -av at:/home/chuyi/cv_project/outputs/yolo_eval/annotation /Users/angelochen/cv_project/outputs/yolo_eval/`
  - 標註：在 `/Users/angelochen/cv_project` 執行 `python outputs/yolo_eval/annotation/annotate_hands.py --dir outputs/yolo_eval/annotation`
  - 標完送回：`rsync -av /Users/angelochen/cv_project/outputs/yolo_eval/annotation/annotations.csv at:/home/chuyi/cv_project/outputs/yolo_eval/annotation/`

## v2 webcam 驗證：事先登記（= v2-2000）（使用者 2026-12-15 同意草稿並指定 A、B 與取景規則；登記時間以本節的 commit 時間為準，在抽樣、產生參考影片、錄任何 v2 影片之前）

**問題**：v2 的 2000 詞模型在 WLASL 上「可驗證」的 778 個詞（`outputs/vocab_scale/verifiable_words_2000.csv` 中 status = 可驗證），
換成使用者自己用 webcam 照參考影片比，**有多少比例認得出來**？
**性質**：v2 分析。v1（`models/final`、30 詞、`data/reference`、session B、決策規則）完全不動；demo.py、webcam_record.py 不加新參數時行為與現在相同。
錄製者是不會手語的組員、照參考影片模仿（同 session A/B）；結果代表「新手照參考影片比」，不能解讀成對 ASL 使用者的辨識率。

### 1. 抽樣（本節 commit 之後才執行）
- 母體：778 個可驗證詞，依 `gloss_idx`（WLASL 詞序）排序
- 亂數：`numpy.random.default_rng(20261215)`，先 `permutation(778)`：前 50 個 = **正式詞**、第 51～60 個 = **備用詞**（依順序）、
  第 61～65 個 = **練習詞**（不計分）；接著同一個亂數產生器再 `permutation(50)` 決定正式 session 的詞順序
- 輸出：`docs/v2_verify_words.csv`（只有詞名、角色、順序，進 git）、`outputs/v2_verify/sample.csv`

### 2. 參考影片（`scripts/make_reference.py` 的挑法；**val 優先**）
- 每詞一支：**先在 val 影片中挑**，該詞沒有 val 影片才從 train 挑（val 沒有拿來訓練，只用來挑 epoch；train 影片模型看過，模仿它比可能偏高）
- 挑法：寬 ≥ 480 優先，再取「至少一隻手」偵測率最高者，並列取解析度較高者；只看畫質與偵測率，不看辨識結果
- 每詞在 `data/reference_v2/reference.csv` 記錄來源（val／train）；結果**另外分「val 參考」「train 參考」兩組報告**
- 輸出 `data/reference_v2/<gloss>.mp4`、`<gloss>.npz`（關鍵點，自我檢查與筆電速度用）、`reference.csv`（不進 git）

### 3. 替換規則
- 只在**最終 session 開始之前**、而且只依參考影片本身判斷：參考影片看不清楚，或使用者無法照著比（需要道具、動作在畫面外、需要第二個人等）
- 被換掉的詞依備用詞順序遞補，原因寫進 `outputs/v2_verify/replacements.csv`（詞、原因、時間）並記在 STATUS.md
- 檢查方式：`v2_verify_run.py --review` 依序播 50 + 10 支參考影片，逐詞按 ok 或寫原因；這時看不到任何辨識結果
- 備用詞用完仍不足 50 詞：照實報告實際詞數，不再抽

### 4. 模型
- 2000 詞、3 個 seed × GRU 256／Transformer 128，共 6 個模型的 softmax 平均（夜間 v2-A 的不預訓練模型，`models/v2/vocab_scale/`）；
  啟動時檢查 sha256，不同就停止（`src/aslcv/v2.py`）

| 檔案 | sha256 |
|---|---|
| 2000_nopt_gru_seed0.pt | 57c3f7de9080409e18e9dc47b124e9f4293f3a05d20852b41066e44457b33298 |
| 2000_nopt_gru_seed1.pt | 4748a1ade721274bb6f3d4474b930025869176db65b1cdb4e7150a398f23b387 |
| 2000_nopt_gru_seed2.pt | e1095bf91e4614b11b8437bb0c598b22064895fe59474492136f6034852cd79d |
| 2000_nopt_tf_seed0.pt | dfd5894faa1d5089bab2155386dadaf24b21d7087c92bd152ebb0b069c4162c1 |
| 2000_nopt_tf_seed1.pt | f2cb2c0c58739dad0c96e482c0284b6561809b34b47e0130c02d34bb43098d88 |
| 2000_nopt_tf_seed2.pt | 0deb862f1ed32ea09b5b2686d335e7fd2bf00c4f94bd985d47dd271ae984e855 |

- **主要結果：在 2000 詞裡選**。次要結果：只在 778 詞裡選（其他詞機率設 0 再正規化）
- 官方 test 的參考數字（伺服器 CPU 重算，與夜間存的機率第一名 100% 一致；`outputs/v2_verify/test_describe.csv`；只用來描述，不拿來改設定）：
  2000 詞裡選、全部 test（1,404 支）top-1 34.9%、top-5 69.5%；2000 詞裡選、只算 778 詞的 test（960 支）48.4%／89.0%；
  只在 778 詞裡選（960 支）67.0%／94.4%。
  **後兩者因選詞方式而偏高**：778 詞是依「seed 0 在這批 test 上前 5 名命中」挑出來的。webcam 上的次要結果（778 詞裡選）也照樣註明這一點

### 5. 錄製（沿用 session A/B 的流程與切段方式）
- 錄製者 chuyi、筆電內建鏡頭 `--camera 1`、1280×720
- 切段（與 A/B 相同）：每一段開始前播參考影片；**空白鍵開始、比完再按一次結束**；以鏡頭原本的幀率存未翻轉的原始 .mp4 與每幀時間戳；
  短於 1 秒、或預覽中偵測到手的幀不到 20% 的片段不存、提示重錄（rejects.csv）；r = 重錄上一段只用在操作失誤
- 關鍵點（主要結果）：伺服器 mediapipe 1.0.1 從 .mp4 重抽，前處理與訓練相同；筆電即時的結果不用於評估
- 每個詞：看參考影片（可重看）→ 練習（不錄、次數不限）→ 正式比 3 次（每次前都播參考影片）
- 和 A/B 的差別（照實寫）：這次是 50 詞打亂、同一個詞連續比 3 次，3 次之間的相關會比 A/B 高
- 顯示辨識結果：練習 session 顯示前 5 名（確認工具）；**最終 session 全程不顯示任何辨識結果**
- **取景規則（新增；依據是 session A 的分析，不是 session B）**：`outputs/webcam_audit/` 顯示 PIZZA 等詞的手常跑到畫面邊緣。
  練習 session 時用取景檢查（預覽畫出邊界，手碰到邊緣就提示，每段結束顯示手貼邊的幀比例）確認**雙手在整個動作中都在畫面內**；
  不在就調整座位或鏡頭距離。確定後把位置（椅子與桌子的距離、鏡頭到身體的距離、螢幕角度等文字描述）寫進 `outputs/v2_verify/position.csv`；
  **最終 session 沿用同一個位置**，開始前程式顯示記錄的位置並要求確認
- 檔案：`data/webcam/chuyi/sessionv2practice/`、`data/webcam/chuyi/sessionv2final/`（不進 git，只留在伺服器與筆電）

### 6. 兩個 session
- **練習 session**：5 個練習詞 × 3 次，確認流程、工具、取景、同步、伺服器重抽都正常；不計分；量筆電速度（第 8 點）
- **最終 session**：50 個正式詞 × 3 次（可以中途休息，程式從沒錄完的詞接著做）。**結果不能拿來改任何東西**（詞、模型、參考影片、規則、位置）
- 最終 session 開始前必須完成：替換檢查（第 3 點）、取景與位置記錄（第 5 點）、筆電速度的決定（第 8 點）

### 7. 指標（最終 session，只評估一次）
- 每一次（150 次）：top-1、top-5 是否命中
- 一個詞**通過** = 3 次中至少 2 次正確答案在前 5 名
- **主要結果**：2000 詞裡選，50 詞的通過比例與 95% Wilson 信賴區間，推估 778 詞整體在 webcam 上的通過比例
  （不做有限母體校正，區間偏保守；推估對象是「778 個在 WLASL 上已可驗證的詞」，不是 2000 詞）
- 次要：top-1 通過比例（3 次中至少 2 次第一名）；150 次的 top-1／top-5（以詞為單位 bootstrap 信賴區間）；
  只在 778 詞裡選的同樣數字（註明偏高）；**「val 參考」「train 參考」兩組分開**的通過比例
- 關係（只描述，50 個詞不下「沒有關係」的結論）：通過與否 vs WLASL 動作幅度、webcam 動作幅度（夜間定義與「看得見的手腕」版）、每詞可用影片數；
  Spearman／點二系列相關與 bootstrap 信賴區間
- 缺漏：某詞正式少於 3 次，缺的次數算沒命中，並列出

### 8. 筆電速度
- 練習 session 量：MacBook Air M1、6 個模型平均的每詞分類時間（前處理 + 6 個模型，不含 MediaPipe），65 支參考影片的關鍵點各跑 20 次取中位數
  （伺服器 CPU 4 執行緒參考值：6 個模型 33 ms、seed 0 的 2 個模型 13 ms）
- 超過 200 ms：替代方案 = 只用 seed 0 的 GRU + Transformer；使用者在最終 session 前決定。選了替代方案，評估也用同一組模型，6 個模型列為次要
- 最終 session 不顯示辨識結果，速度不影響主要結果

### v2 驗證：抽樣與工具（2026-12-15，登記 `f159180` 之後）

- 抽樣（`scripts/v2_verify_prep.py --sample`，seed 20261215；`docs/v2_verify_words.csv`）：
  - 正式 50 詞（session 順序）：bedroom、a lot、room、manage、wallet、find、lesson、snowman、help、know、big、most、homework、next、promise、pants、
    information、secret、italy、russia、skinny、insurance、culture、environment、volunteer、very、dusk、idea、meat、letter、grammar、reason、lazy、
    receive、come、pig、which、motivate、graduation、hawaii、make、polar bear、owl、transfer、quiet、cry、opinion、ask、frog、necklace
  - 備用（依序）：them、government、night、pizza、neutral、cool、carrot、hurt、work、tomato；練習：but、interrupt、farmer、aunt、near
  - "a lot"、"polar bear" 的詞名有空格，檔名也有空格（程式用參數清單傳，沒有問題）
- 參考影片（`--reference`，`data/reference_v2/`，65 支）：正式 50 詞中 **val 44、train 6**、備用 val 8／train 2、練習 val 4／train 1；
  寬 < 480 的 13 支（該詞沒有更大的影片）。train 參考組只有 6 詞，分組報告時這組的信賴區間會很寬
- 工具（不加新參數時 v1 行為不變；`tests/test_v2_verify.py` 檢查，原有測試全部通過）：
  - `src/aslcv/v2.py`：v2 模型載入（sha256 檢查）、6 個模型機率平均、可選只在 778 詞裡選
  - `scripts/webcam_record.py --model-set v2`：參考影片改用 `data/reference_v2`、同一詞連續錄、`--practice-first`（先練習不錄）、
    `--edge-check`（取景檢查）、`--show-pred`（前 5 名，只在練習 session）
  - `scripts/demo.py --model-set v2`：2000 詞、前 5 名、按 1～5 確認；`--v2-vocab verifiable` 只在 778 詞裡選；`--v2-models seed0` 備案
  - `scripts/v2_verify_run.py`：`--practice`、`--review`、`--decide`、正式、`--redo`、`--dry-run`、`--bench`、`--self-check`
  - `docs/v2_verifiable_words.csv`：778 個可驗證詞（demo 的 `--v2-vocab verifiable` 用）
- 還沒做：伺服器端的評估程式（最終 session 之後才需要，依登記第 7 點寫）
- 筆電同步（**都在筆電上執行**，`at` = 伺服器；不用 `--delete`）：程式碼放在伺服器 `outputs/v2_verify/laptop_code/`（commit `4311a25` 的檔案），
  sha256 清單 `outputs/v2_verify/laptop_manifest.sha256`（144 個檔：7 個程式／詞表、6 個模型、65 支參考影片 × mp4/npz 與 reference.csv）
  ```
  mkdir -p /Users/angelochen/cv_project/models/v2/vocab_scale /Users/angelochen/cv_project/outputs/v2_verify
  rsync -av at:/home/chuyi/cv_project/outputs/v2_verify/laptop_code/ /Users/angelochen/cv_project/
  rsync -av --include='2000_nopt_*' --exclude='*' at:/home/chuyi/cv_project/models/v2/vocab_scale/ /Users/angelochen/cv_project/models/v2/vocab_scale/
  rsync -av at:/home/chuyi/cv_project/data/reference_v2 /Users/angelochen/cv_project/data/
  rsync -av at:/home/chuyi/cv_project/outputs/v2_verify/laptop_manifest.sha256 /Users/angelochen/cv_project/outputs/v2_verify/
  cd /Users/angelochen/cv_project && shasum -a 256 -c outputs/v2_verify/laptop_manifest.sha256 | grep -v ': OK$'   # 沒有輸出 = 全部相符
  python tests/test_v2_verify.py && python scripts/v2_verify_run.py --dry-run && python scripts/v2_verify_run.py --self-check
  ```
  錄完送回伺服器：`rsync -av /Users/angelochen/cv_project/data/webcam/chuyi/sessionv2practice /Users/angelochen/cv_project/data/webcam/chuyi/sessionv2final at:/home/chuyi/cv_project/data/webcam/chuyi/`、
  `rsync -av /Users/angelochen/cv_project/outputs/v2_verify/ at:/home/chuyi/cv_project/outputs/v2_verify/`
- 伺服器端程式（2026-12-15，**最終 session 的評估還沒跑、也還沒有資料**）：`scripts/v2_verify_eval.py`
  - `--check-practice`：練習 session 送回後檢查。15 段是否齊全、log.csv 的 camera、伺服器重抽的幀數與 log.csv／_ts.npy 是否一致、
    重抽後偵測率 ≥ 20%、長度 ≥ 1 秒、解析度 1280×720、取景（手貼邊與主手出畫面的幀比例，與 session A 對照）、座位記錄、筆電速度；
    練習詞的前 5 名只用來確認工具、不計分。「手貼邊幀超過 5% 就建議調整座位」是本次訂定的提示門檻（登記只寫「雙手在畫面內」），只是建議
  - 不加參數：最終 session 的正式評估，照登記第 7 點；`final_eval/summary.txt` 已存在就拒絕重跑（只評估一次）；
    沒有 final_words.csv、decisions.csv 或沒有片段時拒絕執行
  - 單元測試 `tests/test_v2_eval.py`（通過規則、缺片段算沒命中、Wilson、只在 778 詞裡選的名次、沒有資料時拒絕且不寫檔）；
    `--check-practice` 另用暫存資料夾與一支 WLASL 影片模擬過，流程跑得通

### v2 驗證：練習 session 檢查結果（2026-12-15 11:0x，`v2_verify_eval.py --check-practice` → `outputs/v2_verify/practice_check_v2practice.txt`）

- 檔案 15/15 段，camera 全部 1，被拒 0 段；伺服器 mediapipe 1.0.1 重抽：幀數與 log.csv、_ts.npy **15/15 完全一致**，
  1280×720、30 fps、每段 2.4～5.4 秒，裁切後手部偵測率 0.90～0.95 → 錄製與重抽流程正常
- 筆電速度：MacBook Air M1（arm64）6 個模型每詞 15.2 ms（p90 16.8 ms），遠低於 200 ms
- **取景沒過**：手常從**畫面下緣**跑出去。主手 Pose 手腕在畫面外的幀：練習平均 17%（farmer_1 74%、near_2／near_3 約 40%、but／interrupt 9～20%），
  session A 平均 6%；偵測到的手貼邊幀：練習平均 9.4%（farmer_1 37%、farmer_2 35%），session A 7.0%。aunt 三段都在畫面內
- **座位描述是空白**（position.csv 的 position 欄空著）。原本的檢查只看有沒有那一列、沒看內容，是程式漏洞，已修正：
  空白不算記錄，`--practice` 結束時空白會要求重填，另加 `--position` 可單獨重新記錄；最終 session 開始前同樣檢查
- 依登記（練習時確認雙手在畫面內，不在就調整座位或鏡頭距離）：最終 session 前要調整座位，並再練一輪確認。
  工具加 `--practice --practice-session v2practice2`（另存資料夾，不覆蓋第一輪）與 `--check-practice --session v2practice2`；練習不計分

### v2 驗證：第二輪練習（v2practice2，調整座位後）檢查結果（2026-12-15，`outputs/v2_verify/practice_check_v2practice2.txt`）

- 檔案 15/15、camera 1、被拒 0；重抽幀數與 log.csv、_ts.npy 15/15 一致；1280×720、30 fps；偵測率 0.89～0.96；筆電 6 個模型 14.5 ms
- 取景（第一輪 → 第二輪，session A 對照）：主手 Pose 手腕在畫面外的幀 17.5% → **8.3%**（A 6.4%）；偵測到的手貼邊 9.4% → **5.9%**（A 7.0%）。
  貼邊全部在畫面下緣；還超過 5% 的段：farmer_2 30%、farmer_3 17%、farmer_1 12%、but_1 9%、but_3 8%、interrupt_2 7%（FARMER 比到最低處時碰到下緣）
- 判斷：取景已和 session A 同一個水準，第一輪的問題（手從下緣大量跑出去）已改善；FARMER 最低處仍會碰到下緣，手腕在畫面內 93～95% 的幀
- 座位描述只寫「有」：不是空白、所以程式沒擋，但沒辦法照著坐回同一個位置；最終 session 前需要用 `--position` 寫成實際的描述
- 備註：NEAR 使用者記錄「右手擋住左手、MediaPipe 沒偵測到」（練習詞，不計分；NEAR 三段的辨識名次 397～626）

### v2-B 人工標註：標註標準與分析規則（2026-12-15，**標註開始前記錄**；登記時間以本節 commit 時間為準。伺服器上還沒有任何標註結果）

**標註標準**（200 張都用同一套，不依類別、模型範圍或位置挑圖；也寫進 `scripts/annotate_hands.py`，啟動時印出）：
- 只標比手語者的手
- 看得出是手、大概在哪就標（含動作拖影、部分遮擋）
- 手掌一半以上在畫面內就標；看不到的點標在推測的位置，或最近的畫面邊緣
- 只露出指尖、或完全看不到的手不標
- 手腕 = 手掌與前臂交界的中點；中指根部 = 中指的掌指關節
- 整張無法判斷才按 x；單張超過 30 秒無法決定就按 x
- 報告時列出 x 的張數與四類（掉幀、快速、模糊、正常）的分布，並列出 x 在 in_model_range 內外各幾張

**分析規則：幀是否進入模型（in_model_range）**（`scripts/yolo_model_range.py`；依實際前處理 `src/aslcv/preprocess.py`，以模型訓練用的 `data/keypoints/` v1 關鍵點計算）：
- 前處理實際的切法：(1) 裁切到「MediaPipe 至少偵測到一隻手的第一幀到最後一幀，前後各多留 2 幀」（`trim_margin = 2`，超出影片就截到頭尾；整支沒偵測到手時不裁切）；
  (2) 範圍內漏抓的幀線性內插補值；(3) 線性重取樣成 32 幀（取樣位置 `linspace(0, T−1, 32)`，每個位置用前後兩幀內插），所以範圍內不一定每一幀都被用到
- `in_model_range` = 幀落在 (1) 的裁切範圍內（主要）；`used_in_resample` = 這一幀在 (3) 有非零權重（參考）。
  兩欄加在 `outputs/yolo_eval/annotate/key.csv` 與 `frames.csv`（伺服器端對照表）；盲標用的 `frames_blind.csv` 不動
- 核對：78 支影片的裁切範圍，與 `preprocess()` 實際裁切的結果完全一致（「preprocess 裁切」vs「先切成 [trim_start, trim_end) 再關掉裁切」的特徵 78/78 相同）
- 結果（標註前，只依 MediaPipe）：in_model_range 177/200（掉幀 50/50、快速 50/50、正常 50/50、**模糊 27/50**；範圍外的 23 張全是模糊類，12 張在開頭、11 張在結尾，
  多是手放下的休息幀）；used_in_resample 175/200
- 報告時偵測率分兩種算：**全部標註圖**、**只算 in_model_range 的幀**（`scripts/yolo_gt_eval.py` 已改，仍未執行）；標註時不依這點挑圖

## 速度稽核（speed audit）：事先登記（2026-12-15；登記時間以本節的 commit 時間為準，在計算任何速度、交叉驗證、手形距離之前）

**要檢驗的懷疑**：(1) 認不出來的詞常是「動作快」的詞（使用者說的「大」是幀與幀之間手移動的距離 = 速度；夜間的「動作幅度」= 整段總路程 ÷ 肩寬，
混了範圍與時長，沒有測到這個假設）；(2) 「pizza 是因為手形像 NO、CANDY」只是混淆結果、沒量過手形；(3) WLASL 每個有 ≥2 支影片的詞，這套方法能不能認。
**不動**：v1、v2 已登記的 6 個模型與詞表、v2 驗證資料（v2final 還沒錄，不等、不用）、session B。輸出 `/home/chuyi/cv_project/outputs/speed_audit/`、模型 `/home/chuyi/cv_project/models/speed_audit/`。
**執行方式**（使用者 2026-12-15 選 A）：便宜的部分（第 1、3b、3c、3d、4 節）先用 CPU 做；交叉驗證（第 2、3a、5 節）等 GPU 0 上沒有使用者的程序、連續空 5 分鐘才開始。

### 1. 速度的定義
- 每幀速度：同一隻手的 Hands 手腕點（landmark 0），在**緊鄰的兩個原始幀 t、t+1 都有偵測到**時的位移 ÷ 肩寬 × fps（單位：肩寬／秒）。
  座標乘回長寬比（x × 寬／高）；肩寬 = 整段 Pose 左右肩距離的中位數；只用原始幀，不用內插、補值或重取樣後的幀，中間有漏抓的幀就不跨過去
- 手的身分：MediaPipe 的 Left/Right 標籤會跳，t 與 t+1 的手用「手腕距離總和最小」的方式配對後才算位移（避免標籤互換造成假的大位移）；手歸到 t+1 的 slot
- 主要動作手 = 位移總和較大的那隻手；兩隻手的有效位移都少於 3 個時，該影片速度記為缺值
- 每支影片：主要動作手速度的中位數、90 百分位（主要指標）、最大值；**快幀比例** = 速度超過「WLASL 全部影片主要動作手速度合併後的 90 百分位」的幀所占比例
- 每個詞：該詞所有影片的影片 90 百分位速度取中位數
- 與夜間「總路程」（`outputs/vocab_scale/amplitude_video.csv` 的 amplitude）並列，算影片層級的 Spearman，說明兩者是否在量同一件事

### 2. 每個詞能不能認（所有有 ≥2 支影片的詞）
- 範圍：WLASL2000 中有 ≥2 支可用影片的詞（1,985 詞、11,873 支）；只有 1 支的詞不納入
- 切分：分層 5 折、依影片分折：每個詞的影片以 seed 0 打亂後輪流分到 5 折（起始折也隨機），同一個詞的影片盡量分散；影片不足 5 支的詞照實記錄被測幾次。
  **不分比劃者**：同一位比劃者可能同時在訓練與測試折 → 準確率會比比劃者獨立高，報告時註明
- 模型：與 v2-A 相同（a2d、10 個增強版本、GRU 256 + Transformer 128 各自 softmax 再平均、seed 0、不預訓練、150 epoch、lr 1e-3、batch 32）；
  每折沒有 val，所以用**固定 150 epoch**、不做 early stopping（與 v1 的交叉驗證相同）。輸出層 2,000 類（WLASL 詞序）
- `outputs/speed_audit/per_word.csv`：影片數、signer 數、被測次數、top-1、top-5、速度（中位數、90 百分位）、總路程、MediaPipe 偵測率（至少一隻手的幀比例）、最常被認成的 3 個詞與次數
- 摘要：依 top-5 分級（≥ 80%、50–80%、< 50%）的詞數；依影片數分組（2、3–4、5–9、≥ 10）的準確率；778 個可驗證詞 vs 其他詞；
  被測只有 1～2 次的詞準確率只能當參考

### 3. 速度假設的檢驗
- **(a) 判定規則**：詞層級，所有有交叉驗證結果且速度不缺值的詞。
  - 描述：詞速度（第 1 節的詞 90 百分位）vs 交叉驗證 top-1（機率平均）的 Spearman 與 bootstrap 95% CI
  - **主要**：加權線性迴歸 `top-1 ~ 速度（標準化）+ log(影片數) + signer 數`，權重 = 被測次數；速度係數的 95% CI 用 bootstrap（重抽詞，2,000 次，seed 0）
  - 事先寫死：CI 完全在負值 →「支持：越快越難認」；包含 0 →「這份資料無法判斷」；完全在正值 →「不支持」
  - 次要（探索性）：影片層級 logistic 迴歸（命中 ~ 該影片 90 百分位速度 + 同樣兩個控制變數）
- **(b) 機制一「實際拍到的幀變少」**（描述）：WLASL 官方 test（夜間 2000 詞 seed 0 的 GRU + Transformer 沒訓練過）的關鍵點序列，在進入前處理之前每 k 幀取 1 幀
  （k = 1、1.5、2、3；取第 round(i × k) 幀），看 top-1、top-5 與 k = 1 相比掉多少（bootstrap CI）；也看掉的幅度和詞速度的關係
- **(c) 機制二「動作糊、點抓不準」**（描述）：
  - 引用 YOLO 評估的模糊實驗（`outputs/yolo_eval/n640/summary.txt` 指標 2：模糊越強 MediaPipe 偵測率越低）
  - 快／慢幀改用 **Pose 手腕**的速度定義（同第 1 節的公式，但用 Pose 15/16、visibility ≥ 0.5；Pose 偵測率 99.7%，不會因為 Hands 漏抓而沒有速度），
    快幀 = 超過全資料 Pose 速度 90 百分位。比較快幀與其他幀（裁切範圍內）：Hands 偵測率、Hands 手腕與 Pose 手腕的距離 ÷ 肩寬（兩個獨立估計的不一致 = 點抓不準）
  - 影片層級：快幀比例高（> 中位數）與低的影片，比較「單手消失再出現」的次數（每秒；偵測到 → 漏抓 1～5 幀 → 再偵測到）與手腕加速度大小的中位數
- **(d) webcam**（描述）：session A（不用 session B）用同一個速度定義重算，每詞 webcam 速度 ÷ 同詞 WLASL 速度；pizza 單獨一行並列出在 30 詞中的名次；
  重新檢查 webcam_audit「使用者比的速度約是 WLASL 的 0.5 倍」這個說法（那是總路程 ÷ 裁切秒數，不是逐幀速度）；與 session A 每詞正確率的 Spearman（探索性）

### 4. 手形是否相似（檢查 pizza 的說法；只描述，不下因果結論）
- 每支影片取主要動作手（第 1 節），每幀三組特徵、彼此分開：
  - **手形**：15 個手指關節角度（各指 3 個關節，含 MCP/PIP；用 MediaPipe 3D 座標，同 preprocess 的 `_hand_angles`）+ 5 個指尖相對手腕的位置
    （除以手掌長、旋轉成手腕→中指根部朝上；左手 slot 的 x 鏡像）
  - **位置**：手腕相對肩膀中心 ÷ 肩寬（左手 slot 的 x 鏡像）
  - **動作軌跡**：手腕位置減去該影片手腕平均位置後的軌跡（÷ 肩寬、x 鏡像），依時間重取樣成 16 點
- 影片距離：手形 = 兩支影片各自「偵測到的幀的手形特徵中位數」的歐氏距離（角度與位置分別標準化後合併）；位置 = 平均位置的距離；軌跡 = 16 點軌跡的平均點距離
- 詞距離 = 兩詞所有跨詞影片對的平均距離；和 2,000 個隨機詞對（≥2 支影片的詞，seed 0）的分布比較，報告百分位
- 比較對象：pizza vs session A 最常被認成的詞（NO、CANDY、DEAF）與交叉驗證裡 pizza 最常被認成的 3 個詞（交叉驗證跑完後補）；session A 的 pizza 片段也和 WLASL 的這些詞比
- 判讀（本次訂定）：手形距離在隨機詞對的百分位 > 25 →「混淆不是因為手形相似」；≤ 10 →「手形相似（只描述）」；其間 →「手形中等相似」

### 5. 改進版（只準備，不換掉已登記的 v2）
- 只有 3(a) 判定為「支持」時才訓練（或使用者另外要求）：訓練時加**時間速度增強**（進入前處理前隨機每 k 幀取 1 幀，k ~ U[1, 2.5]）與
  **空間縮放增強**（手與手臂的點相對肩膀中心縮放 s ~ U[0.8, 1.25]，肩膀不動；因為前處理會除以肩寬，整體縮放沒有效果），其他設定與第 2 節相同
- 只在第 2 節**同一個交叉驗證切分**上比較（不看官方 test）：top-1、top-5、5 折配對（v1 措辭：5/5 =「穩定較好」、4/5 =「多數折較好」、其他 =「沒有一致的差異」），
  並看速度最快 1/5 的詞
- v2 已登記的模型不改；要不要在 v2final 錄製前換成改進版由使用者決定，換的話是登記的事前修改，要記錄時間與原因

### 速度稽核：便宜部分的結果（2026-12-15 13:09～13:14，`scripts/speed_audit.py` → `outputs/speed_audit/*_summary.txt`；交叉驗證還沒跑）

- **第 1 節 速度**（`speed_summary.txt`、`video_speed.csv`）：11,880 支影片，缺值 3 支；快幀門檻（全資料 90 百分位）2.69 肩寬／秒；影片 90 百分位速度中位數 2.51。
  影片層級 Spearman：90 百分位速度 vs 夜間總路程 ρ = 0.58；總路程 vs 裁切後秒數 ρ = 0.33，但速度 vs 秒數 ρ = −0.09
  → **夜間的「總路程」和速度有關但不是同一件事，總路程還混進了影片長短**；使用者的質疑成立，夜間結果不能用來否定速度假設
- **3(b) 幀變少**（描述，`subsample_summary.txt`）：官方 test 1,404 支每 k 幀取 1 幀，top-1 與 k = 1 的差：k = 1.5 −0.3 點（95% CI −1.5～+0.9）、
  k = 2 +0.3（−1.1～+1.6）、k = 3 −0.8（−2.3～+0.9）；top-5 在 k = 3 −1.7（−3.3～−0.1）。和影片速度無關（ρ = −0.02）。
  → 同一個動作比快 2 倍、拍到的幀少一半，辨識幾乎不受影響（前處理本來就會重取樣成 32 幀）；**「幀變少」不太可能是主因**
- **3(c) 動作糊、點抓不準**（描述，`mechanism_summary.txt`）：Pose 判定的快幀（> 4.50 肩寬／秒，54,365 幀）上，MediaPipe Hands 偵測率 **62.9%**，其他幀 **95.9%**；
  同一支影片內配對差 −34.8 點（95% CI −35.4～−34.2，9,409 支）。Hands 與 Pose 手腕的不一致：快幀中位數 0.070 vs 0.051 肩寬。
  快幀比例高的影片，單手消失再出現每秒 1.95 次 vs 1.14 次。YOLO 評估的合成模糊實驗：模糊越強，MediaPipe 偵測率 91.9% → 41.3%。
  → **快的時候 MediaPipe 確實常常抓不到手，抓到的點也比較不準**；這會不會讓辨識變差，要等交叉驗證的 3(a) 判定
- **3(d) webcam**（描述，`webcam_summary.txt`）：session A 每詞 webcam ÷ WLASL（90 百分位逐幀速度）30 詞中位數 **0.77**（95% CI 0.69～0.86），只有 5/30 詞 > 1。
  webcam_audit 的「約 0.5 倍」是總路程 ÷ 秒數，會被畫面外的路徑拉低；用逐幀速度重算後是約 0.77 倍：整體來說使用者比得比 WLASL 慢一些。
  **PIZZA 是例外**：webcam 90 百分位 2.62（30 詞中第 3 快）、與 WLASL 的比 1.02（第 5 大），速度中位數的比 2.03；WLASL 的 pizza 在 30 詞中只是第 12 快。
  （探索性）每詞 webcam 速度 vs session A top-1：ρ = −0.09（−0.51～+0.33），30 個詞看不出關係
- **第 4 節 手形**（`shape_summary.txt`、`shape_pizza.csv`；百分位 = 2,000 個隨機詞對中比它更近的比例，越小越像）：

| 詞對 | 手形 | 位置 | 軌跡 | 依登記的判讀 |
|---|---|---|---|---|
| WLASL pizza–NO | 13 | 28 | 22 | 手形中等相似 |
| WLASL pizza–CANDY | 27 | 35 | 11 | 混淆不是因為手形相似 |
| WLASL pizza–DEAF | 16 | 22 | 46 | 手形中等相似 |
| WLASL pizza–YES | 38 | 28 | 28 | 混淆不是因為手形相似 |
| session A pizza–WLASL NO | 3 | 2 | 54 | 手形相似（只描述） |
| session A pizza–WLASL DEAF | 2 | 0.1 | 72 | 手形相似（只描述） |
| session A pizza–WLASL CANDY | 12 | 5 | 57 | 手形中等相似 |
| session A pizza–WLASL pizza | 12 | 15 | 61 | （參考） |

  → 在 WLASL 上，pizza 的手形**沒有**特別像 CANDY、YES，和 NO、DEAF 只是中等相似；但使用者在 webcam 上比的 pizza，**手形與位置都非常接近 WLASL 的 NO、DEAF**
  （比接近 WLASL 的 pizza 還近），**差在動作軌跡**（軌跡百分位 54～72，不像）。手形特徵是每支影片「主要動作手各幀的中位數」，看的是靜態手形；只描述，不是因果
- 交叉驗證（第 2、3(a) 節，以及只在 3(a)「支持」時才做的第 5 節）：佇列 `scripts/speed_queue.py`（pid 72264，從 `/home/chuyi/overnight_1215_worktrees/speed` 的 detached worktree 執行，
  commit `07a74e4`）等 GPU 0 上沒有使用者程序、連續空 5 分鐘才開工；跑到一半使用者程序出現就停掉那一折、之後重跑。
  CPU 上試跑 1 個 epoch：GRU 59 秒、Transformer 41 秒（一折 150 epoch 約 4 小時，所以等 GPU）；彙整程式用假資料測過

### 速度稽核：交叉驗證與判定結果（2026-12-15 13:29～16:52，`scripts/speed_cv.py` → `outputs/speed_audit/cv_summary.txt`、`per_word.csv`）

- 執行：Transformer 5 折在 CPU（每折 1 個執行緒，約 2 小時）、GRU 5 折在 GPU 0（每折約 7 分鐘）；GRU 第 4 折兩次因使用者的程序上 GPU 而讓出、第 3 次完成。
  使用者指示「繼續等 GPU」後取消了 GRU 改用 CPU 的備案；使用者的 GPU 實驗改成等伺服器沒有 aslcv 程式才開始，所以第 5 節的執行改成延後（不影響登記內容）
- **第 2 節**（1,985 詞、11,873 支；依影片分折、不分比劃者，會比比劃者獨立偏高）：機率平均 top-1 **38.5%**、top-5 **74.4%**（GRU 30.4%、Transformer 39.0%）
  - 依 top-5 分級：**≥ 80% 1,040 詞、50–80% 665 詞、< 50% 280 詞**；被測只有 1～2 次的 15 詞只能參考（≥ 80% 3、50–80% 3、< 50% 9）
  - 依每詞影片數：2 支 top-1 0%／top-5 30%（30 支）；3–4 支 22.3%／62.7%；5–9 支 40.0%／76.2%；≥ 10 支 49.7%／77.1%（影片越多越好認）
  - 778 個可驗證詞：top-1 45.3%、top-5 80.9%（≥ 80% 508、50–80% 234、< 50% 36）；其他詞 32.8%／69.0% → 可驗證詞確實比較好認
    （可驗證詞本來就是用 WLASL test 上前 5 名命中挑的，部分是預期內）
- **第 3(a) 節判定：「不支持」**。詞速度 vs top-1：Spearman ρ = **+0.088**（95% CI +0.044～+0.132，1,985 詞）；
  控制影片數與 signer 數後，速度每快 1 個標準差 top-1 **+1.7 點**（95% CI **+0.3～+3.5**，完全在正值）。依速度五等分（慢→快）top-1：30.2、36.7、36.5、37.8、38.0%。
  （探索性）影片層級 logistic：勝算比 1.02／標準差（−0.017～+0.060）。→ 在 WLASL 上，動作快的詞**沒有**比較難認，反而略好認
- 第 3(b)(c) 的意義：快的時候 MediaPipe 確實常漏抓手（偵測率 63% vs 96%），但前處理會補值與重取樣，幀少一半也幾乎不影響（3b）；整體來看漏抓沒有讓快的詞變難認
- **第 5 節：不做**。依登記只有 3(a)「支持」時才訓練改進版；判定為「不支持」（佇列狀態記為 deferred，實際上依登記不需要再跑）
- **PIZZA**（交叉驗證，12 支、8 位 signer）：top-1 **16.7%**、top-5 **41.7%**（< 50% 那一級），最常被認成 NO 2 次、MISTAKE 1、PENNSYLVANIA 1；
  詞速度在 1,985 詞中第 56 百分位（普通）。→ **pizza 在 WLASL 本身就難認，而且不是因為快**
- 第 4 節重算（加上交叉驗證的混淆詞 MISTAKE、PENNSYLVANIA；`shape_summary.txt`）：WLASL pizza–MISTAKE 手形 38、軌跡 18 百分位 →「混淆不是因為手形相似」；
  pizza–PENNSYLVANIA 手形 10.5 →「手形中等相似」（剛好在 10 的門檻上）。session A 的 pizza vs WLASL PENNSYLVANIA 手形 5.5、vs MISTAKE 51

### v2 驗證：登記補充——次要分析「速度與取景」（2026-12-15，使用者要求；登記時間以本節 commit 時間為準，在 v2final 錄製之前，伺服器上沒有任何 v2final 錄影）

**不改**：主要結果（2000 詞裡選、3 次中 ≥ 2 次前 5 名 = 通過、50 詞通過比例與 Wilson CI）、已登記的 6 個模型與 sha256、詞表、錄製流程。以下都是次要分析。
- **每次錄影要記的量**（伺服器 mediapipe 1.0.1 重抽的關鍵點；都只看前處理裁切範圍內的幀，同 `webcam_audit.py`）：
  - 速度：與 speed_audit 第 1 節**同一個定義**（主要動作手的 Hands 手腕，緊鄰兩幀都有偵測到才算，位移 ÷ 肩寬 × fps，Left/Right 依手腕距離配對），取 **90 百分位**
    （`scripts/speed_audit.py` 的 `video_speed_row`）
  - 手貼邊比例：偵測到的手有任一點距畫面邊緣 < 2% 的幀比例
  - 出畫面比例：主要動作手的 Pose 手腕在畫面外或 visibility < 0.5 的幀比例
  - MediaPipe 偵測率：至少偵測到一隻手的幀比例
- **檢驗（判定規則照 speed_audit 3(a)）**：以「每次」為單位，logistic 迴歸 `前 5 名命中（主要選法：2000 詞裡選、decisions.csv 的模型組）~ 速度（150 次內標準化）+ log(該詞的 WLASL 可用影片數)`；
  速度係數的 95% CI 用**依詞分群的 bootstrap**（重抽詞、每次帶上該詞全部錄影，2,000 次，seed 0；某次重抽全部命中或全部沒中時跳過那一次，並報告跳過幾次）。
  - CI 完全在負值 →「支持：在 webcam 上比得快較難認」；包含 0 →「無法判斷」；完全在正值 →「不支持」
  - 沒錄到的次數（主要結果算沒命中）與速度缺值的錄影不納入這個迴歸，報告實際納入幾次；150 次全部命中或全部沒中時無法估計，判定為「無法判斷」
- **描述（不判定）**：每次的速度 ÷ 同一個詞在 WLASL 的速度（speed_audit `video_speed.csv` 該詞影片 90 百分位速度的中位數）；
  比 WLASL 快（比值 > 1）的那幾次 vs 其他次的前 5 名命中率（Wilson CI）；手貼邊、出畫面、偵測率與命中的關係（分組命中率）
- **限制**：只有 50 個詞、150 次，同一個詞的 3 次高度相關，信賴區間會很寬；「無法判斷」不代表沒有關係，報告時寫明

### v2-B 人工標註：真值版結果（2026-12-16 21:0x，`scripts/yolo_gt_eval.py --tag n640` → `outputs/yolo_eval/n640/gt_summary.txt`、`gt_hands.csv`；只用 CPU）

**標註檔案**（`outputs/yolo_eval/annotation/`，2026-12-16 送回伺服器）：
- 使用者說明：**200 張全部由使用者人工標註**；筆電上的 Claude 只協助製作標註介面，沒有讀取或判斷任何圖片
- `annotations.csv`（**本次評估用的人工真值**）：200/200 張齊全；有手 166 張（274 隻手）、沒有手（按 0）34 張、無法判斷（按 x）**0 張**
- `annotations_claude_orig.csv`：較早的一份完整標註（200 張、有手 170、沒有手 30、280 隻手）。依使用者說明，是人工標註的第一版、複查前的備份；
  檔名裡的「claude」指的是 Claude 製作的介面，**不是 Claude 產生的標註**
- `claude_reviewed.csv`：複查介面的逐張記錄（image、time、changed）：200 張都複查過（12/16 14:52～20:36，相鄰兩張間隔中位數 4 秒），改了 91 張。
  核對：`annotations_claude_orig.csv` 與 `annotations.csv` 內容不同的圖剛好是 changed = 1 的 91 張（87 張改點的位置、4 張從「有手」改成「沒有手」），沒有遺漏或多出
- 按 0（沒有手）的分布：模糊 30、快速 4、掉幀 0、正常 0；模型範圍外（in_model_range = False）的 23 張**全部**是沒有手

**結果**（偵測 = 預測的手腕在真值手腕 1 個真值手掌長內；95% Wilson CI）：

| 類別（真值手數） | MediaPipe 偵測率 | YOLO26n 偵測率 |
|---|---|---|
| 全部（274） | **67.5%**（61.8–72.8%） | **19.3%**（15.1–24.4%） |
| 掉幀（82） | 31.7%（22.6–42.4%） | 8.5%（4.2–16.6%） |
| 快速（68） | 75.0%（63.6–83.8%） | 29.4%（19.9–41.1%） |
| 模糊（26） | 50.0%（32.1–67.9%） | 7.7%（2.1–24.1%） |
| 正常（98） | 96.9%（91.4–99.0%） | 24.5%（17.0–33.9%） |

- **只算 in_model_range**：偵測率與上表完全相同，因為範圍外的 23 張人工標註都沒有手（274 隻真值手都在範圍內）；只有「多報」的張數不同（MediaPipe 多報 20 隻、YOLO 9 隻，兩種範圍相同）
- 抓到的手的手腕誤差中位數：MediaPipe 0.23 手掌長、YOLO 0.26 手掌長
- **掉幀類**：真值裡那一幀**確實有手 50/50 張**（指標 1「前後 2 幀有抓到 → 手應該在」的假設成立）；**真值版救回率 7/82 = 8.5%（4.2–16.6%）**，
  與登記的指標 1（9.9%，7.0–13.8%）一致。（掉幀類每張可能有兩隻真值手，MediaPipe 的 31.7% 是該幀所有真值手，不是只算漏掉的那隻）
- 結論（描述）：人工真值確認先前的判定——YOLO26n 在這些手語影片上抓手的能力遠低於 MediaPipe（全部 19% vs 68%），救不回 MediaPipe 的掉幀；
  MediaPipe 在正常幀幾乎都抓得到（97%），掉幀、模糊、快速的幀較差
- 依使用者指示，v2 驗證（登記、詞表、模型、評估程式）沒有任何修改

## 手機錄製試辦版：事先登記（2026-12-17，使用者要求；登記時間以本節的 commit 時間為準，在收任何真實資料之前）

目的：試做「手機錄 → 審核 → 加入訓練」的資料擴充流程，先確認流程走得通、資料品質能不能用。**這是報告之外的試辦**，不影響任何已報告的結果。

### 範圍與資料角色
- 對象：**只限專題成員與受邀同學**（帶通行碼的連結），不公開
- 詞表：先只收 DEMO30 的 30 個詞（新詞要等確認流程可行、且有足夠多人錄再說）
- 收到的資料（`data/crowd/`，不進 git、不上傳外部服務）**不用於**：修改凍結的辨識系統（參考影片、部署模型、決策規則）、
  webcam session A/B、MS-ASL、G1/G2、X7 的任何評估或決定
- 用它訓練的模型一律存到 `models/crowd/<tag>/`，是「候選模型」，**不取代** `models/final/`

### 隱私
- 影片**只在手機瀏覽器裡處理，不上傳**；只上傳雙手與身體的關鍵點座標（`hands`、`hand_score`、`pose`、`fps`、`size`）、代號、詞
- 代號自取（不可用真名），網頁上要勾選同意；本人告知代號即可要求刪除其全部資料
- 審核看的是骨架動畫（`scripts/crowd_review.py render`），沒有人臉

### 審核標準（核准才會進訓練）
- 核准：比的是選定的詞、與參考影片同一種比法、手勢完整（起訖都在片段內）
- 退回（要寫原因）：比成別的詞或明顯不同比法、只比一半、手大多出框或被擋、同一段比了多個詞
- 限制：組員都不是手語使用者，審核只能判斷「和參考影片像不像」，不能判斷是否為正確 ASL

### 評估方式（看到任何結果之前定下）
- `scripts/crowd_train.py --holdout <代號>`：該代號的片段不訓練，訓練完在這些片段上比較凍結模型與候選模型（top-1、top-3）
- 只做描述性比較；每次只有 1 位保留者、段數少，**不據此宣稱候選模型較好**；不據此調整任何超參數
- 訓練設定與 `train_final.py` 完全相同（a2d、一般版預訓練、排除參考影片、10 個增強版本、seed 0），只多加核准的手機片段

### 已知限制與尚未決定的事
- 手機端用 MediaPipe JS（`tasks-vision@0.10.14`），伺服器用 Python mediapipe 1.0.1，兩者都載入 `models/mediapipe/` 的同一份 `.task` 模型檔。
  2026-12-17 在伺服器用無頭 Chrome 跑完整網頁流程，對 2 支參考影片（want、school）比對：幀數相同、每隻手偵測一致率 93～100%、
  兩邊都偵測到的點平均座標差 0.001～0.005（畫面比例）、凍結模型的前三名與機率幾乎相同（只有 2 支，樣本很小）
- 手機前鏡頭錄的影片是否鏡像依機型與設定而異，左右手可能對調；訓練本來就有 50% 鏡像增強，影響應較小，但未驗證
- 網頁在無頭 Chrome（軟體繪圖）處理 2 秒的影片約 45～60 秒；手機上的速度未實測
- **伺服器對外開放（`--host 0.0.0.0`）尚未決定**：cguhpc2 有公開 IP，開放等於網路上都連得到（有通行碼、但 HTTP 不加密）；
  要先經組員（chuYi）同意，或改在筆電上跑 `crowd_server.py`、同一個 Wi-Fi 的手機連筆電，收完再 rsync 到伺服器

### 程式（2026-12-17）
- `src/aslcv/crowd.py`：上傳檢查（形狀、幀數 10～600、偵測到手 ≥ 20%、詞表、代號、同意）、存檔、審核紀錄（`data/crowd/review_log.csv`）
- `web/crowd/`：手機錄製網頁；`scripts/crowd_server.py`：網頁與上傳（只用 Python 內建套件、預設只聽 127.0.0.1、通行碼）
- `scripts/crowd_review.py`：list／render／approve／reject；`scripts/crowd_train.py`：候選模型與保留者比較
- 測試：`python tests/test_crowd.py`（上傳檢查、存檔審核流程、本機伺服器端到端）

## MS-ASL 資料擴充（30 詞）：事先登記（= v2-MSASL）（2026-12-17 撰寫，使用者確認；登記時間以「正式登記」這次 commit 的時間為準，在下載 train／val 影片與任何訓練之前）

（草稿已於 PR #14 合併；以下「訓練與選模型」「結果的解讀」兩段為使用者確認後的正式版，取代草稿的候選設定。chuYi 有意見可在第一次訓練前修改，修改要補記時間與原因）

性質：**v2 候選模型**。凍結的 v1（部署模型、參考影片、決策規則、session B）完全不動；demo 繼續用 v1，是否改用 v2 報告後另外決定。
模型存 `models/v2/msasl/`、輸出 `outputs/v2_msasl/`（都不進 git）。
（`.gitignore` 已改成 `models/` 底下除 `mediapipe/` 外全部忽略；2026-12-17 檢查 git 歷史，沒有任何模型檔被 commit 過。）

### 連結檢查結果（2026-12-17 10:05～10:13，`msasl_pilot.py --split train|val --n 100000`，只檢查連結、沒下載；紀錄 `data/msasl/pilot_trainval/{train,val}/pilot_log.csv`）
- 範圍：DEMO30 的 30 個詞；已排除與 WLASL 同一支 YouTube 影片且同一個詞的片段（train 1,045 → 989、val 318 → 297）
- train：片段 **745 / 989 可用（75%）**、比劃者 61 / 87；失敗原因（來源影片）已下架 65、私人影片 33、其他 3
- val：片段 **182 / 297 可用（61%）**、比劃者 17 / 30；私人影片 26、已下架 26、其他 2
- 可用與否大多以比劃者為單位（train 57 人全可用、26 人全失敗、4 人部分；val 15、13、2）；最大比劃者占比 train 9%、val 19%
- 每詞可用段數（train＋val）：最少 TELL 13、中位數 32.5；DRINK、TELL 在 test 沒有可用片段，這裡各有 32、13 段
- train、val 的可用片段與 MS-ASL test（112 段）**沒有共用任何 YouTube 影片**；train 與 val 之間也沒有
- 沒有出現 YouTube 阻擋訊息

### 資料分工
| 用途 | 資料 |
|---|---|
| 訓練 | WLASL 30 詞（與 v1 相同：排除 30 支參考影片，310 支）＋ MS-ASL train 下載成功的片段 |
| 選模型 | MS-ASL val 下載成功的片段（只用來選，**選完不併入訓練**） |
| 最後評估（只跑一次） | MS-ASL test 的 112 段（與 v1 外部測試同一份） |

- 不沿用 signer 5 折：WLASL 與 MS-ASL 的比劃者編號互不相通，混合分組無法保證同一人不同時出現在訓練與測試；改用 MS-ASL 官方依比劃者切好的 val／test
- 限制（報告要寫）：WLASL 的比劃者可能出現在 MS-ASL val／test，無法檢查；v1 的外部測試有同樣限制
- session B 不用來評估 v2（仍是 v1 的最終測試）；v2 在 webcam 上的表現交給 v2 webcam 驗證另外處理

### 下載與前處理（全部沿用 v1 外部測試的程式與設定）
- 在**伺服器**下載（不經桌機、不經任何雲端或外部服務）：`msasl_download.py --split train|val`，裁切邊界與 test 相同（`--pad 0.10 --pad-bottom 0.20`），
  輸出 `data/msasl/trainval/{train,val}/clips_pad10_20/`；下載或裁切失敗的排除並列出數量與原因
- 若出現 YouTube 阻擋：停止並回報，不改用其他方法繞過
- 關鍵點：伺服器 mediapipe 1.0.1（`keypoints.Extractor`），特徵 a2d、前處理不改；全部幀偵測不到手的片段照常保留
- 允許的檢查：人工看裁切縮圖（不看任何預測）；只能整體加大裁切邊界並全部重做，並補記

### 訓練與選模型
- 起點與 v1 相同：一般版預訓練（`models/pretrain/rest_a2d_*`）、encoder 學習率 0.3 倍、每支 10 個增強版本、label smoothing 等沿用 `train_final.py`
- **預設沿用 v1 設定**：GRU 大小 256、Transformer 大小 128、微調 100 epoch；GRU 學習率 1e-3、Transformer 5e-4（同 `train_final.py`）
- 唯一的候選變動是**大小**（GRU 改 128、Transformer 改 256）。每個網路的兩種大小各跑 seed 0、1、2，在 MS-ASL val 上比 top-1：
  **只有「3 seed 平均高 1 個百分點以上，且 3 個 seed 中至少 2 個贏」才換**，否則維持 v1 的大小（判斷規則在看任何結果前定下，參考使用者另一門課的做法：小差距常是雜訊）
- 組合：沿用 v1 的 webcam 決策規則 1，在 MS-ASL val 上判斷——預設 GRU＋Transformer softmax 平均；
  只有單一模型的 val top-1（3 seed 平均）比機率平均**高 5 個百分點以上**才改用單一模型（「各自最好」合起來不一定更好，所以組合也要在 val 上確認）
- 最終 v2 = 依上述選定的模型（seed 0）；val 上報告 GRU、Transformer、機率平均三者（3 seed 平均與範圍）

### 最後評估（MS-ASL test，只跑一次）
- 主要：v2 機率平均的 top-1、top-3；彙總方式與 v1 外部測試相同（全部片段、各比劃者、各比劃者平均；以比劃者為單位的 bootstrap 95% 區間，10,000 次）
- v2 − v1（同 112 段配對）：報差值與以比劃者為單位的 bootstrap 95% 區間；只有 9 人，**區間包含 0 時寫「這個樣本量無法判斷」**
- 參考（次要）：同一組設定只用 WLASL 訓練的模型，在 test 上的表現（區分「加了 MS-ASL 資料」與「重新選設定」的效果）；三個 seed 的機率平均範圍
- 不依 test 結果調任何設定；結果只報告

### 結果的解讀（報告與簡報要寫）
- v2 訓練用了 MS-ASL train，所以 **MS-ASL test 對 v2 不是「外部資料集」**，只是「同一資料集裡沒看過的比劃者」；對 v1 則仍是外部測試
- v2 在 test 上比 v1 高，可能只是習慣了 MS-ASL 的影片風格（畫質、角度、取景），**不能據此說 v2 換環境也比較好**
- v2 在其他環境的表現交給「v2 webcam 驗證」（新錄影，不用 session B）；在那之前 v2 的結果都要註明這個限制
- 報告與簡報：v1 的結果（含「三種評估的比較」）不改；v2 另立一頁，不放進 v1 的比較圖

### 時程
- 報告（12/24）優先；登記確認後才下載。報告前若做不完，報告「未來工作」寫 pilot 數字與本登記

### 進度紀錄（checkpoint，2026-12-17 10:55；使用者約 12:00 關閉 Claude，下一個對話從這裡接手）

**已完成**
- 正式登記 `17dba3f`（10:42:19）；連結檢查結果見上
- 10:43 開始在伺服器下載 train。前 11 段中 3 段失敗：詳細模式顯示 YouTube 影片伺服器回傳 **403 Forbidden**，且 yt-dlp 警告找不到 JavaScript 執行環境
  → 依登記**停止並回報**（不是「確認你不是機器人」訊息；11/29 下載 test 時沒有這個問題，推測 YouTube 之後改了驗證）
- 使用者同意後：在 `~/local/bin` 安裝 deno 2.9.9（官方 release、sha256 核對通過，不需 sudo），aslcv 環境安裝 `yt-dlp-ejs==0.8.0`
  （0.9.0 與 yt-dlp 2026.11.23 不相容）。原本失敗的 3 段重試全部成功、沒有 403 → 用**原指令**繼續（已成功的跳過）
- 10:51 改成與 Claude 對話無關的背景程序（`setsid nohup bash scripts/msasl_trainval_prep.sh`，在 `/home/chuyi/cv_project` 執行）：
  下載 train → val → 抽關鍵點 train → val；記錄在 `outputs/v2_msasl/logs/`（`prep.log` 是總進度）。只用 CPU，不訓練、不預測
- 切換時有 1 段（`OSpNDIzYRTw_187.400_tell`）因前後兩個程序同時處理而失敗（暫存檔被刪），不是 YouTube 的問題

**下一個對話要做的事（依序）**
1. 看進度：`cat outputs/v2_msasl/logs/prep.log`；還在跑就等（`ps -ef | grep msasl_`），不要重複啟動
2. 跑完後，用**同一支腳本再跑一次**補抓偶發失敗的片段（已完成的會跳過；與 11/29 的處理方式相同），並在本節補記兩次的成功數與失敗原因
3. 記錄實際可用的段數、比劃者數、每詞段數；全部幀偵測不到手的段數
4. 寫訓練程式（依登記「訓練與選模型」：預設 v1 設定；大小的換與不換、組合規則都照登記），先用 `--dry-run` 試跑
5. 確認 GPU 0 空閒（`nvidia-smi`）再訓練；val 選完後 **test 只跑一次**，結果記到本節
- 12:01 補記：train 下載完成（11:57）**735 / 745 段、比劃者 61 人**；失敗 10 段＝裁切失敗 6（ffmpeg「Error opening output files: Invalid argument」，
  hMddKWsopRc 2 段、jD_YbAqxNe4 1、qk58RD7dz_k 2、498gWK7nFCI 1，可能與方框或檔名有關，**未查**）、ffmpeg code 8 共 3（原因未查）、切換時的衝突 1；
  val 正在下載（12:01 時 46 段全部成功）。下一個對話先查裁切失敗的原因，再依步驟 2 重跑補抓
- 13:20 補記：val 下載 **181 / 182**（17 人；失敗 1 段 ffmpeg code 8）。
  - **裁切失敗 6 段的原因**：這 4 支 YouTube 影片本身只有 5～8 秒，yt-dlp 剪這麼短的影片時產生空檔案（262 bytes、沒有畫面），裁切才報錯；
    重跑不會好，要改下載方式才救得回。只占 0.8%，**依登記排除**、不改下載方式
  - 訓練與評估程式 `scripts/v2_msasl.py`（PR #19）：依登記實作，`--dry-run` 試跑通過（試跑時發現並修正「test 鎖在報表前就寫入」的問題，改成全部寫完才上鎖）
  - 已排定獨立背景程序 `outputs/v2_msasl/logs/chain.sh`：等第一輪準備結束 → 原指令重跑補抓（`pass2_prep.log`）→ 等 GPU 0 空閒（< 1 GB）→
    `v2_msasl.py --phase select`（只用 val；`select.log`、`outputs/v2_msasl/val_summary.txt`）。**test 尚未跑，要在對話中執行並當場核對**

### 結果（2026-12-17；`outputs/v2_msasl/val_summary.txt`、`selection.json`、`test_summary.txt`、`eval_test.csv`；模型 `models/v2/msasl/`）

**資料（第二輪補抓後）**：train **740 / 745**（61 人）、val **182 / 182**（17 人）；剩下 5 段都是短影片裁切失敗（見上），依登記排除。
第二輪（14:08～14:11，原指令重跑）補回 train 5 段、val 1 段。全部幀偵測不到手的片段：0 段。
訓練資料 = WLASL 310 ＋ MS-ASL train 740 = 1,050 段（v1 是 310）。

**選模型（MS-ASL val，182 段、17 人；14:11～14:18）**——依登記規則：
- GRU：v1 大小 256 平均 82.60%，128 為 78.57%（差 −4.03、0/3 seed 贏）→ **維持 256**
- Transformer：v1 大小 128 平均 80.22%，256 為 81.69%（差 +1.47 點但只 1/3 seed 贏，未達「≥2/3」）→ **維持 128**
- 組合：機率平均 84.25%、GRU 82.60%、Transformer 80.22% → **用機率平均**；各 seed 84.07、84.62、84.07
- 結論：v2 與 v1 **設定完全相同**，差別只在多了 MS-ASL train 的資料

**MS-ASL test（只跑一次，14:20:46 上鎖；112 段、9 人）**——**對 v2 不是外部資料集**（見「結果的解讀」）

| | top-1（全部片段） | top-3（全部片段） | 各比劃者平均 top-1 | 各比劃者平均 top-3 |
|---|---|---|---|---|
| v1（凍結，外部測試） | 78.6 [75.0, 89.1] | 89.3 [85.1, 98.7] | 83.6 [72.3, 93.9] | 94.0 [86.0, 99.4] |
| **v2（機率平均，seed 0）** | **89.3** [82.4, 93.2] | **97.3** [91.8, 100.0] | 80.7 [58.7, 95.6] | 95.5 [88.0, 100.0] |

- **v2 − v1（同 112 段配對，比劃者 bootstrap）**：top-1 +10.7 點 [−4.0, +14.2]、top-3 +8.0 點 [+0.0, +12.6]；兩者區間都含 0 → **這個樣本量無法判斷**
  （配對：top-1 v2 對 v1 錯 14 段、v1 對 v2 錯 2 段；top-3 為 9 段、0 段）
- **各比劃者平均的 top-1 反而略低**（80.7 vs 83.6）：段數極少的比劃者拉低（比劃者 9 只有 1 段且答錯、245 為 3 段中 2 段對）；只有 9 人，這個樣本量無法判斷
- 各比劃者 top-1（v1 → v2）：26 為 75.0 → 89.1（64 段）、34 為 84.2 → 94.7（19 段）、101 為 76.9 → 92.3（13 段）
- 較差的詞仍是 NEED：12% → 38%（8 段；常被認成 DEAF、NO）
- **參考（同設定、只用 WLASL 重訓）**：test top-1 78.6／80.4／79.5（seed 0／1／2），與 v1 的 78.6 相同水準；
  v2 各 seed 為 89.3／87.5／87.5 → 進步來自**加入 MS-ASL 資料**，不是重新訓練或選設定
- 解讀（照登記）：v2 在 MS-ASL test 上較高，**可能只是熟悉了 MS-ASL 的影片風格**；換到 webcam 等其他環境是否也較好，要等 v2 webcam 驗證。
  報告與簡報中 v1 的結果不改，v2 另立一頁並註明以上限制；demo 繼續用 v1

## LLM 從前三名造句：事先登記（2026-12-17；登記時間以本節的 commit 時間為準，在建任何 lattice、跑任何模型之前）

README §7.2 原本的 top-3 模式（LLM 從每個位置的前三名挑詞）一直沒做（見「LLM：凍結後的變更計畫」）。這條線把它做出來：
比劃者連續比完一句（`--auto-segment`），每個位置有前三名與機率；LLM 挑出合理的詞組合，給最多 3 個候選句子；
比劃者用 1/2/3 根手指選句子，交叉 = 都不對 → 退回逐詞確認。**demo 不加 `--lattice` 時行為完全不變**。

### 不動的東西
- 辨識系統（凍結）、`src/aslcv/sentence.py` 與 `docs/llm_eval_set.csv`（sha256 `ca7ce059…`，2026-12-17 核對仍相同；`sentence.py` 自 `82ec50d` 起沒改）
- 新功能寫在 `src/aslcv/lattice.py`（只 import `sentence.check`、`is_copy`）；後端抽象 `src/aslcv/llm_backend.py`
- 評估集不跑、不用來調任何東西（E5 是另一件事）；session B 不用

### 輸入、輸出、檢查
- 輸入：每個位置 `[{gloss, p}] × 3`，依比的順序；給模型的文字是 `1: WANT 0.62 | WHAT 0.20 | PINK 0.04`，一行一個位置
- 輸出（structured output）：`{"candidates": [{"glosses": [...], "en": "...", "zh_tw": "..."}]}`，最多 3 個，最可能的放第一個
- prompt `lattice-v1`（`lattice.SYSTEM_LATTICE`，跟程式一起 commit，在任何執行之前）：通用規則沿用改良 prompt（保留詞、可補功能詞、
  沒疑問詞不可問句、沒主詞用 I／you、不可照抄、繁中用台灣繁體），加上「每個位置各挑一個」「優先高機率，只有明顯更合理才挑低的」。
  兩個例句的詞（READ、BOOK、SISTER、COOK、WHERE…）**全部不在 30 詞詞表裡**，所以不可能和 dev 集、評估集、測試集重疊（單元測試檢查）
- 每個候選各自檢查，不合就丟掉：
  1. glosses 從每個位置各挑一個前三名、每個位置剛好用一次（二分圖匹配；順序可以依英文語序調整）
  2. 英文通過 `sentence.check()`（§7.1 原規則，含 NO = no／not）
  3. 句子完整：不是照抄詞序列（`is_copy`）、結尾是 . ? !；繁中不是空的
  4. 同一組詞（不管順序）只留第一個
- 一個都不合 → 把問題回給模型重試一次（同改良 prompt 的做法）；還是沒有 → demo 退回逐詞確認。候選的順序用模型給的，不另外依機率重排

### 評估資料（不用新錄影）
- **dev**：`docs/llm_dev_set.csv` 20 個序列。每個詞從 WLASL 交叉驗證的 out-of-fold 預測（`outputs/final/probs/demo30_gru_h256.npz`、
  `demo30_transformer_h128.npz`，部署的大小；seed 0 的 5 折，GRU 與 Transformer 機率平均）**隨機抽一支同詞影片**，取它的前三名與機率；
  每序列抽 5 次（seed 0）→ 100 個 lattice（`scripts/lattice_build.py --set dev`）。只在伺服器或本機跑，不送外部 API。prompt 只能依 dev 調
- **測試**：新寫的 `docs/llm_lattice_test_set.csv` 20 個序列（2026-12-17 寫，在任何執行之前；題型：無主詞陳述 3、疑問詞問句 4、ASL 語序 3、
  第三人稱 5、時間詞 2、一詞多義 1、否定／肯定 2）。程式檢查過：每個序列跟評估集、dev 集、改良 prompt 例句都沒有「相同或子序列」的關係；
  所有期望英文都通過 `sentence.check()`。lattice 來源：**webcam session A** 的預測（`outputs/webcam/eval_chuyi_A.csv`，`model = 機率平均`、
  `source = laptop`，與 demo 相同的筆電關鍵點）；每序列抽 5 次（seed 1）→ 100 個（`lattice_build.py --set test`）
  - 為什麼用 session A：跟 demo 同一個場景（webcam、筆電 MediaPipe），30 個詞每個都有 5 段。session A 的辨識結果以前看過、用來做過手勢的決定，
    但 LLM 從來沒有依它調過；辨識系統凍結，所以不影響這個測試。不用 MS-ASL：不是 webcam 場景、主要來自 1 人
  - 測試集只跑一次：用選定的模型（與對照組）各跑一次，`lattice_eval.py --final`（輸出已存在就拒絕）；跑完照實記錄，不再改任何東西
- **延遲**：`docs/lattice_latency_set.json`，dev 集 20 個序列配上**人工合成**的干擾詞與機率（`scripts/lattice_latency_set.py`，seed 0，
  正確詞放第 1／2／3 名的機率 0.6／0.25／0.15）。完全不讀 data/、models/、outputs/，**是唯一可以送外部 API 的 lattice**；只量延遲，不算準確率

### 指標（`scripts/lattice_eval.py`、`lattice_score.py`）
- **詞@3（主要指標）**：前 3 個候選裡有「詞全對」的比例（同一組詞，不管順序）。比劃者看得到 3 句，這代表「不用退回逐詞確認」的機會
- 詞@1：第 1 個候選詞全對；**意思@1／意思@3**：詞全對而且英文意思對（跟期望答案之一相同自動算對，其餘人工判，原則沿用 9/28；
  dev 可由 Claude 判，**測試集由組員判**）
- 覆蓋率：正確詞序列在 lattice 裡（每個位置的正確詞都在前三名）＝ LLM 能做到的上限；退回率：沒有合格候選
- **對照組**：每個位置直接取第一名，送 `make_sentence_v2`（demo 現在的設定）→ 詞@1、意思@1
- 延遲：暖機後（第一個 lattice 先跑一次不算）每個 lattice 的時間，含重試；中位數、p90、最大
- 不確定性：比例附 Wilson 95% 區間。同一序列的 5 次抽樣共用詞序列，session A 每個詞只有 5 段，所以區間偏窄；另外列「20 個序列各自的結果」

### 模型與設定
- 在伺服器 RTX 4000 Ada（20 GB；GPU 0）比：**qwen3.5:4b、qwen3.5:9b、gpt-oss:20b**；qwen3.8:27b 也跑（Mac mini 32GB 的部署候選，9/28 在這張卡上跑過）
- 設定：temperature 0、seed 0、thinking 關（gpt-oss 關不掉，用 reasoning low）、num_ctx 4096；Ollama 用完卸載（keep_alive 0）
- 跑之前看 `nvidia-smi`，GPU 0 有人用就等

### 決策規則（看任何結果之前定下）
1. **prompt 定版**：只用 qwen3.5:4b 在 dev 調；`lattice-v1` 之後最多再改 3 版，每一版在跑之前 commit；
   定版 = dev 詞@3 最高的那一版（同分比意思@3，再同分取較早的版本）。然後所有模型用定版 prompt 跑 dev
2. **要不要推薦 lattice 模式**：選定的模型在 dev 上 **詞@3 ≥ 對照組詞@1 + 10 個百分點，且意思@3 ≥ 對照組意思@1 + 10 個百分點** → 推薦；
   否則 `--lattice` 只保留為選項，報告照實寫。不論結果，demo 預設都不變（不加 `--lattice` = 逐詞確認）；上台用不用由組內決定並記在本節
3. **選模型**（每個部署選項各選一次）：在那個選項跑得動、而且通過延遲上限的模型中，選 dev 詞@3 最高的；
   跟最高的差距 ≤ 3 個百分點（100 個 lattice 中 3 個）時選比較快的
4. **測試集**：選定的模型與對照組各跑一次，結果照實記錄，不再改 prompt、模型或規則

### 部署選項與延遲上限
- 上限：延遲集暖機後 **p90 ≤ 3.0 秒、最大 ≤ 5.0 秒**（沿用 566c21e「筆電每句 ≤ 3 秒」的標準；比劃者要等完才能選）
- 各量一次（`lattice_eval.py --lattices docs/lattice_latency_set.json`），記錄網路狀況與時間：
  - MacBook Air 16GB 本機：qwen3.5:4b、qwen3.5:9b（量之前關掉其他程式、清空記憶體）
  - Mac mini 32GB：qwen3.8:27b（約 19 GB）
  - 實驗室 RTX 4000 Ada（cguhpc2）：從筆電經 `ssh -L 11434:localhost:11434 at`（Ollama 仍只聽 127.0.0.1）；量的是筆電端看到的時間
  - Groq（外部 API）：qwen/qwen3.8-27b（preview，可能下架）、openai/gpt-oss-20b、openai/gpt-oss-120b（production）。
    **只送延遲集**；API key 只放環境變數（`GROQ_API_KEY`），不進 git。展示時要不要用外部 API（會送出現場比的詞序列）**要先由組內決定並記在本節**
- 主方案的優先順序：筆電本機（不靠網路）通過準確率與延遲 → 用本機；否則實驗室經 ssh 通道；Groq 只在組內同意後才列入
- 備案（程式已做）：主方案連不到或逾時 → `--lattice-fallback` 的筆電本機模型 → 還不行或沒有合格候選 → 逐詞確認

#### 組內決定：展示時使用 Groq（2026-12-20，使用者回報組內決定；在 lattice 測試集與任何 demo 彩排之前記錄）
- **決定**：demo 的 `--lattice` 主後端用 Groq。依規則 3，Groq 選項只有 `qwen/qwen3.8-27b` 通過延遲上限（0.95 / 2.14 / 2.48 秒）→ 用它；
  規則 2 依本機 qwen3.8:27b 的 dev（詞@3 70、意思@3 70，門檻 63 / 63）成立 → **推薦 lattice 模式**
- **送出去的東西**：只有現場比出的前三名詞與機率（例如 `1: WANT 0.62 | WHAT 0.20 | PINK 0.04`），沒有影像、關鍵點或任何 `data/`、`models/`、`outputs/` 的資料；
  逐詞確認後的造句（`make_sentence_v2`）不經過 Groq，固定用筆電本機 Ollama
- **資料規則不變**：`outputs/` 產生的 lattice（dev、測試集）**仍不可送 Groq**；測試集若要跑，用伺服器本機 qwen3.8:27b，並照實寫「與 Groq 上的模型不一定一樣」
- **啟動**（MacBook Air，`GROQ_API_KEY` 只放環境變數）：
  `python scripts/demo.py --gestures --auto-segment --cross --lattice --llm-backend openai --llm-url https://api.groq.com/openai/v1 --llm-model qwen/qwen3.8-27b --llm-extra '{"reasoning_effort": "none"}' --lattice-fallback qwen3.5:4b`
- **備案**：Groq 連不到或逾時 → 筆電本機 qwen3.5:4b（依規則 2 不推薦 lattice，但可用）→ 沒有合格候選 → 逐詞確認
- **已知風險（照實寫）**：
  - 需要網路；現場網路不穩時會走備案
  - Groq 免費額度每個模型每天 100 次請求、每分鐘 8000 tokens；彩排與提早送出（每排進一個詞就先送一次）都會用掉額度，**demo 當天少彩排**
  - `qwen/qwen3.8-27b` 在 Groq 是 preview，可能下架；Groq 上沒有被強制照 schema 輸出（12/17 看過欄位寫錯，程式當成不合格、會重試或退回）
  - Groq 的模型與本機 Ollama 的 qwen3.8:27b（Q4 量化）輸出不一定一樣：**dev 的 70 / 70 是本機的數字，不是 Groq 的**
  - Groq 的延遲是 Windows 筆電 12/17 量的（台灣的網路）；demo 場地的網路沒量過

### demo 接口（與 UI 線約定；PR #12）
- `--lattice` 開啟（建議配 `--auto-segment`）；不加時 demo 的畫面、按鍵、手勢、`--log` 事件完全不變
- 流程：每比完一個詞，前三名直接排進 lattice（不等確認）→ 合掌或 s 送出 → `st.candidates`（最多 3 個 `dict(en, zh, words, ranks)`）、
  `st.sel` → 「選句子」狀態（`candidates` 不是空的、沒有等待確認的詞）→ 1/2/3 根手指（或 1/2/3 鍵、Enter = 第 1 句）選句；
  交叉 ✖、搖手、r = 都不對 → 剩下的位置一個一個逐詞確認
- 手勢判斷不改（`gesture.py` 不動）：選句子時讓 ControlState 進「等待確認」模式，1/2/3／讚／交叉的判斷與門檻都跟確認詞相同
- `--log` 只在 `--lattice` 時多記 `lattice_add`、`lattice_send`、`choose`、`lattice_reject`

### 已知限制
- dev 同時用來調 prompt 和選模型，dev 的數字偏樂觀；測試集只跑一次就是為了這點
- dev 的錯誤來自 WLASL（不同比劃者、不同場景），測試來自 session A（1 人、每詞 5 段），兩邊的錯誤型態不同
- 只有正確詞序列在 lattice 裡時 LLM 才可能答對；正確詞掉出前三名的情況只能靠退回逐詞確認（再比一次）
- 候選順序用模型給的；§7.1 檢查程式原本的限制（例如 not 可以在沒有 NO 時加否定）照舊

### 程式（2026-12-17，登記 `80aa5b1` 之後；**還沒建任何 lattice、還沒跑任何模型**）
- `src/aslcv/lattice.py`：prompt `lattice-v1`、檢查（二分圖匹配 + `sentence.check` + 完整句）、重試一次、評分函式、demo 狀態轉換（offer／choose／reject／next_pending）
- `src/aslcv/llm_backend.py`：Ollama 與 OpenAI 相容 API（json_schema 不支援時退回 json_object）；API key 只讀環境變數；`is_external()`；Ollama 用完卸載
- `scripts/lattice_build.py`（dev／test lattice）、`lattice_eval.py`（跑模型 + 指標 + Wilson 區間 + 各序列）、`lattice_score.py`（意思對判分表）、
  `lattice_latency_set.py`（延遲集）
  - `lattice_eval.py` 擋兩件事：外部網址只收 docs/ 裡的 lattice；測試集沒加 `--final` 或輸出已存在就拒絕
- `scripts/demo.py`：`--lattice`、`--lattice-fallback`、`--llm-backend`／`--llm-url`／`--llm-extra`／`--llm-timeout`；選句子的畫面暫用 `draw_lattice()`
  （PR #12 合併後改用它的句子卡片）。`send()` 多一個 `host` 參數，預設值與原本相同
- 檢查（Windows 筆電，沒有真資料、模型與攝影機）：
  - `tests/test_lattice.py` 12 組通過（不需要模型）；`test_sentence`、`test_gesture`、`test_cross`、`test_segment`、`test_speech` 通過；
    `test_x7_run` 在 Windows 失敗，master 也一樣（Windows 路徑用 `\`，測試預期 `/`），與這條線無關
  - 用**假資料**（隨機產生的機率檔與 session A 格式的 csv）與**假的 Ollama 伺服器**把 build → eval → score 跑通；兩道拒絕都會觸發
  - demo 主迴圈：重播模式、假辨識、假 LLM，照劇本按鍵：選句、都不對 → 逐詞確認 → 造句、LLM 連不到 → 逐詞確認，三種的 `--log` 事件都對；
    **不加 `--lattice`**：同一套按鍵在 master 與這個分支的 `--log` 事件（去掉時間）**逐列相同**
  - 沒驗證：真的攝影機與手勢（選句子時的 1/2/3、交叉）、真的模型輸出
- `sentence.py` 與評估集 sha256 未變；評估集沒有被任何模型跑過

### 下一步（伺服器，依登記順序）
1. `python scripts/lattice_build.py --set dev`（需要 `outputs/final/probs/demo30_transformer_h128.npz`；沒有的話先 `save_probs.py --vocab demo30 --net transformer --hidden 128`）
2. 看 `nvidia-smi`；`CUDA_VISIBLE_DEVICES=0 nohup ~/local/bin/ollama serve`
3. `python scripts/lattice_eval.py --lattices outputs/lattice/dev_lattices.jsonl --llm-model qwen3.5:4b --baseline` → `lattice_score.py` 判分
4. prompt 依登記最多再改 3 版（每版先 commit）→ 定版後 qwen3.5:9b、gpt-oss:20b、qwen3.8:27b 跑 dev
5. 各部署選項跑延遲集（筆電、Mac mini、ssh 通道；Groq 只送 `docs/lattice_latency_set.json`）
6. 依規則選模型 → `lattice_build.py --set test` → `lattice_eval.py … --final`（只跑一次）→ 組員判意思 → 結果寫進本節

## 補登記：Windows 筆電（RTX 5060 8GB）與 Groq 的延遲試跑（2026-12-17，使用者要求；登記時間以本節的 commit 時間為準，在跑任何模型之前）

- 背景：使用者要求用同樣的模型、在自己的 Windows 筆電上測試，並試用 Groq 免費 API。這台筆電**沒有 data/、outputs/、模型**，
  也連不到伺服器，所以登記的 dev（WLASL out-of-fold）與測試（session A）lattice 都建不出來；**登記的準確率指標與決策規則不能在這台跑**
- 這台筆電：Intel i7-14700HX、16 GB 記憶體、RTX 5060 Laptop 8 GB；Ollama v0.40.23（GitHub 官方 zip，sha256 與 release 標示一致才用；
  免安裝、不開機自動啟動，要用時才 `ollama serve`、只聽 127.0.0.1，用完關掉）。這不是登記的部署選項（demo 在 Mac 上），只當參考
- 跑什麼（全部只用 `docs/lattice_latency_set.json`：dev 序列配上人工合成的干擾詞與機率，不來自 outputs/）：
  1. **延遲**（登記的定義：暖機後含重試，中位數／p90／最大；上限 p90 ≤ 3 秒、最大 ≤ 5 秒）
     - 筆電 Ollama：qwen3.5:4b、qwen3.5:9b、gpt-oss:20b（約 13 GB，大於 8 GB 顯存，會有一部分在 CPU；記錄 GPU 比例）。
       qwen3.8:27b 不跑：約 19 GB，大於顯存 8 GB + 可用記憶體約 8 GB
     - Groq（使用者自己註冊、自己建 API key，放在使用者環境變數 `GROQ_API_KEY`，不進 git、不貼進對話）：qwen/qwen3.8-27b、openai/gpt-oss-20b、
       openai/gpt-oss-120b。免費方案有每分鐘請求數上限，每個 lattice 之間停 3 秒（不算進延遲）；遇到 429 照實記錄
     - 設定同登記：temperature 0、seed 0、thinking 關（gpt-oss 用 low）、num_ctx 4096
  2. **非登記的試跑**：同一份合成 lattice 上的詞@1／詞@3／退回率。**只描述，不套任何決策規則、不依它改 prompt**：
     合成的干擾詞是隨機抽的，跟真的辨識錯誤（例如 WANT↔WHAT）不同，數字不代表 demo 的情況
- 照實註明：延遲集的序列就是 dev 集的序列，所以這次看到的輸出都屬於 dev，不碰測試集與評估集

### Groq 延遲試跑結果（2026-12-17 14:33～14:49，依補登記 `5ee75d8`；`outputs/lattice/runs_lattice_latency_set_groq_*.jsonl`、`logs/`）

- 使用者自己註冊 Groq 免費方案、建 API key；key 存在使用者環境變數 `GROQ_API_KEY`，不在 repo 裡。
  照實註明：使用者把 key 貼進了對話（由 Claude 存進環境變數），已建議測完後在 Groq 撤銷、換新的 key
- 只送 `docs/lattice_latency_set.json`（人工合成，20 個）。免費方案限制（回應標頭）：每個模型每分鐘 8000 token、每天 100 次請求；
  每個 lattice 約 1700 token，所以每個 lattice 之間停 18 秒（不算進延遲）
- 中途發現並修正的問題（都在算任何結果之前修正，第一次的結果保留為 `*_run1_invalid`，不採用）：
  1. Groq 前面的 Cloudflare 擋 Python 預設 User-Agent（403, error 1010）→ 改送通用 User-Agent（`fcf21fb`）
  2. Groq 在「模型的 JSON 不合 schema」時回 400（json_validate_failed），程式誤以為不支援 json_schema，之後都改用 json_object
     → gpt-oss-20b 第一次從第 5 個 lattice 起設定不同；qwen3.8-27b 第一次有 2 個 lattice 撞到 429（每分鐘額度）。
     修正（`bb69deb`）：json_validate_failed 當成一次不合格的回答；429 等 20 秒重送；延遲不算連線錯誤。兩個模型重跑；gpt-oss-120b 第一次沒有錯誤、格式沒變，採用
- 網路：這台筆電當天網路不穩（下載 Ollama 中斷一次、一次 SSL 交握失敗），延遲包含這個網路

| Groq 模型（設定） | 延遲中位數 / p90 / 最大（秒） | 通過上限？（p90 ≤ 3、最大 ≤ 5） | 重試 | 退回 | 平均候選數 |
|---|---|---|---|---|---|
| qwen/qwen3.8-27b（reasoning none） | 0.95 / 2.14 / 2.48 | **是** | 8 / 20 | 4 / 20 | 1.45 |
| openai/gpt-oss-20b（reasoning low） | 1.37 / 3.57 / 4.12 | 否（p90） | 4 / 20 | 2 / 20 | 1.70 |
| openai/gpt-oss-120b（reasoning low） | 1.79 / 3.42 / 3.86 | 否（p90） | 3 / 20 | 0 / 20 | 2.00 |

- **非登記的試跑**（合成 lattice，只描述、不套規則、不依此改 prompt）：詞@3 qwen3.8-27b 6/20、gpt-oss-20b 7/20、gpt-oss-120b 13/20；
  對照組（每個位置取第一名）2/20。合成 lattice 的正確詞有 40% 不在第一名，而且干擾詞是隨機的，跟真的辨識錯誤不同
- 看到的問題（只記錄）：
  - qwen3.8-27b 在 Groq 上**沒有被強制照 schema 輸出**：欄位名稱寫錯（`zh_zh_tw`、`sz_tw`、`g fishing`）或多一個 `note`、少了 `zh_tw`，
    20 個 lattice 中這種候選出現 11 次；最常見的不合格原因是加了不允許的內容詞（33 次）。Groq 的 json_schema 有 strict 模式可以強制格式，
    這次沒開；要不要開，等伺服器那一輪之前決定並寫在這裡
  - Groq 上 temperature 0 也不保證每次一樣：同一個 lattice 的試探請求與正式跑的輸出不同
  - 免費方案每天每個模型 100 次請求：一句話 1～2 次，demo 與彩排夠用，但不夠跑大量評估

### Windows 筆電本機試跑結果（2026-12-17 15:09～15:26，依補登記 `5ee75d8`；`outputs/lattice/runs_lattice_latency_set_win5060*`、`logs/gpu_clean_4b.csv`）

- **範圍改變（使用者決定，15:17）**：本機只跑 qwen3.5:4b，其他模型用 API。qwen3.5:9b 不在 Groq 的模型清單裡，所以**這次沒測**；
  gpt-oss:20b 已在 Groq 測過，不在本機跑。已停止 9b 的下載並刪掉下載到一半的檔案（5.3 GB）；本機只留 qwen3.5:4b（3.3 GB）
- qwen3.5:4b 全部在 GPU（`/api/ps` GPU 比例 1.0；載入 33/33 層）。插電、電源計畫「平衡」；跑的時候顯卡時脈中位數 2490 MHz、功耗 79 W

| 輪次 | 網址 | 延遲中位數 / p90 / 最大（秒） | 通過上限？ | 說明 |
|---|---|---|---|---|
| 第一輪 15:09 | localhost | 10.37 / 21.43 / 35.90（暖機逾時 1 次） | — | **異常，不採用**：每次呼叫只產生約 110 token 卻要 7～9 秒（約 13 token/秒）；之後單獨測速 92 token/秒。確切原因查不出來，推測是先前被停掉的下載還在 Ollama 裡跑 |
| clean a、b 15:20 | localhost | 3.50 / 6.93 / 7.14；3.47 / 6.89 / 7.03 | 否 | Ollama 端每次只花 1.2～1.5 秒，客戶端多了約 2 秒 |
| ipv4 a、b 15:24 | 127.0.0.1 | **1.43 / 2.78 / 2.98；1.43 / 2.80 / 3.04** | **是** | 採用 |

- **找到的問題（程式已修）**：Windows 上連 `localhost` 會先試 IPv6 `::1`，Ollama 只聽 `127.0.0.1`，Windows 對被拒絕的連線會重試，每次多約 2 秒。
  `llm_backend.py` 的 Ollama 預設網址改成 `http://127.0.0.1:11434`（demo `--lattice` 的退回造句也改）。Mac 上被拒絕會立刻改走 IPv4，demo 不受影響
  （`sentence.py` 鎖定，它的預設 `localhost` 沒改）
- 重試：會讓延遲加倍（一次約 1.3 秒，重試的 lattice 約 2.8 秒），20 個中有 5～6 個重試，p90 就是重試的那些
- **非登記的試跑**（合成 lattice，只描述）：詞@3 7/20、詞@1 4/20、退回 1～2/20（四輪的候選內容相同，temperature 0 在本機可重現），對照組 2/20
- 用完：模型卸載（keep_alive 0）、`ollama serve` 關掉；Ollama 是免安裝版（`C:\Users\ting5\ollama`），沒有開機自動啟動

### 兩邊合起來（延遲集，暖機後，含重試）

| 部署 | 模型 | 中位數 / p90 / 最大（秒） | 通過延遲上限？ |
|---|---|---|---|
| Windows 筆電 RTX 5060（本機，127.0.0.1） | qwen3.5:4b | 1.43 / 2.78 / 2.98 | 是 |
| Groq | qwen/qwen3.8-27b | 0.95 / 2.14 / 2.48 | 是 |
| Groq | openai/gpt-oss-20b | 1.37 / 3.57 / 4.12 | 否（p90） |
| Groq | openai/gpt-oss-120b | 1.79 / 3.42 / 3.86 | 否（p90） |

- 這些只是延遲，**不是登記的選模型依據**：登記的 dev 準確率（WLASL out-of-fold）要在伺服器建 lattice 才能算；MacBook Air 與 Mac mini 也還沒量
- 還沒測：qwen3.5:9b（不在 Groq，本機依使用者決定不跑）

## 補登記：lattice 提早送出與等待時畫面不凍結（2026-12-18，使用者決定；在改程式、量任何新數字之前）

- 背景：現在 `--lattice` 要等合掌或 `s` 才呼叫 LLM，而且是在畫面主迴圈裡直接呼叫，等待的 1～3 秒鏡頭畫面整個停住。
  延遲試跑（上面兩節）顯示：gpt-oss-120b 一次呼叫約 1.7 秒，一次就有合格候選的 17 題全部 ≤ 2.44 秒，p90 超過 3 秒是因為 3 題要重問
- **只改 `--lattice` 模式**；不加 `--lattice` 時，畫面、按鍵、手勢、`--log` 事件都跟原本一樣（一般模式的造句仍在主迴圈呼叫，不改）
- 做法：
  1. **背景呼叫**：LLM 在背景執行緒呼叫，主迴圈照常讀鏡頭、畫畫面；等待時畫面顯示「造句中」與已等的秒數。同時最多一個請求在跑；
     結果以「送進去的 lattice 內容」為鍵，lattice 變了，舊結果就不用（請求沒辦法中途取消，只是丟掉結果）
  2. **提早送出**（預設開，`--no-prefetch` 關）：每排進一個詞（`lattice_add`），就在背景把目前的 lattice 送出。
     比劃者合掌或按 `s` 時，同一個 lattice 的結果已經回來 → 立刻顯示候選；還在算 → 等它；lattice 已經變了 → 用新的 lattice 再送
  3. 等待時又比了新的詞或刪掉一個詞 → 改等新的 lattice（不會用舊的候選）；等待時再按 `s`／合掌不重複送出；`c` 清空照常
  4. 退回逐詞確認後，最後的造句（`make_sentence_v2`）在 lattice 模式也改成背景呼叫（畫面不凍結）；等待時不開始錄新的詞
- 成本與副作用（照實寫）：提早送出時，比一句 N 個詞最多送 N 次（原本 1 次，若比劃者改詞再加）。
  本機 Ollama 只是多用 GPU；**Groq 免費方案每個模型每天 100 次請求會用得更快**；比劃時 GPU 同時跑 LLM，可能讓 MediaPipe 掉幀（只描述，筆電上看）
- 指標：**不改登記的延遲上限與選模型規則**（仍用 `lattice_eval.py` 量的每次呼叫延遲，p90 ≤ 3 秒、最大 ≤ 5 秒）。
  新增**描述用**的「使用者實際等待」：從合掌／`s` 到候選出現的秒數，記在 `--log` 的 `lattice_send`／`lattice_reject` 事件（`wait=…s`，以及結果是不是提早送出時已經算好的 `ready=1/0`）；
  不用它選模型，也不用它判斷 120b 是否通過
- 預期（看結果之前寫）：最後一個詞放下要 0.6 秒才結束（`segment.py` END_S），再舉起雙手合掌並穩定 0.5 秒（`gesture.py` HOLD_S），
  所以合掌觸發時，提早送出的請求通常已經跑了 1 秒以上。一次就有合格候選的情況，使用者等待預期大多在 1 秒以內；要重問的情況仍要多等約一次呼叫

### 程式與功能測試（2026-12-18，依上面的補登記）

- `lattice.Prefetcher`：背景執行緒呼叫 LLM；同時最多一個請求，跑的時候又要新的 → 只記最新的一個，跑完再送（中間的不送）；
  結果以 lattice 內容為鍵；後端連不到換下一個，有回應但沒有合格候選不換；背景出錯回傳空的候選（不會讓畫面一直等）
- `demo.py --lattice`：送出只登記「開始等」，每幀 `poll()` 檢查結果；等待時顯示 `making sentences... N.Ns`；`--no-prefetch` 關掉提早送出。
  `--log` 的 `lattice_send`／`lattice_reject` 多記 `wait=`（合掌／s 到候選出現的秒數）、`ready=`（按下時是否已算好）、`head=`（請求比按下早開始幾秒）；新事件 `lattice_prefetch`、`lattice_cancel`
- **補登記之外加的一項（功能測試時發現，照實記錄）**：demo 開始時在背景把 Ollama 模型載入並保留 30 分鐘（`Backend.warm()`），離開時卸載。
  原因：Ollama 閒置 5 分鐘會卸載模型，第一次造句要多等載入（實測 warm 一次 5.8 秒，筆電用電池時）；雲端後端不做事。離開時卸載也符合共用伺服器「用完卸載」的規則
- 單元測試 `tests/test_lattice.py` 16 組通過（新增：一次一個且最新的優先、後端換手與錯誤不卡住、warm／unload），連跑 5 次沒有不穩定；
  其餘 test_sentence、test_gesture、test_cross、test_segment、test_speech 通過
- 不加 `--lattice`：同一組按鍵在改之前（`29636fb`）與改之後的 `--log` 事件完全相同（7 個事件）
- 實際跑 demo（重播模式、假辨識、本機 Ollama qwen3.5:4b，按鍵由程式送；**筆電當時用電池**）：

| 情境 | 結果 |
|---|---|
| 提早送出，最後一個詞後 9 秒才送出 | `wait=0.00s ready=1`：候選立刻出現 |
| 關掉提早送出（`--no-prefetch`），詞後 2 秒送出 | `wait=4.58s`，等待期間畫面照常更新（畫了 45 張，原本會停住） |
| 送出後 0.3 秒又比一個詞 | 改等 3 個詞的 lattice，候選用到新加的 TELL；`wait=7.28s`，畫面照常更新（70 張） |

- **發現：筆電用電池時 LLM 慢約 3 倍**。同一個 qwen3.5:4b、模型全部在 GPU：插電（12/17）每秒 92 token、一次呼叫約 1.3 秒；
  用電池（12/18，電量 81%，電源計畫「平衡」）顯示卡時脈 240～1470 MHz、功耗 19～44 W，每秒 31 token、一次呼叫約 4 秒。
  **上台用本機模型一定要插電**。用電池時每次呼叫比每個詞的間隔（約 2 秒）還久，提早送出的請求會排隊，等待時間縮短得有限
- 已知限制：第一個詞排進去時也會提早送出（1 個詞的 lattice），這個結果多半用不到；用電池這種慢的情況下會擋住後面 2 個詞的請求。
  插電時一次呼叫（約 1.3 秒）比比一個詞（約 2 秒）快，預期不會擋到；要不要改成 2 個詞以上才送，等插電實測後再決定
- 這些都是功能測試，不是登記的延遲量測；登記的延遲上限與選模型規則不變

### 使用者決定：lattice 用 v1、前三名（2026-12-18，在建任何真實 lattice 之前）

- 時程圖第 ⑧ 項曾寫「v2 前 5 名 + LLM 造句」，與登記（前三名、v1 的 out-of-fold 機率）不一致；使用者決定**維持登記：v1、前三名**
- 所以 dev lattice 照原登記用 `outputs/final/probs/demo30_*`（v1 部署大小，seed 0 的 5 折 out-of-fold），測試集用 webcam session A 的 v1 辨識結果；程式與登記都不改
- demo 若之後改用 v2（依「MS-ASL 資料擴充」的登記，要先做 v2 webcam 驗證），lattice 的 dev 結果不一定適用，要另外登記重做
## lattice dev 執行紀錄（2026-12-18，cguhpc2 自架 session；分支 `claude/lattice-llm-candidates`）

### 前置
- 14:11 `tests/test_lattice.py` 16 組通過；`docs/llm_eval_set.csv` sha256 `ca7ce059…` 不變，`sentence.py` 自 `82ec50d` 起沒改
- **程式修正（建 lattice 之前）**：`lattice_build.py` 第一次執行失敗——`save_probs.py` 把 `video_id` 存成 object 陣列，`allow_pickle=False` 讀不到。
  改成只有 `video_id` 這一欄用 `allow_pickle=True` 讀（伺服器自己產生的檔案），commit `9eacc74`（14:12:00）；Windows 寫程式時沒有真資料，所以沒測到
- 14:12:06 `python scripts/lattice_build.py --set dev` → `outputs/lattice/dev_lattices.jsonl`，100 個（20 序列 × 5，seed 0）
  - **覆蓋率 75/100**（Wilson 95% 66～82%）：正確詞序列每個位置都在前三名，= LLM 能答對的上限
  - 每個位置都是第 1 名正確（= 對照組詞@1 的上限）：53/100（43～62%）
  - 255 個位置中正確詞排名：第 1 名 195（76.5%）、第 2 名 29（11.4%）、第 3 名 5（2.0%）、不在前三名 26（10.2%）
- GPU 0（RTX 4000 Ada 20 GB）空著（GPU 1 有別的服務）；`CUDA_VISIBLE_DEVICES=0 nohup ~/local/bin/ollama serve`，**Ollama 0.34.4**，只聽 127.0.0.1
- 14:12～14:16 pull qwen3.5:9b（6.6 GB）、gpt-oss:20b（13 GB）；qwen3.5:4b、qwen3.8:27b 原本就有

- 照實註明：上一節「使用者決定：v1、前三名」的 commit（`7d39ba7`）是 14:15:16，dev lattice 是 14:12:06 建的，所以那節標題的「在建任何真實 lattice 之前」以 commit 時間看不成立；
  但建 lattice 用的就是 v1、前三名（與登記相同），內容沒有差別

### 對照組的定義（看任何模型結果之前補寫）
- 登記的對照組 =「每個位置取第一名 → `make_sentence_v2`（demo 現在的設定）」。詞@1 跟模型無關；意思@1 取決於造句的模型，登記沒寫是哪一個
- 定為：**決策規則 2 用 qwen3.5:4b 的對照組**（demo 現在預設的模型，S2），也就是 prompt 定版那一輪 `--baseline` 的結果；
  其他模型也加 `--baseline`，它們自己的對照組只列出、不用於規則
- 各模型的輸出：`outputs/lattice/runs_dev_lattices_<tag>.jsonl`；qwen3.5:4b 的 tag 是 prompt 版本（v1～v4），其他模型是 `<模型>_<定版>`

### prompt 定版（只用 qwen3.5:4b、只看 dev）

- **v1 第一次（14:19～14:38，中斷，不採用）**：`lattice_eval.py … --baseline --tag v1`。發現兩件事：
  1. 對照組（`make_sentence_v2`，num_ctx 2048）和 lattice（num_ctx 4096）交錯呼叫，**Ollama 每次都重新載入模型**，每個 lattice 多約 6 秒
     （Ollama 記錄：lattice 那次呼叫本身約 1.3 秒，每秒 85～90 token）。改成對照組在所有 lattice 之後才跑（`1bc93d1`；輸出不受影響）
  2. 跑到第 71 個時被 Claude Code 背景工作的 20 分鐘上限停掉；程式最後才寫檔，**沒有留下輸出**。看過的只有進度行（候選數、命中、秒數）
- **v1（14:38～14:42，`1bc93d1`）**：GPU 比例 1.0（2.91 GB）。詞@1 53/100、**詞@3 57/100**、退回 4/100、重試 14；對照組詞@1 53/100；
  延遲中位數 1.42、p90 2.58、最大 3.06 秒（伺服器，只描述）
  - 覆蓋到卻沒答對 18 個。主要原因：(a) 模型每次都給 3 個候選，但很多被檢查擋掉（沒疑問詞卻寫成問句 28 次、照抄 11 次、
    英文用了沒選的詞 6+5+3 次），最後只剩 1 個候選的 31 次；(b) 挑了機率高但說不通的組合（WANT + NO → I want no.，PIZZA 0.19 沒選）；
    (c) 同一個詞出現在好幾個位置時（WHAT／WANT），glosses 給成 3 個詞配 2 個位置，兩次都退回
- **v2（看過 v1 結果後改；在跑之前 commit）**：`PROMPT_VERSION = "lattice-v2"`，只改規則 1、2 與候選數：
  - 「Give up to 3」→「Give 3 candidates」
  - 規則 1 加「glosses 的數目要等於編號的行數」（針對 c）
  - 規則 2 改成明確的組法：候選 1 = 每個位置的第一名，說不通（例：\"I read red.\"）才在能修正的位置換第二名；
    候選 2、3 = 把一兩個「第一名沒把握」（機率低或跟第二名接近）的位置換成第二或第三名；每個候選都要說得通（針對 a、b）
  - 新加的文字沒有 30 詞詞表裡的詞（一開始寫的例子 \"I want no.\" 用到 WANT、NO，而且來自 dev，commit 前改成 READ／RED）；兩個例句不變
  - 對照組不跑（與 prompt 無關，用 v1 那一輪的）
- **v2（14:43～14:46，`9a13793`）**：詞@1 55/100、**詞@3 60/100**、退回 5/100、重試 14；延遲中位數 1.45、p90 2.71、最大 3.15 秒
  - 覆蓋到卻沒答對 15 個。其中 7 次模型**寫出了正確的詞組合，但被檢查擋掉**：沒疑問詞卻寫成是非問句（Do you want a computer?、Does your mother work?）、
    glosses 有 DOG 英文卻沒有 dog（What do you eat?）、No one likes apples. 等；其餘是說不通的組合（I want a man.、What do you work?）
- **v3（看過 v2 結果後改；在跑之前 commit）**：`lattice-v3`，只改規則 3、4：
  - 規則 3 加「每個候選自己檢查：glosses 裡的每個詞都出現在英文裡，英文沒有清單上其他（沒選）的詞」
  - 規則 4 加「是非問句（Do you ...? / Does she ...?）也不行」
  - 新加的文字沒有詞表裡的詞（除了規則 4 原本就列的疑問詞）
- **v3（14:46～14:49，`cfabbc4`）**：詞@1 59/100、**詞@3 64/100**、退回 3/100、重試 10；延遲中位數 1.41、p90 1.68、最大 3.15 秒
  - 覆蓋到卻沒答對 11 個：被檢查擋掉的正確組合剩 2 個 lattice（What does the man want to drink? 多加了 what；No one likes apples.）；
    其餘多半是「第一名的組合說不通卻照選」（I want no.、I want a man.、I want before.），正確詞在第二名
- **v4（最後一版，看過 v3 結果後改；在跑之前 commit）**：`lattice-v4`，規則不變，只加第三個例句：
  第一名的組合說不通（COOK + SHOE），候選 1 改用第二名（I cook soup.）。例句的詞 COOK、BOOK、LOOK、SHOE、SOUP、SHE 都不在 30 詞詞表、
  dev 集、評估集、測試集裡（單元測試 `test_prompt_examples_do_not_overlap_sets` 通過）。依登記，這是 v1 之後的第 3 版，之後不再改
- **v4（14:50～14:52，`ce5810a`）**：詞@1 54/100、**詞@3 59/100**、退回 3/100、重試 7；延遲中位數 1.42、p90 1.58、最大 3.16 秒

| prompt | 詞@1 | 詞@3 | 退回 | 重試 | 延遲中位數 / p90 / 最大（秒） |
|---|---|---|---|---|---|
| v1 | 53 | 57 | 4 | 14 | 1.42 / 2.58 / 3.06 |
| v2 | 55 | 60 | 5 | 14 | 1.45 / 2.71 / 3.15 |
| **v3** | **59** | **64** | 3 | 10 | 1.41 / 1.68 / 3.15 |
| v4 | 54 | 59 | 3 | 7 | 1.42 / 1.58 / 3.16 |

（qwen3.5:4b，dev 100 個 lattice；覆蓋率 75、對照組詞@1 53。v1→v3 多 7 個 lattice，100 個、同序列 5 次抽樣相關，這個樣本量無法確定差距是真的）
- **定版 = v3**（dev 詞@3 最高，依登記規則 1）。`src/aslcv/lattice.py` 改回 `cfabbc4` 的內容（`PROMPT_VERSION = "lattice-v3"`）；v4 的文字留在 `ce5810a`

### 所有模型跑 dev（定版 v3，`d0d30cd`；2026-12-18 14:53～15:51，`lattice_eval.py --lattices outputs/lattice/dev_lattices.jsonl --llm-model <模型> --baseline --tag <模型>_v3`）

- 每個模型開始前檢查 GPU 0（都是 2 MiB，沒人用）；依序 qwen3.5:4b → qwen3.5:9b → gpt-oss:20b（`--llm-think low`）→ qwen3.8:27b；每個跑完自動卸載（keep_alive 0）
- `/api/ps` GPU 比例：qwen3.5:4b 2.91 GB **1.0**、qwen3.5:9b 5.21 GB **1.0**、gpt-oss:20b 11.86 GB **1.0**、qwen3.8:27b 16.09 GB **1.0**（全部在 GPU）
- gpt-oss 的 `think: "low"`：Ollama 0.34.4 接受、沒有錯誤；暖機 27.65 秒
- 重現性：qwen3.5:4b 用同一 prompt 重跑，候選與 v3 那一輪 **100/100 相同**，對照組與 v1 那一輪 100/100 相同（temperature 0 可重現）
- 對照組（`make_sentence_v2`）的 gpt-oss：它關不掉 thinking，對照組每句 12～20 秒，100 句約 21 分鐘；17 句重試後仍沒過檢查（demo 會顯示詞序列）。
  各模型對照組沒過檢查的：4b 12、9b 7、27b 2、gpt-oss 17（都算意思錯）
- 意思對：Claude 依 9/28 原則判（只照抄 → 錯；主詞換人、否定消失、沒主詞的陳述句寫成命令句 → 錯；冠詞、所有格、單複數、時態不改變意思 → 對），
  每格寫理由：`docs/lattice_judge_dev_<模型>_v3.csv`（只有詞序列與模型的句子）。和期望答案完全相同的自動判對；人工判的：4b 21、9b 16、gpt-oss 33、27b 4 列

| 模型（dev，100 個 lattice） | 覆蓋率 | 詞@1 | **詞@3** | 意思@1 | **意思@3** | 退回 | 該模型對照組 詞@1 / 意思@1 | 伺服器延遲 中位數 / p90 / 最大（秒，只描述） | 20 序列中 詞@3 比對照組詞@1 多／少 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | 75（66～82） | 59（49～68） | **64（54～73）** | 52（42～62） | **56（46～65）** | 3（1～8） | 53 / 53 | 1.42 / 1.70 / 3.15 | 9 / 1 |
| qwen3.5:9b | 75 | 56（46～65） | **64（54～73）** | 52（42～62） | **60（50～69）** | 3（1～8） | 53 / 53 | 2.34 / 3.81 / 4.87 | 9 / 1 |
| gpt-oss:20b（low） | 75 | 64（54～73） | **69（59～77）** | 54（44～63） | **59（49～68）** | 2（1～7） | 53 / 48 | 10.29 / 20.80 / 40.79 | 12 / 1 |
| qwen3.8:27b | 75 | 61（51～70） | **70（60～78）** | 61（51～70） | **70（60～78）** | 1（0～5） | 53 / 53 | 2.84 / 3.19 / 5.56 | 10 / 0 |

（數字 = 100 個中的個數 = 百分比；括號是 Wilson 95% 區間，把 100 個當獨立，但同一序列的 5 次抽樣相關，實際區間更寬。
**決策用的對照組 = qwen3.5:4b：詞@1 53、意思@1 53**（看結果之前定的，見「對照組的定義」）。伺服器延遲是 RTX 4000 Ada 上 dev lattice 的時間，**不是登記的延遲上限依據**）

### 依登記的規則（不另訂規則）

- **規則 2（要不要推薦 lattice 模式）**：門檻 = 詞@3 ≥ 53 + 10 = **63** 且 意思@3 ≥ 53 + 10 = **63**
  - qwen3.8:27b：70 / 70 → **兩個條件都成立**
  - qwen3.5:4b 64 / **56**、qwen3.5:9b 64 / **60**、gpt-oss:20b 69 / **59** → 詞@3 成立、**意思@3 不成立**
  - 規則寫的是「選定的模型」，所以結論依部署選項而定：**選到 qwen3.8:27b 的部署 → 推薦；選到 qwen3.5:4b／9b 或 gpt-oss 的部署 → 不推薦，`--lattice` 只當選項**
  - 4b、9b、gpt-oss 詞@3 夠、意思@3 不夠的原因：詞選對了，但句子把主詞或對象換掉（What dog do you want?、I work for my mother.）或寫成命令句（Yes, go to school.）
- **規則 3（每個部署選項選模型）**：延遲上限以延遲集（`docs/lattice_latency_set.json`）為準，p90 ≤ 3 秒、最大 ≤ 5 秒

| 部署選項 | 跑得動的模型 | 延遲集 | 依規則 |
|---|---|---|---|
| MacBook Air 16GB 本機 | qwen3.5:4b、qwen3.5:9b | **待量** | 兩者 dev 詞@3 同為 64（差 0 ≤ 3）→ 兩個都通過的話選比較快的；**沒量之前不選**。不論選哪個，規則 2 都不成立 → 不推薦 lattice |
| Mac mini 32GB | qwen3.8:27b | **待量** | 通過的話 → qwen3.8:27b，規則 2 成立 → 推薦 |
| 實驗室 RTX 4000 Ada（筆電經 ssh） | 四個都可以 | **待量**（要從筆電端量） | 依 dev 詞@3：27b 70、gpt-oss 69（差 1 ≤ 3，選快的；伺服器上 27b 快很多）、4b／9b 64。27b 通過的話 → qwen3.8:27b → 推薦 |
| Groq（要先由組內同意） | 已量：qwen/qwen3.8-27b 通過（0.95 / 2.14 / 2.48）；gpt-oss-20b、gpt-oss-120b 不通過（p90） | 已量 | 通過的只有 qwen3.8-27b → **qwen/qwen3.8-27b**，規則 2 依本機 qwen3.8:27b 的 dev 成立 → 推薦；但 Groq 版本沒有（也不能）跑 dev，見限制 |
| （參考）Windows RTX 5060 本機 | qwen3.5:4b（已量通過 1.43 / 2.78 / 2.98）；9b 沒量 | 部分 | 不是登記的部署選項；4b → 規則 2 不成立 |

### 限制（照實寫）
- **dev 同時用來調 prompt（只用 qwen3.5:4b，v1～v4 看了 4 次）與選模型，數字偏樂觀**；真正的數字要看測試集（session A，只跑一次）
- 只有 100 個 lattice、20 個序列，每序列 5 次抽樣相關：
  - 27b 與 gpt-oss（70 vs 69）、4b 與 9b（64 vs 64）的差距**這個樣本量無法判斷**
  - 27b 意思@3 70 與 4b 56 差 14 個，區間（60～78 vs 46～65）有重疊，方向一致但不能說很確定
- prompt 是用 qwen3.5:4b 調的，對其他模型不一定是最好的；這是登記的做法
- 意思對由 Claude 判（dev 依登記可以）；判分標準與 9/28 相同，但只有一個判分者
- Groq 的 qwen3.8-27b 不一定和本機 Ollama 的 qwen3.8:27b（Q4 量化）輸出一樣，而且 Groq 上它沒有被強制照 schema 輸出（12/17 試跑看到欄位名稱寫錯）；
  依資料規則 dev lattice 不能送 Groq，所以 Groq 版本的準確率**無法在 dev 驗證**
- 伺服器延遲只描述：gpt-oss:20b 在這張卡上中位數 10 秒，連對照組都要 5.6 秒，現場用不了；27b 伺服器上 p90 3.19 秒，經 ssh 從筆電量可能更慢
- 中途偏離與修正：`lattice_build.py` 的 `video_id` 讀取（`9eacc74`）、對照組交錯造成重新載入（`1bc93d1`）、v1 第一次被時間上限停掉（沒有輸出），都在上面記了
- 合併 commit `24b80f9` 的訊息是 git 預設的英文（已推送，不改寫歷史）

### 收尾
- 15:51 所有模型都已卸載（`/api/ps` 空的）；`ollama serve` 已關（GPU 0 回到 2 MiB）
- 單元測試 `tests/test_lattice.py` 16 組通過（定版 v3）；`sentence.py`、評估集沒改、沒跑；session B、測試集沒碰

### 還沒做
1. MacBook Air（qwen3.5:4b、9b）、Mac mini（qwen3.8:27b）、筆電經 ssh 到實驗室的延遲集
2. 測試集：要等使用者看過 dev 結果並明確同意，才 `lattice_build.py --set test` 與 `lattice_eval.py … --final`（選定的模型與對照組各一次）；意思對由組員判
3. Groq 要不要用（會送出現場比的詞序列）由組內決定

### 伺服器本機的延遲集（2026-12-19，只描述、不是登記的延遲量測；在量之前寫）
- 目的：登記的「實驗室」選項要從筆電經 ssh 量（筆電端看到的時間）。伺服器本機量到的是**下限**（少了網路與 ssh）：
  如果本機的 p90 就超過 3 秒，這個選項不可能通過；本機通過則**不代表**經 ssh 也通過
- 量：qwen3.5:4b、qwen3.5:9b、qwen3.8:27b（gpt-oss:20b 在 dev 上中位數就 10 秒，不量），`lattice_eval.py --lattices docs/lattice_latency_set.json --tag server_<模型>`，定版 v3
- 不用這個結果選模型；選模型仍等筆電經 ssh、Mac mini、MacBook Air 的延遲集
- **結果（14:50～14:53，`355019d`；Ollama 0.34.4，GPU 比例都是 1.0；跑完卸載、`ollama serve` 已關）**：

| 模型（伺服器本機，延遲集 20 個，暖機後含重試） | 中位數 / p90 / 最大（秒） | 本機就超過上限？ |
|---|---|---|
| qwen3.5:4b | 1.44 / 2.80 / 3.25 | 否（經 ssh 要再量） |
| qwen3.5:9b | 3.26 / **4.55** / **5.19** | **是**（p90、最大都超過） |
| qwen3.8:27b | 2.91 / **3.25** / 3.34 | **是**（p90 超過 3.0） |

  - 依上面事先寫的推論：**實驗室選項下，qwen3.8:27b、qwen3.5:9b 不可能通過延遲上限**（經 ssh 只會更慢）；gpt-oss:20b 也不可能（dev 中位數 10 秒）。
    實驗室選項剩 qwen3.5:4b 待經 ssh 確認；4b 依規則 2 不推薦 lattice
  - 合成 lattice 上的詞@3（4b 7/20、9b 5/20、27b 8/20）只描述，干擾詞是隨機的，不代表 demo
- 所以 qwen3.8:27b 還可能通過延遲上限的只剩 **Mac mini 32GB（待量）** 與 **Groq（已量通過，要組內同意）**

### 筆電端還要量的延遲集（指令；筆電要先有這個分支的 `src/`、`scripts/`、`docs/`）
- MacBook Air（插電、關掉其他程式）：
  `python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-model qwen3.5:4b --tag air_qwen3.5-4b`，9b 同樣（`--tag air_qwen3.5-9b`）
- Mac mini：`python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-model qwen3.8:27b --tag mini_qwen3.8-27b`
- 實驗室經 ssh（伺服器先 `CUDA_VISIBLE_DEVICES=0 nohup ~/local/bin/ollama serve`；用 11435 避免和筆電本機 Ollama 衝突）：
  筆電 `ssh -N -L 11435:localhost:11434 at`，另一個終端機
  `python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-model qwen3.5:4b --llm-url http://localhost:11435 --tag ssh_qwen3.5-4b`
- 量完把 `outputs/lattice/runs_lattice_latency_set_*.jsonl` rsync 回伺服器（只有合成 lattice 的結果）

### MacBook Air qwen3.5:4b 延遲集（2026-12-21 送回）：**量測失敗，沒有延遲資料**

- 檔案：`outputs/lattice/runs_lattice_latency_set_air_qwen3.5-4b.jsonl`（12/21 19:54 rsync 回伺服器；backend `ollama:qwen3.5:4b@http://127.0.0.1:11434`、prompt `lattice-v3`）
- **20/20 筆都是連線錯誤**：`URLError(ConnectionRefusedError(61, 'Connection refused'))`，每筆約 0.0001 秒、`attempts = 0`、沒有任何候選 →
  量的時候筆電上的 Ollama 沒有在跑（沒有 `ollama serve`），**沒有任何一筆送到模型**
- 依 `lattice_eval.py` 的定義，連線錯誤不算延遲 → 能算延遲的 0 筆，**中位數／p90／最大、退回、重試都無法計算，無法依規則 3 判定**；
  MacBook Air 選項的 qwen3.5:4b 仍是**待量**（這份檔案不採用，保留為紀錄）
- 對照：伺服器本機 qwen3.5:4b（12/19，同一份延遲集、定版 v3）20/20 正常：1.44 / 2.80 / 3.25 秒，重試 4 個 lattice（各重試 1 次）、退回 3 個
- 這只影響「Groq 斷線時的備案」：#25 的組內決定（主後端 Groq qwen/qwen3.8-27b）不變；qwen3.5:4b 依規則 2 本來就不推薦 lattice，
  就算之後量到通過延遲上限，也只當備案
- 重量（MacBook Air，插電、關掉其他程式）：先開 Ollama（`ollama serve` 或打開 Ollama app），確認 `ollama list` 有 qwen3.5:4b，再
  `python scripts/lattice_eval.py --lattices docs/lattice_latency_set.json --llm-model qwen3.5:4b --tag air_qwen3.5-4b`；
  跑之前把這份失敗的檔案改名（例如加 `_connrefused`）避免被覆蓋或混淆

#### 重量結果（2026-12-21 20:03 送回；`runs_lattice_latency_set_air_qwen3.5-4b.jsonl`）：**不通過延遲上限**
- 失敗的那份已改名 `runs_lattice_latency_set_air_qwen3.5-4b_connrefused.jsonl` 一起送回，保留為紀錄、不採用
- 重量：20/20 筆正常（連線錯誤 0），qwen3.5:4b、`lattice-v3`、MacBook Air 本機 Ollama（`127.0.0.1:11434`）

| qwen3.5:4b，延遲集 20 個（暖機後、含重試） | 中位數 / p90 / 最大（秒） | 重試 | 退回 | 通過上限？（p90 ≤ 3、最大 ≤ 5） |
|---|---|---|---|---|
| **MacBook Air 本機（12/21）** | **9.01 / 18.52 / 21.43** | 8 個 lattice 各重試 1 次 | 4 個 | **否**（20 個全部超過 5 秒；最快 7.2 秒） |
| 伺服器本機（12/19，對照，不是登記的部署選項） | 1.44 / 2.80 / 3.25 | 4 個 lattice 各重試 1 次 | 3 個 | p90 與最大都在上限內（只描述） |

- **依規則 3**：MacBook Air 選項的 qwen3.5:4b **不通過**延遲上限 → 不能被選；qwen3.5:9b 比 4b 慢（伺服器上就是 3.26 / 4.55 / 5.19），不再量，視為不通過。
  → **MacBook Air 本機沒有合格的 lattice 模型**（原因沒有查；只記錄量到的時間）
- 這只影響「Groq 斷線時的備案」：#25 的組內決定（主後端 Groq qwen/qwen3.8-27b）不變；4b 依規則 2 本來就不推薦 lattice

### demo 備案改變（2026-12-21，使用者決定；依 Air 延遲不通過）
- 原備案（#25「組內決定：展示時使用 Groq」）：Groq 連不到或逾時 → 筆電本機 qwen3.5:4b 的 lattice（整句）→ 逐詞確認
- **改為**：
  - **網路斷線**：改用**手機熱點**重新連網，繼續用 Groq（主後端不變）
  - **完全離線**：改跑**逐詞模式（A）**——demo 不加 `--lattice`，逐詞確認後再造句
  - **不用** MacBook Air 本機 qwen3.5:4b 的整句（lattice）模式：延遲集中位數 9 秒、最大 21 秒，比劃者等不了
- 逐詞模式確認完之後的造句（`make_sentence_v2`）仍照 #25 用筆電本機 Ollama；那是一次一句，和 lattice 的延遲集不是同一件事，這次沒有改
- 只記錄決定；`demo.py` 沒有改（啟動指令裡的 `--lattice-fallback` 是程式的自動備案，要不要從上台指令拿掉由組內決定）

## 補登記：gpt-oss:120b 加入 dev 比較（只當參考）（2026-12-19，使用者決定；登記時間以本節的 commit 時間為準，在下載與跑 120b 之前）

- 背景：Groq 選項依規則 3 只有 qwen/qwen3.8-27b 通過延遲上限；gpt-oss-120b 在 Groq 的 p90 3.42 秒（3 題重問造成）不通過，而且依資料規則 dev lattice 不能送 Groq，
  所以 120b 一直沒有 dev 準確率。12/17 合成 lattice 的試跑（只描述）120b 詞@3 13/20、27b 6/20，使用者想知道 120b 在真實 dev 上的表現
- **照實註明：這是看過其他四個模型的 dev 結果、看過 Groq 延遲之後才加的**
- 做法：在伺服器本機（cguhpc2，RTX 4000 Ada 20 GB + 系統記憶體 188 GB）用 Ollama 跑 `gpt-oss:120b`（約 65 GB，GPU 放不下，一部分在 CPU，記錄 GPU 比例），
  資料不離開伺服器。設定同其他模型：定版 prompt v3、temperature 0、seed 0、`--llm-think low`、num_ctx 4096；不跑對照組（決策用的對照組是 qwen3.5:4b，已有）
  - `lattice_eval.py --lattices outputs/lattice/dev_lattices.jsonl --llm-model gpt-oss:120b --llm-think low --tag gpt-oss-120b_v3`
  - 意思對由 Claude 依同一套原則判（`docs/lattice_judge_dev_gpt-oss-120b_v3.csv`）
- **延遲標準不變（p90 ≤ 3 秒、最大 ≤ 5 秒）**：120b 在 Groq 不通過，所以依規則 3 **不能被選**；它的 dev 結果**只當參考**，不改變任何部署選項的選擇與規則 2 的結論。
  伺服器上的延遲（CPU 參與，會很慢）不代表任何部署選項
- 限制：伺服器的 Ollama 版本（Q4 量化）與 Groq 上的 openai/gpt-oss-120b 不一定輸出相同，dev 結果只是 Groq 版本的近似；
  Groq 免費方案每個模型每天 100 次請求，提早送出會讓每句送多次
- 使用者另外要在筆電上用 Groq 的 120b 實際試 demo：那是使用者自己的試用（會把現場比的詞序列送到 Groq），不是登記的量測，不記成結果；正式上台用不用外部 API 仍要組內決定
- **結果（2026-12-19 15:17～15:57，`d818ca8`；`outputs/lattice/runs_dev_lattices_gpt-oss-120b_v3.jsonl`）**：pull 15:04～15:17（65 GB）；`/api/ps` 61.52 GB、**GPU 比例 0.288**（其餘在 CPU）；
  `think: "low"` 接受；跑完卸載、`ollama serve` 已關。意思對由 Claude 判（`docs/lattice_judge_dev_gpt-oss-120b_v3.csv`；人工判 15 列，
  新判的 2 句：No, I like apple. → 錯（否定消失）；What do you want, dog? → 對（想要的仍是狗，不自然））

| 模型（dev 100 個，定版 v3） | 詞@1 | 詞@3 | 意思@1 | 意思@3 | 退回 | 重試 | 伺服器延遲 中位數 / p90 / 最大（秒，CPU 參與，只描述） |
|---|---|---|---|---|---|---|---|
| gpt-oss:120b（參考） | 65（55～74） | **71（61～79）** | 64（54～73） | **69（59～77）** | 0 | 0 | 22.48 / 33.76 / 51.00 |
| qwen3.8:27b（比較用，12/18） | 61（51～70） | 70（60～78） | 61（51～70） | 70（60～78） | 1 | 2 | 2.84 / 3.19 / 5.56 |

  - 120b 與 27b 的差距（詞@3 71 vs 70、意思@3 69 vs 70）**這個樣本量無法判斷**；120b 沒有退回、沒有重試
  - 依補登記：延遲標準不變，120b 在 Groq 的 p90 3.42 秒不通過 → **不能被選，結論不變**（規則 2、3 的結果同 12/18）
  - 伺服器版本（Ollama，量化）不一定等於 Groq 的 openai/gpt-oss-120b；Groq 上 120b 的 3 題重問（12/17，合成 lattice）在這裡的 dev 上沒有出現

## 補登記：lattice 測試集與 120b 參考（2026-12-21，使用者決定；登記時間以本節的 commit 時間為準，在 build 測試集之前）

- 使用者同意跑測試集（`docs/llm_lattice_test_set.csv` 20 序列 × webcam session A 的 v1 預測，每序列抽 5 次、seed 1 → 100 個；`lattice_build.py --set test`）。
  **只跑一次**：`lattice_eval.py` 一律加 `--final`（輸出已存在就拒絕）；跑完不再改 prompt、模型或規則
- **規則 4 的「選定的模型」= 組內決定的 Groq `qwen/qwen3.8-27b`**（見「組內決定：展示時使用 Groq」）。但依資料規則，`outputs/` 產生的測試集**不能送 Groq**，
  所以用**伺服器本機 Ollama 的 `qwen3.8:27b`** 代替。照實寫：本機（Q4 量化）與 Groq 上的模型**不一定輸出相同**，測試集的數字是本機版本的
- **對照組** = qwen3.5:4b 的 `--baseline`（每個位置取第一名 → `make_sentence_v2`，demo 現在的設定），與 dev 的「對照組的定義」相同。
  實作：qwen3.8:27b 那一次執行加 `--baseline` 時，程式的對照組會用同一個 `--llm-model`；為了讓對照組是 qwen3.5:4b，對照組另外用
  `--llm-model qwen3.5:4b --baseline --final --tag qwen3.5-4b_baseline` 跑一次（這次執行也會產生 4b 的 lattice 候選，**只列出、不參與任何結論**）
- **gpt-oss:120b 也在伺服器本機跑一次測試集，只當參考**（同 12/19 補登記：Groq 上延遲不通過 → 依規則 3 不能被選，不改任何結論）。
  照實寫：**這是看過 dev 結果之後才加的**。設定 `--llm-think low`、不加 `--baseline`
- 設定與 dev 相同：定版 prompt **v3**、temperature 0、seed 0、num_ctx 4096；qwen3.8:27b thinking 關
- **意思對由組員判**（登記），Claude 不判：`lattice_score.py` 只產生判分表 `docs/lattice_judge_test_<tag>.csv`，英文與期望答案完全相同的自動算對，其餘留空
- 依規則 4，結果照實記錄；規則 2 的推薦與否仍以 dev 為準（登記沒有寫測試集要重新套規則 2），測試集的數字只報告
- 執行：伺服器 GPU 0（先看 `nvidia-smi`）、`nice`、`ollama serve` 只聽 127.0.0.1；順序 qwen3.8:27b → qwen3.5:4b（對照組）→ gpt-oss:120b（最慢，最後）；每個跑完卸載，全部做完關掉 `ollama serve`

### lattice 測試集結果（2026-12-20 20:14～21:01，依補登記 `614525a`；cguhpc2 GPU 0、Ollama 0.34.4、只聽 127.0.0.1）

- 照實註明：本節標題的日期依使用者指示寫 12-21，實際登記 commit 與執行都在 **2026-12-20**（commit `614525a` 20:14:10，build 20:14:24）
- 20:14:24 `python scripts/lattice_build.py --set test` → `outputs/lattice/test_lattices.jsonl`（100 個 = 20 序列 × 5，seed 1；webcam session A 的 v1 預測，每詞 5 段）
  - **覆蓋率 96/100**（Wilson 90～98%）；每個位置都是第一名正確：50/100（40～60%）
  - 250 個位置中正確詞排名：第 1 名 192（76.8%）、第 2 名 29（11.6%）、第 3 名 25（10.0%）、不在前三名 4（1.6%）
  - dev（WLASL）的覆蓋率是 75/100：session A 是同一個人、同一場景，正確詞多半留在前三名
- 執行（每個都加 `--final`；`--final` 以輸出檔名判斷，每個 tag 一個檔，不需要改程式）：
  - 20:14～20:21 `lattice_eval.py --lattices outputs/lattice/test_lattices.jsonl --final --tag qwen3.8-27b_v3 --llm-model qwen3.8:27b --baseline`（GPU 比例 **1.0**，16.09 GB）
  - 20:21～20:25 `… --final --tag qwen3.5-4b_baseline --llm-model qwen3.5:4b --baseline`（GPU 比例 **1.0**，2.91 GB）：**決策用的對照組**
  - 20:25～21:01 `… --final --tag gpt-oss-120b_v3 --llm-model gpt-oss:120b --llm-think low --llm-timeout 600`（GPU 比例 **0.288**，61.52 GB；`--llm-timeout 600` 與 12/19 dev 相同）
  - 三次都沒有連線錯誤、沒有 429；每個跑完卸載，21:01 後 `ollama serve` 已關（GPU 0 回到 2 MiB）

| 模型（測試集 100 個） | 覆蓋率 | 詞@1 | **詞@3** | 退回 | 對照組詞@1 | 意思@1／意思@3 | 伺服器延遲 中位數 / p90 / 最大（秒，只描述） |
|---|---|---|---|---|---|---|---|
| **qwen3.8:27b（選定模型的本機代替）** | 96（90～98） | 58（48～67） | **69（59～77）** | 1（0～5） | 50（40～60） | **待組員判分** | 2.88 / 3.52 / 6.65 |
| qwen3.5:4b（只列出；它的 `--baseline` 是決策用對照組） | 96 | 53（43～62） | 64（54～73） | 4（2～10） | 50 | 待組員判分 | 1.44 / 2.75 / 3.36 |
| gpt-oss:120b（**參考，不能被選**） | 96 | 64（54～73） | 80（71～87） | 0（0～4） | 50 | 待組員判分 | 20.08 / 29.68 / 42.29 |

（數字 = 100 個中的個數 = %；括號是 Wilson 95% 區間，把 100 個當獨立，同序列的 5 次抽樣相關，實際更寬。
對照組詞@1 = 每個位置取第一名，與模型無關，都是 50）

- **qwen3.8:27b vs 對照組**：詞@3 69 vs 詞@1 50，多 19 個；20 個序列中 9 個詞@3 比對照組多、0 個比較少。測試集上沒有重新套規則 2（登記），只報告
- **dev → 測試**：qwen3.8:27b 詞@3 dev 70 → 測試 69；對照組詞@1 dev 53 → 測試 50。兩邊資料來源不同（WLASL vs session A），差距在區間內，**這個樣本量無法判斷**有沒有變化
- **120b（參考）**：詞@3 80，比 27b 多 11 個，區間（71～87 vs 59～77）有重疊；看完 dev 才加、延遲不通過，**不能被選、不改任何結論**
- 本機 qwen3.8:27b 與 demo 實際用的 Groq `qwen/qwen3.8-27b` **不一定輸出相同**；測試集的數字是本機版本的
- 對照組造句（`make_sentence_v2`）沒通過檢查、改顯示詞序列的：qwen3.5:4b 12 句、qwen3.8:27b 1 句、120b 沒跑對照組（這些算意思錯）
- 伺服器延遲只描述（不是登記的延遲量測）；qwen3.8:27b 的 p90 3.52 秒與 12/19 本機延遲集的 3.25 秒同樣超過 3 秒，demo 依組內決定用 Groq

### 測試集判分（組員判，Claude 不判）
- 判分表（只產生）：英文與期望答案完全相同的已自動填 1，其餘留空
  - `docs/lattice_judge_test_qwen3.8-27b_v3.csv`：119 列，**待判 4**
  - `docs/lattice_judge_test_qwen3.5-4b_baseline.csv`：110 列，**待判 28**（其中 `who = top1` 的 14 列是決策用對照組的意思@1；`who = lattice` 的 14 列是 4b 自己的候選，只列出，但程式要全部填完才算分）
  - `docs/lattice_judge_test_gpt-oss-120b_v3.csv`：80 列，**待判 21**（參考）
- 判法：`meaning` 填 1／0、`reason` 寫理由；原則沿用 9/28（只照抄詞序列 → 錯；主詞換人、否定消失、沒主詞的陳述句寫成命令句 → 錯；冠詞、單複數、時態不改變意思 → 對）
- 判完各跑一次 `python scripts/lattice_score.py --runs outputs/lattice/runs_test_lattices_<tag>.jsonl --judge docs/lattice_judge_test_<tag>.csv` 得到意思@1／意思@3，結果補進本節
## X7 收尾：停在現有記錄（偏離登記；2026-12-19，使用者決定）

- **決定**：X7 不再補錄，停在現有記錄。原因：期末時間不足，筆電鏡頭的時間改給 v2-2000 webcam 驗證（12/24 繳交）
- **偏離的登記**：「A1 擴充」X7 一節（20 次：5 句 × 2 輪 × 一步／兩步）、「X7 補登記：兩種模式都加 `--cross`」（12/14 16:41，`943066f`）、
  「X7 練習階段與引導程式：補登記」（12/14 16:55，`c5c99db`）
- **現有有效次數**：
  - 12/10 的 run01 已作廢、算練習（見「照實記錄（使用者告知，2026-12-14）」第 1 點）
  - 12/14 之後的 run01 早於引導程式登記（`c5c99db`，16:55），依使用者，**不計入**
  - **伺服器上沒有任何 X7 記錄檔**（`outputs/x7/` 不存在，筆電的記錄從未同步）。所以這裡**無法確認**引導程式登記之後有幾次有效的正式 run；
    能在伺服器核對的有效次數 = 0。筆電上若另有記錄檔，未同步、未核對，不計入
- **結論**：只寫「初步結果、樣本不足、無法判斷一步與兩步的差異」。最終錯詞數、確認秒數、重比與刪除次數都不報告數字
- **一步／兩步的預設模式**：
  - 依登記的決定規則，兩個條件**都成立**才用一步：條件 1（X1）成立（S4 定案後重跑：session A 一步 − 兩步 = 3.33 個百分點 < 5）；
    **條件 2（X7）沒有資料、無法判斷** → 依規則，預設應維持**兩步**
  - **demo 採用一步確認是使用者的選擇**（比錯可以用雙手食指交叉重比，`--cross`），**不是資料得出的結論**，這一點偏離登記的決定規則，報告照實寫
  - 照實註明一步的已知風險：X1 在其他比劃者上，一步「沒比劃卻被加了詞」比兩步高（MS-ASL 12.50% vs 0.00%、WLASL 7.28% vs 0.81%，S4 定案後的數字）；
    G1c 有 1/20 在交叉成形前先觸發 1 根手指，一步模式會直接誤加一個詞
  - 本次**只改 STATUS.md**：`demo.py` 的 `--steps` 預設值（2）沒有改；上台要用一步就在指令加 `--steps 1`
- PR #12（UI）原本標「X7 做完前不要合併」：X7 已收尾，可以進入審查

### 更正（12/20）：伺服器上其實有 X7 記錄檔，有效次數 = 6

- **原紀錄錯誤**：上面寫「伺服器上沒有任何 X7 記錄檔、能核對的有效次數 = 0」不對。使用者已在 **12/19 17:06** 把筆電的 `outputs/x7/` 同步到伺服器
  （`/home/chuyi/cv_project/outputs/x7/` 的建立時間 12/19 17:06:56），**早於**寫那段紀錄的 commit（`ea0f804`，12/19 21:22）。
  原紀錄寫成 0，是因為當時沒有重新檢查伺服器上的檔案，沿用了先前「沒有同步」的狀態
- **檔案**（10 個；`ls -l` 第一行「總用量」不是檔案）：`notes.csv`、`practice_run01_step1.csv`、`run01_step1.csv`、`run02_step2.csv`～`run08_step2.csv`
- **不計入**：
  - `practice_run01_step1.csv`：12/10 的作廢 run01（已改名為練習）
  - `run01_step1.csv`：只有 meta 一列（沒有比任何詞、沒有送出），檔案時間 12/14 16:51:39，早於引導程式登記（`c5c99db`，12/14 16:55:00），依原決定不計入
  - `run08_step2.csv`（MOTHER LIKE PIZZA，兩步）：**沒有跑完**——三個詞都確認了（mother like pizza），但記錄裡**沒有「送出」**就結束（quit 在 40.2 秒），
    `notes.csv` 也沒有 run08 這一列；照引導程式的判斷（沒有送出 = 沒完成），不計入
- **逐一核對 run02～run07**：每個檔都有 meta（`--steps` 與順序表相同、`fist=True`、`cross=True`）、送出（send）與結束（quit），送出的詞序列與目標句完全相同，
  `notes.csv` 都有一列、return code 0 → **都完整跑完**

| run | 句子 | 模式 | 送出的詞序列 | 完成時間（notes.csv） |
|---|---|---|---|---|
| 02 | WANT PIZZA | 兩步 | want pizza | 16:59:37 |
| 03 | WHAT WANT | 一步 | what want | 17:01:14 |
| 04 | WHAT WANT | 兩步 | what want | 17:02:29 |
| 05 | WANT COMPUTER | 一步 | want computer | 17:03:00 |
| 06 | WANT COMPUTER | 兩步 | want computer | 17:04:00 |
| 07 | MOTHER LIKE PIZZA | 一步 | mother like pizza | 17:05:03 |

- **有效次數 = 6**（登記 20 次）：**一步 3 次**（run03、05、07）、**兩步 3 次**（run02、04、06）；
  時間範圍 **2026-12-14 約 16:58～17:05:03**（run02 依 notes.csv 的秒數推算約 16:58:08 開始；run08 在 17:05:54 中斷）。全部晚於引導程式登記（16:55:00）
- **結論不變**：每種模式只有 3 次、各句只有 1 次，**樣本不足、無法判斷**一步與兩步的差異；依原決定，仍不報告最終錯詞數、確認秒數、重比與刪除次數的數字。
  一步／兩步預設模式的說明（條件 2 無法判斷 → 規則上應維持兩步；demo 用一步是使用者的選擇）也不變

## demo 的 v2-2000 模式改成只顯示前三名（2026-12-20，使用者決定；偏離「v2 webcam 驗證：事先登記」工具清單中「demo.py --model-set v2：2000 詞、前 5 名、按 1～5 確認」那一行）

- `demo.py --model-set v2` 原本顯示前 5 名、按 1～5 確認；改成與 v1 相同：**前三名、選 1/2/3**（手勢本來就只有 1/2/3 根手指）
- **不影響登記的評估**：v2-2000 的主要結果（3 次中至少 2 次在前 5 名）由 `scripts/v2_verify_eval.py` 從錄影重算，不經過 demo；最終 session 全程不顯示辨識結果
- 合併 master 時，UI 的前三名卡片改成依 `st.k` 畫（目前都是 3），按鍵說明也照數量列出

## v2-2000 webcam 驗證：最終 session 結果（2026-12-20；`scripts/v2_verify_eval.py`（master `2cb9cfb`）→ `outputs/v2_verify/final_eval/summary.txt`、`clips.csv`、`words.csv`、`wlasl_cv_compare.csv`）

**執行前檢查（只讀，全部符合登記）**：150/150 段 .mp4 與 _ts.npy 齊全、幀數與 log.csv 一致；`final_words.csv` 與 `docs/v2_verify_words.csv` 的正式 50 詞完全相同（含順序），
**沒有用到備用詞**（沒有 replacements.csv）；`position.csv` 最終 session 前確認（20:04）「椅背離桌緣 60 cm，螢幕往後仰約 110 度，畫面下緣到腰，晚上開天花板燈」；
`decisions.csv` = all（6 個模型）；log.csv 150 列 camera 全部 1，錄製 12/20 20:05～21:40；rejects.csv 1 段（INFORMATION，沒偵測到手，已重錄）；
notes 50 詞都錄滿 3 次、沒有 redo。註：前幾筆座位描述有「背對窗戶」，12/20 這筆沒寫；距離、角度、畫面下緣相同
**執行**：12/20 21:44～22:01，CPU，依登記只跑一次（sha256 檢查通過），伺服器 mediapipe 1.0.1 重抽

- **主要結果（2000 詞裡選）：通過 33/50 = 66.0%（95% Wilson CI 52.2%–77.6%）**；推估 778 個可驗證詞在 webcam 上約 2/3 能通過（約 52%～78%，不做有限母體校正）
- 次要：
  - top-1 通過（3 次中 ≥ 2 次第一名）：19/50 = 38.0%（25.9%–51.8%）
  - 150 次的 top-1 35.3%（以詞 bootstrap 95% CI 24.0%–46.7%）、top-5 67.3%（56.0%–78.0%）
  - 只在 778 詞裡選（**因選詞方式而偏高**）：通過 38/50 = 76.0%（62.6%–85.7%），top-1 通過 20/50 = 40.0%
  - val 參考 44 詞：通過 29/44 = 65.9%（51.1%–78.1%）；train 參考 6 詞：4/6 = 66.7%（30.0%–90.3%）→ train 組只有 6 詞，**這個樣本量無法判斷**兩組有沒有差別
  - 通過與否 vs WLASL 幅度、webcam 幅度（兩種定義）、WLASL 影片數：相關都在 −0.14～+0.06，CI 都跨 0 → 50 個詞**無法判斷**
- **速度與取景（登記補充的次要檢驗）：「無法判斷」**。logistic 前 5 名命中 ~ 速度 + log(WLASL 影片數)，速度係數 +0.908（勝算比 2.48／SD，1 SD = 1.85 肩寬／秒），
  依詞分群 bootstrap 95% CI −0.382～+2.977（2,000 次有效、跳過 0 次）→ 包含 0。描述：比 WLASL 快的 12 次命中 9/12 = 75.0%（46.8%–91.1%）、其他 92/138 = 66.7%（58.4%–74.0%）；
  主手出畫面比例高於中位數（0.116）的 74 次命中 58.1%（46.7%–68.7%）、其他 76.3%（65.6%–84.5%）；手貼邊、偵測率分組的差異更小。150 次、50 詞，CI 都很寬
- **沒通過的 17 詞**（括號 = 3 次中前 5 名命中次數）：dusk（0）、most（0）、culture（1）、ask（1）、cry（0）、next（1）、russia（1）、motivate（0）、secret（0）、grammar（0）、
  big（0）、room（1）、promise（0）、come（0）、make（1）、snowman（0）、polar bear（1）。
  常見的第一名：DUSK→EVENING 3/3、SECRET→PRIVATE 3/3、MOTIVATE→PRAY 3/3、CULTURE→CANDLE 3/3、COME→GYMNASTICS 3/3、ROOM→BOX／DINING ROOM、SNOWMAN→SNOW；
  其中幾組是意思相近的詞（DUSK／EVENING、SECRET／PRIVATE、SNOWMAN／SNOW、ROOM／DINING ROOM），在 ASL 可能是相同或相近的手勢——**未核對，只描述**
- **和 WLASL 交叉驗證的同一批 50 詞比較（只描述；`speed_audit/per_word.csv`）**：交叉驗證 top-1 平均 50.0%、top-5 平均 83.3%；webcam 每次 top-1 35.3%、top-5 67.3%（各低約 15 點）。
  依交叉驗證的 top-5 分級：≥ 80% 的 34 詞中 webcam 通過 24、50–80% 的 14 詞中 9、< 50% 的 2 詞中 0。
  每詞 webcam top-5 命中率 vs 交叉驗證 top-5：Spearman ρ = 0.15（−0.14～+0.43）→ 這個樣本量**無法判斷** WLASL 上好認的詞在 webcam 上是否也比較好認。
  交叉驗證依影片分折、不分比劃者，本來就偏高
- 限制：錄製者 1 人（不會手語、照參考影片模仿）、同一詞連續比 3 次；結果代表「新手照參考影片比」

### v2-2000：沒通過的詞 vs 被認成的詞——資料核對（2026-12-20；**看過結果後的事後分析，只描述**；主要結果 33/50 = 66% 不改）

`scripts/v2_pair_check.py` → `outputs/v2_verify/final_eval/pair_check.csv`、`pair_check.txt`；只用 CPU。使用者要求用資料核對、不用肉眼判斷。
- 方法：(1) WLASL 裡兩詞之間「來源影片相同（同一個 url）」與「關鍵點完全相同」的樣本，沿用 `vocab_leak_check.py`；
  (2) 手形／位置／軌跡距離，沿用 speed_audit 第 4 節：參考影片對參考影片（正確詞用 `data/reference_v2` 的參考影片；被認成的詞依同一挑法——val 優先、寬 ≥ 480、偵測率最高——挑一支），
  與 2,000 個隨機不同詞影片對比較；詞對詞平均距離，與 speed_audit 的 2,000 個隨機詞對比較。百分位 = 隨機配對中比它更近的比例，**越小越像**
- SNOWMAN 的 webcam 第一名是 SNOW、LATER、SNOW（2/3 次，不是 3 次都同一個詞）；其他 5 對都是 3/3

| 詞對（正確 → 被認成） | WLASL 同一來源影片／關鍵點相同 | 參考影片 手形／位置／軌跡 | 詞對詞 手形／位置／軌跡 | 正確詞自己的影片之間 |
|---|---|---|---|---|
| SECRET → PRIVATE | **4 ／ 2** | 26 ／ 2 ／ 1 | **0.4 ／ 0.2 ／ 4** | 0.4 ／ 0.2 ／ 3 |
| DUSK → EVENING | **1 ／ 1** | 58 ／ 81 ／ 10 | 6 ／ 59 ／ 70 | 1 ／ 14 ／ 92 |
| MOTIVATE → PRAY | 0 ／ 0 | 0.5 ／ 41 ／ 5 | 19 ／ 2 ／ 0.5 | 9 ／ 2 ／ 0.3 |
| CULTURE → CANDLE | 0 ／ 0 | 23 ／ 0.5 ／ 1 | 9 ／ 4 ／ 20 | 20 ／ 16 ／ 55 |
| SNOWMAN → SNOW | 0 ／ 0 | 1 ／ 43 ／ 94 | 0.4 ／ 3 ／ 95 | 0 ／ 0 ／ 83 |
| COME → GYMNASTICS | 0 ／ 0 | 31 ／ 47 ／ 69 | 9 ／ 11 ／ 62 | 5 ／ 5 ／ 80 |

- **SECRET／PRIVATE**：WLASL 有 4 支來源影片同時被標成兩個詞，其中 2 支關鍵點完全相同；詞對詞的手形、位置、軌跡距離都在隨機詞對最近的 0.2%～4%，
  和 SECRET 自己的影片之間一樣近 → 資料上這兩個詞在 WLASL 裡**幾乎就是同一個手勢**（同一支影片有兩個標籤），模型分不開是可預期的
- **DUSK／EVENING**：WLASL 有 1 支來源影片同時被標成兩個詞（關鍵點也相同）；詞對詞手形相近（6 百分位），位置、軌跡不特別像 → 資料上**有重疊**，但不像 SECRET／PRIVATE 那麼一致
- **MOTIVATE／PRAY、CULTURE／CANDLE**：WLASL 裡沒有共用的影片；但位置與軌跡非常接近（MOTIVATE／PRAY 詞對詞位置 2、軌跡 0.5；CULTURE／CANDLE 參考影片位置 0.5、軌跡 1）→ **動作很相似的不同詞**
- **SNOWMAN／SNOW**：沒有共用影片；手形與位置接近（詞對詞手形 0.4、位置 3），軌跡不像（95）→ 手形相同、動作不同
- **COME／GYMNASTICS**：沒有共用影片，三種距離都只是中等（9～62）→ 資料**不支持**「同一個手勢」，失敗的原因從這些特徵看不出來
- 限制：每詞只有 4～10 支 WLASL 影片；「關鍵點相同」只表示資料集裡有重複標註，不等於 ASL 本身是同一個手勢；只描述，不據此修改主要結果或任何設定

## 資料規則偏離：WLASL 參考影片截圖上傳到雲端工作區（2026-12-20 22:50，照實記錄；2026-12-21 寫）

- **發生了什麼**：Claude（雲端對話）為了檢查參考影片拼接時加上的字幕，把 **1 張 WLASL 參考影片的截圖**（寬 320 像素，**含人臉**）上傳到雲端工作區；
  發現後立刻刪除，**沒有開啟**
- **違反的規則**：CLAUDE.md「資料授權：WLASL 為 C-UDA，只限學術用途、只給專案成員；webcam 錄影有人臉。`data/`、`models/`、`outputs/` 永遠不進 git、不上傳到任何外部服務」
- **之後不再這樣做**：檢查影片或截圖內容一律在伺服器或筆電本機處理，不上傳到任何雲端工作區或外部服務；需要人看的，由組員在本機看


## E5 正式評估：執行機器登記（2026-12-21；登記時間以本節的 commit 時間為準，在正式跑評估集之前；評估集還沒被任何模型跑過）

- **執行機器**：使用者的 **MacBook Air**（`--machine macbook-air`）。理由：demo 實際用筆電的輸出（X8：筆電與伺服器的輸出不完全相同，「E5 在哪一邊跑要在跑之前寫明」）
- **模型與設定**：定版 S2 設定（2026-12-04）＝ **qwen3.5:4b**、改良 prompt（`make_sentence_v2`，英文 + 繁中）、thinking 關、temperature 0、seed 0、num_ctx 2048；
  不合 §7.1 規則重試一次，兩次都不合 → 退回詞序列（demo 的行為）。程式 `scripts/e5_run.py`（`a88fa87`），暖機只用 WANT PIZZA（不在評估集裡、不計入）
- **只跑一次**：`--final` 會先寫 `outputs/e5/STARTED_macbook-air.txt`，檔案已存在就拒絕；中斷也算跑過，要不要重跑由使用者決定並記在這裡
- **鎖定核對**：跑之前程式自動核對 `docs/llm_eval_set.csv` sha256 = `ca7ce059…`（§7.2 評估集重新鎖定）、`src/aslcv/sentence.py`（換行統一成 LF）= `82ec50d` 的版本；不同就停止
- **判分**：由**組員**照 9/28 的同一套原則判（`scripts/e5_run.py` 產生的打亂順序評分表 `judge_macbook-air.csv`，只有編號、不給 id 與題型）：
  **意思 1/0、通順度 1～5、繁中 1/0**，每格寫理由；英文跟期望英文任一版本完全相同 → 意思預填 1。評完用 `scripts/e5_score.py --machine macbook-air` 統計（Wilson 95% 區間、各題型）
- **判分細則補登記（2026-12-24 01:3x，判分開始之前；評分表已產生但還沒有人填）**：原登記只寫了「通順度 1～5」沒有定義每一級，補上：
  **5** 自然，像母語者寫的；**4** 小瑕疵（例如冠詞或介系詞不太自然），不影響理解；**3** 看得懂但明顯不自然；**2** 文法明顯錯誤；**1** 看不懂，或只是照抄詞序列。
  意思與繁中沿用 9/28 原則：照抄詞序列、主詞換人、否定消失、沒主詞的陳述句寫成命令句 → 意思 0；冠詞、單複數、時態不改變意思 → 不扣；繁中「後來」被讀成過去 → 繁中 0
- **伺服器的 dry-run**（只跑 dev 集 `docs/llm_dev_set.csv`、不碰評估集；輸出 `outputs/e5_dryrun/`）只用來確認流程，不算 E5 結果
- **伺服器 dry-run 結果**（2026-12-21 20:19，`e5_run.py --machine server-dryrun --dry-run` → `outputs/e5_dryrun/`）：鎖定核對通過（評估集 `ca7ce059…`、sentence.py `48a28e2a…`）；
  dev 20 組全部通過 §7.1、重試 0、退回 0、英文與期望完全相同 19，評分表正常產生 → 流程可用。只跑 dev 集，評估集只做 sha256 核對、沒有送進模型
  - 照實記錄：原本要讓 Ollama 只用 CPU（`CUDA_VISIBLE_DEVICES=""`），但伺服器的 Ollama 0.34.4 開著 Vulkan 後端，繞過了這個設定，
    **實際在 GPU 0（RTX 4000）上跑了約 17 秒**（3.2 GiB）；當時 GPU 0 上沒有使用者的程序，沒碰 GPU 1。跑完已卸載模型、關掉 `ollama serve`。
    之後要讓伺服器 Ollama 只用 CPU，需另外關掉 Vulkan（例如 `OLLAMA_VULKAN=0`，未驗證）
- 筆電要同步的檔案：伺服器 `outputs/e5_laptop_code/`（`scripts/e5_run.py`、`e5_score.py`、`src/aslcv/sentence.py`、`docs/llm_eval_set.csv`、`llm_dev_set.csv`、`tests/test_e5.py`，
  取自本分支），sha256 清單 `outputs/e5_laptop_code/outputs/e5_manifest.sha256`

## 依比劃者分折的交叉驗證（signer CV）：事先登記（2026-12-21，使用者要求；登記時間以本節的 commit 時間為準，在建切分與任何訓練之前）

**目的**：速度稽核的 5 折交叉驗證（`scripts/speed_cv.py`）依影片分折，同一位比劃者可能同時在訓練與測試，結果偏樂觀；這次**依比劃者分折**，估計模型對「沒見過的人」的表現。
不改任何已登記的模型、v1、v2-2000；輸出 `/home/chuyi/cv_project/outputs/signer_cv/`、模型 `/home/chuyi/cv_project/models/signer_cv/`（都不進 git）。

- **資料與切分**：與 speed_cv 相同的影片範圍（WLASL2000 中有 ≥ 2 支可用影片的詞，1,985 詞、11,873 支），
  `sklearn GroupKFold(n_splits=5, shuffle=True, random_state=0)`，group = `signer_id`；同一位比劃者的影片只會在同一折
- **模型**：與 speed_cv **完全相同**（a2d、10 個增強版本、GRU 256 + Transformer 128 各自 softmax 再平均、seed 0、不預訓練、固定 150 epoch、lr 1e-3、batch 32；
  直接呼叫 `speed_cv.run_fold`，只換切分檔與輸出位置）。輸出層 2,000 類
- **無法測的詞**：**所有影片都來自同一位比劃者的詞**，依比劃者分折時一定沒有「別人」的訓練影片 → 無法測，**列出數量、不計入**任何結果
  - 另外照實列出（本次訂定，只描述）：有 ≥ 2 位比劃者、但某一折的訓練集剛好沒有這個詞的測試影片數（那些比劃者全在同一折）；這些影片**照樣計入**（這就是「沒見過的人」會遇到的情況），另附排除它們的數字
- **主要結果**：在**同一批可測影片**上（上述「可測」的影片，兩種切分各有一次預測），比較依比劃者 vs 依影片（speed_cv 既有結果 `outputs/speed_audit/cv/base_fold*.npz`）的
  top-1、top-5：差 = 依比劃者 − 依影片，**以詞為單位 bootstrap 95% CI**（重抽詞、帶上該詞所有可測影片，2,000 次，seed 0）。只描述差有多大，不另訂判定門檻
- **次要**：依比劃者分折重算每詞 top-5 分級（≥ 80%、50–80%、< 50%）的詞數；778 個可驗證詞（`docs/v2_verifiable_words.csv`）的 top-1、top-5 與分級
- **GPU 與時間**：`nohup setsid` 佇列；GPU 0 上連續 5 分鐘沒有使用者的程序才開始一折；跑到一半使用者程序出現就停掉那一折、之後重跑；不碰 GPU 1。
  **2026-12-22 09:00** 還沒跑完的折標「未完成」並停止，已完成的照實報告（不完整時主要結果只用已完成的折、並寫明）；跑不完不影響報告（可寫成未來工作）
- 已知限制：WLASL 每位比劃者的影片數差很多（前 5 人佔 4 成以上），各折大小不均；signer_id 是資料集標註，可能有同一人不同編號的情況，無法核對

### signer CV：切分與執行紀錄（2026-12-21 20:24，在任何訓練之前；只描述切分，沒有結果）
- 程式 `scripts/signer_cv.py`（`--folds`／`--fold k`／`--summary`）、佇列 `scripts/signer_queue.py`（commit 1175b73）；佇列從 `/home/chuyi/overnight_1215_worktrees/signer`（固定在 1175b73 的 worktree）以 `nohup setsid` 在 20:24:06 啟動
- 切分（`outputs/signer_cv/folds_summary.txt`）：11,873 支、1,985 詞、78 位比劃者；每折影片 1,408／2,638／2,955／2,924／1,948 支，比劃者 16／16／16／15／15 位（各折大小不均，如登記時預期）
- **無法測的詞：0 個**（1,985 詞每個都有 ≥ 2 位比劃者；最少 2 位，有 29 詞剛好 2 位，中位數 5 位）→ 全部 11,873 支都可測
- 某一折訓練集沒有這個詞的測試影片：20 支（照樣計入，另附排除它們的數字）
- 與登記的一處執行差異（照實記錄）：speed_cv 當時 GRU 在 GPU、Transformer 在 CPU 跑（平行模式，見 `outputs/speed_audit/cv/base_fold*.json`）；這次兩個模型都在 GPU 0 跑。
  架構、超參數、seed 都相同，但 GPU 與 CPU 的浮點運算不完全一樣，訓練結果會有小差異；這個差異跟切分方式的效果混在一起，無法分開

### signer CV：結果（2026-12-21 21:40；5/5 折完成，`outputs/signer_cv/summary.txt`、`per_word.csv`）
- 執行：20:29:07 開始 fold 0，21:39:50 完成 fold 4；每折都一次跑完，**沒有被使用者程序打斷、沒有重跑、沒有失敗**；只用 GPU 0（每折約 3.3 GB），沒碰 GPU 1。
  每折訓練時間 GRU 206～411 s、Transformer 361～589 s（`outputs/signer_cv/cv/base_fold*.json`）
- **白話結論**：換成「測試的人完全沒出現在訓練集」之後，top-1 只掉約 2 個百分點，但 top-5 掉了約 9 個百分點；兩者的 95% CI 都不含 0。
  之前依影片分折的數字確實偏樂觀，偏樂觀的部分主要在「前五名有沒有包到正解」
- **主要結果**（同一批 11,873 支、1,985 詞；差 = 依比劃者 − 依影片；以詞 bootstrap 2,000 次、seed 0）

| | 依影片分折（speed_cv） | 依比劃者分折 | 差（95% CI） |
|---|---|---|---|
| top-1 | 38.5% | 36.8% | −1.7 點（−2.7～−0.8） |
| top-5 | 74.4% | 65.6% | −8.8 點（−9.8～−8.0） |
| top-1，排除 20 支「該折訓練集沒有這個詞」 | 38.6% | 36.9% | −1.7 點（−2.6～−0.7） |
| top-5，同上 | 74.5% | 65.7% | −8.8 點（−9.6～−7.9） |

- **次要：每詞 top-5 分級**（1,985 詞）：依比劃者 ≥80% 767、50–80% 720、<50% 498；依影片 ≥80% 1,040、50–80% 665、<50% 280
- **次要：778 個可驗證詞**（全部可測，5,424 支）：依比劃者 top-1 43.4%、top-5 72.1%（依影片 45.3%、80.9%）；分級 ≥80% 373、50–80% 285、<50% 120
- 事後描述（不是登記的分析，只幫助解讀）：
  - 上面登記過「GPU／CPU 差異與切分效果混在一起」。GRU 在兩次都是 GPU 訓練，單看 GRU：top-1 30.4% → 28.8%、top-5 62.4% → 54.5%，
    下降幅度與整體（ensemble）差不多，所以 top-5 的下降**看起來主要不是**裝置差異造成的（Transformer 單獨：39.0% → 37.3%、73.8% → 65.1%）
  - 各折差異大：依比劃者分折的 top-5 從 60.3%（fold 3）到 71.8%（fold 4），反映「換到哪幾位比劃者」影響很大；5 折、78 人的樣本無法判斷是哪些人的特徵造成
- 限制：78 位比劃者中少數人影片特別多，各折大小不均（1,408～2,955 支）；signer_id 是資料集標註，無法核對是否有同一人不同編號；
  CI 只反映「詞」的抽樣變異，沒有反映「比劃者」的抽樣變異（比劃者只有 78 位，真正的不確定性可能比這個 CI 更大）

## loss 曲線：事先登記（2026-12-21，使用者要求補畫報告用的 loss 曲線；登記時間以本節的 commit 時間為準，在寫程式、跑任何訓練之前）

**性質：只描述，不用來改任何設定。模型不存檔；凍結的辨識系統（部署模型、前處理、參考影片、決策規則）與 `src/aslcv/` 完全不動。**
只用 WLASL demo30，不碰 webcam（session B 是最終測試）與 MS-ASL。

### 設定（使用者 2026-12-21 選定）

- 原始規格寫「一般版預訓練、150 epoch」；核對後發現部署（`scripts/train_final.py`）是 100 epoch，150 是「不預訓練」用的設定，
  且一般版預訓練含留出折的比劃者（不同的詞）。使用者選：**100 epoch + 比劃者獨立預訓練**，與已登記的每折結果同條件
- 與 `scripts/ablation3d.py` 的 outer 完全相同：a2d、demo30、signer 5 折（`signer_folds(seed=0)`）、10 個增強版本、
  從 `models/pretrain/strict_a2d_{h256,tf128}e60/demo30_fold<k>.pt` 微調（encoder 學習率 ×0.3、100 epoch；Transformer 學習率 5e-4）、
  GRU 256 與 Transformer 128、**只跑 seed 0**、5 折都跑
- 新程式 `scripts/loss_curve.py`：不改 `models.py`，在腳本裡繼承 `TorchModel`、複製 `fit` 迴圈，訓練步驟（亂數消耗順序）不變，
  只在每個 epoch 結束時多記：
  - train loss：該 epoch 所有 batch 的平均（含 label smoothing 0.1、增強版本隨機抽、dropout 開著，即訓練實際最小化的量）
  - 留出折 loss：eval 模式、原版影片（不增強），同樣用 label smoothing 0.1（與 train loss 同定義）；另存不含 smoothing 的交叉熵
  - 留出折 top-1
  - 留出折評估在 `torch.no_grad()`、eval 模式，不消耗訓練用的亂數
- 輸出 `outputs/loss_curve/epochs.csv`（模型、折、epoch、各指標）；圖 `outputs/figures/loss_curve.png`
  （x = epoch，GRU、Transformer 兩個面板；train loss 實線、留出折 loss 虛線；5 折各一條淡線、平均一條粗線）
- 伺服器 GPU 0（先看 `nvidia-smi`）、`nice`

### 檢查（不通過就停下回報，不畫圖）

- 最後一個 epoch 的留出折 top-1 對照 `outputs/ablation3d/demo30_a2d.csv`（hidden 256）、`demo30_a2d_tf.csv`（hidden 128）的 seed 0、outer：
  - GRU 256：66.7、77.9、75.0、85.3、80.6（平均 77.1）
  - Transformer 128：71.0、72.1、75.0、85.3、86.6（平均 78.0）
- 通過條件：每折差 ≤ 1.5 點，且 5 折平均差 ≤ 1.0 點（訓練步驟相同，預期完全一致；GPU 非確定性可能造成小差異）

### 不做的事

- 不依 loss 曲線改 epoch 數、學習率或任何設定；不做 early stopping 分析的結論，只描述曲線形狀

### loss 曲線結果（2026-12-21 22:29～22:31 CST，`scripts/loss_curve.py` → `outputs/loss_curve/epochs.csv`、`outputs/figures/loss_curve.png`）

- 檢查通過：最後一個 epoch 的留出折 top-1 與登記的 seed 0 每折結果**完全相同**（GRU 256：66.7／77.9／75.0／85.3／80.6；
  Transformer 128：71.0／72.1／75.0／85.3／86.6；每折差 0.00）→ 複製的訓練迴圈與 ablation3d 一致
- 只描述（5 折平均，loss 含 label smoothing 0.1）：
  - GRU 256：第 100 epoch train loss 0.69、留出折 loss 1.37（不含 smoothing 的交叉熵 1.00）；留出折 loss 約第 30 epoch 後大致持平（第 30 epoch 1.38、最低 1.36 在第 70 epoch）
  - Transformer 128：第 100 epoch train loss 0.71、留出折 loss 1.43（交叉熵 1.01）；約第 40 epoch 後持平（第 30 epoch 1.49、最低 1.43 在第 49 epoch）
  - 兩者在持平之後留出折 loss 都沒有明顯回升；train 與留出折之間的差距（約 0.7）是換人造成的落差，不是後段過擬合
- 依登記不據此改 epoch 數或任何設定；以上「最低在第幾 epoch」只有 seed 0、每折 67～69 支測試影片，波動大，不代表該停在那裡
- 另外：同時補了報告圖 `scripts/plot_compare.py`（分類器每折比較，平均 62.7／70.0／75.8／76.9／80.5 檢查通過）、
  `scripts/plot_learning_curve.py`（學習曲線，100% 的值與 summary.txt 相同），圖在 `outputs/figures/`

## v2-MSASL 在 webcam session A 上與 v1 比較：事先登記（2026-12-23，使用者要求；登記時間以本節的 commit 時間為準，在用 v2-MSASL 預測任何 webcam 片段之前）

**問題**：加入 MS-ASL 訓練資料後（v2-MSASL），原本 30 個詞在使用者 webcam 上是變好、變差還是差不多。
v2-MSASL 從來沒在 webcam 上測過（它的登記寫「交給 v2 webcam 驗證」，但實際做的 v2 webcam 驗證是 v2-2000，見「命名對照」）。
**性質：只評估。** 不改任何模型、不重新訓練；v1（`models/final`，凍結）、`data/`、`src/aslcv/` 都不動；demo 繼續用 v1。

### 資料
- **webcam session A**（chuyi、150 段＝30 詞 × 5 段）：依「Webcam 評估的決策規則」它是驗證資料，可以分析
- 關鍵點：與 v1 主要結果相同的來源＝伺服器 mediapipe 1.0.1 從 .mp4 重抽的快取 `data/webcam_reextract/chuyi/sessionA/*.npz`（150 個都已存在；只讀，不重抽、不寫入 data/）
- **不用 session B**：它是 v1 的最終測試，依 v2-MSASL 登記不用來評估 v2

### 比較
- v1：`models/final/gru_demo30_a2d.pt`（`29da7170…`）＋ `transformer_demo30_a2d.pt`（`328dba68…`），機率平均；跑之前核對 sha256
- v2-MSASL：依 `outputs/v2_msasl/selection.json` 選定的模型＝`models/v2/msasl/gru_h256_s0_v2.pt`（`1d26e8d0…`）＋ `transformer_h128_s0_v2.pt`（`f81d31ff…`），機率平均（seed 0，與 MS-ASL test 評估相同）
- 同樣 150 段、同樣前處理（各模型檔內存的 cfg、mu、sd；兩者 cfg 相同），只換模型；兩個都**只跑一次**（`outputs/v2msasl_webcam/DONE` 存在就拒絕重跑）
- v1 的重現檢查：v1 在本次的 top-1／top-3 應等於 STATUS「session A 最終報告」的機率平均 78.0%／96.7%（同一份快取、同一模型）；不同就停下回報

### 指標與判定（在看結果之前寫死）
- 指標：top-1、top-3（機率平均）
- 配對比較：以「段」配對，差 = v2 − v1（百分點）；95% 信賴區間用**以詞為單位的 bootstrap**：30 個詞有放回抽 30 個，帶著各詞的 5 段，2,000 次，百分位法，亂數種子 0
- **判定（只看 top-1 差的區間）**，依下列順序取第一個成立的（使用者給的四個條件有重疊，例如區間 [−4, −1] 同時符合「下界 > −5」與「上界 < 0」；登記時定下先判變好、再判變差）：
  1. 下界 > 0 →「變好」
  2. 上界 < 0 →「變差」
  3. 下界 > −5 →「沒有明顯變差（可接受）」
  4. 其他 →「無法判斷」（區間太寬時寫「這個樣本量無法判斷」）
- top-3 差與區間只描述，不判定
- 另外只描述：每個詞 v1 vs v2 的 top-1 正確次數（各 5 段），列出變好、變差的詞；配對表（v2 對 v1 錯、v1 對 v2 錯的段數）

### 限制（報告要寫）
- session A 曾用來決定 v1 的部分設定（決策規則 1～3、WHAT 重錄的備案），對 v1 稍微有利
- 只有 1 位錄製者（不會手語、照參考影片模仿）、每詞 5 段；以詞 bootstrap 的區間不包含「換一個人」的變異

### 執行
- 新程式 `scripts/v2msasl_webcam.py`（重用 `webcam_eval.py` 的 `load_model`、`softmax`）；只用 CPU（`CUDA_VISIBLE_DEVICES=""`）、`nice -n 19`
- 輸出 `outputs/v2msasl_webcam/`（逐段 `clips.csv`、逐詞 `words.csv`、`summary.txt`；不進 git）；結果寫回本節

### 結果（2026-12-23 23:53:38，`scripts/v2msasl_webcam.py`（`e2e31fa`）→ `outputs/v2msasl_webcam/summary.txt`、`clips.csv`、`words.csv`）

- 照實記錄：23:53:25 第一次執行時，這份 clone 沒有 `models/v2` 的連結（cloud_setup 只連 `final`、`pretrain`），在列印 v2 模型 sha256 時就停了；
  當時 v1 檢查已過、**還沒上鎖、沒有用 v2 預測任何片段**、輸出資料夾是空的。補上連結 `models/v2 → /home/chuyi/cv_project/models/v2`（gitignore，只讀）後 23:53:38 執行，這是唯一一次完整執行
- 正式執行前的試跑：以 v1 代替 v2、輸出到暫存區，確認流程；沒有用 v2 預測任何 webcam 片段
- 檢查通過：v1 sha256 = 凍結點；v1 重現 top-1 78.0%、top-3 96.7%，與「session A 最終報告」相同
- v2-MSASL 模型：`gru_h256_s0_v2.pt`（`1d26e8d0…`）＋ `transformer_h128_s0_v2.pt`（`f81d31ff…`），機率平均

| 機率平均（150 段） | v1（凍結） | v2-MSASL | v2 − v1 | 以詞 bootstrap 95% 區間 | 配對（v2 對 v1 錯／v1 對 v2 錯） |
|---|---|---|---|---|---|
| top-1 | 78.0%（117） | **84.7%（127）** | **+6.7 點** | [+2.0, +11.3] | 11 段／1 段 |
| top-3 | 96.7%（145） | 98.0%（147） | +1.3 點 | [−1.3, +4.0] | 3 段／1 段 |

- **判定（登記規則，top-1）：區間 [+2.0, +11.3]，下界 > 0 →「變好」**；top-3 只描述（區間含 0）
- 逐詞 top-1（各 5 段，v1 → v2；只描述）：變好 9 個詞——DOCTOR 3→5、DOG 0→2、FAMILY 4→5、GO 4→5、LIKE 4→5、NEED 1→2、PIZZA 0→1、TELL 3→4、WHO 1→2；
  變差 1 個——APPLE 3→2（v2 有 3 段 APPLE→YES）；其餘 20 詞不變。單一詞只有 5 段，逐詞的差異這個樣本量無法判斷
- v2 仍常錯的：DOG→CANDY 3、LATER→DRINK 3、PIZZA→NO 3、WHO→CANDY 3、APPLE→YES 3；LATER 的 top-3 由 4 降為 3
- 解讀與限制（報告要寫）：
  - 只有 1 位錄製者（不會手語、照參考影片模仿）、每詞 5 段；bootstrap 只對「換一組詞」，**不包含「換一個人」**，不能說換人也會變好
  - session A 曾用來決定 v1 的部分設定，對 v1 稍微有利；在這個條件下 v2 仍較高
  - session B（v1 的最終測試）沒有用；v2 若要正式取代 v1，需要新的、沒用過的 webcam 資料（例如其他組員）
  - 依 v2-MSASL 登記，demo 繼續用 v1；是否改用 v2 由使用者另外決定
