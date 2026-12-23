# ASL 手語錄製網頁（試辦版）：組員用說明

> **這份在 repo 裡的角色（2026-12-23）**：這是 `asl_crowd_demo.zip`（給組員的最小可執行包）裡的 `README.md` 原文，放在 repo 方便改版同步。
> 打包內容：`scripts/crowd_server.py`、`scripts/crowd_review.py`、`web/crowd/`、`models/mediapipe/*.task`、
> `src/aslcv/{crowd,data,augment,preprocess}.py`（＋空的 `__init__.py`）、`tests/test_crowd.py`，加上三個 bat／command 檔：
> 包裡的 `start_windows.bat` 對應 repo 的 `scripts/start_crowd_demo.bat`（包裡的版本直接在包的根目錄執行）；`review_windows.bat` 對應 `scripts/review_crowd_windows.bat`；`start_mac.command` 只在包裡。
> 不含 `data/`、`outputs/`、`models/final`、`models/pretrain`、`crowd_train.py`。改這份文件時，重新打包的 zip 也要一起換掉。

電腦視覺期末專題「基於關鍵點的 ASL 孤立詞辨識」的**補充資料蒐集網頁**。
同學用手機打開網頁、比一個詞錄一段影片；手機瀏覽器自己把影片轉成骨架座標，**只把座標上傳**，影片不會離開手機。
收到的片段要經組員**人工審核**，核准的才可能用來訓練「候選模型」。

> 這份是從專題 repo（`chlono17/cv_project`，master）抽出的**最小可執行包**，只含錄製、上傳與審核需要的檔案。
> 完整規則以 repo 的 `STATUS.md`「手機錄製試辦版：事先登記」為準；更完整的說明見 repo 的 `docs/crowd_guide.md`、`docs/crowd_summary.md`、`docs/crowd_browser_demo.md`。

---

## 先讀：使用規則

1. **只給專題成員與受邀同學用**。帶通行碼的連結不要貼到公開群組或網路上
2. 代號**不要用真名**；錄的人必須在網頁上自己勾選同意
3. 收到的資料（`data/crowd/`）和審核 GIF（`outputs/`）**不進 git、不傳到雲端硬碟、LINE 群組、AI 對話或任何外部服務**；收完交給負責同步到 cguhpc2 的組員（用 rsync／scp，不要加 `--delete`；不會連線就用隨身碟或當面複製）
4. 收到的資料**不能**拿來修改凍結的辨識系統，也不用於任何已登記的評估；訓練出的模型只是候選模型，不取代 `models/final/`
5. 有人告知代號要求刪除，就把他的資料刪掉（見最後一段）
6. 骨架動畫（審核用的 GIF）**不要放進報告或簡報**
7. 示範用影片請用**自己錄的**，不要用 WLASL、MS-ASL 或別人的影片

---

## 包內容

| 路徑 | 用途 |
|---|---|
| `start_windows.bat` | Windows：雙擊啟動伺服器（通行碼 `demo`，只給本機） |
| `start_mac.command` | macOS：雙擊啟動伺服器（Linux 用 `bash start_mac.command`） |
| `review_windows.bat` | Windows：雙擊審核（列出待審 → 輸入 id → 打開骨架 GIF → 核准或退回） |
| `scripts/crowd_server.py` | 伺服器：提供網頁、接收上傳、存成待審（只用 Python 內建套件） |
| `scripts/crowd_review.py` | 審核工具：list／render／approve／reject |
| `web/crowd/` | 錄製網頁（`index.html`、`app.js`） |
| `models/mediapipe/*.task` | MediaPipe 手部、姿勢模型（Google，Apache 2.0），網頁從伺服器下載這兩個檔 |
| `src/aslcv/` | 上傳檢查與存檔（`crowd.py`）及其相依程式 |
| `tests/test_crowd.py` | 自我檢查：`python tests/test_crowd.py` 四項都 `ok` 就代表環境沒問題 |

執行後會多出 `data/crowd/`（收到的資料）與 `outputs/crowd/review/`（審核 GIF），這兩個資料夾**不要分享出去**。

---

## 快速開始（自己電腦上試，約 5 分鐘）

需要：Python 3.10 以上（建議 Anaconda，已內建 numpy、pandas、matplotlib），以及能連 `cdn.jsdelivr.net` 的網路（網頁要下載 MediaPipe 程式）。

1. 解壓縮，記住資料夾位置
2. 啟動伺服器：
   - **Windows**：雙擊 `start_windows.bat`
   - **macOS**：雙擊 `start_mac.command`（第一次若被擋：右鍵 → 打開；或在終端機執行 `bash start_mac.command`）
   - **手動**：在資料夾裡執行
     ```
     python -m pip install numpy pandas scikit-learn matplotlib pillow
     python scripts/crowd_server.py --token demo
     ```
3. 看到「錄製網頁：http://127.0.0.1:8765/?t=demo」就成功了，**這個視窗不要關**
4. 用瀏覽器打開 **http://localhost:8765/?t=demo**（與 127.0.0.1 是同一個），出現「ASL 手語錄製（試辦版）」；第一次會下載辨識模型，約 10～30 秒，等到狀態框顯示「準備好了」
5. 結束：回到伺服器視窗按 Ctrl+C

在電腦上「錄影並上傳」會開**選檔視窗**（不是鏡頭），選一段自己錄好的 2～3 秒影片即可。

---

## 給手機錄（正式使用）

手機要能連到你的電腦，所以**手機和電腦連同一個 Wi-Fi**，伺服器改成聽所有網路介面：

```
python scripts/crowd_server.py --host 0.0.0.0
```

- 終端機印出 `http://<伺服器 IP>:8765/?t=<通行碼>`；把 `<伺服器 IP>` 換成電腦的**區網 IP**
  （Windows：`ipconfig` 看「IPv4 位址」；macOS：系統設定 → Wi-Fi → 詳細資訊），例如 `http://192.168.1.23:8765/?t=Ab3xYz...`
- 不加 `--token` 時通行碼每次啟動都會換；要固定就加 `--token <自訂>`
- Windows 防火牆跳出詢問時，要允許「私人網路」，手機才連得到
- **不要在 cguhpc2 上開 `--host 0.0.0.0`**：它有公開 IP，等於整個網路都連得到，要先經 chuYi 同意
- 傳輸是 HTTP（不加密），所以只在可信任的 Wi-Fi 使用

### 手機上的步驟

1. 打開連結，等狀態框出現「準備好了」
2. 填代號（英數字、底線、減號，最多 32 字，不用真名），勾選同意
3. 選要比的詞（DEMO30 的 30 個詞），畫面會大字顯示該詞
4. 按「錄影並上傳」→ 手機相機錄一段：**一段只比一個詞**、前後各停一下、上半身與雙手都在畫面內、光線夠、最長 20 秒
5. 手機會顯示「分析中… X/Y 幀（影片不會上傳）」，分析完自動上傳
6. 看到「✓ 已收到「WANT」：N 幀，P% 看到手」就可以選下一個詞繼續錄

代號、同意與選的詞會記在手機瀏覽器裡，下次打開自動帶入。

---

## 上傳時實際發生什麼

| # | 在哪裡 | 做什麼 | 失敗時的訊息 |
|---|---|---|---|
| 1 | 手機 | 用網址的通行碼向伺服器要詞表，載入 MediaPipe（能用 GPU 就用） | 「通行碼錯誤或過期」 |
| 2 | 手機 | 檢查同意、代號格式、影片 ≤ 20 秒 | 「請先勾選同意」等 |
| 3 | 手機 | 每秒取 30 幀，抽左右手各 21 點、身體 33 點的座標 | — |
| 4 | 手機 | 看到手的幀 < 20% 就不上傳 | 「只有 X% 的幀看到手…」 |
| 5 | 手機 → 伺服器 | `POST /api/upload`，只送座標＋代號＋詞＋同意（JSON，**沒有影片**） | — |
| 6 | 伺服器 | 再檢查一次：通行碼、大小 ≤ 5 MB、形狀、代號、詞表、幀數 10～600、看到手 ≥ 20% | 具體原因 |
| 7 | 伺服器 | 存到 `data/crowd/pending/<id>.npz`（座標）與 `<id>.json`（代號、詞、幀數、時間） | — |

---

## 審核（負責審核的組員）

**Windows 最簡單**：伺服器可以先關掉，雙擊 `review_windows.bat`，照畫面提示輸入 id、看 GIF、輸入 `a`（核准）或 `r`（退回）。

手動指令（在資料夾裡另開一個終端機）：

```
python scripts/crowd_review.py list                                   # 列出待審
python scripts/crowd_review.py render <id>                            # 畫骨架 GIF → outputs/crowd/review/<id>.gif
python scripts/crowd_review.py approve <id> --reviewer 你的名字
python scripts/crowd_review.py reject  <id> --reviewer 你的名字 --reason "原因"
python scripts/crowd_review.py list --state approved                  # 看已核准的
```

- `render` 需要 matplotlib 與 pillow（啟動檔會自動檢查安裝）。出現 `No module named 'matplotlib'` 代表用到的不是 Anaconda 那支 Python：
  Windows PowerShell 改用 `& "$HOME\anaconda3\python.exe" scripts\crowd_review.py ...`，或先 `python -m pip install matplotlib pillow`。這個包**沒有參考影片**，所以 GIF 只會畫錄製者的骨架；
  要和參考影片並排比對，請在有 `data/reference/` 的環境（cguhpc2）執行
- 核准：比的是選定的詞、和參考影片同一種比法、起訖都在片段內
- 退回（要寫原因）：比成別的詞或明顯不同比法、只比一半、手大多出框或被擋、一段比了多個詞
- 看 GIF 時順便檢查：比動作的手在錄影時的同一側（前鏡頭可能左右相反）、手指線條連續、肩膀那條灰線一直都在（特徵用肩膀對齊）
- 我們都不是手語使用者，審核只能判斷「和參考影片像不像」，不能判斷是否為正確的 ASL
- 審核紀錄存在 `data/crowd/review_log.csv`；核准／退回的檔案會從 `pending/` 移到 `approved/`／`rejected/`

訓練候選模型（`crowd_train.py`）需要預訓練模型與資料，**只能在 cguhpc2 的完整 repo 執行**，不在這個包裡。

---

## 選用：讓 Claude 代為操作（展示用）

伺服器啟動後，可以讓 Claude 透過 Chrome 擴充功能（Claude in Chrome）開網頁、填表、上傳、截圖。步驟與要貼給 Claude 的 prompt 見 repo 的 `docs/crowd_browser_demo.md`。重點：

- 網址要用 **`http://localhost:8765/?t=demo`**（Claude 的上傳工具不接受 `127.0.0.1`）
- 影片要附加到 Claude 對話（會上傳到 Anthropic，3.8 MB 以內），有人臉的影片請先想清楚；不想上傳就自己選檔
- 啟動伺服器、審核指令仍要自己在終端機做

---

## 常見問題

| 狀況 | 處理 |
|---|---|
| 一直停在「載入辨識模型中」 | 確認能連 cdn.jsdelivr.net；重新整理頁面 |
| 「通行碼錯誤或過期」 | 伺服器重開過且沒有固定 `--token`，通行碼已換；用新印出的連結 |
| 手機打不開網頁 | 手機與電腦是否同一個 Wi-Fi、是否用 `--host 0.0.0.0`、IP 是否正確、防火牆是否允許 |
| 「只有 X% 的幀看到手」 | 雙手要在畫面內、光線要夠，重錄 |
| 「影片太長」 | 每段最長 20 秒，一段只比一個詞 |
| 分析很慢 | 沒有 GPU 加速時會慢（2 秒影片在電腦上可能要 45～60 秒），等它跑完 |
| 自我檢查 | `python tests/test_crowd.py`，四項都 `ok` |

## 刪除某人的資料

對方告知代號後，刪掉 `data/crowd/pending/`、`approved/`、`rejected/` 底下**檔名含該代號**的 `.npz` 與 `.json`，
並請負責 repo 的組員在 STATUS.md 記一筆（只寫代號，不寫其他個資）。

## 已知限制（照實）

- **2026-12-23 第一次真實測試**：用手機前鏡頭錄的 PIZZA（2.8 秒，裁成直式、轉 H.264）在 Windows 桌機的 Chrome 上傳：84 幀、100% 看到手，成功存進 `pending/`；
  在 Windows 上 `list`、`render` 都跑通（`render` 一開始因為缺 matplotlib 失敗，已補進啟動檔）。審核者目視覺得可以，但只有 1 段，還不能說流程穩定
- **還沒在手機瀏覽器裡直接錄過**：手機上的處理速度未知；前鏡頭是否左右相反只靠 1 段目視，還沒有逐幀確認
- 審核 GIF 在這個包裡沒有參考影片可並排；Windows 上 `approve`／`reject` 只在單元測試與雲端測試跑過
- 手機版與伺服器版抽出的關鍵點只比對過 2 支影片，樣本很小
- 收集的人少時，資料量不足以擴充新詞；目前只收 DEMO30 的 30 個詞
