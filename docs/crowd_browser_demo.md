# 手機錄製網頁：在自己電腦上展示（可交給瀏覽器版 Claude 操作）

2026-12-22；2026-12-23 依實測改寫第一、二段並補實測紀錄（見第五段）。網頁介紹見 [`crowd_summary.md`](crowd_summary.md)。這份說明讓你在**自己的電腦**跑網頁，再讓對話式 Claude（Claude in Chrome 等瀏覽器工具）幫你操作與截圖。

## 先知道

- 瀏覽器版 Claude 跑在你的電腦上，所以網頁伺服器也要開在**你的電腦**（`127.0.0.1`），它才連得到；不需要動 cguhpc2
- 「錄影並上傳」在電腦上會開**選檔視窗**（不是鏡頭）。Claude 不點這個按鈕，而是用 Claude in Chrome 的 `file_upload` 直接把影片放進上傳欄位，所以**不必你選檔**；但影片要先**附加到 Claude 對話**（會上傳到 Anthropic，單次 3.8 MB 以內），有人臉的影片請先想清楚。不想上傳影片的話，改用第二段最後的「自己選檔版」
- 網址用 **`http://localhost:8765/?t=demo`**：`file_upload` 不接受 `127.0.0.1` 這種 IP 寫法，兩者連到的是同一個伺服器
- 資料只存在你電腦的 `data/crowd/`；影片在瀏覽器裡處理，伺服器（你的電腦）只收到關鍵點
- 示範用影片：**用你自己錄的一小段**（例如手機錄 2～3 秒、比一個詞，傳到電腦）。不要用 WLASL、MS-ASL 的影片，也不要用別人的影片

## 一、你要先做的（約 10 分鐘，只做一次）

1. 安裝 Python 3.10 以上（Windows 從 python.org 安裝時勾選「Add to PATH」）
2. 取得程式（擇一）：`git clone https://github.com/chlono17/cv_project.git`，或在 GitHub 網頁 Code → Download ZIP 後解壓縮
3. 在專案資料夾開終端機，安裝套件：
   ```
   python -m pip install numpy pandas scikit-learn
   ```
4. 啟動網頁伺服器（固定通行碼方便操作）。Windows 也可以直接雙擊 `scripts/start_crowd_demo.bat`（會一併檢查並安裝第 3 步的套件）：
   ```
   python scripts/crowd_server.py --token demo
   ```
   看到「錄製網頁：http://127.0.0.1:8765/?t=demo」就成功了（給 Claude 操作時改開 `localhost` 那個網址，同一個伺服器）；**這個終端機視窗不要關**
5. 自己先用瀏覽器打開 `http://localhost:8765/?t=demo` 確認看得到「ASL 手語錄製（試辦版）」；第一次會下載辨識模型，約 10～30 秒
6. 準備好示範影片（見上方），**附加到 Claude 對話**；並在對話裡寫明「可以幫我勾同意」（勾選同意需要你明確授權）
7. 在 Chrome 安裝並登入 Claude 擴充功能（Claude in Chrome），讓它連上同一個帳號

需要網路：網頁會從 cdn.jsdelivr.net 下載 MediaPipe 程式。Windows 防火牆若跳出詢問，因為只聽 127.0.0.1，選「取消」也可以。

## 二、貼給瀏覽器版 Claude 的 prompt

```text
請用 Claude in Chrome 幫我操作一個本機的網頁並截圖，這是我們期末專題的「手語錄製（試辦）」網頁，伺服器已經在我的電腦上跑起來了。示範影片我已附加在這個對話，可以幫我勾同意。

1. 開新分頁，打開 http://localhost:8765/?t=demo（不要用 127.0.0.1，file_upload 不接受 IP 網址）
2. 等下方狀態框出現「準備好了」（第一次載入模型可能要 10～30 秒）。如果出現「✗ 通行碼錯誤」或打不開，停下來告訴我
3. 在「你的代號」填 demo01，勾選同意，在「要比的詞」選 WANT，然後截圖（截圖 1：準備好）
4. 不要點「錄影並上傳」按鈕（會開系統選檔視窗）。用 read_page 或 find 找到「錄影並上傳」的檔案欄位（input type=file），用 file_upload 把我附加的影片放進去，origin 填 http://localhost:8765
5. 觀察狀態框：出現「分析中…」時截圖（截圖 2），出現「✓ 已收到」或「✗」時再截圖（截圖 3），並把狀態框的文字原文告訴我
6. 不要改網址、不要按其他按鈕、不要提交任何其他資料；結束後關掉你開的分頁
```

**自己選檔版**（不想把影片傳給 Claude 時）：把第 4 步換成「告訴我『可以選檔了』，等我回覆；選檔由我自己在選檔視窗操作，你不要碰」，第 5 步改成「我回覆後再觀察狀態框」。開頭那句「示範影片我已附加在這個對話」也拿掉。

## 三、展示「人工審核」（你自己在終端機做，選做）

**Windows 最簡單**：雙擊 `scripts/review_crowd_windows.bat`（展示包裡叫 `review_windows.bat`，同一個工具）。它會列出待審片段 → 你輸入 id → 畫出骨架 GIF 並打開 →
輸入 `a` 核准、`r` 退回（要填代號，退回再填原因），或直接按 Enter 先不決定。缺 matplotlib、pillow 會自動安裝。

其他系統，或想自己打指令：另開一個終端機，在專案資料夾：

```
python scripts/crowd_review.py list
python scripts/crowd_review.py approve <上一行列出的 id> --reviewer 你的名字
python scripts/crowd_review.py list --state approved
```

`render <id>` 會畫骨架動畫（需要 `python -m pip install matplotlib pillow`）；那是關鍵點的視覺化，**不要放進報告或簡報**（資料規則：報告不放關鍵點）。

## 四、常見問題

| 狀況 | 處理 |
|---|---|
| 狀態一直停在「載入辨識模型中」 | 檢查網路（要能連 cdn.jsdelivr.net）；重新整理頁面 |
| 「只有 X% 的幀看到手」 | 影片裡雙手要在畫面內、光線要夠；換一段影片 |
| 「影片太長」 | 每段最長 20 秒，一段只比一個詞 |
| 分析很慢 | 電腦沒有顯示卡加速時會慢（2 秒影片可能要 1 分鐘左右），等它跑完 |
| 結束 | 回到跑伺服器的終端機按 Ctrl+C；示範資料在 `data/crowd/`，不需要可以整個刪掉 |

## 五、實測紀錄（2026-12-23，Windows 桌機＋Claude in Chrome）

使用者要求「讓 Claude 自己操作全部流程」，在使用者的 Windows 桌機實際跑了一次。結論：**網頁、伺服器、上傳、瀏覽器端分析、錯誤提示整條流程都能跑通，而且不需要人手選檔**；但這次用的是沒有手的合成影片，所以結果是 ✗，伺服器沒有收到任何資料。

| 步驟 | 誰做 | 結果 |
|---|---|---|
| 下載程式、啟動伺服器 | 使用者雙擊 `scripts/start_crowd_demo.bat`（見下方說明） | 伺服器在 127.0.0.1:8765 正常回應，模型檔能下載 |
| 開網頁、填代號 demo01、勾同意、選 WANT | Claude（Claude in Chrome） | 狀態框「準備好了：選詞 → 按「錄影並上傳」。」 |
| 選檔上傳 | Claude（擴充功能的 `file_upload` 直接把檔案放進 `<input type=file>`，**不會開作業系統的選檔視窗**） | 成功 |
| 分析 | 瀏覽器（MediaPipe） | 狀態框「分析中… 30/90 幀（影片不會上傳）」 |
| 結果 | — | 狀態框原文「✗ 只有 0% 的幀看到手，請讓雙手留在畫面內重錄」 |
| 人工審核（第三段） | 未做 | 沒有被收下的資料可審 |

測試影片：Claude 自己產生的 3 秒合成影片（藍底上兩個膚色方塊左右移動，沒有任何人），依第一段的規定**沒有**用 WLASL、MS-ASL 或別人的影片。0% 是預期結果：MediaPipe 本來就不會把方塊當成手。要看到「✓ 已收到」，仍需要使用者自己錄的真實影片。

### 這次發現、與原本說明不同的地方（第 1、2 點已於 2026-12-23 改寫進第一、二段）

1. **選檔可以不靠人**：第一段說「選檔這一步要你自己選」，那是指點按鈕會開系統視窗的情況。Claude in Chrome 的 `file_upload` 可以直接把檔案放進上傳欄位（單次上限 3.8 MB），所以第二段 prompt 的第 4 步改成由 Claude 上傳（原本是「告訴我可以選檔了、由我自己選」，保留為「自己選檔版」）。代價是影片要先附加到 Claude 對話（會上傳到 Anthropic），有人臉的影片要先想清楚
2. **網址要用 `localhost`**：`file_upload` 不接受 IP 位址當網址來源，用 `http://127.0.0.1:8765/?t=demo` 會被拒；改開 **`http://localhost:8765/?t=demo`** 就可以，連到的是同一個伺服器
3. **終端機仍要人做**：Claude 的電腦操作對終端機（PowerShell、Anaconda Prompt、cmd）只能點、不能打字，所以啟動伺服器與第三段的 `crowd_review.py` 不能由 Claude 代打。改成給一個雙擊就能啟動的 `scripts/start_crowd_demo.bat`
4. **權限確認要人按**：Chrome 擴充功能第一次操作網站、勾選同意這類動作，都需要使用者在對話或擴充功能裡明確允許

### `scripts/start_crowd_demo.bat`（Windows）

在專案資料夾雙擊即可：優先用 `%USERPROFILE%\anaconda3\python.exe`，找不到才用 PATH 上的 `python`；缺 numpy／pandas／scikit-learn／matplotlib／pillow 才安裝（matplotlib、pillow 是第三段 `render` 畫 GIF 要用的）；再用通行碼 `demo` 啟動 `crowd_server.py`。黑色視窗不要關，結束按 Ctrl+C。
