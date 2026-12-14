# 筆電作業步驟：錄控制手勢（G1）、demo 實測（X7）、延遲與記憶體（X8）

依據 STATUS.md 三節登記：「X3 控制手勢錄製計畫（G1）：修訂登記」「A1 擴充：一步／兩步確認、握拳、X1／X2／X5／X7／X8：事先登記」。
本說明 2026-12-03 改版：鏡頭用**筆電內建鏡頭 `--camera 1`**（G1 錄完後更正：登記時誤寫成 0）、手勢 7 種 × 20 次、idle 另開 session `G1idle`、
demo 實測改成一步／兩步比較並自動記錄。

大約 **1.5 小時**（推測）：準備 10 分鐘、錄手勢 35 分鐘、idle 5 分鐘、demo 實測 30 分鐘、延遲與記憶體 10 分鐘。

資料角色（錄之前就定下）：
- G1、G1idle = **dev**：可以看結果、調整手勢門檻（調整要在 STATUS.md 記成事後變更）
- 門檻定案之後，**另外再錄 G2 = 測試**，只評估、不調整（和 webcam session A / B 的分法一樣）
- 影片有人臉：只放在 `data/`，不進 git、不上傳任何外部服務

---

## 0. 準備（只要做一次）

**① 讓伺服器那份 repo 換到這個分支**（筆電是從伺服器的 `~/cv_project` 複製程式）：

```bash
ssh at 'cd ~/cv_project && git fetch origin && git checkout claude/gesture-g1-plan && git pull --ff-only'
```

**② 在筆電上更新程式**（筆電不是 git repo；不加 `--delete`）：

```bash
cd ~/cv_project && rsync -av at:cv_project/src at:cv_project/scripts at:cv_project/docs at:cv_project/STATUS.md ./
```

**③ 啟用環境、自我檢查**（會開一下攝影機）：

```bash
conda activate aslcv
```

```bash
python scripts/webcam_record.py --self-check --camera 1
```

全部 `[OK]` 再往下。

**④ 確認還沒有舊的 G1**：`data/webcam/chuyi/sessionG1/` 不能存在（裡面若有舊的 `order.csv`，會沿用舊的 6 種 × 10 次順序）。

**⑤ 場地**：筆電內建鏡頭、平常 demo 的位置與光線；上半身與雙手都在畫面裡。

---

## 1. 錄控制手勢 G1（7 種 × 20 次，約 35 分鐘）

```bash
python scripts/webcam_record.py --signer chuyi --session G1 --words one two three thumb wave prayer fist --reps 20 --no-reference --camera 1
```

工具會把 7 種手勢每一輪打亂順序，畫面上方顯示 `round k/20`。每一段的做法：

1. 畫面出現大字（例如 `TWO`）→ **手先放下**，按空白鍵開始
2. 舉手、做手勢、**停住約 1.5 秒**（搖手：左右揮約 2 秒、2~3 個來回；握拳：停住約 2 秒）
3. 手放下，再按一次空白鍵結束

| 畫面的字 | 手勢 |
|---|---|
| ONE | 只伸食指 |
| TWO | 伸食指＋中指，拇指收起 |
| THREE | 你習慣的 3 就好（食中無名，或 ASL 的拇指食中）；**整場固定用同一種** |
| THUMB | 握拳、拇指朝上（比讚） |
| WAVE | 張開手掌左右揮 |
| PRAYER | 雙手合掌，指尖朝上，在胸前 |
| FIST | 握拳，五指都彎、拇指收在外面（不要翹起來） |

握拳先錄起來；要不要真的用「握拳刪除上一個詞」之後再決定，不用就不使用這些片段。

**每一輪換一點條件**（看畫面上的 round）：

| round | 條件 |
|---|---|
| 1~12 | 平常的位置與慣用手 |
| 13~16 | 往後坐約 30~50 公分（離鏡頭遠一點） |
| 17~20 | 換另一隻手（PRAYER 照常雙手） |

按鍵：`r` = 剛剛那段不算、重錄；`n` = 跳過；`q` = 離開（已錄的保留，下次同一個指令會從中斷處繼續）。
短於 1 秒或幾乎沒偵測到手的片段會被拒，照提示重錄就好。140 段很長，中間可以 `q` 休息再接著錄。

---

## 2. 錄「不是手勢的日常動作」G1idle（10 段，約 5 分鐘）

用來量：等待確認時，比劃者的自然動作會不會被誤當成手勢。**一定要用另一個 session `G1idle`**（同一個 session 會沿用手勢的順序檔，錄不到 idle）。

```bash
python scripts/webcam_record.py --signer chuyi --session G1idle --words idle --reps 10 --no-reference --camera 1
```

每段約 **5 秒**，手要在畫面裡（完全沒手的片段會被拒），每段做一種、不要做任何控制手勢：

| round | 動作 |
|---|---|
| 1 | 抓臉或摸下巴 |
| 2 | 撥頭髮 |
| 3 | 推眼鏡或摸耳朵 |
| 4 | 指螢幕上的字 |
| 5 | 雙手放在桌上、身體前面不動 |
| 6 | 邊講話邊自然比手畫腳 |
| 7 | 手放下再舉起來伸懶腰 |
| 8 | 喝水（拿杯子） |
| 9 | 雙手交握放在胸前 |
| 10 | 揉眼睛 |

---

## 3. 存檔與同步

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1
```

```bash
python scripts/extract_webcam_local.py --signer chuyi --session G1idle
```

```bash
bash scripts/sync_webcam_to_server.sh
```

檔案會在 `data/webcam/chuyi/sessionG1/`、`sessionG1idle/`。同步完跟 Claude 說一聲，伺服器會用 mediapipe 1.0.1 重抽關鍵點再評估。

---

## 4. demo 實測：一步 vs 兩步（X7，20 次，約 30 分鐘）

開始／結束比詞用**空白鍵**；確認、重比、刪除、送出都用**手勢**（除了空白鍵，盡量不碰鍵盤）。

- 一步（`--steps 1`）：舉 1/2/3 根手指 = 直接確認第 1/2/3 名；比讚 = 確認第 1 名
- 兩步（`--steps 2`）：舉 1/2/3 根手指 = 框起來；比讚 = 確認框起來的（沒框 = 第 1 名）
- 兩種都一樣：**雙手食指交叉 = 都不對、重比**（搖手、`r` 鍵照常可用）；詞與詞之間雙手合掌 = 送出
- 兩種模式都加 `--fist`（握拳刪除，D1）與 `--cross`（交叉重比；12/14 補登記，因為搖手在 G1L 只認出 1/10）
- 門檻要是 12/14 定案的版本（`gesture.py` 的 `CURL = 1.3`），筆電同步前先確認

**目標是最後送出的詞序列正確**：辨識錯了就用手指選、交叉（或搖手）重比，或握拳刪掉再比。

**建議用引導程式**（12/14 補登記）：先練習，再逐次跑；指令、順序與下面完全相同，每次開 demo 前會說明一步／兩步的操作並播放要比的詞的參考影片，結束後問備註（存到 `outputs/x7/notes.csv`）。

```bash
python scripts/x7_run.py --practice   # 練習階段：9 個詞的參考影片，照著比幾次（不記錄）
python scripts/x7_run.py              # 正式：從還沒做的那一次開始；中途按 q 可暫停，下次接著做
python scripts/x7_run.py --dry-run    # 看 20 次的指令與進度
python scripts/x7_run.py --redo 05    # 某一次當掉要重跑（舊檔改名保留）
```

不用引導程式時照下面手動跑。

開始前確認：`ls outputs/x7/` 裡只有 `practice_` 開頭的舊練習檔，沒有 `run01_*`（12/10 的 run01 算練習，X7 從 run01 重新開始）。

每次一個指令（`<N>` 是 01～20 的流水號；`<句子>` 換成要比的句子）：

```bash
python scripts/demo.py --gestures --steps 1 --fist --cross --camera 1 --log outputs/x7/run<N>_step1.csv --target "<句子>"
```

```bash
python scripts/demo.py --gestures --steps 2 --fist --cross --camera 1 --log outputs/x7/run<N>_step2.csv --target "<句子>"
```

每次比完、合掌送出後按 `q` 離開。順序照下表：

| 流水號 | 句子 | 模式 | | 流水號 | 句子 | 模式 |
|---|---|---|---|---|---|---|
| 01 | WANT PIZZA | 一步 | | 11 | WANT PIZZA | 兩步 |
| 02 | WANT PIZZA | 兩步 | | 12 | WANT PIZZA | 一步 |
| 03 | WHAT WANT | 一步 | | 13 | WHAT WANT | 兩步 |
| 04 | WHAT WANT | 兩步 | | 14 | WHAT WANT | 一步 |
| 05 | WANT COMPUTER | 一步 | | 15 | WANT COMPUTER | 兩步 |
| 06 | WANT COMPUTER | 兩步 | | 16 | WANT COMPUTER | 一步 |
| 07 | MOTHER LIKE PIZZA | 一步 | | 17 | MOTHER LIKE PIZZA | 兩步 |
| 08 | MOTHER LIKE PIZZA | 兩步 | | 18 | MOTHER LIKE PIZZA | 一步 |
| 09 | WHO GO SCHOOL | 一步 | | 19 | WHO GO SCHOOL | 兩步 |
| 10 | WHO GO SCHOOL | 兩步 | | 20 | WHO GO SCHOOL | 一步 |

記錄檔會自動寫入時間、前三名、每個手勢動作與最後送出的詞序列；另外只需手記「沒做卻觸發了什麼」「做了沒反應」，寫在備註傳給 Claude。
Ollama 沒開也可以，畫面會直接顯示詞序列（`[LLM unavailable] ...`），不影響這個實驗。

同步記錄檔：

```bash
rsync -av outputs/x7 at:cv_project/outputs/
```

---

## 5. 延遲與記憶體（X8，用 Ollama，約 10 分鐘）

LLM 延遲（qwen3.5:4b、改良 prompt；第一次要先 `ollama pull qwen3.5:4b`）：

```bash
python scripts/bench_llm.py --model qwen3.5:4b --prompt improved --think off --dev --tag air
```

辨識與 MediaPipe 的延遲：

```bash
python scripts/bench_latency.py --video data/reference/want.mp4
```

記憶體：開著 demo（另一個終端機執行 `python scripts/demo.py --gestures --camera 1`，Ollama 也載入 qwen3.5:4b）時，看前 10 名的記憶體用量：

```bash
top -l 1 -o mem -n 10
```

把三個指令的輸出傳給 Claude。

---

## 注意

- 錄的過程中**不要**看結果再改比法；有問題寫在備註，之後一起看
- 如果某種手勢一直被拒或一直認不出，照樣錄完、在備註寫下來就好，不要現場自己調整比法去「迎合」程式
- `data/webcam/chuyi/sessionG1*/` 只在筆電與伺服器之間用 `sync_webcam_to_server.sh` 搬，不要用其他方式傳

---

## 7. 補錄雙手食指交叉 G1c（20 段，約 3 分鐘；登記見 STATUS.md「雙手食指交叉 ✖ = 重比」）

```bash
python scripts/webcam_record.py --signer chuyi --session G1c --words cross --reps 20 --no-reference --camera 1
```

每段：手先放下 → 空白鍵 → 兩手各只伸食指、在胸前交叉成 ✖，**停住約 1.5 秒** → 手放下 → 空白鍵。

| round | 條件 |
|---|---|
| 1~12 | 平常位置 |
| 13~16 | 往後坐 30~50 公分（手明顯變小） |
| 17~20 | 換哪一隻手在前 |

錄完照第 3 節抽關鍵點（`--session G1c`）並同步。
