# 控制手勢錄製步驟（筆電，A1 手勢操作的 dev 資料）

目的：量「控制手勢認不認得出來」，這是 `docs/gesture_report.md` 裡唯一還沒有數字的部分；也順便在筆電上實際走一次免鍵盤的 demo。
大約 **40 分鐘**：準備 10 分鐘、錄手勢 20 分鐘、demo 實測 10 分鐘。

資料角色（錄之前就定下）：
- 這次錄的是 **G1 = dev**，可以拿來看結果、調整手勢門檻（調整要在 STATUS.md 記成事後變更）
- 門檻定案之後，**另外再錄一次 G2 = 測試**，只評估、不調整（和 webcam session A / B 的分法一樣）
- 影片有人臉：只放在 `data/`，不進 git、不上傳任何外部服務

---

## 0. 準備（只要做一次）

**① 讓伺服器那份 repo 換到有手勢程式的分支**（伺服器上的 `~/cv_project` 目前還在 master，筆電是從那裡複製程式）：

```bash
ssh at 'cd ~/cv_project && git fetch origin && git checkout claude/amazing-shannon-mkdhyl && git pull --ff-only'
```

**② 在筆電上更新程式**（筆電不是 git repo；不加 `--delete`）：

```bash
cd ~/cv_project && rsync -av at:cv_project/src at:cv_project/scripts at:cv_project/STATUS.md ./
```

**③ 啟用環境、自我檢查**（會開一下攝影機）：

```bash
conda activate aslcv
```

```bash
python scripts/webcam_record.py --self-check
```

全部 `[OK]` 再往下。

**④ 場地**：和 session B 一樣的鏡頭（`--camera 1`）、位置、光線；坐在平常 demo 的位置，上半身與雙手都在畫面裡。

---

## 1. 錄控制手勢（6 種 × 10 次，約 15 分鐘）

```bash
python scripts/webcam_record.py --signer chuyi --session G1 --words one two three thumb wave prayer --reps 10 --no-reference --camera 1
```

工具會把 6 種手勢每一輪打亂順序，畫面上方顯示 `round k/10`。每一段的做法：

1. 畫面出現大字（例如 `TWO`）→ **手先放下**，按空白鍵開始
2. 舉手、做手勢、**停住約 1.5 秒**（搖手：左右揮約 2 秒、揮 2~3 個來回）
3. 手放下，再按一次空白鍵結束

每種手勢怎麼比（手掌朝鏡頭、手指朝上）：

| 畫面的字 | 手勢 |
|---|---|
| ONE | 只伸食指 |
| TWO | 伸食指＋中指，拇指收起 |
| THREE | 你習慣的 3 就好（食中無名，或 ASL 的拇指食中）；**整場固定用同一種** |
| THUMB | 握拳、拇指朝上（比讚） |
| WAVE | 張開手掌左右揮 |
| PRAYER | 雙手合掌，指尖朝上，在胸前 |

**每一輪換一點條件**（看畫面上的 round）：

| round | 條件 |
|---|---|
| 1~6 | 平常的位置與慣用手 |
| 7~8 | 往後坐約 30~50 公分（離鏡頭遠一點） |
| 9~10 | 換另一隻手（PRAYER 照常雙手） |

按鍵：`r` = 剛剛那段不算、重錄；`n` = 跳過；`q` = 離開（已錄的保留，下次同一個指令會從中斷處繼續）。
短於 1 秒或幾乎沒偵測到手的片段會被拒，照提示重錄就好。

---

## 2. 錄「不是手勢的日常動作」（10 段，約 5 分鐘）

用來量：等待確認時，比劃者的自然動作會不會被誤當成手勢。

```bash
python scripts/webcam_record.py --signer chuyi --session G1 --words idle --reps 10 --no-reference --camera 1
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
bash scripts/sync_webcam_to_server.sh
```

檔案會在 `data/webcam/chuyi/sessionG1/`（`one_1.mp4` … `idle_10.mp4`、`log.csv`、`rejects.csv`）。同步完跟 Claude 說一聲，伺服器會用 mediapipe 1.0.1 重抽關鍵點再評估。

---

## 4. demo 實測（免鍵盤走完一句，約 10 分鐘）

```bash
python scripts/demo.py --gestures --auto-segment --camera 1
```

若筆電上的 Ollama 用的是別的模型，加 `--llm-model <模型名稱>`；Ollama 沒開也沒關係，畫面會直接顯示詞序列（`[LLM unavailable] ...`），不影響測手勢。

一句話的流程：

1. 手放下 → 舉起來比一個詞 → 手放下（約 0.6 秒後跳出前三名）
2. 第一名對：比讚確認；不是第一名：舉 2 或 3 根手指反白、再比讚；三個都不對：搖手重比
3. 下一個詞重複 1~2
4. 全部比完：手放下，再雙手合掌 → 送出造句

試這 3 句，各走 **2 次**（共 6 次）：WANT COMPUTER、WHAT WANT、MOTHER LIKE PIZZA

每次在下表記一行（手寫或另存都可以，傳給 Claude）：

| 句子 | 第幾次 | 有沒有走完 | 碰鍵盤次數 | 重比次數 | 誤觸（沒做卻觸發了什麼） | 認不出（做了沒反應） | 備註 |
|---|---|---|---|---|---|---|---|
| WANT COMPUTER | 1 | | | | | | |

另外順便量筆電的辨識速度（可跳過）：

```bash
python scripts/bench_latency.py
```

---

## 注意

- 錄的過程中**不要**看結果再改比法；有問題寫在備註，之後一起看
- 如果某種手勢一直被拒或一直認不出，照樣錄完、在備註寫下來就好，不要現場自己調整比法去「迎合」程式
- `data/webcam/chuyi/sessionG1/` 只在筆電與伺服器之間用 `sync_webcam_to_server.sh` 搬，不要用其他方式傳
