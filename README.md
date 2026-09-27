# ASL 孤立詞辨識 + LLM 組句（電腦視覺期末專題）

完整進度、實驗結果與所有決策紀錄在 [STATUS.md](STATUS.md)；給組員的講解文件見 STATUS.md 開頭的連結。

- 辨識：MediaPipe 關鍵點 → 前處理（肩膀正規化、手形、手指角度）→ GRU + Transformer（機率平均），WLASL 其他 1,892 詞預訓練
- 組句：辨識前三名由比劃者確認，LLM 只造句（`src/aslcv/sentence.py`，提案 §7.1 規則）
- 錄製：`scripts/webcam_record.py`（組員說明見 [docs/recording_guide.md](docs/recording_guide.md)）；demo：`scripts/demo.py`

## demo 句子

| 詞序列 | 期望英文 | 備註 |
|---|---|---|
| WANT PIZZA | I want pizza. | |
| WHAT WANT | What do you want? | |
| **WANT COMPUTER** | I want a computer. | **原本是 NEED DOCTOR**（I need a doctor.）；最終測試後更換，見 STATUS.md |
| MOTHER LIKE PIZZA | Mother likes pizza. | |
| WHO GO SCHOOL | Who is going to school? | |

demo 句子是在最終測試（session B）後調整過的，所以 demo 只是展示，不能當辨識率的證據；辨識率以 STATUS.md 的 session B 結果為準。
