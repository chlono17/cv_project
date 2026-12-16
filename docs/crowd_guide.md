# 手機錄製試辦版：操作說明

規則（誰可以錄、資料怎麼用、審核標準）以 STATUS.md「手機錄製試辦版：事先登記」為準。影片不會離開手機，只上傳關鍵點。

## 1. 開伺服器（擇一）

**A. 筆電（建議先用這個）**：筆電和手機連同一個 Wi-Fi。
```
cd ~/cv_project && conda activate aslcv
python scripts/crowd_server.py --host 0.0.0.0
```
終端機會印出 `http://<伺服器 IP>:8765/?t=<通行碼>`；把 `<伺服器 IP>` 換成筆電的區網 IP（系統設定 → Wi-Fi → 詳細資訊）。
收完後把 `data/crowd/` 同步到伺服器（不要用 `--delete`）。

**B. 伺服器 cguhpc2**：有公開 IP，開了等於網路上都連得到。**要先經 chuYi 同意**才可以加 `--host 0.0.0.0`。

通行碼每次啟動都會換；要固定就加 `--token <自訂>`。不要把連結貼到公開的地方。

## 2. 手機錄製
1. 打開連結（手機要能上網，第一次會下載辨識模型，約 10～30 秒）
2. 填代號（不要用真名）、勾選同意、選詞
3. 按「錄影並上傳」→ 手機相機錄一段（只比一個詞、上半身與雙手都在畫面內）→ 手機自己分析後上傳
4. 看到「✓ 已收到」就可以錄下一個詞

## 3. 審核（伺服器）
```
python scripts/crowd_review.py list
python scripts/crowd_review.py render <id>        # 骨架動畫 outputs/crowd/review/<id>.gif，與參考影片並排
python scripts/crowd_review.py approve <id> --reviewer 你的名字
python scripts/crowd_review.py reject <id> --reviewer 你的名字 --reason "原因"
```

## 4. 訓練候選模型（伺服器）
```
CUDA_VISIBLE_DEVICES=0 nice python scripts/crowd_train.py --holdout <某位錄製者的代號>
```
存到 `models/crowd/pilot/`，**不會**動到 `models/final/`。結果只做描述性比較，記到 STATUS.md。

## 5. 刪除某人的資料
有人要求刪除時，刪掉 `data/crowd/*/` 底下檔名含該代號的 `.npz` 與 `.json`，並在 STATUS.md 記一筆（不寫代號以外的個資）。
