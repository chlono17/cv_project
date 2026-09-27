# 組員錄製說明（webcam 測試集）

錄製工具：`python scripts/webcam_record.py --signer <你的代號> --session B --camera <鏡頭編號> --reps 5`

1. 第一次先跑 `python scripts/webcam_record.py --self-check`，確認攝影機、視窗、模型都正常
2. 每一段開始前會自動播參考影片；看完、照著比。可以按 p 重播
3. 畫面出現大字的詞時，按空白鍵開始，比完再按一次；手放下再結束
4. **比法、左右手、手形都照參考影片**；**手的高度也要跟參考影片一樣**（所有詞都適用；例如 NEED 在胸前，不要舉到臉旁）
   ——這一條於 2026-09-27 21:27:54 CST 加入（原因：錄製者 NEED 的食指尖比參考影片高約 0.4 個肩寬，落在 DEAF 的高度範圍；見 STATUS.md「NEED 錯誤分析」）
5. 片段短於 1 秒或幾乎沒偵測到手會被拒，照提示重錄
6. 固定鏡頭與筆電位置，整場不要換；光線保持一致
7. 錄完：`python scripts/extract_webcam_local.py --signer <代號> --session B`，再 `bash scripts/sync_webcam_to_server.sh`

你的資料只用於最終測試：不拿來訓練、微調或做任何選擇（見 STATUS.md「凍結點」）。
