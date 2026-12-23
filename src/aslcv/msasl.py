"""v2-MSASL 模型組（30 詞，WLASL＋MS-ASL train；GRU 256＋Transformer 128、seed 0）：路徑、sha256 檢查、載入、固定假輸入。

只有 demo.py／webcam_record.py 加 --model-set msasl、筆電自我檢查與 demo 切換評估會用到；v1（models/final）不經過這裡。
模型的來源與選定見 STATUS.md「MS-ASL 資料擴充（30 詞）：事先登記（= v2-MSASL）」；切換規則見「v2-MSASL demo 切換：事先登記」。
"""
from pathlib import Path

import numpy as np

from .v2 import sha256

ROOT = Path(__file__).resolve().parents[2]
MSASL_MODELS = {  # 名稱 → (路徑, sha256)
    "GRU": ("models/v2/msasl/gru_h256_s0_v2.pt", "1d26e8d0648af2249a1eaac5a54bf1a46352ba94c328eb41c73e94e40fb81256"),
    "Transformer": ("models/v2/msasl/transformer_h128_s0_v2.pt", "f81d31ffe2016bba13fb500aa1ce65a6eb02b2ef98a84c2eedd6f95350dce822"),
}


def check_msasl(root=ROOT):
    """檔案不存在或 sha256 與登記不同就丟 ValueError。"""
    for rel, want in MSASL_MODELS.values():
        p = Path(root) / rel
        if not p.exists():
            raise ValueError(f"找不到 {rel}（先從伺服器同步）")
        if sha256(p) != want:
            raise ValueError(f"{rel} 的 sha256 與登記（{want[:8]}…）不同")


def load_msasl(root=ROOT):
    """核對 sha256 後載入，回傳 {名稱: (net, cfg, mu, sd, glosses)}，格式與 demo.load_models() 相同。"""
    from webcam_eval import load_model  # scripts/ 要在 sys.path（demo、webcam_record、評估程式都有）
    check_msasl(root)
    models = {k: load_model(Path(root) / rel) for k, (rel, _) in MSASL_MODELS.items()}
    assert len({tuple(m[4]) for m in models.values()}) == 1, "各模型詞表需一致"
    return models


def fake_kp(frames=45, fps=30.0):
    """固定的假輸入（不含任何真人資料、不用亂數）：右手舉起、左右擺動、放下。只用來確認兩台電腦算出一樣的結果。"""
    t = np.linspace(0, 1, frames, dtype=np.float64)
    lift = np.clip(np.minimum(t, 1 - t) * 4, 0, 1)
    pose = np.zeros((frames, 33, 4), np.float32)
    pose[:, :, 3] = 1.0
    pose[:, :, :2] = (0.5, 0.9)
    for j, xy in {0: (.50, .25), 2: (.52, .22), 5: (.48, .22), 11: (.60, .45), 12: (.40, .45), 13: (.64, .65), 14: (.36, .65), 15: (.64, .85)}.items():
        pose[:, j, :2] = xy
    wx, wy = 0.38 + 0.05 * np.sin(4 * np.pi * t), 0.85 - 0.40 * lift
    pose[:, 16, 0], pose[:, 16, 1] = wx, wy
    hands = np.full((frames, 2, 21, 3), np.nan, np.float32)
    seen = lift > 0.3
    for j in range(21):
        f, k = (0, 0) if j == 0 else ((j - 1) // 4, (j - 1) % 4 + 1)
        x = wx + (f - 2) * 0.010 * (k > 0)
        y = wy - (0.03 * (k > 0) + 0.015 * k) * (1.0 if f in (1, 2) else 0.6)
        hands[seen, 1, j, 0], hands[seen, 1, j, 1], hands[seen, 1, j, 2] = x[seen], y[seen], -0.01 * k
    score = np.zeros((frames, 2), np.float32)
    score[seen, 1] = 0.95
    return dict(hands=hands, hand_score=score, pose=pose, fps=np.float32(fps), size=np.array([1280, 720], np.float32))


# 伺服器 cguhpc2（CPU）用 demo.predict 算 fake_kp() 的前三名與機率；筆電要在 TOL 之內相同。數字沒有意義，只用來核對
EXPECTED = [('before', 0.3117), ('no', 0.1782), ('want', 0.0455)]
TOL = 0.005
