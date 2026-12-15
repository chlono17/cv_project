"""v2 模型組（WLASL2000、3 seed × GRU 256／Transformer 128 的機率平均）：載入、sha256 檢查、預測。

v1（models/final 的 30 詞部署模型）不經過這裡；只有 demo.py／webcam_record.py 加 --model-set v2、v2 驗證程式才會用到。
模型檔是 2026-12-15 夜間 v2-A 詞彙規模實驗的 2000 詞不預訓練模型（STATUS.md「v2-A 詞彙規模」）。
"""
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "models/v2/vocab_scale"
# 檔名 → sha256（2026-12-15 v2 webcam 驗證登記；不同就停止）
V2_MODELS = {
    "2000_nopt_gru_seed0.pt": "57c3f7de9080409e18e9dc47b124e9f4293f3a05d20852b41066e44457b33298",
    "2000_nopt_gru_seed1.pt": "4748a1ade721274bb6f3d4474b930025869176db65b1cdb4e7150a398f23b387",
    "2000_nopt_gru_seed2.pt": "e1095bf91e4614b11b8437bb0c598b22064895fe59474492136f6034852cd79d",
    "2000_nopt_tf_seed0.pt": "dfd5894faa1d5089bab2155386dadaf24b21d7087c92bd152ebb0b069c4162c1",
    "2000_nopt_tf_seed1.pt": "f2cb2c0c58739dad0c96e482c0284b6561809b34b47e0130c02d34bb43098d88",
    "2000_nopt_tf_seed2.pt": "0deb862f1ed32ea09b5b2686d335e7fd2bf00c4f94bd985d47dd271ae984e855",
}
SEED0 = ["2000_nopt_gru_seed0.pt", "2000_nopt_tf_seed0.pt"]  # 筆電太慢時的備案（登記中的替代方案）


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_v2(names=None, model_dir=V2_DIR, check=True):
    """回傳 {檔名: (net, cfg, mu, sd, glosses)}；check=True 時 sha256 不符就丟 ValueError。"""
    import torch

    from .models import NETS
    from .preprocess import PrepConfig
    out = {}
    for name in names or list(V2_MODELS):
        p = Path(model_dir) / name
        if check and sha256(p) != V2_MODELS[name]:
            raise ValueError(f"{p} 的 sha256 與登記不同")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = PrepConfig(**ck["cfg"])
        net = NETS[ck["arch"]["net"]](ck["mu"].shape[0], len(ck["glosses"]), hidden=ck["arch"]["hidden"], layers=ck["arch"]["layers"])
        net.load_state_dict(ck["state_dict"]); net.eval()
        out[name] = (net, cfg, ck["mu"], ck["sd"], list(ck["glosses"]))
    assert len({tuple(m[4]) for m in out.values()}) == 1, "各模型詞表需一致"
    return out


def probs_from_features(models, X):
    """X: (N, L, D) 已前處理的特徵 → (N, C) 各模型 softmax 的平均。"""
    import torch
    ps = []
    for net, _, mu, sd, _ in models.values():
        with torch.no_grad():
            ps.append(torch.softmax(net(torch.tensor((X - mu) / sd, dtype=torch.float32)), -1).numpy())
    return np.mean(ps, 0)


def predict_kp(models, kp, mask=None):
    """單一片段（keypoints dict）→ 依機率排序的 (詞陣列, 機率陣列)。mask：bool (C,)，False 的詞機率設 0 再重新正規化。"""
    from .preprocess import preprocess
    cfg = next(iter(models.values()))[1]
    p = probs_from_features(models, preprocess(kp, cfg)[None])[0]
    if mask is not None:
        p = np.where(mask, p, 0.0)
        p = p / p.sum()
    order = np.argsort(-p)
    return np.array(next(iter(models.values()))[4])[order], p[order]
