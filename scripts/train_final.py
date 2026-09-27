"""訓練給 webcam 測試與 demo 用的模型：30 詞全部影片，特徵 2D + 角度（z=0），大小依 signer CV 內層驗證平均選：
GRU 256（71.5% > 128 的 70.8%）；Transformer 見 --net transformer 時印出的值。
  python scripts/train_final.py                   # → models/final/gru_demo30_a2d.pt
  python scripts/train_final.py --net transformer # → models/final/transformer_demo30_a2d.pt

預訓練用一般版（models/pretrain/rest_a2d_h256e60.pt，其他 1,892 詞、不排除比劃者）：部署時沒有測試折需要排除。
訓練時排除 30 支參考影片（data/reference/reference.csv）：錄製者會照參考影片模仿，模型若看過它們，webcam 評估會偏高。
這個模型看過其餘全部 WLASL 影片，所以不能拿 WLASL 評估，只能用你們自錄的 webcam 資料評估。
輸出 models/final/gru_demo30_a2d.pt：state_dict、arch、mu/sd、cfg、glosses。
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_augmented, load_dataset  # noqa: E402
from aslcv.models import TorchModel  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

import pandas as pd  # noqa: E402

FEAT = "a2d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="gru", choices=["gru", "transformer"])
    a = ap.parse_args()
    label = FEAT if a.net == "gru" else f"{FEAT}_tf"
    d = pd.read_csv(ROOT / f"outputs/ablation3d/demo30_{label}.csv")
    inner = d[d.split == "inner"].groupby("hidden").top1.mean()
    HIDDEN = int(inner.idxmax())
    print(f"{a.net}: inner-validation mean by size {inner.round(4).to_dict()} → {HIDDEN}")
    tag = f"h{HIDDEN}e60" if a.net == "gru" else f"tf{HIDDEN}e60"
    cfg = FEATURE_SETS[FEAT]
    X, y, meta, glosses = load_dataset(cfg, DEMO30)
    refs = set(pd.read_csv(ROOT / "data/reference/reference.csv", dtype={"video_id": str}).video_id)
    keep = ~meta.video_id.isin(refs).to_numpy()
    assert (~keep).sum() == len(refs), "每支參考影片都應在 30 詞資料中"
    X, y, meta = X[keep], y[keep], meta[keep].reset_index(drop=True)
    print(f"排除 {len(refs)} 支參考影片，剩 {len(X)} 支訓練")
    Xa = load_augmented(meta, cfg, k=10)
    m = TorchModel(len(glosses), 0, init=str(ROOT / f"models/pretrain/rest_{FEAT}_{tag}.pt"),
                   enc_lr_mult=0.3, epochs=100, **({"lr": 5e-4} if a.net == "transformer" else {})).fit(X, y, Xa)
    out = ROOT / f"models/final/{a.net}_demo30_a2d.pt"; out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=m.net.state_dict(), arch=dict(net=m.net_kind, hidden=m.hidden, layers=m.layers),
                    mu=m.mu, sd=m.sd, cfg=dataclasses.asdict(cfg), feat=FEAT, glosses=glosses, n_train=len(X),
                    excluded_reference_videos=sorted(refs)), out)
    print(f"saved {out} ({len(X)} videos, {len(glosses)} glosses)")


if __name__ == "__main__":
    main()
