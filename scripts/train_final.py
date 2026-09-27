"""訓練給 webcam 測試與 demo 用的模型：30 詞全部影片，特徵 2D + 角度（z=0），GRU 大小依內層驗證平均選（256）。

預訓練用一般版（models/pretrain/rest_a2d_h256e60.pt，其他 1,892 詞、不排除比劃者）：部署時沒有測試折需要排除。
這個模型看過全部 WLASL 影片，所以不能拿 WLASL 評估，只能用你們自錄的 webcam 資料評估。
輸出 models/final/gru_demo30_a2d.pt：state_dict、arch、mu/sd、cfg、glosses。
"""
import dataclasses
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, load_augmented, load_dataset  # noqa: E402
from aslcv.models import TorchModel  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

FEAT, HIDDEN = "a2d", 256


def main():
    cfg = FEATURE_SETS[FEAT]
    X, y, meta, glosses = load_dataset(cfg, DEMO30)
    Xa = load_augmented(meta, cfg, k=10)
    m = TorchModel(len(glosses), 0, init=str(ROOT / f"models/pretrain/rest_{FEAT}_h{HIDDEN}e60.pt"),
                   enc_lr_mult=0.3, epochs=100).fit(X, y, Xa)
    out = ROOT / "models/final/gru_demo30_a2d.pt"; out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=m.net.state_dict(), arch=dict(net=m.net_kind, hidden=m.hidden, layers=m.layers),
                    mu=m.mu, sd=m.sd, cfg=dataclasses.asdict(cfg), feat=FEAT, glosses=glosses, n_train=len(X)), out)
    print(f"saved {out} ({len(X)} videos, {len(glosses)} glosses)")


if __name__ == "__main__":
    main()
