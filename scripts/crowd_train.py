"""手機錄製試辦版：用 WLASL 30 詞 + 已核准的手機片段訓練「候選模型」，存到 models/crowd/（不碰凍結的 models/final/）。

  CUDA_VISIBLE_DEVICES=0 python scripts/crowd_train.py --holdout s01
      訓練時排除代號 s01 的片段，訓練完用 s01 的片段比較「凍結模型」與「候選模型」（top-1、top-3）

訓練設定與 scripts/train_final.py 相同（a2d、一般版預訓練、排除 30 支參考影片、每支 10 個增強版本、seed 0），
只多加手機片段。候選模型只是試辦結果，依 STATUS.md 試辦版登記：不取代凍結模型、不用 webcam session B 或 MS-ASL 調整任何東西。
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.augment import augment  # noqa: E402
from aslcv.crowd import load_approved  # noqa: E402
from aslcv.data import DEMO30, load_augmented, load_dataset  # noqa: E402
from aslcv.models import TorchModel, topk_acc  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, preprocess  # noqa: E402
from webcam_eval import load_model  # noqa: E402

FEAT = "a2d"
DATA = ROOT / "data/crowd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="gru", choices=["gru", "transformer"])
    ap.add_argument("--holdout", help="這位比劃者（代號）的片段不訓練，只用來比較")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--data", default=str(DATA), help="手機資料資料夾（預設 data/crowd）")
    ap.add_argument("--extra-words", default="", help="30 詞以外的新詞（逗號分隔，例如彩蛋 67）：加成新類別")
    ap.add_argument("--extra-data", default=str(ROOT / "data/crowd_extra"), help="新詞的手機資料資料夾")
    a = ap.parse_args()
    extra = [w.strip().lower() for w in a.extra_words.split(",") if w.strip() and w.strip().lower() not in DEMO30]
    out = ROOT / "models/crowd" / a.tag / f"{a.net}_demo30_a2d_crowd.pt"
    assert "models/final" not in str(out)

    label = FEAT if a.net == "gru" else f"{FEAT}_tf"
    inner = pd.read_csv(ROOT / f"outputs/ablation3d/demo30_{label}.csv").query("split == 'inner'").groupby("hidden").top1.mean()
    hidden = int(inner.idxmax())
    init = ROOT / f"models/pretrain/rest_{FEAT}_{'h' if a.net == 'gru' else 'tf'}{hidden}e60.pt"
    cfg = FEATURE_SETS[FEAT]

    X, y, meta, glosses = load_dataset(cfg, DEMO30)
    refs = set(pd.read_csv(ROOT / "data/reference/reference.csv", dtype={"video_id": str}).video_id)
    keep = ~meta.video_id.isin(refs).to_numpy()
    X, y, meta = X[keep], y[keep], meta[keep].reset_index(drop=True)
    Xa = load_augmented(meta, cfg, k=10)

    crowd = load_approved(a.data, set(glosses))
    if extra:  # 新詞接在 30 詞後面，成為第 31、32… 類
        glosses = list(glosses) + extra
        crowd += load_approved(a.extra_data, set(extra))
        missing = [w for w in extra if not any(m["word"] == w for _, m in crowd)]
        if missing:
            sys.exit(f"新詞沒有已核准的片段：{missing}（先用 crowd_review.py --data {a.extra_data} approve <id> --reviewer <名字> 核准）")
    train = [(kp, m) for kp, m in crowd if m["contributor"] != a.holdout]
    test = [(kp, m) for kp, m in crowd if m["contributor"] == a.holdout]
    if not train:
        sys.exit("沒有可訓練的已核准手機片段")
    vocab = {g: i for i, g in enumerate(glosses)}
    rng = np.random.default_rng(0)
    Xc = np.stack([preprocess(kp, cfg) for kp, _ in train])
    yc = np.array([vocab[m["word"]] for _, m in train])
    Xca = np.stack([np.stack([preprocess(augment(kp, rng), cfg) for _ in range(10)]) for kp, _ in train])
    print(f"WLASL {len(X)} 支 + 手機 {len(train)} 段（{len({m['contributor'] for _, m in train})} 人）訓練"
          + (f"；保留 {a.holdout} 的 {len(test)} 段比較" if a.holdout else ""))

    m = TorchModel(len(glosses), 0, init=str(init), enc_lr_mult=0.3, epochs=100,
                   **({"lr": 5e-4} if a.net == "transformer" else {})).fit(
        np.concatenate([X, Xc]), np.concatenate([y, yc]), np.concatenate([Xa, Xca]))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=m.net.state_dict(), arch=dict(net=m.net_kind, hidden=m.hidden, layers=m.layers),
                    mu=m.mu, sd=m.sd, cfg=dataclasses.asdict(cfg), feat=FEAT, glosses=glosses,
                    n_train=len(X) + len(train), n_crowd=len(train), crowd_ids=[mm["id"] for _, mm in train],
                    holdout=a.holdout, excluded_reference_videos=sorted(refs)), out)
    print(f"saved {out}")

    if test:
        Xt = np.stack([preprocess(kp, cfg) for kp, _ in test])
        yt = np.array([vocab[mm["word"]] for _, mm in test])
        cand = m.scores(Xt)
        pairs = [("候選模型", cand)]
        if not extra:  # 有新詞時凍結模型不認得，無法比較
            net, _, mu, sd, gl = load_model(ROOT / f"models/final/{a.net}_demo30_a2d.pt")
            assert gl == glosses
            with torch.no_grad():
                pairs.insert(0, ("凍結模型", net(torch.tensor((Xt - mu) / sd, dtype=torch.float32)).numpy()))
        for name, s in pairs:
            print(f"{name}：top-1 {topk_acc(s, yt, 1):.1%}、top-3 {topk_acc(s, yt, 3):.1%}（{len(yt)} 段、1 人）")
        print("注意：只有 1 位比劃者、段數少，這個樣本量無法判斷兩者是否真的有差異")


if __name__ == "__main__":
    main()
