"""NEED 反事實測試（只分析、不修改任何設定）：只把手的高度移到跟 WLASL 一樣，看部署模型會不會改認成 NEED。

錄製者 10 段 NEED（session A、B 各 5 段，伺服器 mediapipe 1.0.1 重抽）：把兩隊手的 y 整體往下移同一個量，
讓食指尖高度中位數（need_analysis.heights 的定義，肩寬正規化）等於 WLASL NEED 全部影片的中位數。
只動手的 y：hand_local（以手腕為原點、除以掌長）與手指角度不受平移影響，只有肩膀正規化的座標會變；
pose 不動，所以肩膀基準不變。
部署模型（GRU、Transformer 機率平均）分別對原始與平移後的片段分類。輸出 outputs/error_analysis/need_counterfactual.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.data import KP_DIR, load_meta  # noqa: E402
from aslcv.preprocess import preprocess  # noqa: E402
from need_analysis import heights  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402


def shoulder_width(kp):
    pose = kp["pose"].astype(float); w, h = kp["size"]
    sh = pose[:, [11, 12], :2] * [w / h, 1]
    ok = ~np.isnan(sh).any((1, 2))
    return float(np.median(np.linalg.norm(sh[ok, 0] - sh[ok, 1], axis=-1)))


def predict(kp, loaded, glosses):
    ps = []
    for net, cfg, mu, sd, _ in loaded.values():
        with torch.no_grad():
            ps.append(softmax(net(torch.tensor((preprocess(kp, cfg) - mu) / sd, dtype=torch.float32)[None])[0].numpy()))
    p = np.mean(ps, 0); order = np.argsort(-p); names = np.array(glosses)[order]
    return dict(pred=names[0], need_rank=int(np.flatnonzero(names == "need")[0]) + 1,
                p_need=float(p[glosses.index("need")]), p_deaf=float(p[glosses.index("deaf")]))


def main():
    meta = load_meta()
    target = float(np.median([heights(dict(np.load(KP_DIR / f"{v}.npz")))[1] for v in meta[meta.gloss == "need"].video_id]))
    loaded = {k: load_model(ROOT / v) for k, v in MODELS.items()}
    glosses = list(next(iter(loaded.values()))[4])
    rows = []
    for s in "AB":
        for k in range(1, 6):
            kp = dict(np.load(ROOT / f"data/webcam_reextract/chuyi/session{s}/need_{k}.npz"))
            cur = heights(kp)[1]
            moved = dict(kp); moved["hands"] = kp["hands"].copy()
            moved["hands"][..., 1] += (target - cur) * shoulder_width(kp)  # NaN（沒偵測到）維持 NaN
            new = heights(moved)[1]
            a, b = predict(kp, loaded, glosses), predict(moved, loaded, glosses)
            rows.append(dict(session=s, rep=k, tip_before=cur, tip_after=new, **{f"{c}_before": v for c, v in a.items()},
                             **{f"{c}_after": v for c, v in b.items()}))
    D = pd.DataFrame(rows)
    (ROOT / "outputs/error_analysis").mkdir(parents=True, exist_ok=True)
    D.round(4).to_csv(ROOT / "outputs/error_analysis/need_counterfactual.csv", index=False)
    print(f"WLASL NEED 食指尖高度中位數 {target:+.2f}（肩寬正規化，0 = 肩線，負 = 較高）")
    for r in D.itertuples():
        print(f"  {r.session}{r.rep}  食指尖 {r.tip_before:+.2f}→{r.tip_after:+.2f}  "
              f"第一名 {r.pred_before.upper():8s}→{r.pred_after.upper():8s}  NEED 名次 {r.need_rank_before:2d}→{r.need_rank_after:2d}  "
              f"P(NEED) {r.p_need_before:.2f}→{r.p_need_after:.2f}  P(DEAF) {r.p_deaf_before:.2f}→{r.p_deaf_after:.2f}")
    flips = int(((D.pred_before != "need") & (D.pred_after == "need")).sum())
    print(f"\n原本不是 NEED、移動後變成 NEED：{flips} / {int((D.pred_before != 'need').sum())} 段；"
          f"原本就是 NEED：{int((D.pred_before == 'need').sum())} 段，移動後仍是 NEED：{int(((D.pred_before == 'need') & (D.pred_after == 'need')).sum())}")
    print(f"前三名含 NEED：{int((D.need_rank_before <= 3).sum())} → {int((D.need_rank_after <= 3).sum())} / 10")
    print(f"P(DEAF) 中位數 {D.p_deaf_before.median():.2f} → {D.p_deaf_after.median():.2f}；"
          f"P(NEED) 中位數 {D.p_need_before.median():.2f} → {D.p_need_after.median():.2f}")


if __name__ == "__main__":
    main()
