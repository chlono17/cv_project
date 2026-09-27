"""參考影片的代表性檢查：用關鍵點距離（不用任何模型的辨識結果）找出和同一詞其他影片差很多的參考影片。

每支影片 → preprocess（a2d：雙手位置 + 手形 + 手指角度，32 幀）→ 各維度用該詞所有影片的平均/標準差標準化。
兩支影片的距離 = 32 幀逐幀歐氏距離的平均；左撇子會把動作左右反過來，所以另算「把其中一支鏡像」的距離，取較小者。
每支影片的離群分數 = 它到同詞其他影片的距離中位數；報告參考影片在同詞中的名次（1 = 最離群）與 z 分數。
輸出 outputs/error_analysis/reference_outliers.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.augment import augment  # noqa: E402
from aslcv.data import DEMO30, KP_DIR, load_meta  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, preprocess  # noqa: E402

CFG = FEATURE_SETS["a2d"]
MIRROR_ONLY = dict(p_mirror=1.0, rot_deg=0, scale=(1, 1), shear=0, crop=0, keep_frames=(1, 1), noise=0, p_drop=0)


def main():
    meta = load_meta()
    ref = pd.read_csv(ROOT / "data/reference/reference.csv", dtype={"video_id": str}).set_index("gloss")
    rng = np.random.default_rng(0)
    rows = []
    for g in DEMO30:
        vids = list(meta[meta.gloss == g].video_id)
        kps = [dict(np.load(KP_DIR / f"{v}.npz")) for v in vids]
        X = np.stack([preprocess(k, CFG) for k in kps])
        Xm = np.stack([preprocess(augment(k, rng, **MIRROR_ONLY), CFG) for k in kps])
        mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Z, Zm = (X - mu) / sd, (Xm - mu) / sd
        n = len(vids)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    D[i, j] = min(np.linalg.norm(Z[i] - Z[j], axis=1).mean(), np.linalg.norm(Z[i] - Zm[j], axis=1).mean())
        score = np.array([np.median(np.delete(D[i], i)) for i in range(n)])
        r = vids.index(ref.loc[g, "video_id"])
        order = np.argsort(-score)
        rows.append(dict(gloss=g, reference=vids[r], n_videos=n, ref_rank=int(np.flatnonzero(order == r)[0]) + 1,
                         ref_z=round((score[r] - score.mean()) / score.std(), 2), most_outlying=vids[order[0]],
                         most_outlying_z=round((score[order[0]] - score.mean()) / score.std(), 2)))
    df = pd.DataFrame(rows)
    df["flag"] = np.where((df.ref_rank == 1) | (df.ref_z >= 1.5), "差很多", "")
    out = ROOT / "outputs/error_analysis/reference_outliers.csv"; df.to_csv(out, index=False)
    print(df.sort_values("ref_z", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
