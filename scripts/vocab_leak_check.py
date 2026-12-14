"""v2-A 資料外洩檢查：官方 test 影片是否和 train 用到同一段來源影片（同 url）或關鍵點完全相同。只讀檔。
輸出 /home/chuyi/cv_project/outputs/vocab_scale/leak_test_dup.csv（每支 test 影片：同 url 的 train 影片數、其中同詞的數目、關鍵點是否完全相同）
並對 probs_*.npz 算「排除與 train 同 url（或同 url 且同詞）的 test 影片」後的 top-1（只當補充，不取代登記的指標）。
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from vocab_inventory import KP, OUT, wlasl_instances  # noqa: E402


def main():
    df = wlasl_instances()
    df = df[df.available]
    u = pd.DataFrame([dict(video_id=str(i["video_id"]), url=i["url"]) for e in json.load(open(ROOT / "data/meta/WLASL_v0.3.json"))
                      for i in e["instances"]])
    df = df.merge(u, on="video_id")
    df["h"] = [hashlib.md5(np.nan_to_num(np.load(KP / f"{v}.npz")["hands"]).round(4).tobytes()).hexdigest() for v in df.video_id]
    rows = []
    for top in [100, 300, 1000, 2000]:
        s = df[df.gloss_idx < top]
        tr, te = s[s.split == "train"], s[s.split == "test"]
        for r in te.itertuples():
            same = tr[tr.url == r.url]
            rows.append(dict(rung=top, video_id=r.video_id, gloss=r.gloss, n_train_same_url=len(same),
                             n_train_same_url_same_gloss=int((same.gloss == r.gloss).sum()), same_keypoints=bool(r.h in set(tr.h))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "leak_test_dup.csv", index=False)
    print(d.groupby("rung").agg(n_test=("video_id", "size"), same_url=("n_train_same_url", lambda x: (x > 0).sum()),
                                same_url_same_gloss=("n_train_same_url_same_gloss", lambda x: (x > 0).sum()),
                                same_kp=("same_keypoints", "sum")).to_string())
    print("\n排除與 train 同 url 的 test 影片後的機率平均 top-1（補充）：")
    for f in sorted(OUT.glob("probs_*.npz")):
        z = np.load(f, allow_pickle=True)  # video_id 存成 object 陣列（自己產生的檔）
        rung = int(f.stem.split("_")[1])
        p = (z["p_gru"].astype(np.float32) + z["p_tf"].astype(np.float32)) / 2
        hit = p.argmax(1) == z["y"]
        msg = f"  {f.stem[6:]}: 全部 {hit.mean():.1%}（n={len(hit)}）"
        for name, cond in [("同 url", d.n_train_same_url > 0), ("同 url 且同詞", d.n_train_same_url_same_gloss > 0)]:
            bad = set(d[(d.rung == rung) & cond].video_id)
            keep = ~np.isin(z["video_id"].astype(str), list(bad))
            msg += f"；排除{name} → {hit[keep].mean():.1%}（n={keep.sum()}）"
        print(msg)


if __name__ == "__main__":
    main()
