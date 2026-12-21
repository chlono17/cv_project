"""v2-2000 webcam 驗證：沒通過的詞與它被認成的詞，用資料核對兩者是否「相同或相近的手勢」。
**看過結果後的事後分析，只描述**；主要結果（通過 33/50 = 66%）不改。只用 CPU、只讀檔。

對每一對（正確的詞 A、被認成的詞 B）：
  1. WLASL 裡 A、B 之間有沒有「關鍵點完全相同」或「來源影片相同（同一個 url）」的樣本——沿用 scripts/vocab_leak_check.py 的方法
     （關鍵點 = Hands 座標 NaN 補 0、取到小數 4 位後的 md5；url = WLASL_v0.3.json 的 url 欄）
  2. 手形、位置、軌跡距離——沿用 scripts/speed_audit.py 第 4 節的特徵與距離（video_shape_feats，手形角度與指尖位置各自以全資料標準差縮放）：
     (a) 參考影片對參考影片：A 的參考影片（data/reference_v2/reference.csv）vs B 依同一挑法（make_reference：val 優先、寬 ≥ 480、偵測率最高）挑出的一支；
         百分位 = 在 2,000 個「隨機兩個不同詞、各隨機一支影片」的影片對中，比它更近的比例
     (b) 詞對詞（同 speed_audit 第 4 節）：兩詞所有跨詞影片對的平均距離，百分位對照 outputs/speed_audit/shape_random_pairs.csv
     參考：A 自己的影片之間（A–A）的距離百分位，看「同一個詞不同人比」有多近
  CUDA_VISIBLE_DEVICES="" python scripts/v2_pair_check.py
輸出：outputs/v2_verify/final_eval/pair_check.csv、pair_check.txt
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from speed_audit import KP, video_shape_feats  # noqa: E402
from vocab_inventory import wlasl_instances  # noqa: E402

OUT = Path("/home/chuyi/cv_project/outputs/v2_verify/final_eval")
PAIRS = [("dusk", "evening"), ("secret", "private"), ("snowman", "snow"), ("motivate", "pray"), ("culture", "candle"), ("come", "gymnastics")]


def kp_hash(v):
    return hashlib.md5(np.nan_to_num(np.load(KP / f"{v}.npz")["hands"]).round(4).tobytes()).hexdigest()


def pick_reference(d):
    """make_reference 的挑法：val 優先（沒有才用 train，再沒有才用其他），寬 ≥ 480 優先，再取偵測率最高、解析度最高。"""
    for split in ["val", "train", "test"]:
        x = d[d.split == split]
        if len(x):
            break
    rows = []
    for v in x.video_id:
        z = np.load(KP / f"{v}.npz")
        w, h = (float(s) for s in z["size"])
        rows.append((v, w >= 480, float((~np.isnan(z["hands"][:, :, 0, 0])).any(1).mean()), w * h))
    return sorted(rows, key=lambda r: (r[1], r[2], r[3]), reverse=True)[0][0], split


def main():
    df = wlasl_instances()
    df = df[df.available].copy()
    urls = pd.DataFrame([dict(video_id=str(i["video_id"]), url=i["url"]) for e in json.load(open(ROOT / "data/meta/WLASL_v0.3.json"))
                         for i in e["instances"]])
    df = df.merge(urls, on="video_id")
    words = sorted({w for p in PAIRS for w in p})
    df["kp_hash"] = None
    sel = df.gloss.isin(words)
    df.loc[sel, "kp_hash"] = [kp_hash(v) for v in df[sel].video_id]

    # 特徵：全部影片（算手形的標準差、隨機影片對、詞對詞距離）
    feats = {}
    for r in df.itertuples():
        f = video_shape_feats(dict(np.load(KP / f"{r.video_id}.npz")))
        if f is not None:
            feats[r.video_id] = (r.gloss, f)
    sd = np.array([f["shape"] for _, f in feats.values()]).std(0) + 1e-6

    def dist(fa, fb):
        z = (fa["shape"] - fb["shape"]) / sd
        return dict(shape=float(np.sqrt((z[:15] ** 2).mean() + (z[15:] ** 2).mean())),
                    pos=float(np.linalg.norm(fa["pos"] - fb["pos"])),
                    traj=float(np.linalg.norm(fa["traj"] - fb["traj"], axis=1).mean()))

    by_word = {}
    for v, (g, f) in feats.items():
        by_word.setdefault(g, []).append((v, f))
    cnt = df.gloss.value_counts()
    pool = [g for g in by_word if cnt.get(g, 0) >= 2]
    rng = np.random.default_rng(0)
    null_v = []
    for _ in range(2000):  # 隨機兩個不同詞、各隨機一支影片
        a, b = rng.choice(len(pool), 2, replace=False)
        va, vb = by_word[pool[a]], by_word[pool[b]]
        null_v.append(dist(va[rng.integers(len(va))][1], vb[rng.integers(len(vb))][1]))
    null_v = pd.DataFrame(null_v)
    null_w = pd.read_csv("/home/chuyi/cv_project/outputs/speed_audit/shape_random_pairs.csv")

    def word_dist(a, b):
        ds = [dist(fa, fb) for va, fa in by_word[a] for vb, fb in by_word[b] if va != vb]
        return {k: float(np.mean([d[k] for d in ds])) for k in ["shape", "pos", "traj"]}

    ref = pd.read_csv(ROOT / "data/reference_v2/reference.csv", dtype={"video_id": str}).set_index("gloss")
    clips = pd.read_csv(OUT / "clips.csv")
    rows, L = [], ["v2-2000：沒通過的詞 vs 被認成的詞——**看過結果後的事後分析，只描述**；主要結果（通過 33/50 = 66%）不改", ""]
    for a, b in PAIRS:
        da, db = df[df.gloss == a], df[df.gloss == b]
        same_url = sorted(set(da.url) & set(db.url))
        same_kp = sorted(set(da.kp_hash) & set(db.kp_hash))
        ra = ref.loc[a, "video_id"]
        rb, rb_split = pick_reference(db)
        rr = dist(feats[ra][1], feats[rb][1])
        ww = word_dist(a, b)
        aa = word_dist(a, a)
        top1 = clips[clips.gloss == a].top5.str.split(r" \| ").str[0].tolist()
        row = dict(pair=f"{a}–{b}", webcam_top1="; ".join(top1), n_a=len(da), n_b=len(db), same_url=len(same_url), same_keypoints=len(same_kp),
                   ref_a=ra, ref_b=rb, ref_b_split=rb_split,
                   **{f"ref_{k}_pct": round(float((null_v[k] < v).mean() * 100), 1) for k, v in rr.items()},
                   **{f"word_{k}_pct": round(float((null_w[k] < v).mean() * 100), 1) for k, v in ww.items()},
                   **{f"self_{k}_pct": round(float((null_w[k] < v).mean() * 100), 1) for k, v in aa.items()})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "pair_check.csv", index=False)
    L.append("百分位：在隨機的不同詞配對中比它更近的比例（越小越像）。ref = 參考影片對參考影片（對照 2,000 個隨機影片對）；"
             "word = 詞對詞平均（對照 speed_audit 的 2,000 個隨機詞對）；self = 正確的詞自己的影片之間")
    L.append("")
    L.append(res.to_string(index=False))
    L.append("")
    for r in res.itertuples():
        dup = f"來源影片相同 {r.same_url}、關鍵點相同 {r.same_keypoints}"
        L.append(f"{r.pair}（webcam 第一名：{r.webcam_top1}）：WLASL 裡 {dup}；參考影片 手形 {r.ref_shape_pct:.0f}／位置 {r.ref_pos_pct:.0f}／軌跡 {r.ref_traj_pct:.0f} 百分位；"
                 f"詞對詞 手形 {r.word_shape_pct:.0f}／位置 {r.word_pos_pct:.0f}／軌跡 {r.word_traj_pct:.0f}；自己 {r.self_shape_pct:.0f}／{r.self_pos_pct:.0f}／{r.self_traj_pct:.0f}")
    txt = "\n".join(L)
    (OUT / "pair_check.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
