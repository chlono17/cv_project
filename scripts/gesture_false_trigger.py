"""A1 手勢操作：用現有的手語關鍵點量「手語被當成控制手勢」的誤觸率（依 STATUS.md「A1 手勢操作：事先登記」）。

這些片段全部是手語、沒有任何控制手勢，所以任何觸發都算誤觸。把每一段都當成在「等待確認／閒置」狀態下比的
（偏悲觀的上限：實際 demo 在這兩個狀態下通常不會比手語）。不載入任何辨識模型，辨識系統不受影響。

  nice python scripts/gesture_false_trigger.py                 # webcam、MS-ASL、WLASL 全部
  nice python scripts/gesture_false_trigger.py --sets webcam --jobs 4

資料：webcam = data/webcam_reextract/（session A+B，300 段，1 人，伺服器 mediapipe 1.0.1）
      msasl  = data/msasl_kp/clips_pad10_20/（112 段，9 人）；wlasl = data/keypoints/（11,880 段）
設定：main = 登記的門檻；其餘為敏感度分析（只描述，不用來選參數）
輸出：outputs/gesture/clips_<資料>.csv（逐段：各手勢的幀比例、各設定觸發了哪些手勢）、summary.csv、summary.txt
"""
import argparse
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.gesture import ONE, PRAYER, STATIC, THREE, THUMB, TWO, WAVE, GestureTracker, frame_gesture  # noqa: E402

CONFIGS = {  # 名稱: GestureTracker 參數
    "main": {},
    "hold0.3": dict(hold_s=0.3),
    "hold0.8": dict(hold_s=0.8),
    "no_still": dict(still=None),
    "no_up": dict(use_up=False),
}
GESTURES = [ONE, TWO, THREE, THUMB, WAVE, PRAYER]
AWAIT = [ONE, TWO, THREE, THUMB, WAVE]  # 等待確認狀態會解讀的手勢；閒置只解讀 PRAYER


def list_clips(name):
    if name == "webcam":
        rows = [(p, p.stem.rsplit("_", 1)[0], "chuyi", p.parent.name)
                for p in sorted((ROOT / "data/webcam_reextract/chuyi").glob("session*/*.npz"))]
    elif name == "msasl":
        meta = pd.read_csv(ROOT / "data/msasl/clips_pad10_20.csv", encoding="utf-8-sig")
        signer = dict(zip(meta.file.str.replace(".mp4", "", regex=False), meta.signer_id.astype(str)))
        rows = [(p, p.stem.rsplit("_", 1)[1], signer.get(p.stem, "?"), "test")
                for p in sorted((ROOT / "data/msasl_kp/clips_pad10_20").glob("*.npz"))]
    else:
        meta = pd.read_csv(ROOT / "data/meta/wlasl2000_hf.csv", dtype={"video_id": str, "signer_id": str})
        rows = [(ROOT / f"data/keypoints/{v}.npz", g, s, sp) for v, g, s, sp in
                zip(meta.video_id, meta.gloss, meta.signer_id, meta.split)]
        rows = [r for r in rows if r[0].exists()]
    return pd.DataFrame(rows, columns=["path", "gloss", "signer", "part"])


def run_clip(path):
    z = np.load(path)
    hands, fps, size = z["hands"], float(z["fps"]) or 25.0, tuple(z["size"])
    out = dict(n_frames=len(hands), fps=fps, hand_rate=float((~np.isnan(hands[:, :, 0, 0])).any(1).mean()) if len(hands) else 0.0)
    for use_up, tag in ((True, ""), (False, "_noup")):
        g = [frame_gesture(h, size, use_up)[0] for h in hands]
        for k in STATIC:
            out[f"frac_{k}{tag}"] = g.count(k) / max(len(g), 1)
    for c, kw in CONFIGS.items():
        tr = GestureTracker(size, **kw)
        fired = [f for i, h in enumerate(hands) if (f := tr.update(h, i / fps)) is not None]
        out[f"trig_{c}"] = ";".join(sorted(set(fired)))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(name, df):
    rows = []
    for c in CONFIGS:
        sets = df[f"trig_{c}"].fillna("").str.split(";").apply(lambda s: set(x for x in s if x))
        groups = {g: [g] for g in GESTURES}
        groups["any_await"] = AWAIT                     # 等待確認狀態下，任何一個控制動作
        groups["consequential"] = [THUMB, WAVE]         # 會直接確認或丟掉這個詞的
        for gname, gs in groups.items():
            k = int(sets.apply(lambda s: bool(s & set(gs))).sum()); n = len(df)
            lo, hi = wilson(k, n)
            rows.append(dict(data=name, config=c, gesture=gname, clips=n, triggered=k, rate=k / n, wilson_lo=lo, wilson_hi=hi))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["webcam", "msasl", "wlasl"], choices=["webcam", "msasl", "wlasl"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs/gesture"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summaries, buf = [], io.StringIO()
    for name in a.sets:
        clips = list_clips(name)
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(run_clip, clips.path, chunksize=16))
        df = pd.concat([clips.assign(path=clips.path.map(lambda p: p.relative_to(ROOT).as_posix())), pd.DataFrame(res)], axis=1)
        df.to_csv(out / f"clips_{name}.csv", index=False)
        s = summarize(name, df); summaries.append(s)
        with redirect_stdout(buf):
            print(f"\n==== {name}：{len(df)} 段、{df.signer.nunique()} 位比劃者、{df.gloss.nunique()} 個詞；"
                  f"偵測到手的幀比例中位數 {df.hand_rate.median():.2f}")
            print("逐幀（登記門檻）：" + "、".join(f"{k} {df[f'frac_{k}'].mean():.2%}" for k in STATIC))
            m = s[s.config == "main"]
            for r in m.itertuples():
                print(f"  {r.gesture:13s} 觸發 {r.triggered:5d}/{r.clips}  {r.rate:6.2%}  Wilson [{r.wilson_lo:.2%}, {r.wilson_hi:.2%}]")
            print("敏感度（any_await / consequential / prayer）：")
            for c in CONFIGS:
                sc = s[s.config == c].set_index("gesture").rate
                print(f"  {c:9s} {sc['any_await']:6.2%} / {sc['consequential']:6.2%} / {sc[PRAYER]:6.2%}")
            trig = df[df.trig_main.fillna("") != ""]
            if len(trig):
                top = trig.groupby("gloss").size().sort_values(ascending=False).head(10)
                per = df.groupby("gloss").size()
                print("誤觸最多的詞（登記門檻；觸發段數 / 該詞段數）：" +
                      "、".join(f"{g} {k}/{per[g]}" for g, k in top.items()))
                print("觸發內容：" + "、".join(f"{k} {v}" for k, v in trig.trig_main.value_counts().head(8).items()))
    pd.concat(summaries).to_csv(out / "summary.csv", index=False)
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
