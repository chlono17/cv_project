"""A1 擴充 X1／X2：用現有的手語關鍵點量「一步／兩步確認下沒比劃卻被加了詞」與「握拳誤觸」
（依 STATUS.md「A1 擴充：一步／兩步確認、握拳、X1／X2／X5／X7／X8：事先登記」）。

片段全部是手語、沒有控制手勢，所以任何觸發都算誤觸。不載入任何辨識模型，辨識系統不受影響。
  X1：每段從頭到尾當成在「等待確認」（偏悲觀上限，與 A1 相同，不加 0.5 秒等待），逐幀餵進 ControlState（A1 門檻），
      看第一個結束等待的動作：added（確認＝加了詞）、dropped（搖手重比）、none；兩步的反白不算結束
  X2：握拳（GestureTracker(fist=True, only=(FIST,))，1.0 秒）至少觸發一次的片段比例；逐幀判成握拳的比例
決定只用 webcam session A、MS-ASL、WLASL；session B 是最終測試，只列出。

  nice python scripts/gesture_steps_trigger.py                 # webcam、MS-ASL、WLASL 全部
輸出：outputs/gesture_steps/clips_<資料>.csv、summary.csv、summary.txt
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
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.gesture import FIST, ControlState, GestureTracker, frame_gesture  # noqa: E402
from gesture_false_trigger import list_clips, wilson  # noqa: E402

DIFF_PP = 5.0                    # X1 條件 1：一步 − 兩步 < 5 個百分點（session A）
FIST_IDLE, FIST_REC = 0.05, 0.02  # X2：閒置可用 ≤ 5%、自動切段錄詞中可用 ≤ 2%（A、MS-ASL、WLASL 都要符合）


def await_outcome(hands, fps, size, steps):
    cs = ControlState(size, steps=steps)
    cs.set_mode("await", -10.0)  # 不加進入狀態後的等待
    for i, h in enumerate(hands):
        a = cs.step(h, i / fps)
        if a and a[0] == "confirm":
            return "added", i / fps
        if a and a[0] == "redo":
            return "dropped", i / fps
    return "none", np.nan


def run_clip(path):
    z = np.load(path)
    hands, fps, size = z["hands"], float(z["fps"]) or 25.0, tuple(z["size"])
    out = dict(n_frames=len(hands), fps=fps)
    for steps in (1, 2):
        out[f"x1_step{steps}"], out[f"x1_step{steps}_t"] = await_outcome(hands, fps, size, steps)
    tr = GestureTracker(size, fist=True, only=(FIST,))
    out["x2_fist"] = any(tr.update(h, i / fps) == FIST for i, h in enumerate(hands))
    out["x2_frac"] = float(np.mean([frame_gesture(h, size, fist=True)[0] == FIST for h in hands])) if len(hands) else 0.0
    return out


def rate(k, n):
    lo, hi = wilson(k, n)
    return dict(clips=n, triggered=int(k), rate=k / n if n else np.nan, wilson_lo=lo, wilson_hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["webcam", "msasl", "wlasl"], choices=["webcam", "msasl", "wlasl"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs/gesture_steps"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, buf, groups = [], io.StringIO(), {}
    for name in a.sets:
        clips = list_clips(name)
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(run_clip, clips.path, chunksize=16))
        df = pd.concat([clips.assign(path=clips.path.map(lambda p: p.relative_to(ROOT).as_posix())), pd.DataFrame(res)], axis=1)
        df.to_csv(out / f"clips_{name}.csv", index=False)
        if name == "webcam":
            groups["webcam_A"] = df[df.part == "sessionA"]
            groups["webcam_B（最終測試，只列出）"] = df[df.part == "sessionB"]
        else:
            groups[name] = df
    for g, df in groups.items():
        n = len(df)
        for steps in (1, 2):
            for oc in ("added", "dropped"):
                rows.append(dict(data=g, metric=f"x1_step{steps}_{oc}", **rate((df[f"x1_step{steps}"] == oc).sum(), n)))
        rows.append(dict(data=g, metric="x2_fist", **rate(df.x2_fist.sum(), n)))
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    r = s.set_index(["data", "metric"]).rate
    with redirect_stdout(buf):
        for g, df in groups.items():
            print(f"\n==== {g}：{len(df)} 段、{df.signer.nunique()} 位比劃者、{df.gloss.nunique()} 個詞")
            for m in s[s.data == g].itertuples():
                print(f"  {m.metric:18s} {m.triggered:5d}/{m.clips}  {m.rate:6.2%}  Wilson [{m.wilson_lo:.2%}, {m.wilson_hi:.2%}]")
            print(f"  逐幀判成握拳的比例（平均）{df.x2_frac.mean():.2%}")
            for col, lab in (("x1_step1", "一步加了詞"), ("x1_step2", "兩步加了詞")):
                hit = df[df[col] == "added"]
                if len(hit):
                    top = hit.groupby("gloss").size().sort_values(ascending=False).head(8); per = df.groupby("gloss").size()
                    print(f"  {lab}最多的詞：" + "、".join(f"{w} {k}/{per[w]}" for w, k in top.items()))
            hit = df[df.x2_fist]
            if len(hit):
                top = hit.groupby("gloss").size().sort_values(ascending=False).head(8); per = df.groupby("gloss").size()
                print("  握拳誤觸最多的詞：" + "、".join(f"{w} {k}/{per[w]}" for w, k in top.items()))
        print("\n==== 依登記的判定（session B 不參與）")
        if "webcam_A" in groups:
            d = 100 * (r["webcam_A", "x1_step1_added"] - r["webcam_A", "x1_step2_added"])
            print(f"X1 條件 1：session A 一步 − 兩步「加了詞」= {d:.2f} 個百分點 → {'成立' if d < DIFF_PP else '不成立'}（< {DIFF_PP:g}）"
                  "；條件 2 要等 X7")
        dec = [g for g in ("webcam_A", "msasl", "wlasl") if g in groups]
        if len(dec) == 3:
            fr = {g: r[g, "x2_fist"] for g in dec}
            txt = "、".join(f"{g} {v:.2%}" for g, v in fr.items())
            print(f"X2 握拳：{txt}")
            print(f"  閒置（按鍵切段）可以用（都 ≤ {FIST_IDLE:.0%}）：{'是' if max(fr.values()) <= FIST_IDLE else '否'}")
            print(f"  自動切段錄詞中可以用（都 ≤ {FIST_REC:.0%}）：{'是' if max(fr.values()) <= FIST_REC else '否'}")
        else:
            print("X2：資料不齊（要 webcam、msasl、wlasl 三者），不判定")
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
