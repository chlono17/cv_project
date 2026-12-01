"""A1-2 自動切段的離線評估（依 STATUS.md「A1-2 自動切段：事先登記」；只評估，不用結果調任何參數）。

每段前面補 1.0 秒、後面補 1.5 秒沒有手的幀（Pose 沿用頭尾那一幀），從閒置狀態逐幀餵進 AutoSegmenter；
辨識中同時用只看合掌的 GestureTracker（觸發就丟掉這段）。用第一個有效段送進凍結的部署模型，與原始片段（按鍵切段）並列。

  nice python scripts/segment_eval.py

資料：webcam = data/webcam_reextract/chuyi/session{A,B}（各 150 段）；msasl = data/msasl_kp/clips_pad10_20（112 段，只描述）
先檢查：模型 sha256 等於凍結點；原始片段的機率平均等於已登記的數字，不相等就停止。
輸出：outputs/segment/eval_<資料>.csv（逐段）、summary.txt
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.gesture import PRAYER, GestureTracker  # noqa: E402
from aslcv.preprocess import preprocess  # noqa: E402
from aslcv.segment import AutoSegmenter, is_active  # noqa: E402
from msasl_eval import FROZEN_SHA, MAIN, sha256  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402

PAD_BEFORE, PAD_AFTER = 1.0, 1.5
REGISTERED = {("webcam", "sessionA"): (78.0, 96.7), ("webcam", "sessionB"): (76.7, 94.0), ("msasl", "test"): (78.6, 89.3)}


def pad(kp):
    fps = float(kp["fps"]) or 25.0
    a, b = round(PAD_BEFORE * fps), round(PAD_AFTER * fps)
    nan_h = np.full((1,) + kp["hands"].shape[1:], np.nan, kp["hands"].dtype)
    return dict(hands=np.concatenate([np.repeat(nan_h, a, 0), kp["hands"], np.repeat(nan_h, b, 0)]),
                hand_score=np.concatenate([np.zeros((a, 2), np.float32), kp["hand_score"], np.zeros((b, 2), np.float32)]),
                pose=np.concatenate([np.repeat(kp["pose"][:1], a, 0), kp["pose"], np.repeat(kp["pose"][-1:], b, 0)]),
                fps=kp["fps"], size=kp["size"])


def simulate(kp):
    """回傳 (有效段的幀編號列表, 太短丟掉的段數, 被合掌丟掉的段數)。"""
    fps, size = float(kp["fps"]) or 25.0, tuple(kp["size"])
    seg, pray = AutoSegmenter(), GestureTracker(size, only=(PRAYER,))
    segments, drops, prayed = [], 0, 0
    for i, h in enumerate(kp["hands"]):
        t = i / fps
        ev = seg.update(is_active(h), i, t)
        if ev and ev[0] == "start":
            pray.reset()
        elif ev and ev[0] == "end":
            segments.append(ev[1])
        elif ev and ev[0] == "drop":
            drops += 1
        if seg.recording() and pray.update(h, t) == PRAYER:
            seg.cancel(); prayed += 1
    return segments, drops, prayed


def predict(loaded, kp):
    probs = {}
    for name, (net, cfg, mu, sd, _) in loaded.items():
        x = preprocess(kp, cfg)
        with torch.no_grad():
            probs[name] = softmax(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy())
    probs[MAIN] = np.mean([probs["GRU"], probs["Transformer"]], 0)
    return probs


def rank_of(p, glosses, gloss):
    names = np.array(glosses)[np.argsort(-p)]
    return int(np.flatnonzero(names == gloss)[0]) + 1, names[0]


def list_clips():
    rows = [("webcam", p.parent.name, p, p.stem.rsplit("_", 1)[0])
            for p in sorted((ROOT / "data/webcam_reextract/chuyi").glob("session*/*.npz"))]
    rows += [("msasl", "test", p, p.stem.rsplit("_", 1)[1]) for p in sorted((ROOT / "data/msasl_kp/clips_pad10_20").glob("*.npz"))]
    return rows


def main():
    torch.set_num_threads(4)
    for name, rel in MODELS.items():
        h = sha256(ROOT / rel)
        if not h.startswith(FROZEN_SHA[name]):
            sys.exit(f"{name} 的 sha256 與凍結點不同，停止")
    loaded = {k: load_model(ROOT / v) for k, v in MODELS.items()}
    glosses = next(iter(loaded.values()))[4]

    rows = []
    for data, part, path, gloss in list_clips():
        kp = dict(np.load(path))
        padded = pad(kp)
        segments, drops, prayed = simulate(padded)
        r = dict(data=data, part=part, file=path.name, gloss=gloss, n_frames=len(kp["hands"]), n_segments=len(segments),
                 outcome="ok" if len(segments) == 1 else "miss" if not segments else "split", drops=drops, prayer_cancel=prayed)
        if segments:
            idx = segments[0]
            r["seg_len"] = len(idx)
            sub = {k: padded[k][idx] for k in ("hands", "hand_score", "pose")} | dict(fps=padded["fps"], size=padded["size"])
            auto = predict(loaded, sub)
        orig = predict(loaded, kp)
        for m in orig:
            r[f"rank_orig_{m}"], r[f"pred_orig_{m}"] = rank_of(orig[m], glosses, gloss)
            r[f"rank_auto_{m}"], r[f"pred_auto_{m}"] = rank_of(auto[m], glosses, gloss) if segments else (0, "")  # 沒切到算錯
        rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/segment"; out.mkdir(parents=True, exist_ok=True)
    for data, d in df.groupby("data"):
        d.to_csv(out / f"eval_{data}.csv", index=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("檢查：原始片段（按鍵切段）的機率平均 vs 已登記")
        bad = False
        for (data, part), d in df.groupby(["data", "part"]):
            t1, t3 = (d[f"rank_orig_{MAIN}"] == 1).mean() * 100, d[f"rank_orig_{MAIN}"].between(1, 3).mean() * 100
            reg = REGISTERED[(data, part)]
            same = abs(t1 - reg[0]) < 0.05 and abs(t3 - reg[1]) < 0.05
            bad |= not same
            print(f"  {data} {part}: {t1:.1f} / {t3:.1f}（登記 {reg[0]} / {reg[1]}）{'相同' if same else '**不同**'}")
        if bad:
            print("原始片段的數字與登記不同，停止（不報告切段結果）")
        else:
            for (data, part), d in df.groupby(["data", "part"]):
                n = len(d); oc = d.outcome.value_counts()
                print(f"\n==== {data} {part}：{n} 段")
                print(f"  切段：剛好一段 {oc.get('ok', 0)}、沒切到 {oc.get('miss', 0)}、切成兩段以上 {oc.get('split', 0)}；"
                      f"太短丟掉的段 {d.drops.sum()}、被合掌丟掉 {d.prayer_cancel.sum()}")
                for m in [MAIN, "GRU", "Transformer"]:
                    ro, ra = d[f"rank_orig_{m}"], d[f"rank_auto_{m}"]
                    lost = int(((ro == 1) & (ra != 1)).sum()); gained = int(((ro != 1) & (ra == 1)).sum())
                    diff = int((d[f"pred_orig_{m}"] != d[f"pred_auto_{m}"]).sum())
                    print(f"  {m:12s} 按鍵 {(ro == 1).mean():6.1%} / {ro.between(1, 3).mean():6.1%}   "
                          f"自動 {(ra == 1).mean():6.1%} / {ra.between(1, 3).mean():6.1%}   "
                          f"第一名不同 {diff} 段（對→錯 {lost}、錯→對 {gained}）")
                bad_rows = d[d.outcome != "ok"]
                if len(bad_rows):
                    print("  沒切好的段：" + "、".join(f"{r.file}（{r.outcome}，{r.n_segments} 段）" for r in bad_rows.itertuples()))
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
