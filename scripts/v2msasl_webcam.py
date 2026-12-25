"""v2-MSASL vs v1 在 webcam session A 上的比較（登記見 STATUS.md「v2-MSASL 在 webcam session A 上與 v1 比較：事先登記」）。

只評估、不訓練、不改任何模型或 data/：讀伺服器重抽的快取關鍵點 data/webcam_reextract/chuyi/sessionA/*.npz（150 段），
v1（models/final，凍結）與 v2-MSASL（models/v2/msasl，selection.json 選定、seed 0）各自 GRU + Transformer 機率平均，
前處理用各模型檔內存的 cfg、mu、sd（與 webcam_eval.py 相同）。只跑一次：outputs/v2msasl_webcam/DONE 存在就拒絕。
檢查：v1 sha256 = 凍結點；v1 的 top-1／top-3 要等於 session A 最終報告的 78.0／96.7，不同就停止、不報 v2。
判定：v2 − v1 的 top-1 差（以段配對），以詞為單位的 bootstrap 95% 區間（2,000 次、種子 0、百分位法），依序：
  下界 > 0 → 變好；上界 < 0 → 變差；下界 > −5 → 沒有明顯變差（可接受）；其他 → 無法判斷。top-3 只描述。
  CUDA_VISIBLE_DEVICES="" nice -n 19 python scripts/v2msasl_webcam.py
輸出 outputs/v2msasl_webcam/：clips.csv（逐段）、words.csv（逐詞）、summary.txt、DONE
"""
import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.preprocess import preprocess  # noqa: E402
from webcam_eval import load_model, softmax  # noqa: E402

OUT = ROOT / "outputs/v2msasl_webcam"
KP = ROOT / "data/webcam_reextract/chuyi/sessionA"
V1 = {"GRU": ("models/final/gru_demo30_a2d.pt", "29da7170"), "Transformer": ("models/final/transformer_demo30_a2d.pt", "328dba68")}
V1_EXPECT = (78.0, 96.7)      # STATUS「session A 最終報告」機率平均
N_BOOT, SEED = 2000, 0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def v2_paths():
    sel = json.loads((ROOT / "outputs/v2_msasl/selection.json").read_text())
    assert sel["combo"] == "機率平均" and not sel["dry_run"], sel
    return {"GRU": f"models/v2/msasl/gru_h{sel['choice']['gru']}_s0_v2.pt",
            "Transformer": f"models/v2/msasl/transformer_h{sel['choice']['transformer']}_s0_v2.pt"}


def predict(paths, files, glosses_ref):
    nets = {k: load_model(ROOT / p) for k, p in paths.items()}
    for net, cfg, mu, sd, gl in nets.values():
        assert gl == glosses_ref, "詞表順序需一致"
    rows = []
    for f in files:
        kp = dict(np.load(f))
        gloss = f.stem.rsplit("_", 1)[0]
        ps = []
        for net, cfg, mu, sd, _ in nets.values():
            x = preprocess(kp, cfg)
            with torch.no_grad():
                ps.append(softmax(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy()))
        p = np.mean(ps, 0)
        names = np.array(glosses_ref)[np.argsort(-p)]
        rows.append(dict(file=f.name, gloss=gloss, pred=names[0], rank=int(np.flatnonzero(names == gloss)[0]) + 1,
                         top3="|".join(names[:3])))
    return pd.DataFrame(rows)


def boot_ci(df, col):
    """以詞為單位的 bootstrap：每次有放回抽 30 個詞（帶著各詞全部段），算 v2 − v1 的平均差（百分點）。"""
    per = df.groupby("gloss")[[f"{col}_v1", f"{col}_v2"]].agg(["sum", "count"])
    s1, s2, n = per[(f"{col}_v1", "sum")].values, per[(f"{col}_v2", "sum")].values, per[(f"{col}_v1", "count")].values
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(n), size=(N_BOOT, len(n)))
    d = (s2[idx].sum(1) - s1[idx].sum(1)) / n[idx].sum(1) * 100
    return np.percentile(d, [2.5, 97.5])


def verdict(lo, hi):
    if lo > 0:
        return "變好"
    if hi < 0:
        return "變差"
    if lo > -5:
        return "沒有明顯變差（可接受）"
    return "無法判斷（這個樣本量無法判斷）"


def main():
    if (OUT / "DONE").exists():
        sys.exit(f"{OUT / 'DONE'} 已存在：依登記只跑一次，拒絕重跑")
    for name, (p, pre) in V1.items():
        if not sha256(ROOT / p).startswith(pre):
            sys.exit(f"{p} 的 sha256 不是凍結點 {pre}…，停止")
    files = sorted(KP.glob("*.npz"))
    if len(files) != 150:
        sys.exit(f"快取關鍵點應有 150 個，實際 {len(files)}，停止")
    glosses = load_model(ROOT / V1["GRU"][0])[4]
    v2 = v2_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("v2-MSASL 模型：" + "、".join(f"{k} {p}（{sha256(ROOT / p)[:8]}…）" for k, p in v2.items()))
        a = predict({k: v[0] for k, v in V1.items()}, files, glosses)
        v1_t1, v1_t3 = (a["rank"] == 1).mean() * 100, (a["rank"] <= 3).mean() * 100
        print(f"v1 重現檢查：top-1 {v1_t1:.1f}、top-3 {v1_t3:.1f}（應為 {V1_EXPECT[0]}、{V1_EXPECT[1]}）")
        ok = (round(v1_t1, 1), round(v1_t3, 1)) == V1_EXPECT
    if not ok:
        (OUT / "v1_check_failed.txt").write_text(buf.getvalue(), encoding="utf-8")
        print(buf.getvalue())
        sys.exit("v1 重現檢查不通過，停止、沒有跑 v2")
    (OUT / "DONE").write_text("started\n")        # v2 開始預測前上鎖：之後不論結果都算跑過
    b = predict(v2, files, glosses)
    df = a.merge(b, on=["file", "gloss"], suffixes=("_v1", "_v2"))
    df["top1_v1"], df["top1_v2"] = (df.rank_v1 == 1).astype(int), (df.rank_v2 == 1).astype(int)
    df["top3_v1"], df["top3_v2"] = (df.rank_v1 <= 3).astype(int), (df.rank_v2 <= 3).astype(int)
    df.to_csv(OUT / "clips.csv", index=False)
    words = df.groupby("gloss")[["top1_v1", "top1_v2", "top3_v1", "top3_v2"]].sum()
    words["top1_diff"] = words.top1_v2 - words.top1_v1
    words.sort_values(["top1_diff", "top1_v1"]).to_csv(OUT / "words.csv")
    with redirect_stdout(buf):
        print(f"\n== 整體（150 段，機率平均）")
        res = {}
        for col, lab in (("top1", "top-1"), ("top3", "top-3")):
            x1, x2 = df[f"{col}_v1"].mean() * 100, df[f"{col}_v2"].mean() * 100
            lo, hi = boot_ci(df, col)
            res[col] = (x1, x2, lo, hi)
            print(f"{lab}：v1 {x1:.1f}%（{df[f'{col}_v1'].sum()}/150）、v2 {x2:.1f}%（{df[f'{col}_v2'].sum()}/150）；"
                  f"v2 − v1 {x2 - x1:+.1f} 點，以詞 bootstrap 95% 區間 [{lo:+.1f}, {hi:+.1f}]")
            print(f"  配對：v2 對 v1 錯 {int(((df[f'{col}_v2'] == 1) & (df[f'{col}_v1'] == 0)).sum())} 段、"
                  f"v1 對 v2 錯 {int(((df[f'{col}_v1'] == 1) & (df[f'{col}_v2'] == 0)).sum())} 段")
        x1, x2, lo, hi = res["top1"]
        print(f"\n== 判定（登記規則，只看 top-1）：區間 [{lo:+.1f}, {hi:+.1f}] → {verdict(lo, hi)}")
        print("\n== 逐詞 top-1 正確次數（各 5 段，v1 → v2；只描述）")
        for g, r in words.sort_values(["top1_diff", "top1_v1"]).iterrows():
            print(f"  {g.upper():<11} {r.top1_v1} → {r.top1_v2}（{r.top1_diff:+d}）   top-3 {r.top3_v1} → {r.top3_v2}")
        print("變好的詞：" + ("、".join(f"{g.upper()} {r.top1_diff:+d}" for g, r in words[words.top1_diff > 0].iterrows()) or "無"))
        print("變差的詞：" + ("、".join(f"{g.upper()} {r.top1_diff:+d}" for g, r in words[words.top1_diff < 0].iterrows()) or "無"))
        wrong = df[df.rank_v2 != 1]
        print("\n== v2 的錯誤（真正的詞 → 猜成）：" + "、".join(f"{t.upper()}→{p.upper()} {n}" for (t, p), n in
                                                    wrong.groupby(["gloss", "pred_v2"]).size().sort_values(ascending=False).items()))
    (OUT / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    (OUT / "DONE").write_text("done\n")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
