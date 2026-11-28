"""MS-ASL 外部測試：用凍結的部署模型評估 MS-ASL test 切分的 30 詞片段。

依 STATUS.md「MS-ASL 外部測試：事先登記」執行，只跑一次，結果不用來修改任何設定。

  python scripts/msasl_eval.py
  python scripts/msasl_eval.py --clips data/msasl/clips_pad10_20 --list data/msasl/clips_pad10_20.csv

步驟：
  1. 檢查部署模型的 sha256 與凍結點相同（不同就停止）
  2. 用伺服器的 mediapipe 從裁好的片段抽關鍵點，快取在 data/msasl_kp/<片段資料夾名>/
  3. 與訓練、webcam 相同的 preprocess（a2d），GRU、Transformer、兩者機率平均各自預測
  4. 依登記的方式彙總：全部片段、各比劃者、各比劃者平均，以比劃者為單位 bootstrap 95% 信賴區間
輸出：outputs/msasl/eval_test.csv（逐段）、outputs/msasl/summary_test.txt（印出的全部內容）

試跑（只確認環境與流程能跑完，不需要部署模型，也看不到任何真正的結果）：
  python scripts/msasl_eval.py --dry-run --n 5
  用隨機權重的模型取代部署模型，只處理前 n 段；準確率沒有意義。
  關鍵點快取與輸出另放在 data/msasl_kp_dryrun/、outputs/msasl_dryrun/，不會混進正式評估。
"""
import argparse
import hashlib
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
from aslcv.preprocess import preprocess  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402  與 webcam 評估共用模型載入

FROZEN_SHA = {"GRU": "29da7170", "Transformer": "328dba68"}  # STATUS.md 凍結點
MAIN = "機率平均"
MIN_CLIPS = 5        # 片段少於這個數的比劃者，在「各比劃者分開」表中合併成「其他」
N_BOOT = 10_000
REF = {"webcam session B（1 人）": (76.7, 94.0), "資料集 signer 5 折（30 詞）": (80.5, None)}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract(mp4, cache):
    if not cache.exists():
        from aslcv.keypoints import Extractor
        global _EX
        if "_EX" not in globals():
            _EX = Extractor()
        kp = _EX.process_video(mp4)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **kp)
    return dict(np.load(cache))


def acc(d):
    return (d["rank"] == 1).mean() * 100, d["rank"].between(1, 3).mean() * 100


def boot_ci(d, rng):
    """以比劃者為單位重抽：回傳 (全部片段 top1, top3, 各比劃者平均 top1, top3) 各自的 2.5% 與 97.5% 分位數。"""
    per = {s: (g["rank"].to_numpy()) for s, g in d.groupby("signer_id")}
    signers = list(per)
    res = np.empty((N_BOOT, 4))
    for i in range(N_BOOT):
        pick = rng.choice(len(signers), len(signers), replace=True)
        rs = [per[signers[j]] for j in pick]
        allr = np.concatenate(rs)
        res[i] = [(allr == 1).mean(), ((allr >= 1) & (allr <= 3)).mean(),
                  np.mean([(r == 1).mean() for r in rs]), np.mean([((r >= 1) & (r <= 3)).mean() for r in rs])]
    return np.percentile(res * 100, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/msasl/clips_pad10_20")
    ap.add_argument("--list", default="data/msasl/clips_pad10_20.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="用隨機權重的模型試跑，不需要部署模型")
    ap.add_argument("--n", type=int, default=5, help="試跑時只處理前幾段")
    a = ap.parse_args()
    clip_dir, list_csv = ROOT / a.clips, ROOT / a.list

    import mediapipe
    print(f"mediapipe {mediapipe.__version__}")
    if a.dry_run:
        print("=== 試跑模式：隨機權重的模型，準確率沒有意義，只用來確認流程能跑完 ===")
        loaded = dry_models()
    else:
        for name, rel in MODELS.items():
            h = sha256(ROOT / rel)
            print(f"{name}: {rel} sha256 {h[:8]}…")
            if not h.startswith(FROZEN_SHA[name]):
                sys.exit(f"{name} 的 sha256 與凍結點（{FROZEN_SHA[name]}…）不同，停止：外部測試只能用凍結的部署模型")
        loaded = {k: load_model(ROOT / v) for k, v in MODELS.items()}
    glosses = next(iter(loaded.values()))[4]
    assert all(m[4] == glosses for m in loaded.values()), "各模型詞表需一致"

    lst = pd.read_csv(list_csv, encoding="utf-8-sig", dtype={"signer_id": str, "youtube_id": str})
    failed = lst[lst.ok != 1]
    lst = lst[lst.ok == 1]
    if a.dry_run:
        lst = lst.head(a.n)
    missing = [f for f in lst.file if not (clip_dir / f).exists()]
    if missing:
        sys.exit(f"清單上有 {len(missing)} 個片段不在 {clip_dir}，例如 {missing[:3]}；請先同步完整")

    rows = []
    cache_dir = ROOT / ("data/msasl_kp_dryrun" if a.dry_run else "data/msasl_kp") / clip_dir.name
    for i, r in enumerate(lst.itertuples(), 1):
        kp = extract(clip_dir / r.file, cache_dir / (Path(r.file).stem + ".npz"))
        n_frames = len(kp["hands"])
        hand_frames = int((~np.isnan(kp["hands"][:, :, 0, 0])).any(1).sum()) if n_frames else 0
        probs = {}
        for name, (net, cfg, mu, sd, _) in loaded.items():
            x = preprocess(kp, cfg)
            with torch.no_grad():
                probs[name] = softmax(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy())
        probs[MAIN] = np.mean([probs["GRU"], probs["Transformer"]], 0)
        for name, p in probs.items():
            order = np.argsort(-p)
            names = np.array(glosses)[order]
            rows.append(dict(model=name, file=r.file, signer_id=r.signer_id, gloss=r.word, pred=names[0],
                             rank=int(np.flatnonzero(names == r.word)[0]) + 1,
                             top3="|".join(names[:3]), top3_p="|".join(f"{v:.2f}" for v in p[order[:3]]),
                             frames=n_frames, hand_frames=hand_frames))
        if i % 20 == 0:
            print(f"  已處理 {i}/{len(lst)}")
    df = pd.DataFrame(rows)
    out = ROOT / ("outputs/msasl_dryrun" if a.dry_run else "outputs/msasl")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "eval_test.csv", index=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        report(df, failed, glosses, np.random.default_rng(a.seed))
    text = buf.getvalue()
    print(text)
    (out / "summary_test.txt").write_text(text, encoding="utf-8")
    print(f"逐段結果：{out / 'eval_test.csv'}；摘要：{out / 'summary_test.txt'}")


def dry_models():
    """試跑用：與部署模型相同的介面，但權重是隨機的。"""
    from aslcv.data import DEMO30
    from aslcv.models import NETS
    from aslcv.preprocess import FEATURE_SETS, feature_dim
    cfg = FEATURE_SETS["a2d"]
    d = feature_dim(cfg)
    torch.manual_seed(0)
    out = {}
    for name, net, layers in [("GRU", "gru", 2), ("Transformer", "transformer", 4)]:
        m = NETS[net](d, len(DEMO30), hidden=128, layers=layers).eval()
        out[name] = (m, cfg, np.zeros(d, np.float32), np.ones(d, np.float32), list(DEMO30))
    return out


def report(df, failed, glosses, rng):
    d0 = df[df.model == MAIN]
    print(f"== 資料：{len(d0)} 段、{d0.signer_id.nunique()} 位比劃者、{d0.gloss.nunique()} 個詞"
          f"（模型輸出仍為 {len(glosses)} 類）；下載或裁切失敗而排除：{len(failed)} 段")
    if len(failed):
        print(failed[["word", "signer_id", "youtube_id", "start", "error"]].to_string(index=False))
    no_hand = d0[d0.hand_frames == 0]
    print(f"全部幀都偵測不到手（照常計入）：{len(no_hand)} 段" + (f"：{', '.join(no_hand.file)}" if len(no_hand) else ""))
    print(f"每段偵測到手的幀比例：中位數 {(d0.hand_frames / d0.frames).median():.2f}")

    print("\n== 主要結果（依登記：全部片段、各比劃者平均；95% 信賴區間為以比劃者為單位的 bootstrap，"
          f"{N_BOOT:,} 次）")
    lines = []
    for name, d in df.groupby("model", sort=False):
        t1, t3 = acc(d)
        per = d.groupby("signer_id").apply(lambda g: pd.Series(acc(g), index=["t1", "t3"]))
        m1, m3 = per.t1.mean(), per.t3.mean()
        lo, hi = boot_ci(d, rng)
        lines.append(dict(模型=name, 片段數=len(d),
                          全部片段_top1=f"{t1:.1f} [{lo[0]:.1f}, {hi[0]:.1f}]", 全部片段_top3=f"{t3:.1f} [{lo[1]:.1f}, {hi[1]:.1f}]",
                          各比劃者平均_top1=f"{m1:.1f} [{lo[2]:.1f}, {hi[2]:.1f}]", 各比劃者平均_top3=f"{m3:.1f} [{lo[3]:.1f}, {hi[3]:.1f}]"))
    print(pd.DataFrame(lines).to_string(index=False))
    print(f"（主要結果是「{MAIN}」；GRU、Transformer 只列出參考）")

    print(f"\n== 各比劃者分開（{MAIN}；片段少於 {MIN_CLIPS} 段的比劃者合併成「其他」）")
    cnt = d0.signer_id.value_counts()
    grp = d0.signer_id.where(d0.signer_id.map(cnt) >= MIN_CLIPS, "其他")
    tab = d0.assign(group=grp).groupby("group").apply(
        lambda g: pd.Series({"片段數": len(g), "人數": g.signer_id.nunique(),
                             "top1": round(acc(g)[0], 1), "top3": round(acc(g)[1], 1)}))
    tab = tab.astype({"片段數": int, "人數": int}).sort_values("片段數", ascending=False)
    print(tab.to_string())
    print("每位比劃者（全部列出）：" + "、".join(
        f"{s}: {acc(g)[0]:.0f}%/{acc(g)[1]:.0f}%（{len(g)} 段）" for s, g in
        sorted(d0.groupby("signer_id"), key=lambda x: -len(x[1]))))

    print(f"\n== 逐詞（{MAIN}，top-1 / top-3，段數）")
    w = d0.groupby("gloss").apply(lambda g: f"{acc(g)[0]:.0f}% / {acc(g)[1]:.0f}%（{len(g)}）")
    print(w.to_string())
    absent = sorted(set(glosses) - set(d0.gloss))
    print(f"沒有測試片段的詞：{', '.join(absent) if absent else '無'}")

    wrong = d0[d0["rank"] != 1]
    if len(wrong):
        print(f"\n== 常見混淆（{MAIN}，真正的詞 → 猜成）")
        print(wrong.groupby(["gloss", "pred"]).size().sort_values(ascending=False).head(10).to_string())

    print("\n== 描述性對照（不做檢定）")
    t1, t3 = acc(d0)
    print(f"MS-ASL 外部測試（{MAIN}，全部片段）：top-1 {t1:.1f}%、top-3 {t3:.1f}%")
    for k, (r1, r3) in REF.items():
        print(f"{k}：top-1 {r1}%" + (f"、top-3 {r3}%" if r3 is not None else ""))


if __name__ == "__main__":
    main()
