"""用部署模型評估自錄的 webcam 片段（data/webcam/<signer>/session<k>/*.mp4）。

  python scripts/webcam_eval.py                      # 全部錄製者、全部 session
  python scripts/webcam_eval.py --signer chuyi --session A
每段片段做與訓練相同的 preprocess，同時用 GRU、Transformer 與兩者機率平均預測，與檔名的詞比對。
評估在伺服器上做即可：筆電錄完用 sync_webcam_to_server.sh 同步回來，不必把 Transformer 同步到筆電。
關鍵點來源（--source）：
  reextract（主要結果）：伺服器用 mediapipe 1.0.1 從錄下的原始影片 .mp4 重抽，快取在 data/webcam_reextract/
  laptop（對照）：筆電錄完後用 extract_webcam_local.py 從同一支影片離線抽的 .npz（data/webcam_laptop/）
決策規則只套用在主要結果；另外列出兩種來源的第一名一致率。
輸出 outputs/webcam/eval_<signer>_<session>.csv（逐段）並印出 top-1 / top-3、逐詞準確率、常見混淆。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.models import NETS  # noqa: E402
from aslcv.preprocess import PrepConfig, preprocess  # noqa: E402


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PrepConfig(**ck["cfg"])
    d_in = ck["mu"].shape[0]
    net = NETS[ck["arch"]["net"]](d_in, len(ck["glosses"]), hidden=ck["arch"]["hidden"], layers=ck["arch"]["layers"])
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net, cfg, ck["mu"], ck["sd"], ck["glosses"]


MODELS = {"GRU": "models/final/gru_demo30_a2d.pt", "Transformer": "models/final/transformer_demo30_a2d.pt"}


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def decide(df):
    """依 STATUS.md「Webcam 評估的決策規則」（評估前定下）印出判斷。"""
    t1 = df.groupby("model").apply(lambda d: (d["rank"] == 1).mean() * 100)
    print("\n== 決策規則")
    base = "機率平均" if "機率平均" in t1 else t1.idxmax()
    better = [m for m in t1.index if m != base and t1[m] - t1[base] >= 5]
    print(f"1. 模型：{base} {t1[base]:.1f}%；" + (f"改用 {better[0]}（高 {t1[better[0]] - t1[base]:.1f} 點）" if better
          else "沒有單一模型高 5 點以上 → 維持" + base))
    chosen = better[0] if better else base
    print(f"2. 門檻 60%：{chosen} {t1[chosen]:.1f}% → " + ("通過" if t1[chosen] >= 60 else
          "未通過：先看偵測失敗率，再用 session A 微調、另錄 session B 測試"))
    d = df[df.model == chosen]
    for w in ["pizza", "go"]:
        x = d[d.gloss == w]
        hits = int(x["rank"].between(1, 3).sum())
        print(f"3. {w.upper()}：前三名命中 {hits} / {len(x)} 次 → " + ("保留" if hits >= 3 else "換掉 demo 句子裡的這個詞")
              if len(x) else f"3. {w.upper()}：沒有錄到")
    x = d[d.gloss == "what"]  # 備案規則（STATUS.md 補登，在看到新 WHAT 結果之前）
    if len(x):
        hits = int(x["rank"].between(1, 3).sum())
        print(f"4. WHAT：前三名命中 {hits} / {len(x)} 次 → " + ("demo 保留 WHAT WANT" if hits >= 3
              else "demo 把 WHAT WANT 換成 WHO WANT PIZZA（Who wants pizza?）"))
    ww = d[d.gloss.isin(["what", "want"])]
    if len(ww):
        print("   WHAT ↔ WANT 互相認錯：" + "、".join(f"{t.upper()}→{p.upper()} {int(((ww.gloss == t) & (ww.pred == p)).sum())} 次"
                                          for t, p in [("what", "want"), ("want", "what")]))


def reextract(mp4_path):
    """從 .mp4 重抽關鍵點（伺服器的 mediapipe），快取到 data/webcam_reextract/。"""
    rel = mp4_path.relative_to(ROOT / "data/webcam").with_suffix(".npz")
    out = ROOT / "data/webcam_reextract" / rel
    if not out.exists():
        from aslcv.keypoints import Extractor
        global _EX
        if "_EX" not in globals():
            _EX = Extractor()
        kp = _EX.process_video(mp4_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **kp)
    return dict(np.load(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", default="*")
    ap.add_argument("--session", default="*")
    ap.add_argument("--source", default="both", choices=["reextract", "laptop", "both"])
    a = ap.parse_args()
    import mediapipe
    print(f"伺服器 mediapipe {mediapipe.__version__}（重抽用）")
    loaded = {k: load_model(ROOT / v) for k, v in MODELS.items() if (ROOT / v).exists()}
    glosses = next(iter(loaded.values()))[4]
    assert all(m[4] == glosses for m in loaded.values()), "各模型詞表需一致"
    files = sorted(p for p in (ROOT / "data/webcam").glob(f"{a.signer}/session{a.session}/*.mp4") if ".tmp" not in p.name)
    if not files:
        print("找不到錄製檔：data/webcam/<signer>/session<k>/*.mp4"); return
    def laptop_npz(f):
        return ROOT / "data/webcam_laptop" / f.relative_to(ROOT / "data/webcam").with_suffix(".npz")
    sources = ["reextract", "laptop"] if a.source == "both" else [a.source]
    if "laptop" in sources and not all(laptop_npz(f).exists() for f in files):
        print(f"筆電離線抽的關鍵點不齊（{sum(laptop_npz(f).exists() for f in files)} / {len(files)}），laptop 來源只評估有的部分")
    rows = []
    for f, src in [(f, src) for f in files for src in sources if src == "reextract" or laptop_npz(f).exists()]:
        gloss = f.stem.rsplit("_", 1)[0]
        kp = reextract(f) if src == "reextract" else dict(np.load(laptop_npz(f)))
        probs = {}
        for name, (net, cfg, mu, sd, _) in loaded.items():
            x = preprocess(kp, cfg)
            with torch.no_grad():
                probs[name] = softmax(net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy())
        if len(probs) > 1:
            probs["機率平均"] = np.mean(list(probs.values()), 0)
        for name, p in probs.items():
            order = np.argsort(-p)
            names = np.array(glosses)[order]
            rank = int(np.flatnonzero(names == gloss)[0]) + 1 if gloss in glosses else -1
            rows.append(dict(source=src, model=name, signer=f.parent.parent.name, session=f.parent.name, file=f.name, gloss=gloss,
                             pred=names[0], rank=rank, top3="|".join(names[:3]),
                             top3_p="|".join(f"{v:.2f}" for v in p[order[:3]])))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/webcam"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"eval_{a.signer.replace('*', 'all')}_{a.session.replace('*', 'all')}.csv", index=False)
    main_src = "reextract" if "reextract" in sources else sources[0]
    if len(sources) == 2:
        w = df.pivot_table(index=["model", "file"], columns="source", values="pred", aggfunc="first")
        if "laptop" in w:
            w = w.dropna()
            print("== 兩種關鍵點來源的第一名一致率（伺服器重抽 vs 筆電離線抽）："
                  + "、".join(f"{m} {(g.reextract == g.laptop).mean():.0%}（{len(g)} 段）" for m, g in w.groupby(level=0)))
    summ = df.groupby(["source", "signer", "session", "model"], sort=False).agg(
        n=("file", "size"), top1=("rank", lambda r: (r == 1).mean()), top3=("rank", lambda r: r.between(1, 3).mean()))
    print(f"== 整體（主要結果 = {main_src}）"); print((summ.assign(top1=summ.top1 * 100, top3=summ.top3 * 100)).round(1).to_string())
    df_all, df = df, df[df.source == main_src]
    core = ["want", "pizza", "what", "need", "doctor", "mother", "like", "who", "go", "school"]
    per = df[df.gloss.isin(core)].pivot_table(index="gloss", columns="model", values="rank",
                                              aggfunc=lambda r: f"{(r == 1).mean():.0%}/{r.between(1, 3).mean():.0%}")
    print("\n== 10 個核心詞（top-1 / top-3）"); print(per.reindex(core).to_string())
    decide(df)  # 決策規則只用主要結果
    for name, d in df.groupby("model", sort=False):
        wrong = d[d["rank"] != 1]
        if len(wrong):
            print(f"\n== {name} 常見混淆（真正的詞 → 猜成）")
            print(wrong.groupby(["gloss", "pred"]).size().sort_values(ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
