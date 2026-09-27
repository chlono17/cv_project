"""用部署模型評估自錄的 webcam 片段（data/webcam/<signer>/session<k>/*.npz）。

  python scripts/webcam_eval.py                      # 全部錄製者、全部 session
  python scripts/webcam_eval.py --signer chuyi --session A
每段片段做與訓練相同的 preprocess，模型預測後與檔名的詞比對。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/final/gru_demo30_a2d.pt"))
    ap.add_argument("--signer", default="*")
    ap.add_argument("--session", default="*")
    a = ap.parse_args()
    net, cfg, mu, sd, glosses = load_model(a.model)
    files = sorted((ROOT / "data/webcam").glob(f"{a.signer}/session{a.session}/*.npz"))
    if not files:
        print("找不到錄製檔：data/webcam/<signer>/session<k>/*.npz"); return
    rows = []
    for f in files:
        gloss = f.stem.rsplit("_", 1)[0]
        x = preprocess(dict(np.load(f)), cfg)
        with torch.no_grad():
            s = net(torch.tensor((x - mu) / sd, dtype=torch.float32)[None])[0].numpy()
        order = np.argsort(-s)
        rank = int(np.flatnonzero(np.array(glosses)[order] == gloss)[0]) + 1 if gloss in glosses else -1
        rows.append(dict(signer=f.parent.parent.name, session=f.parent.name, file=f.name, gloss=gloss,
                         pred=glosses[order[0]], rank=rank, top3="|".join(np.array(glosses)[order[:3]])))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/webcam"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"eval_{a.signer.replace('*', 'all')}_{a.session.replace('*', 'all')}.csv", index=False)
    for (sg, ss), d in df.groupby(["signer", "session"]):
        print(f"== {sg}/{ss}: {len(d)} 段；top-1 {(d['rank'] == 1).mean():.1%}，top-3 {d['rank'].between(1, 3).mean():.1%}")
    per = df.groupby("gloss").agg(n=("file", "size"), top1=("rank", lambda r: (r == 1).mean()),
                                  top3=("rank", lambda r: r.between(1, 3).mean())).sort_values("top1")
    print("\n逐詞（全部片段）："); print(per.round(2).to_string())
    wrong = df[df["rank"] != 1]
    if len(wrong):
        print("\n常見混淆（真正的詞 → 猜成）："); print(wrong.groupby(["gloss", "pred"]).size().sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
