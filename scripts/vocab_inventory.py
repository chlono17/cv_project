"""v2-A 詞彙規模的資料盤點（只讀 metadata 與關鍵點檔是否存在，不訓練）。

詞表 = WLASL_v0.3.json 的詞順序前 N 個（官方 WLASL100/300/1000/2000）；可用影片 = 有 data/keypoints/<id>.npz 的影片。
輸出（不進 git）：
  /home/chuyi/cv_project/outputs/vocab_scale/inventory.csv           每詞：可用影片數、signer 數、官方 train/val/test 支數、缺片數
  /home/chuyi/cv_project/outputs/vocab_scale/inventory_summary.txt   影片數分組、≥2 signer 詞數、各官方子集的詞數與影片數、可驗證詞資料條件
用法：python scripts/vocab_inventory.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KP = ROOT / "data/keypoints"
OUT = Path("/home/chuyi/cv_project/outputs/vocab_scale")
RUNGS = [100, 300, 1000, 2000]


def wlasl_instances():
    """WLASL_v0.3.json 攤平：每支影片一列（gloss_idx = 詞在 json 的順序）。"""
    rows = []
    for gi, e in enumerate(json.load(open(ROOT / "data/meta/WLASL_v0.3.json"))):
        for ins in e["instances"]:
            rows.append(dict(video_id=str(ins["video_id"]), gloss=e["gloss"], gloss_idx=gi, split=ins["split"],
                             signer_id=ins["signer_id"]))
    df = pd.DataFrame(rows)
    df["available"] = df.video_id.map(lambda v: (KP / f"{v}.npz").exists())
    return df


def main():
    df = wlasl_instances()
    missing = set(open(ROOT / "data/meta/missing.txt").read().split())
    df["in_missing_txt"] = df.video_id.isin(missing)
    a = df[df.available]
    g = df.groupby(["gloss_idx", "gloss"])
    inv = pd.DataFrame(dict(
        n_json=g.size(), n_available=g.available.sum(), n_missing=g.in_missing_txt.sum(),
        n_signers=a.groupby(["gloss_idx", "gloss"]).signer_id.nunique(),
        train=a[a.split == "train"].groupby(["gloss_idx", "gloss"]).size(),
        val=a[a.split == "val"].groupby(["gloss_idx", "gloss"]).size(),
        test=a[a.split == "test"].groupby(["gloss_idx", "gloss"]).size())).fillna(0).astype(int).reset_index()
    inv["rung"] = inv.gloss_idx.map(lambda i: next(r for r in RUNGS if i < r))
    inv["data_verifiable"] = (inv.test >= 1) & (inv.train >= 3) & (inv.n_signers >= 2)
    reasons = []
    for r in inv.itertuples():
        why = [s for c, s in [(r.test < 1, "test 0 支"), (r.train < 3, f"train {r.train} 支 < 3"),
                              (r.n_signers < 2, f"signer {r.n_signers} 位 < 2")] if c]
        reasons.append("；".join(why))
    inv["unverifiable_reason"] = reasons
    OUT.mkdir(parents=True, exist_ok=True)
    inv.to_csv(OUT / "inventory.csv", index=False)

    lines = ["v2-A 詞彙規模盤點（WLASL_v0.3.json；可用 = 有關鍵點檔）", ""]
    lines.append(f"json 影片 {len(df)}、可用 {df.available.sum()}、missing.txt 列出 {len(missing)}；"
                 f"不可用但不在 missing.txt：{(~df.available & ~df.in_missing_txt).sum()}；可用但在 missing.txt：{(df.available & df.in_missing_txt).sum()}")
    lines.append(f"有關鍵點檔但不在 json：{len(set(p.stem for p in KP.glob('*.npz')) - set(df.video_id))}")
    lines.append(f"train/test video_id 重疊：{len(set(a[a.split == 'train'].video_id) & set(a[a.split == 'test'].video_id))}")
    lines.append("")
    for top in RUNGS:
        s = inv[inv.gloss_idx < top]
        sa = a[a.gloss_idx < top]
        bins = pd.cut(s.n_available, [-1, 0, 1, 2, 4, 9, 10**6], labels=["0", "1", "2", "3–4", "5–9", "≥10"]).value_counts().sort_index()
        lines.append(f"== WLASL{top}：{top} 詞，可用影片 ≥1 的詞 {(s.n_available > 0).sum()}，可用影片 {len(sa)}"
                     f"（json {s.n_json.sum()}，缺 {s.n_json.sum() - len(sa)}，{len(sa) / s.n_json.sum():.0%} 可用）")
        lines.append(f"   官方切分可用支數：train {(sa.split == 'train').sum()}、val {(sa.split == 'val').sum()}、test {(sa.split == 'test').sum()}；"
                     f"有 train 的詞 {(s.train > 0).sum()}、有 test 的詞 {(s.test > 0).sum()}、train 與 test 都有 {((s.train > 0) & (s.test > 0)).sum()}")
        lines.append("   每詞可用影片數分組（詞數）：" + "、".join(f"{k} 支 {v}" for k, v in bins.items()))
        lines.append(f"   ≥2 位 signer 的詞：{(s.n_signers >= 2).sum()}；符合可驗證詞資料條件（test ≥1、train ≥3、≥2 signer）：{s.data_verifiable.sum()}")
        lines.append(f"   每詞可用影片數 中位數 {s.n_available.median():.0f}、平均 {s.n_available.mean():.1f}；signer 數（可用影片）{sa.signer_id.nunique()}")
        lines.append("")
    txt = "\n".join(lines)
    (OUT / "inventory_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
