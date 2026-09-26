"""診斷圖（不訓練）：WANT vs WHAT、TELL vs WHO 的 ① 手腕深度 (b) ② 掌寬 隨時間變化。

每支影片取偵測到較多幀的那隻手（slot），依 preprocess 相同方式裁掉休息幀、校正長寬比、以肩寬為單位：
  ① 手腕深度 = (Pose 同側手腕 z − 兩肩 z 平均) / 肩寬      （與特徵 wrist_depth 相同）
  ② 掌寬     = |食指 MCP(5) − 小指 MCP(17)|（2D）/ 肩寬    （手指彎曲不影響；手掌轉向時會變窄）
重取樣成 32 點（缺值先插值）後畫各類別平均 ± 標準差。
可分性：每支影片取「平均值」與「後 1/4 − 前 1/4 的變化量」兩種摘要，算兩類之間的 AUC（0.5 = 分不開）。
事先訂的判準：掌寬任一摘要在任一詞對 AUC ≥ 0.75 就算分得開，才把掌寬加成特徵。

輸出 outputs/figures/depth_palm_diagnosis.png、outputs/error_analysis/depth_palm_auc.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import KP_DIR, load_meta  # noqa: E402

PAIRS = [("want", "what"), ("tell", "who")]
COLORS = ["#2a78d6", "#eb6834"]  # 參考調色盤類別色第 1、2 格
L = 32


def interp_resample(x):
    t = np.arange(len(x)); ok = ~np.isnan(x)
    if ok.sum() < 2:
        return None
    x = np.interp(t, t[ok], x[ok])
    return np.interp(np.linspace(0, len(x) - 1, L), t, x)


def signals(video_id):
    z = np.load(KP_DIR / f"{video_id}.npz")
    hands, pose = z["hands"].astype(float), z["pose"].astype(float)
    w, h = z["size"]
    present = ~np.isnan(hands[:, :, 0, 0])
    if not present.any():
        return None
    idx = np.flatnonzero(present.any(1)); a, b = max(idx[0] - 2, 0), idx[-1] + 3
    hands, pose, present = hands[a:b], pose[a:b], present[a:b]
    ar = w / h
    sh = pose[:, [11, 12]]
    sw = np.nanmedian(np.hypot((sh[:, 0, 0] - sh[:, 1, 0]) * ar, sh[:, 0, 1] - sh[:, 1, 1]))
    slot = int(present[:, 1].sum() >= present[:, 0].sum())  # 1 = Right slot = 比劃者右手
    wrist = 16 if slot == 1 else 15
    depth = (pose[:, wrist, 2] - pose[:, [11, 12], 2].mean(1)) * ar / sw
    hs = hands[:, slot]
    palm = np.hypot((hs[:, 5, 0] - hs[:, 17, 0]) * ar, hs[:, 5, 1] - hs[:, 17, 1]) / sw
    d, p = interp_resample(depth), interp_resample(palm)
    return None if d is None or p is None else (d, p)


def auc(pos, neg):
    """Mann–Whitney AUC；方向不重要，取 max(auc, 1 − auc)。"""
    pos, neg = np.asarray(pos), np.asarray(neg)
    s = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    return max(s, 1 - s)


def main():
    for f in ["Noto Sans CJK TC", "Noto Serif CJK TC"]:
        if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    meta = load_meta()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150, sharex=True)
    rows = []
    x = np.linspace(0, 100, L)
    for r, pair in enumerate(PAIRS):
        data = {}
        for g in pair:
            sig = [signals(v) for v in meta[meta.gloss == g].video_id]
            sig = [s for s in sig if s is not None]
            data[g] = (np.stack([s[0] for s in sig]), np.stack([s[1] for s in sig]))
        for c, (name, unit) in enumerate([("① 手腕深度（相對肩膀，÷ 肩寬）", "depth"), ("② 掌寬（÷ 肩寬）", "palm")]):
            ax = axes[r, c]
            for k, g in enumerate(pair):
                arr = data[g][c]
                m, sd = arr.mean(0), arr.std(0)
                ax.fill_between(x, m - sd, m + sd, color=COLORS[k], alpha=0.15, linewidth=0)
                ax.plot(x, m, color=COLORS[k], linewidth=2, label=f"{g.upper()}（{len(arr)} 支）")
            a_, b_ = data[pair[0]][c], data[pair[1]][c]
            q = L // 4
            for summ, fa, fb in [("mean", a_.mean(1), b_.mean(1)),
                                 ("change", a_[:, -q:].mean(1) - a_[:, :q].mean(1), b_[:, -q:].mean(1) - b_[:, :q].mean(1))]:
                rows.append(dict(pair=f"{pair[0]}/{pair[1]}", signal=unit, summary=summ, auc=round(auc(fa, fb), 3),
                                 n=f"{len(fa)}/{len(fb)}"))
            best = max(r_["auc"] for r_ in rows[-2:])
            ax.set_title(f"{pair[0].upper()} vs {pair[1].upper()}：{name}　最佳 AUC {best:.2f}", fontsize=9.5)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8); ax.set_axisbelow(True)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8, colors="#555")
            ax.legend(fontsize=8, frameon=False)
            if r == 1:
                ax.set_xlabel("影片進度（%，已裁掉休息幀）", fontsize=9)
    fig.suptitle("類別平均 ± 標準差（每支影片取比劃較多的那隻手；該詞的全部影片）", fontsize=10)
    fig.tight_layout()
    out = ROOT / "outputs/figures/depth_palm_diagnosis.png"; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig)
    df = pd.DataFrame(rows); (ROOT / "outputs/error_analysis").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "outputs/error_analysis/depth_palm_auc.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
