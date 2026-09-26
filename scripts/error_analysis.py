"""錯誤分析：混淆矩陣（30 詞）＋ 以 ASL-LEX 2.0 的音韻特徵解釋常見混淆。

讀 outputs/improve/preds/<variant>.csv（3 個 seed 的比劃者獨立 CV 預測）與 data/meta/asllex/signdata.csv。
輸出：
  outputs/figures/confusion_demo30.png       30 詞混淆矩陣（每列 = 真正的詞，數值 = 被猜成各詞的比例）
  outputs/error_analysis/pairs_<vocab>.csv   每組混淆詞對與它們的 ASL-LEX 特徵是否相同
  並印出「常被搞混的詞對」與「隨機詞對」的特徵相同比例比較

WLASL 詞對應 ASL-LEX：先找同名條目，否則用第一個變體（例如 what → what_1），這些詞標記 variant=True；
我們不知道 WLASL 影片用的是哪個變體，所以這些詞的比對只能參考。

用法：python scripts/error_analysis.py --variant A_local_aug_pt_strict_h256e60
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.data import DEMO30, DEMO_CORE  # noqa: E402

FEATURES = {"Handshape.2.0": "手形", "MajorLocation.2.0": "主要位置", "Movement.2.0": "動作",
            "SignType.2.0": "單雙手類型", "SelectedFingers.2.0": "用到的手指"}
# 參考調色盤的藍色 sequential ramp（淺 → 深），0 用白色表面
BLUES = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def asllex_table(glosses):
    d = pd.read_csv(ROOT / "data/meta/asllex/signdata.csv", encoding="latin-1", low_memory=False)
    ids = d.EntryID.astype(str).str.lower()
    rows = {}
    for g in glosses:
        hit = d[ids == g]
        variant = False
        if hit.empty:
            cand = d[ids.str.replace(r"_\d+$", "", regex=True) == g].sort_values("EntryID")
            hit, variant = cand.head(1), len(cand) > 0
        elif (ids.str.replace(r"_\d+$", "", regex=True) == g).sum() > 1:
            variant = True
        if not hit.empty:
            rows[g] = dict(entry=hit.EntryID.iloc[0], variant=variant, **{k: hit[k].iloc[0] for k in FEATURES})
    return pd.DataFrame.from_dict(rows, orient="index")


def pair_table(p, lex):
    """無向詞對 → 每個 seed 平均被互相搞混的次數，加上特徵是否相同。"""
    wrong = p[p["rank"] != 1].assign(pred=p.top5.str.split("|").str[0])
    n_seeds = p.seed.nunique()
    cnt = wrong.apply(lambda r: tuple(sorted([r.gloss, r.pred])), axis=1).value_counts() / n_seeds
    rows = []
    for (a, b), c in cnt.items():
        row = dict(a=a, b=b, confusions_per_seed=round(c, 2))
        if a in lex.index and b in lex.index:
            row["variant_involved"] = bool(lex.loc[a, "variant"] or lex.loc[b, "variant"])
            for k, name in FEATURES.items():
                va, vb = lex.loc[a, k], lex.loc[b, k]
                row[name] = (va == vb) if pd.notna(va) and pd.notna(vb) else np.nan
                row[f"{name}_值"] = f"{va} / {vb}"
        rows.append(row)
    return pd.DataFrame(rows)


def baseline(glosses, lex):
    """所有可比對詞對的特徵相同比例（隨機配對的基準）。"""
    out = {name: [] for name in FEATURES.values()}
    for a, b in itertools.combinations([g for g in glosses if g in lex.index], 2):
        for k, name in FEATURES.items():
            va, vb = lex.loc[a, k], lex.loc[b, k]
            if pd.notna(va) and pd.notna(vb):
                out[name].append(va == vb)
    return {k: np.mean(v) for k, v in out.items()}


def plot_confusion(p, path):
    order = DEMO_CORE + [g for g in DEMO30 if g not in DEMO_CORE]
    pred = p.top5.str.split("|").str[0]
    cm = pd.crosstab(p.gloss, pred).reindex(index=order, columns=order, fill_value=0)
    cm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(10.5, 9.5), dpi=150)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(cm.values, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(order)), [g.upper() for g in order], rotation=90, fontsize=8, color="#444")
    ax.set_yticks(range(len(order)), [g.upper() for g in order], fontsize=8, color="#444")
    # 分隔核心詞與干擾詞；2px 表面色格線讓相鄰格子分開
    ax.set_xticks(np.arange(-.5, len(order)), minor=True); ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1); ax.tick_params(which="minor", length=0)
    ax.axhline(len(DEMO_CORE) - .5, color="#888", linewidth=1); ax.axvline(len(DEMO_CORE) - .5, color="#888", linewidth=1)
    for i in range(len(order)):  # 只標對角線與 ≥ 15% 的混淆，避免每格都有數字
        for j in range(len(order)):
            v = cm.values[i, j]
            if i == j or v >= 0.15:
                ax.text(j, i, f"{v:.0%}".replace("%", ""), ha="center", va="center", fontsize=6.5,
                        color="white" if v >= 0.5 else "#222")
    ax.set_xlabel("模型猜的詞", fontsize=10); ax.set_ylabel("真正比的詞", fontsize=10)
    ax.set_title("30 詞混淆矩陣（比劃者獨立 5 折 × 3 seed；每列加總 100%；左上 10 個為 demo 核心詞）", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("比例", fontsize=9); cb.ax.tick_params(labelsize=8)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A_local_aug_pt_strict_h256e60")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    for f in ["Noto Sans CJK TC", "Noto Serif CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "AR PL UMing TW"]:
        if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break

    p = pd.read_csv(ROOT / f"outputs/improve/preds/{a.variant}.csv", dtype={"video_id": str})
    out = ROOT / "outputs/error_analysis"; out.mkdir(parents=True, exist_ok=True)
    plot_confusion(p[p.vocab == "demo30"], ROOT / "outputs/figures/confusion_demo30.png")

    for vocab in ["demo30", "all100"]:
        d = p[p.vocab == vocab]
        glosses = sorted(d.gloss.unique())
        lex = asllex_table(glosses)
        pairs = pair_table(d, lex)
        pairs.to_csv(out / f"pairs_{vocab}.csv", index=False)
        base = baseline(glosses, lex)
        top = pairs.head(a.top)
        top_clean = top[top.variant_involved == False]  # noqa: E712
        print(f"\n===== {vocab}: {len(lex)}/{len(glosses)} glosses matched to ASL-LEX "
              f"({int(lex.variant.sum())} via variants)")
        print(f"feature-match rate: top {a.top} confused pairs vs all pairs (random baseline)")
        for name in FEATURES.values():
            print(f"  {name:8s} top{a.top}={top[name].mean():.0%} (無變體 {len(top_clean)} 組: {top_clean[name].mean():.0%})"
                  f"   baseline={base[name]:.0%}")
        cols = ["a", "b", "confusions_per_seed", "variant_involved"] + [f"{n}_值" for n in FEATURES.values()]
        print(top[cols].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
