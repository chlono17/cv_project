"""期末簡報用的圖：全部用 matplotlib 從 outputs/ 的結果檔畫，不改任何既有檔案。
讀原始結果檔：消融（outputs/ablation3d，配對方式同 final_compare.py）、模型比較（outputs/final/compare_table.csv）、
  webcam session B（outputs/webcam/eval_chuyi_B.csv）、LLM 延遲（outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv）、
  詞彙規模（outputs/vocab_scale/summary_ladder.csv）。
沒有逐筆結果檔的數字照抄 report_draft.md／STATUS.md（各函式註解寫出處）：兩者機率平均、三種評估的區間、ASL-LEX 比對、
  手勢 G1L、LLM 判分、lattice、YOLO／速度稽核／v2-MSASL。
尺寸以「在 1920×1080 投影片上顯示的 px ÷ 100」為英吋，字級 ≥ 17pt（約等於投影片上 24px）。
  nice python scripts/make_figures.py
輸出：outputs/figures/slides/*.png（資料夾已有檔案就停，不覆蓋）
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from final_compare import nested_deep  # noqa: E402

OUT = REPO / "outputs/figures/slides"

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
BG, INK, SOFT, GRID = "#FAFAF7", "#1D2329", "#5B6C75", "#DDE3E2"
TEAL, ORANGE, GREY = "#2E7D74", "#D9692B", "#8A9BA3"
plt.rcParams.update({
    "font.family": "Noto Sans CJK TC", "font.size": 18, "axes.edgecolor": GRID, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": INK, "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.titlesize": 20,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 14,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def vgrid(ax):
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)


def hgrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)


# 1 消融：15 組配對差值（seed × 折）。預訓練 = 巢狀選模 a2d − a2d_nopt；特徵 = GRU 256 外層測試
def ablation_diffs(vocab):
    A3 = REPO / "outputs/ablation3d"

    def outer(label):
        d = pd.read_csv(A3 / f"{vocab}_{label}.csv")
        return d[(d.split == "outer") & (d.hidden == 256)].set_index(["seed", "fold"]).top1 * 100

    nested = {k: nested_deep(vocab, k)[0].set_index(["seed", "fold"]).top1 * 100 for k in ("a2d", "a2d_nopt")}
    base = outer("a2d")
    return {"pretrain": (nested["a2d"] - nested["a2d_nopt"]).sort_index().values,
            "angles": (base - outer("2d")).sort_index().values, "angz": (outer("a") - base).sort_index().values,
            "wrist": (outer("a2db") - base).sort_index().values, "palm": (outer("a2dp") - base).sort_index().values}


def ablation():
    D = {v: ablation_diffs(v) for v in ("all100", "demo30")}
    rows = [("pretrain", "預訓練（1,892 詞）"), ("angles", "加手指關節角度"), ("angz", "角度改含深度 z"),
            ("wrist", "加手腕深度"), ("palm", "再加掌寬")]
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (v, name) in zip(axes, [("all100", "100 詞"), ("demo30", "30 詞")]):
        for r, (k, _) in enumerate(rows):
            vals = np.array(D[v][k]); y = r + rng.uniform(-0.18, 0.18, len(vals))
            ax.scatter(vals, y, s=70, color=TEAL, alpha=0.7, lw=0, zorder=3)
            m = vals.mean(); ax.plot([m, m], [r - 0.32, r + 0.32], color=ORANGE, lw=4, zorder=4)
            ax.text(1.02, r, f"{m:+.1f}\n{(vals > 0).sum()}/15 變好", va="center", ha="left", fontsize=16, color=INK, transform=ax.get_yaxis_transform())
        ax.axvline(0, color=SOFT, ls="--", lw=1.2)
        ax.set_xlim(-8, 13); ax.set_title(name); vgrid(ax)
        ax.set_xlabel("top-1 差值（百分點），往右 = 變好")
    axes[0].set_yticks(range(len(rows)), [l for _, l in rows]); axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=7)
    save(fig, "ablation")


# 2 模型比較（outputs/final/compare_table.csv；兩者平均取 report_draft §6.4）
def models():
    t = pd.read_csv(REPO / "outputs/final/compare_table.csv").set_index(["vocab", "model"]).top1
    names = ["SVM", "RF", "GRU 不預訓練", "GRU", "Transformer"]
    labels = ["SVM", "RF", "GRU\n不預訓練", "GRU\n預訓練", "Transformer\n預訓練", "兩者\n機率平均"]
    ens = {"demo30": 80.5, "all100": 73.6}
    fig, ax = plt.subplots(figsize=(10.4, 7.0))
    x = np.arange(len(labels)); w = 0.38
    for i, (v, lab, c) in enumerate([("demo30", "30 詞", TEAL), ("all100", "100 詞", GREY)]):
        vals = [t[(v, n)] for n in names] + [ens[v]]
        b = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=lab)
        ax.bar_label(b, fmt="%.1f", padding=4, fontsize=16, color=INK)
    ax.set_xticks(x, labels, fontsize=17); ax.set_ylim(0, 100); ax.set_ylabel("top-1（%）")
    ax.legend(frameon=False, loc="upper left", ncol=2); hgrid(ax); ax.tick_params(axis="x", length=0)
    save(fig, "models")


# 3 webcam session B：每段的名次（outputs/webcam/eval_chuyi_B.csv，伺服器重抽、兩者機率平均）
def webcam():
    d = pd.read_csv(REPO / "outputs/webcam/eval_chuyi_B.csv")
    d = d[(d.source == "reextract") & (d.model == "機率平均")].copy()
    d["k"] = d.file.str.extract(r"_(\d+)\.")[0].astype(int)
    g = d.groupby("gloss")
    order = sorted(g.groups, key=lambda w: ((g.get_group(w)["rank"] == 1).sum(), (g.get_group(w)["rank"] <= 3).sum(), w))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 7.6))
    for ax, words in zip(axes, [order[:15], order[15:]]):
        for r, w in enumerate(words):
            ranks = g.get_group(w).sort_values("k")["rank"].values
            for c, rk in enumerate(ranks):
                col = ORANGE if rk == 1 else GREY if rk <= 3 else BG
                ax.add_patch(plt.Rectangle((c + 0.06, r + 0.08), 0.88, 0.84, color=col, ec=GREY if rk > 3 else col, lw=1.2))
        ax.set_xlim(0, 5); ax.set_ylim(len(words), 0)
        ax.set_yticks(np.arange(len(words)) + 0.5, [w.upper() for w in words], fontsize=16)
        ax.set_xticks([]); ax.tick_params(axis="y", length=0)
        for s in ax.spines.values(): s.set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ORANGE, label="第一名就對"), Patch(color=GREY, label="在前三名內"),
                        Patch(facecolor=BG, edgecolor=GREY, label="不在前三名")],
               loc="lower center", ncol=3, frameon=False, fontsize=17, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2)
    n1, n3 = int((d["rank"] == 1).sum()), int((d["rank"] <= 3).sum())
    print("webcam B top1", n1, "top3", n3, "of", len(d))
    save(fig, "webcam_b")


# 4 三種評估（數字取 report_draft §6.4、§6.7、§6.8～6.9）
def evals():
    rows = [("WLASL 比劃者分組\n5 折 × 3 seed", 80.5, None, None, TEAL),
            ("webcam session B\n1 人、150 段", 76.7, 64.0, 88.0, ORANGE),
            ("MS-ASL 全部片段\n9 人、112 段", 78.6, 75.0, 89.1, ORANGE),
            ("MS-ASL 每人權重相同", 83.6, 72.3, 93.9, ORANGE)]
    fig, ax = plt.subplots(figsize=(16.6, 5.6))
    for r, (lab, v, lo, hi, c) in enumerate(rows):
        if lo is not None:
            ax.plot([lo, hi], [r, r], color=SOFT, lw=3, solid_capstyle="round")
            ax.text(hi + 0.8, r, f"{lo:.1f}～{hi:.1f}", va="center", fontsize=16, color=SOFT)
        else:
            ax.text(v + 1.2, r, "沒有區間（看 5 折是否同向）", va="center", fontsize=16, color=SOFT)
        ax.scatter([v], [r], s=260, color=c, zorder=3)
        ax.text(v, r - 0.3, f"{v:.1f}%", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_ylim(len(rows) - 0.5, -0.75)
    ax.set_xlim(50, 100); ax.set_xlabel("30 詞 top-1（%），線段 = 95% 區間"); vgrid(ax); ax.tick_params(axis="y", length=0)
    save(fig, "evals")


# 5 錯誤分析（report_draft §6.6：ASL-LEX 標註比對）
def confusion():
    cats = ["手的位置相同", "動作相同", "手形相同"]
    top, rnd = [50, 62, 15], [31, 47, 5]
    fig, ax = plt.subplots(figsize=(10.4, 7.0))
    x = np.arange(3); w = 0.38
    for i, (vals, lab, c) in enumerate([(top, "最常混淆的 20 組詞", ORANGE), (rnd, "隨機配對的詞", GREY)]):
        b = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=lab)
        ax.bar_label(b, fmt="%d%%", padding=4, fontsize=17, color=INK)
    ax.set_xticks(x, cats, fontsize=18); ax.set_ylim(0, 80); ax.set_ylabel("符合的比例（%）")
    ax.legend(frameon=False, loc="upper right"); hgrid(ax); ax.tick_params(axis="x", length=0)
    save(fig, "confusion")


# 6 手勢 G1L（STATUS「S4 重跑（G1L）結果與定案」）
def gesture():
    labs = ["1 根手指", "2 根手指", "3 根手指", "比讚", "搖手", "合掌", "握拳"]
    vals = [10, 9, 9, 5, 1, 8, 9]
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    b = ax.barh(labs, vals, color=[ORANGE if v <= 5 else TEAL for v in vals], height=0.62)
    ax.bar_label(b, labels=[f"{v}/10" for v in vals], padding=6, fontsize=17, color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, 11); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_xlabel("認出的段數（每種 10 段）")
    vgrid(ax); ax.tick_params(axis="y", length=0)
    save(fig, "gesture")


# 7 LLM 逐詞模式：判分（STATUS「判分結果」）＋ 延遲（outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv）
def llm():
    d = pd.read_csv(REPO / "outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16.6, 6.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    bars = a.bar(["意思對", "文法對", "繁中對"], [20, 19, 18], color=TEAL, width=0.55)
    a.bar_label(bars, labels=["20/20", "19/20", "18/20"], padding=4, fontsize=17, color=INK)
    a.set_ylim(0, 22); a.set_yticks([0, 5, 10, 15, 20]); a.set_title("20 句中幾句對"); hgrid(a); a.tick_params(axis="x", length=0)
    s = np.sort(d.secs.values)
    b.scatter(s, np.arange(len(s)), s=80, color=TEAL, zorder=3)
    b.axvline(3, color=ORANGE, ls="--", lw=2); b.text(2.95, len(s) - 0.5, "上限 3 秒", ha="right", va="top", color=ORANGE, fontsize=17)
    b.set_xlim(0, 3.5); b.set_yticks([]); b.spines["left"].set_visible(False)
    b.set_xlabel("每句延遲（秒，暖機後；一點 = 一句）"); b.set_title(f"延遲 {s.min():.2f}～{s.max():.2f} 秒"); vgrid(b)
    fig.tight_layout(w_pad=4)
    print("llm n", len(d), "retries", int(d.retries.sum()))
    save(fig, "llm")


# 8 整句模式（STATUS「lattice dev 執行紀錄」「lattice 測試集結果」：詞全對 @3，100 組）
def lattice():
    labs = ["取第一名\n（不用 LLM）", "qwen3.5\n4b", "qwen3.8\n27b（選定）", "gpt-oss\n120b（參考）"]
    dev, test = [53, 64, 70, 71], [50, 64, 69, 80]
    fig, ax = plt.subplots(figsize=(10.4, 7.0))
    x = np.arange(4); w = 0.38
    for i, (vals, lab, c) in enumerate([(dev, "dev（WLASL 預測）", GREY), (test, "測試集（自錄 webcam）", TEAL)]):
        bb = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=lab)
        ax.bar_label(bb, padding=4, fontsize=17, color=INK)
    ax.set_xticks(x, labs, fontsize=17); ax.set_ylim(0, 100); ax.set_ylabel("100 組中有詞全對候選的組數")
    ax.legend(frameon=False, loc="upper left"); hgrid(ax); ax.tick_params(axis="x", length=0)
    save(fig, "lattice")


# 9 詞彙規模（outputs/vocab_scale/summary_ladder.csv，兩模型平均、不預訓練）
def vocab():
    d = pd.read_csv(REPO / "outputs/vocab_scale/summary_ladder.csv")
    d = d[(d.net == "ens") & (d.pretrain == "nopt")].sort_values("rung")
    fig, ax = plt.subplots(figsize=(10.4, 7.0))
    x = np.arange(len(d))
    for col, lab, c in [("top10", "前 10 名內", TEAL), ("top5", "前 5 名內", GREY), ("top1", "第一名", ORANGE)]:
        ax.plot(x, d[col], marker="o", ms=10, lw=3, color=c, label=lab)
        for xi, v in zip(x, d[col]): ax.text(xi, v + (-6 if col == "top5" else 2.5), f"{v:.1f}", ha="center", fontsize=16, color=INK)
    ax.set_xticks(x, [f"{r:,} 詞\n（test {n:,} 支）" for r, n in zip(d.rung, d.n_test)], fontsize=16)
    ax.set_ylim(0, 100); ax.set_ylabel("準確率（%）"); ax.legend(frameon=False, loc="lower left"); hgrid(ax)
    ax.tick_params(axis="x", length=0)
    save(fig, "vocab")


# 10 其他延伸（STATUS「v2-B 人工標註真值版」「速度稽核」「MS-ASL 資料擴充：結果」）
def extras():
    panels = [("YOLO vs MediaPipe", ["MediaPipe", "YOLO"], [67.5, 19.3], "人工標註 274 隻手抓到（%）"),
              ("動作快時", ["快的幀", "其他幀"], [62.9, 95.9], "MediaPipe 偵測到手（%）"),
              ("加 MS-ASL 訓練", ["v1", "v2-MSASL"], [78.6, 89.3], "MS-ASL test top-1（%）")]
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.6))
    for ax, (t, labs, vals, yl) in zip(axes, panels):
        b = ax.bar(labs, vals, color=[TEAL, GREY], width=0.55)
        ax.bar_label(b, fmt="%.1f", padding=4, fontsize=17, color=INK)
        ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_title(yl, fontsize=17, fontweight="normal", color=SOFT)
        hgrid(ax); ax.tick_params(axis="x", length=0)
    fig.tight_layout(w_pad=3)
    save(fig, "extras")


if __name__ == "__main__":
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} 已有檔案，不覆蓋")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (ablation, models, webcam, evals, confusion, gesture, llm, lattice, vocab, extras):
        f()
