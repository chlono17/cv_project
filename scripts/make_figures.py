"""期末簡報用的圖：每張圖的數字都由這支程式從結果檔讀出或重算，不手抄（2026-12-20 改：原本有幾張照抄報告數字）。
  消融            outputs/ablation3d（配對方式同 final_compare.py）
  模型比較        outputs/final/compare_table.csv、ensemble_paired.csv
  webcam B        outputs/webcam/eval_chuyi_B.csv（名次）、ci_session_B.csv（以詞重抽的區間）
  三種評估        ensemble_paired.csv、ci_session_B.csv、outputs/msasl/summary_test.txt（msasl_eval.py 的以人重抽區間）
  手勢 G1L        outputs/gesture_tune_g1l/dev_CURL=1.3.csv（S4 定案門檻）
  LLM 逐詞        docs/llm_air_judge.csv（判分）、outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv（延遲）
  整句模式        outputs/lattice/runs_{dev,test}_*.jsonl，用 aslcv.lattice 重算詞全對
  詞彙規模        outputs/vocab_scale/summary_ladder.csv
  其他延伸        outputs/yolo_eval/n640/gt_hands.csv、outputs/speed_audit/mechanism_summary.txt、outputs/{msasl,v2_msasl}/eval_test.csv
錯誤分析不在這裡畫：直接用 error_analysis.py 跑出來的 outputs/figures/confusion_demo30.png。
尺寸以「在 1920×1080 投影片上顯示的 px ÷ 100」為英吋，字級 ≥ 17pt（約等於投影片上 24px）。
  nice python scripts/make_figures.py --out outputs/figures/slides_v2
輸出資料夾已有檔案就停，不覆蓋
"""
import argparse
import json
import re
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
sys.path.insert(0, str(REPO / "src"))
from final_compare import nested_deep  # noqa: E402
from aslcv import lattice as L  # noqa: E402

O = REPO / "outputs"
OUT = None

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
    A3 = O / "ablation3d"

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


# 2 模型比較（compare_table.csv；兩者機率平均 = ensemble_paired.csv 的 score 列）
def models():
    t = pd.read_csv(O / "final/compare_table.csv").set_index(["vocab", "model"]).top1
    names = ["SVM", "RF", "GRU 不預訓練", "GRU", "Transformer"]
    labels = ["SVM", "RF", "GRU\n不預訓練", "GRU\n預訓練", "Transformer\n預訓練", "兩者\n機率平均"]
    e = pd.read_csv(O / "final/ensemble_paired.csv")
    e = e[(e.kind == "score") & (e.model == "機率平均")].set_index("vocab").top1
    ens = {"demo30": e["demo30"], "all100": e["all100"]}
    print("ensemble", ens)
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
    d = pd.read_csv(O / "webcam/eval_chuyi_B.csv")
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


# 4 三種評估：交叉驗證（ensemble_paired.csv）、webcam B（ci_session_B.csv）、MS-ASL（msasl_eval.py 的 summary_test.txt）
def evals():
    e = pd.read_csv(O / "final/ensemble_paired.csv")
    cv = e[(e.vocab == "demo30") & (e.kind == "score") & (e.model == "機率平均")].top1.iloc[0]
    ci = pd.read_csv(O / "webcam/ci_session_B.csv").set_index("metric").loc["top-1"]
    line = next(l for l in (O / "msasl/summary_test.txt").read_text().splitlines() if l.strip().startswith("機率平均"))
    n = [float(x) for x in re.findall(r"[\d.]+", line)]   # 片段數, 全部 top1 [lo, hi], 全部 top3 [..], 各人 top1 [lo, hi], ...
    rows = [("WLASL 比劃者分組\n5 折 × 3 seed", cv, None, None, TEAL),
            ("webcam session B\n1 人、150 段", ci.point * 100, ci.boot_lo * 100, ci.boot_hi * 100, ORANGE),
            (f"MS-ASL 全部片段\n{int(n[0])} 段", n[1], n[2], n[3], ORANGE),
            ("MS-ASL 每人權重相同", n[7], n[8], n[9], ORANGE)]
    print("evals", [(r[1], r[2], r[3]) for r in rows])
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
    ax.set_xlim(50, 100); ax.set_xlabel("30 詞 top-1（%），線段 = 95% 區間（bootstrap）"); vgrid(ax); ax.tick_params(axis="y", length=0)
    save(fig, "evals")


# 6 手勢 G1L：S4 定案門檻（CURL 1.3）在 G1L 上的結果，hit = 認出正確手勢
def gesture():
    d = pd.read_csv(O / "gesture_tune_g1l/dev_CURL=1.3.csv")
    d = d[d.cond == "G1L"]
    names = [("one", "1 根手指"), ("two", "2 根手指"), ("three", "3 根手指"), ("thumb", "比讚"), ("wave", "搖手"), ("prayer", "合掌"), ("fist", "握拳")]
    vals = [int((d[d.gloss == g].outcome == "hit").sum()) for g, _ in names]
    tot = [int((d.gloss == g).sum()) for g, _ in names]
    print("gesture", vals, tot)
    labs = [l for _, l in names]
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    b = ax.barh(labs, vals, color=[ORANGE if v <= t / 2 else TEAL for v, t in zip(vals, tot)], height=0.62)
    ax.bar_label(b, labels=[f"{v}/{t}" for v, t in zip(vals, tot)], padding=6, fontsize=17, color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, max(tot) + 1); ax.set_xlabel(f"認出的段數（每種 {max(tot)} 段）")
    vgrid(ax); ax.tick_params(axis="y", length=0)
    save(fig, "gesture")


# 7 LLM 逐詞模式：判分（docs/llm_air_judge.csv）＋ 延遲（outputs/llm_compare/bench_air_qwen3.5-4b_improved.csv）
def llm():
    d = pd.read_csv(O / "llm_compare/bench_air_qwen3.5-4b_improved.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16.6, 6.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    j = pd.read_csv(REPO / "docs/llm_air_judge.csv")
    k = [int(j[c].sum()) for c in ("meaning", "grammar", "zh_ok")]
    bars = a.bar(["意思對", "文法對", "繁中對"], k, color=TEAL, width=0.55)
    a.bar_label(bars, labels=[f"{v}/{len(j)}" for v in k], padding=4, fontsize=17, color=INK)
    a.set_ylim(0, len(j) + 2); a.set_title(f"{len(j)} 句中幾句對"); hgrid(a); a.tick_params(axis="x", length=0)
    s = np.sort(d.secs.values)
    b.scatter(s, np.arange(len(s)), s=80, color=TEAL, zorder=3)
    b.axvline(3, color=ORANGE, ls="--", lw=2); b.text(2.95, len(s) - 0.5, "上限 3 秒", ha="right", va="top", color=ORANGE, fontsize=17)
    b.set_xlim(0, 3.5); b.set_yticks([]); b.spines["left"].set_visible(False)
    b.set_xlabel("每句延遲（秒，暖機後；一點 = 一句）"); b.set_title(f"延遲 {s.min():.2f}～{s.max():.2f} 秒"); vgrid(b)
    fig.tight_layout(w_pad=4)
    print("llm n", len(d), "retries", int(d.retries.sum()))
    save(fig, "llm")


# 8 整句模式：每組 lattice 的 3 個候選裡有沒有「詞全對」（aslcv.lattice.hit_rank）；取第一名 = 每個位置拿第一名
def lattice():
    def score(split, tag):
        rs = [json.loads(l) for l in open(O / f"lattice/runs_{split}_lattices_{tag}.jsonl")]
        rs = [r for r in rs if not r.get("warmup")]
        hit = sum(L.hit_rank(r["cands"], r["sequence"].split()) is not None for r in rs)
        top = sum(L.same_words(L.top1(r["positions"]), r["sequence"].split()) for r in rs)
        return hit, top, len(rs)

    tags = {"dev": ["qwen3.5-4b_v3", "qwen3.8-27b_v3", "gpt-oss-120b_v3"],
            "test": ["qwen3.5-4b_baseline", "qwen3.8-27b_v3", "gpt-oss-120b_v3"]}
    res = {k: [score(k, t) for t in v] for k, v in tags.items()}
    print("lattice", res)
    n = res["test"][0][2]
    labs = ["取第一名\n（不用 LLM）", "qwen3.5\n4b", "qwen3.8\n27b（選定）", "gpt-oss\n120b（參考）"]
    fig, ax = plt.subplots(figsize=(10.4, 7.0))
    x = np.arange(4); w = 0.38
    for i, (k, lab, c) in enumerate([("dev", "dev（WLASL 預測）", GREY), ("test", "測試集（自錄 webcam）", TEAL)]):
        vals = [res[k][0][1]] + [h for h, _, _ in res[k]]
        bb = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=lab)
        ax.bar_label(bb, padding=4, fontsize=17, color=INK)
    ax.set_xticks(x, labs, fontsize=17); ax.set_ylim(0, n); ax.set_ylabel(f"{n} 組中有詞全對候選的組數")
    ax.legend(frameon=False, loc="upper left"); hgrid(ax); ax.tick_params(axis="x", length=0)
    save(fig, "lattice")


# 9 詞彙規模（outputs/vocab_scale/summary_ladder.csv，兩模型平均、不預訓練）
def vocab():
    d = pd.read_csv(O / "vocab_scale/summary_ladder.csv")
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


# 10 其他延伸：YOLO 人工標註（gt_hands.csv）、速度稽核（speed_audit.py --mechanism 的 summary）、v1 vs v2-MSASL（eval_test.csv）
def extras():
    g = pd.read_csv(O / "yolo_eval/n640/gt_hands.csv").groupby("model").found
    yolo = (g.mean() * 100).reindex(["mediapipe", "yolo"]).values
    n_hands = int(g.count()["mediapipe"])
    m = re.search(r"快幀 ([\d.]+)%、其他 ([\d.]+)%", (O / "speed_audit/mechanism_summary.txt").read_text())
    speed = [float(m.group(1)), float(m.group(2))]
    acc = [(pd.read_csv(O / f"{d}/eval_test.csv").query("model == '機率平均'")["rank"] == 1).mean() * 100 for d in ("msasl", "v2_msasl")]
    print("extras", yolo, speed, acc)
    panels = [(["MediaPipe", "YOLO"], yolo, f"人工標註 {n_hands} 隻手抓到（%）"),
              (["快的幀", "其他幀"], speed, "MediaPipe 偵測到手（%）"),
              (["v1", "v2-MSASL"], acc, "MS-ASL test top-1（%）")]
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.6))
    for ax, (labs, vals, yl) in zip(axes, panels):
        b = ax.bar(labs, vals, color=[TEAL, GREY], width=0.55)
        ax.bar_label(b, fmt="%.1f", padding=4, fontsize=17, color=INK)
        ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_title(yl, fontsize=17, fontweight="normal", color=SOFT)
        hgrid(ax); ax.tick_params(axis="x", length=0)
    fig.tight_layout(w_pad=3)
    save(fig, "extras")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(O / "figures/slides_v2"))
    OUT = Path(ap.parse_args().out)
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} 已有檔案，不覆蓋")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (ablation, models, webcam, evals, gesture, llm, lattice, vocab, extras):
        f()
