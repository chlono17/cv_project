"""報告用的統計圖（只讀伺服器上已有的結果檔，不重新訓練；只用 CPU）。

只畫統計圖：不放任何影片畫面、關鍵點動畫或人臉。字型用 Noto Sans CJK TC（繁體中文）。
配色：dataviz 參考調色盤的前三格（藍 #2a78d6、橘 #eb6834、青綠 #1baf7a；validate_palette.js all-pairs 通過，
青綠對白底 < 3:1 → 有青綠的圖一律直接標註）。每張圖下方附一行說明與 STATUS.md 出處。
  CUDA_VISIBLE_DEVICES="" nice -n 19 python scripts/make_report_figures.py
輸出：docs/figures/fig1_vocab_scale.png … fig8_lattice.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv import lattice as L  # noqa: E402

O = Path("/home/chuyi/cv_project/outputs")
FIG = ROOT / "docs/figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1"

plt.rcParams.update({
    "font.family": "Noto Sans CJK TC", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2,
})


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def save(fig, name, caption, source):
    fig.canvas.draw()  # 量出圖（含刻度文字）的實際下緣，說明放在它下面，避免重疊
    y0 = fig.get_tightbbox(fig.canvas.get_renderer()).y0 / fig.get_figheight()
    fig.text(0.01, y0 - 0.015, f"{caption}\n〔STATUS.md：{source}〕", fontsize=8, color=MUTED, ha="left", va="top")
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}：{caption}")


def bar_labels(ax, bars, vals, fmt="{:.0f}%", tops=None):
    """數值標在柱子（或誤差線）上方，不被誤差線擋住。"""
    for i, (b, v) in enumerate(zip(bars, vals)):
        y = max(b.get_height(), tops[i]) if tops is not None and np.isfinite(tops[i]) else b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, y + 1, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK2)


# ---------- 1. 詞彙規模 ----------
def fig1():
    r = pd.read_csv(O / "vocab_scale/runs.csv")
    e = r[(r.net == "ens") & (r.pretrain == "nopt")]
    g = e.groupby("rung")[["top1", "top5", "top10"]].agg(["mean", "min", "max"]) * 100
    x = g.index.to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for col, color, mk, name in [("top10", AQUA, "s", "top-10"), ("top5", ORANGE, "^", "top-5"), ("top1", BLUE, "o", "top-1")]:
        m, lo, hi = g[(col, "mean")], g[(col, "min")], g[(col, "max")]
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=color, marker=mk, markersize=7, capsize=3, label=name,
                    markeredgecolor="white", markeredgewidth=1.2)
        ax.text(x[-1] * 1.08, m.iloc[-1], f"{name} {m.iloc[-1]:.0f}%", color=INK2, va="center", fontsize=9)
        ax.text(x[0] / 1.08, m.iloc[0], f"{m.iloc[0]:.0f}%", color=INK2, va="center", ha="right", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x]); ax.minorticks_off()
    ax.set_xlim(70, 3600); ax.set_ylim(0, 100)
    ax.set_xlabel("詞數（官方 WLASL 子集，扣掉缺片）"); ax.set_ylabel("官方 test 準確率（%）")
    ax.set_title("詞越多越難認：第一名從 68% 降到 33%，但正確答案多半在前 10 名", fontsize=11, loc="left", color=INK)
    ax.legend(loc="lower left", ncol=3)
    save(fig, "fig1_vocab_scale.png", "GRU + Transformer 機率平均、不預訓練；點 = 3 個 seed 平均，誤差線 = 3 seed 的最小～最大", "v2-A 結果")


# ---------- 2. 影片數分組 ----------
GROUPS = [(2, 2, "2"), (3, 4, "3–4"), (5, 9, "5–9"), (10, 10 ** 6, "≥10")]


def fig2():
    pw2 = pd.read_csv(O / "vocab_scale/per_word_2000.csv")
    amp = pd.read_csv(O / "vocab_scale/amplitude_word.csv")[["gloss", "n_videos"]]
    t = pw2.merge(amp, on="gloss")
    t["k1"] = t[[c for c in t if c.startswith("top1_2000")]].mean(axis=1) * t.n_test
    t["k5"] = t[[c for c in t if c.startswith("top5_2000")]].mean(axis=1) * t.n_test
    cv = pd.read_csv(O / "speed_audit/per_word.csv")
    cv["k1"], cv["k5"] = cv.top1 * cv.n_tested, cv.top5 * cv.n_tested
    rows = []
    for lo, hi, name in GROUPS:
        a = t[t.n_videos.between(lo, hi)]
        b = cv[cv.n_videos.between(lo, hi)]
        rows.append(dict(group=name, off_w=len(a), off_n=int(a.n_test.sum()), off1=a.k1.sum(), off5=a.k5.sum(),
                         cv_w=len(b), cv_n=int(b.n_tested.sum()), cv1=b.k1.sum(), cv5=b.k5.sum()))
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    w = 0.38
    xs = np.arange(len(d))
    for ax, kk, title in [(axes[0], "1", "top-1"), (axes[1], "5", "top-5")]:
        for i, (pre, color, name) in enumerate([("off", BLUE, "官方 test（2000 詞，3 seed 平均）"), ("cv", ORANGE, "5 折交叉驗證（1,985 詞）")]):
            p = d[f"{pre}{kk}"] / d[f"{pre}_n"] * 100
            ci = np.array([wilson(round(k), n) for k, n in zip(d[f"{pre}{kk}"], d[f"{pre}_n"])]) * 100
            bars = ax.bar(xs + (i - 0.5) * w, p, w * 0.92, color=color, label=name,
                          yerr=[np.nan_to_num(p - ci[:, 0]), np.nan_to_num(ci[:, 1] - p)], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            bar_labels(ax, bars, p, tops=ci[:, 1])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{g} 支\n（{ow}／{cw} 詞）" for g, ow, cw in zip(d.group, d.off_w, d.cv_w)], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("每個詞的可用影片數（括號：官方 test／交叉驗證的詞數）")
    axes[0].set_ylabel("準確率（%，該組測試影片合併）"); axes[0].set_ylim(0, 105)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("影片越多越好認：只有 3–4 支影片的詞明顯較差", x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, "fig2_videos_per_word.png", "誤差線 = Wilson 95% 區間；「2 支」組很小（官方 test 5 支、交叉驗證 30 支影片），只能參考；交叉驗證依影片分折、不分比劃者，會偏高",
         "v2-A 結果；速度稽核：交叉驗證與判定結果")


# ---------- 3. X10 學習曲線 ----------
def fig3():
    lc = pd.read_csv(O / "learning_curve/runs.csv")
    e = lc[lc.model == "機率平均"]
    per_seed = e.groupby(["vocab", "frac", "seed"]).top1.mean().reset_index()
    g = per_seed.groupby(["vocab", "frac"]).top1.agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for vocab, color, mk, name in [("demo30", BLUE, "o", "demo30（30 詞）"), ("all100", ORANGE, "^", "all100（100 詞）")]:
        x = g[g.vocab == vocab]
        m = x["mean"] * 100
        ax.errorbar(x.frac * 100, m, yerr=[m - x["min"] * 100, x["max"] * 100 - m], color=color, marker=mk, markersize=7, capsize=3,
                    label=name, markeredgecolor="white", markeredgewidth=1.2)
        ax.text(102, m.iloc[-1], f"{name} {m.iloc[-1]:.1f}%", va="center", fontsize=9, color=INK2)
    ax.set_xlim(20, 135); ax.set_ylim(40, 90); ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("使用的訓練影片比例（%，每個詞分開抽）"); ax.set_ylabel("signer 5 折 top-1（%）")
    ax.set_title("影片加到 100% 還在上升（demo30 75%→100% 多數折上升）", loc="left", fontsize=11, color=INK)
    ax.legend(loc="lower right")
    save(fig, "fig3_learning_curve.png", "GRU + Transformer 機率平均；點 = 3 seed 平均（每個 seed 先取 5 折平均），誤差線 = seed 最小～最大；不能外推到更多影片",
         "X10 結果")


# ---------- 4. MediaPipe vs YOLO 人工真值 ----------
CATS = [("normal", "正常"), ("fast", "快速"), ("blur", "模糊"), ("dropped", "掉幀")]


def fig4():
    g = pd.read_csv(O / "yolo_eval/n640/gt_hands.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.38
    xs = np.arange(len(CATS) + 1)
    labels = []
    for i, (model, color, name) in enumerate([("mediapipe", BLUE, "MediaPipe（v1 設定）"), ("yolo", ORANGE, "YOLO26n-pose（Hand Keypoints 訓練）")]):
        ps, los, his = [], [], []
        for cat, _ in [("all", "全部")] + CATS:
            x = g[(g.model == model) & ((g.category == cat) | (cat == "all"))]
            k, n = int(x.found.sum()), len(x)
            lo, hi = wilson(k, n)
            ps.append(k / n * 100); los.append(lo * 100); his.append(hi * 100)
            if i == 0:
                labels.append(n)
        ps = np.array(ps)
        bars = ax.bar(xs + (i - 0.5) * w, ps, w * 0.92, color=color, label=name,
                      yerr=[ps - np.array(los), np.array(his) - ps], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        bar_labels(ax, bars, ps, tops=np.array(his))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}\n（{k} 隻手）" for n, k in zip(["全部"] + [c[1] for c in CATS], labels)], fontsize=9)
    ax.set_ylim(0, 115); ax.set_ylabel("偵測率（%，抓到的人工標註手）")
    ax.set_title("對人工真值：YOLO 只抓到 19% 的手，MediaPipe 68%", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "fig4_gt_detection.png", "200 張人工標註（274 隻手）；抓到 = 手腕在真值 1 個手掌長內；誤差線 = Wilson 95% 區間；只算模型範圍內的幀結果相同",
         "v2-B 人工標註：真值版結果")


# ---------- 5. 合成模糊 ----------
def fig5():
    m = pd.read_csv(O / "yolo_eval/n640/metric2.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for model, color, mk, name in [("mediapipe", BLUE, "o", "MediaPipe"), ("yolo", ORANGE, "^", "YOLO26n")]:
        x = m[m.model == model].groupby("k").agg(det=("n_det", lambda s: s.clip(upper=2).sum()), n=("n_det", "size")).reset_index()
        p = x.det / (2 * x.n) * 100
        ci = np.array([wilson(int(k), int(2 * n)) for k, n in zip(x.det, x.n)]) * 100
        ax.fill_between(x.k, ci[:, 0], ci[:, 1], color=color, alpha=0.15, lw=0)
        ax.plot(x.k, p, color=color, marker=mk, markersize=7, label=name, markeredgecolor="white", markeredgewidth=1.2)
        ax.text(34.5, p.iloc[-1], f"{name} {p.iloc[-1]:.0f}%", va="center", fontsize=9, color=INK2)
        ax.text(-1, p.iloc[0], f"{p.iloc[0]:.0f}%", va="center", ha="right", fontsize=8, color=INK2)
    ax.set_xticks([0, 9, 17, 25, 33]); ax.set_xlim(-5, 45); ax.set_ylim(0, 100)
    ax.set_xlabel("合成動作模糊的核長（像素；0 = 原圖）"); ax.set_ylabel("偵測率（%，抓到的手數 ÷ 2）")
    ax.set_title("模糊越強越抓不到手；YOLO 一開始就低很多", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper right")
    save(fig, "fig5_blur.png", "172 幀（MediaPipe 雙手都抓到的幀）× 5 種核長，每格 344 隻手；色帶 = Wilson 95% 區間；兩者都用單張圖模式", "v2-B 結果（指標 2）")


# ---------- 6. 速度 ----------
def fig6():
    pw = pd.read_csv(O / "speed_audit/per_word.csv").dropna(subset=["speed_p90", "top1"])
    q = pd.qcut(pw.speed_p90, 5, labels=["最慢\n1/5", "2", "3", "4", "最快\n1/5"])
    g = pw.groupby(q, observed=False).agg(top1=("top1", "mean"), n=("gloss", "size"), lo=("speed_p90", "min"), hi=("speed_p90", "max"))
    rng = np.random.default_rng(0)
    ci = []
    for _, x in pw.groupby(q, observed=False):
        v = x.top1.to_numpy()
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        ci.append(np.percentile(bs, [2.5, 97.5]))
    ci = np.array(ci) * 100
    txt = (O / "speed_audit/mechanism_summary.txt").read_text()
    import re
    fast, slow = (float(v) for v in re.search(r"快幀 ([\d.]+)%、其他 ([\d.]+)%", txt).groups())
    nf, ns = (int(v) for v in re.search(r"幀數：快 (\d+)、其他 (\d+)", txt).groups())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    p = g.top1 * 100
    bars = ax.bar(range(5), p, 0.6, color=BLUE, yerr=[p - ci[:, 0], ci[:, 1] - p], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    bar_labels(ax, bars, p, tops=ci[:, 1])
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{c}\n{lo:.1f}–{hi:.1f}" for c, lo, hi in zip(g.index, g.lo, g.hi)], fontsize=8)
    ax.set_ylim(0, 60); ax.set_ylabel("交叉驗證 top-1（%，各詞平均）")
    ax.set_xlabel("詞的速度五等分（各 397 詞；下排 = 速度範圍，肩寬／秒）")
    ax.set_title("快的詞沒有比較難認（判定：不支持）", loc="left", fontsize=10, color=INK)
    ax = axes[1]
    vals = [slow, fast]
    cis = [wilson(round(slow / 100 * ns), ns), wilson(round(fast / 100 * nf), nf)]
    bars = ax.bar([0, 1], vals, 0.55, color=[BLUE, ORANGE],
                  yerr=[[v - c[0] * 100 for v, c in zip(vals, cis)], [c[1] * 100 - v for v, c in zip(vals, cis)]], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    bar_labels(ax, bars, vals, "{:.1f}%")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"其他幀\n（{ns:,} 幀）", f"快幀\n（{nf:,} 幀）"], fontsize=8)
    ax.set_ylim(0, 110); ax.set_ylabel("MediaPipe 手部偵測率（%）")
    ax.set_title("但快的時候 MediaPipe 常抓不到手", loc="left", fontsize=10, color=INK)
    save(fig, "fig6_speed.png", "左：1,985 詞、誤差線 = 以詞 bootstrap 95% 區間；右：快幀 = Pose 手腕速度 > 全資料 90 百分位（4.50 肩寬／秒），裁切範圍內，誤差線 Wilson（極窄）",
         "速度稽核：交叉驗證與判定結果；速度稽核：便宜部分的結果（3c）")


# ---------- 7. v2-2000 ----------
def fig7():
    c = pd.read_csv(O / "v2_verify/final_eval/clips.csv")
    m = pd.read_csv(O / "v2_verify/final_eval/wlasl_cv_compare.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw=dict(width_ratios=[1, 1.2]))
    ax = axes[0]
    wl = [m.cv_top1.mean() * 100, m.cv_top5.mean() * 100]
    wc = [(c.rank2000 == 1).mean() * 100, (c.rank2000 <= 5).mean() * 100]
    xs = np.arange(2); w = 0.38
    b1 = ax.bar(xs - w / 2, wl, w * 0.92, color=BLUE, label="WLASL 交叉驗證（同 50 詞）")
    b2 = ax.bar(xs + w / 2, wc, w * 0.92, color=ORANGE, label="webcam 最終 session（150 次）")
    bar_labels(ax, b1, wl); bar_labels(ax, b2, wc)
    ax.set_xticks(xs); ax.set_xticklabels(["top-1", "top-5"]); ax.set_ylim(0, 100); ax.set_ylabel("命中率（%）")
    ax.set_title("webcam 比 WLASL 低約 15 點", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    order = ["≥80%", "50–80%", "<50%"]
    g = m.groupby("tier_top5").agg(n=("gloss", "size"), passed=("passed", "sum")).reindex(order)
    ax.bar(range(3), g.n, 0.6, color="#d9d8d3", label="該組詞數")
    bars = ax.bar(range(3), g.passed, 0.6, color=BLUE, label="webcam 通過")
    for i, (n, k) in enumerate(zip(g.n, g.passed)):
        ax.text(i, n + 0.5, f"{int(k)}/{int(n)} 通過", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"WLASL top-5\n{o}" for o in order], fontsize=9)
    ax.set_ylim(0, 40); ax.set_ylabel("詞數")
    ax.set_title("依 WLASL 難度分組的 webcam 通過數", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("v2-2000：隨機 50 詞在 webcam 上通過 33/50 = 66%（95% CI 52–78%）", x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, "fig7_v2_2000.png", "通過 = 3 次中至少 2 次正確答案在前 5 名；錄製者 1 人、照參考影片模仿；交叉驗證不分比劃者、偏高；兩邊每詞的相關 ρ = 0.15，這個樣本量無法判斷",
         "v2-2000 webcam 驗證：最終 session 結果")


# ---------- 8. lattice ----------
def lattice_score(f):
    rows = [json.loads(x) for x in open(f) if x.strip()]
    t = [r["sequence"].split() for r in rows]
    h = [L.hit_rank(r["cands"], tt) for r, tt in zip(rows, t)]
    base = sum(L.same_words(L.top1(r["positions"]), tt) for r, tt in zip(rows, t))
    return len(rows), sum(x is not None for x in h), base


def fig8():
    lat = O / "lattice"
    dev = [("qwen3.5:4b", "runs_dev_lattices_qwen3.5-4b_v3.jsonl"), ("qwen3.5:9b", "runs_dev_lattices_qwen3.5-9b_v3.jsonl"),
           ("gpt-oss:20b", "runs_dev_lattices_gpt-oss-20b_v3.jsonl"), ("qwen3.8:27b", "runs_dev_lattices_qwen3.8-27b_v3.jsonl"),
           ("gpt-oss:120b（參考）", "runs_dev_lattices_gpt-oss-120b_v3.jsonl")]
    test = [("qwen3.5:4b", "runs_test_lattices_qwen3.5-4b_baseline.jsonl"), ("qwen3.8:27b", "runs_test_lattices_qwen3.8-27b_v3.jsonl"),
            ("gpt-oss:120b（參考）", "runs_test_lattices_gpt-oss-120b_v3.jsonl")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw=dict(width_ratios=[6, 4]), sharey=True)
    for ax, items, title in [(axes[0], dev, "dev（WLASL，100 個 lattice）"), (axes[1], test, "測試集（session A，100 個，只跑一次）")]:
        names, vals, cis, base = ["對照組\n詞@1"], [], [], None
        for name, f in items:
            n, k3, b = lattice_score(lat / f)
            base = (b, n)
            names.append(name.replace("（", "\n（"))
            vals.append(k3 / n * 100); cis.append(wilson(k3, n))
        b, n = base
        allv = [b / n * 100] + vals
        allci = [wilson(b, n)] + cis
        colors = [MUTED] + [ORANGE if "27b" in nm else BLUE for nm in names[1:]]
        bars = ax.bar(range(len(allv)), allv, 0.6, color=colors,
                      yerr=[[v - c[0] * 100 for v, c in zip(allv, allci)], [c[1] * 100 - v for v, c in zip(allv, allci)]],
                      error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        bar_labels(ax, bars, allv, tops=np.array([c[1] * 100 for c in allci]))
        ax.set_xticks(range(len(allv))); ax.set_xticklabels(names, fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        if ax is axes[0]:
            ax.axhline(63, color=INK2, lw=1, ls="--", label="規則 2 門檻：詞@3 ≥ 63（對照組 53 + 10）")
            ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("詞@3（%，前 3 個候選有詞全對）"); axes[0].set_ylim(0, 100)
    fig.suptitle("LLM 從前三名造句：qwen3.8:27b 詞@3 比對照組（每個位置取第一名）多約 17～19 點", x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, "fig8_lattice.png", "橘 = 選定模型 qwen3.8:27b（demo 用 Groq 版）；灰 = 對照組詞@1；120b 是看完 dev 才加的參考、不能被選；誤差線 Wilson（同序列 5 次抽樣相關，實際更寬）；意思@3 未畫",
         "lattice dev 執行紀錄；lattice 測試集結果")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8]:
        f()
