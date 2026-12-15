"""v2 webcam 驗證的伺服器端檢查與評估（依 STATUS.md「v2 webcam 驗證：事先登記」第 7 點；只用 CPU）。

  CUDA_VISIBLE_DEVICES="" python scripts/v2_verify_eval.py --check-practice   # 練習 session 送回後：檔案、伺服器重抽關鍵點、取景、速度
  CUDA_VISIBLE_DEVICES="" python scripts/v2_verify_eval.py                    # 最終 session 全部送回後：正式評估（**只跑一次**）

關鍵點（主要結果）：伺服器 mediapipe 1.0.1 從 .mp4 重抽（與 session A/B 相同，快取在 data/webcam_reextract/<signer>/<session>/）。
模型：outputs/v2_verify/decisions.csv 最後一筆（all = 6 個模型、seed0 = seed 0 的 2 個）；sha256 與登記不同就停止。
正式評估：
  - 每一次：top-1、top-5 是否命中（2000 詞裡選 = 主要；只在 778 詞裡選 = 次要，因選詞方式而偏高）
  - 詞「通過」= 3 次中至少 2 次在前 5 名；缺的次數算沒命中
  - 主要結果：50 詞（final_words.csv）的通過比例與 95% Wilson 信賴區間，推估 778 個可驗證詞（不做有限母體校正）
  - 次要：top-1 通過；150 次的 top-1／top-5（以詞為單位 bootstrap 95% CI）；778 詞裡選；val 參考／train 參考兩組；
    decisions 選 seed0 時，另列 6 個模型的結果
  - 關係（只描述）：通過與否 vs WLASL 動作幅度、webcam 動作幅度（夜間定義與「看得見的手腕」版）、每詞可用影片數；
    點二系列相關（= 通過 0/1 與數值的 Pearson）與 Spearman，bootstrap 95% CI（重抽詞）
  - 次要分析「速度與取景」（登記補充 2026-12-15）：每次錄影的速度（speed_audit 第 1 節定義，90 百分位）、手貼邊、出畫面、偵測率；
    logistic「前 5 名命中 ~ 速度 + log(詞的 WLASL 影片數)」，依詞分群 bootstrap 的 CI，判定規則同 speed_audit 3(a)；比 WLASL 快的那幾次命中率（描述）
輸出：outputs/v2_verify/practice_check_<session>.txt、practice_clips_<session>.csv；outputs/v2_verify/final_eval/（clips.csv、words.csv、summary.txt）
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = Path("/home/chuyi/cv_project/outputs/v2_verify")
VS = Path("/home/chuyi/cv_project/outputs/vocab_scale")
SPEED = Path("/home/chuyi/cv_project/outputs/speed_audit")
REPS, MIN_SECONDS, MIN_HAND, SPEED_LIMIT_MS = 3, 1.0, 0.20, 200
N_BOOT = 10_000


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%}（95% CI {lo:.1%}–{hi:.1%}）" if n else "n = 0"


def read_csv(p):
    return pd.read_csv(p) if Path(p).exists() else pd.DataFrame()


def clip_files(signer, session, words):
    """{(詞, 第幾次): mp4 路徑}，只列存在的。"""
    d = ROOT / f"data/webcam/{signer}/session{session}"
    return {(w, r): d / f"{w}_{r}.mp4" for w in words for r in range(1, REPS + 1) if (d / f"{w}_{r}.mp4").exists()}


def load_models(which):
    from aslcv.v2 import SEED0, load_v2
    try:
        return load_v2(SEED0 if which == "seed0" else None)
    except ValueError as e:
        sys.exit(str(e))


def probs(models, kp):
    from aslcv.preprocess import preprocess
    from aslcv.v2 import probs_from_features
    cfg = next(iter(models.values()))[1]
    return probs_from_features(models, preprocess(kp, cfg)[None])[0]


def rank_of(p, idx, mask=None):
    if mask is not None:
        p = np.where(mask, p, 0.0)
    return int((p > p[idx]).sum()) + 1  # 同分不會發生（softmax 平均）；名次從 1 開始


def clip_features(kp):
    """與 webcam_audit 相同的取景與幅度量測。"""
    from motion_amplitude import amplitude
    from speed_audit import video_speed_row
    from webcam_audit import amp_visible, clip_stats
    st = clip_stats(kp)
    return dict(frames_reextract=st["n_frames"], detect_any_trim=st["detect_any_trim"], edge_frac=st["edge_frac"],
                out_frac=st["out_frac"], amp_nightly=amplitude(kp)[0], amp_visible=amp_visible(kp)[0],
                speed_p90=video_speed_row(kp)[0]["speed_p90"])


def speed_analysis(clips, n_boot=2000, seed=0):
    """次要分析「速度與取景」（v2 驗證登記補充）：每次錄影為單位。回傳 (報告文字 list, 判定)。"""
    from sklearn.linear_model import LogisticRegression
    L = ["== 次要分析：速度與取景（每次錄影為單位；50 詞、最多 150 次，同一詞的 3 次高度相關，CI 會很寬）"]
    vs = pd.read_csv(SPEED / "video_speed.csv")
    wl = vs.groupby("gloss").speed_p90.median()
    inv = pd.read_csv(VS / "inventory.csv").set_index("gloss").n_available
    c = clips.dropna(subset=["speed_p90"]).copy()
    c["hit5"] = (c.rank2000 <= 5).astype(int)
    c["log_n"] = np.log(c.gloss.map(inv).astype(float))
    L.append(f"   納入 {len(c)} 次（{c.gloss.nunique()} 詞）；速度缺值排除 {len(clips) - len(c)} 次；沒錄到的次數不在這裡（主要結果算沒命中）")
    if c.hit5.nunique() < 2 or len(c) < 10:
        L.append("   全部命中或全部沒中（或次數太少），無法估計 → 依登記：「無法判斷」")
        return L, "無法判斷"
    mu, sd = c.speed_p90.mean(), c.speed_p90.std()
    X = np.column_stack([(c.speed_p90 - mu) / sd, c.log_n])
    y = c.hit5.to_numpy()

    def coef(idx):
        return LogisticRegression(C=1e6, max_iter=2000).fit(X[idx], y[idx]).coef_[0][0]
    b = coef(np.arange(len(c)))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(c.gloss.to_numpy() == g) for g in c.gloss.unique()]
    bs, skipped = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[idx])) < 2:
            skipped += 1; continue
        bs.append(coef(idx))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    verdict = "支持：在 webcam 上比得快較難認" if hi < 0 else ("不支持" if lo > 0 else "無法判斷")
    L.append(f"   logistic 前 5 名命中 ~ 速度(標準化，1 SD = {sd:.2f} 肩寬／秒) + log(詞的 WLASL 影片數)：速度係數 {b:+.3f}"
             f"（勝算比 {np.exp(b):.2f}／SD；依詞分群 bootstrap 95% CI {lo:+.3f}～{hi:+.3f}，{len(bs)} 次有效、跳過 {skipped} 次）")
    L.append(f"   → 依登記（同 speed_audit 3(a)）：「{verdict}」")
    c["ratio"] = c.speed_p90 / c.gloss.map(wl)
    for name, sel in [("比 WLASL 快（比值 > 1）", c.ratio > 1), ("不比 WLASL 快（比值 ≤ 1）", c.ratio <= 1)]:
        x = c[sel]
        L.append(f"   （描述）{name}：{fmt(int(x.hit5.sum()), len(x))}")
    for col, name in [("edge_frac", "手貼邊比例"), ("out_frac", "出畫面比例"), ("detect_any_trim", "MediaPipe 偵測率")]:
        med = c[col].median()
        a, b2 = c[c[col] > med], c[c[col] <= med]
        L.append(f"   （描述）{name} 高於中位數 {med:.3f}：{fmt(int(a.hit5.sum()), len(a))}；其他：{fmt(int(b2.hit5.sum()), len(b2))}")
    L.append("")
    return L, verdict


# ---------- 練習 session 檢查 ----------
def check_practice(signer, session="v2practice"):
    from webcam_eval import reextract
    import mediapipe
    words = pd.read_csv(ROOT / "docs/v2_verify_words.csv")
    words = list(words[words.role == "practice"].sort_values("session_order").gloss)
    d = ROOT / f"data/webcam/{signer}/session{session}"
    L = [f"v2 練習 session 檢查（{signer}、{session}；伺服器 mediapipe {mediapipe.__version__} 重抽）", ""]
    problems = []
    files = clip_files(signer, session, words)
    L.append(f"== 檔案：{len(files)}/{len(words) * REPS} 段（{d}）")
    missing = [f"{w}_{r}" for w in words for r in range(1, REPS + 1) if (w, r) not in files]
    if missing:
        problems.append("缺片段：" + "、".join(missing))
    log = read_csv(d / "log.csv")
    rej = read_csv(d / "rejects.csv")
    L.append(f"   log.csv {len(log)} 列、rejects.csv {len(rej)} 列（被拒後重錄）；camera 欄：{sorted(set(log.camera.astype(str))) if len(log) else '-'}")
    if len(log) and set(log.camera.astype(str)) != {"1"}:
        problems.append("log.csv 的 camera 不是 1")
    models = load_models("all") if files else None
    rows = []
    for (w, r), f in files.items():
        kp = reextract(f)
        ts = f.with_name(f.stem + "_ts.npy")
        lg = log[log.file == f.stem].iloc[-1] if len(log) and (log.file == f.stem).any() else None
        p = probs(models, kp)
        glosses = next(iter(models.values()))[4]
        top5 = [glosses[i] for i in np.argsort(-p)[:5]]
        rows.append(dict(file=f.stem, gloss=w, rep=r, frames_log=None if lg is None else int(lg.frames),
                         frames_ts=len(np.load(ts)) if ts.exists() else None, seconds=None if lg is None else float(lg.seconds),
                         fps=float(kp["fps"]), width=int(kp["size"][0]), height=int(kp["size"][1]),
                         rank2000=rank_of(p, glosses.index(w)), top5=" | ".join(top5), **clip_features(kp)))
    c = pd.DataFrame(rows)
    if len(c):
        c.to_csv(OUT / f"practice_clips_{session}.csv", index=False)
        L.append("")
        L.append("== 伺服器重抽（每段）")
        L.append(c[["file", "frames_log", "frames_ts", "frames_reextract", "seconds", "fps", "width", "height", "detect_any_trim",
                    "edge_frac", "out_frac", "rank2000", "top5"]].round(3).to_string(index=False))
        bad_frames = c[(c.frames_reextract != c.frames_ts) | (c.frames_reextract != c.frames_log)]
        if len(bad_frames):
            problems.append("重抽的幀數與 log.csv／_ts.npy 不同：" + "、".join(bad_frames.file))
        if (c.detect_any_trim < MIN_HAND).any():
            problems.append("重抽後手部偵測率 < 20%：" + "、".join(c[c.detect_any_trim < MIN_HAND].file))
        if (c.seconds < MIN_SECONDS).any():
            problems.append("片段短於 1 秒：" + "、".join(c[c.seconds < MIN_SECONDS].file))
        if ((c.width != 1280) | (c.height != 720)).any():
            problems.append("解析度不是 1280×720（登記）：" + "、".join(c[(c.width != 1280) | (c.height != 720)].file))
        L.append("")
        L.append("== 取景（登記：雙手在整個動作中都在畫面內；與 session A 比較，`outputs/webcam_audit/clips.csv`）")
        a = read_csv("/home/chuyi/cv_project/outputs/webcam_audit/clips.csv")
        L.append(f"   手貼邊幀比例：練習 平均 {c.edge_frac.mean():.3f}、最大 {c.edge_frac.max():.3f}（{c.loc[c.edge_frac.idxmax(), 'file']}）"
                 + (f"；session A 平均 {a.edge_frac.mean():.3f}" if len(a) else ""))
        L.append(f"   主手出畫面幀比例：練習 平均 {c.out_frac.mean():.3f}、最大 {c.out_frac.max():.3f}"
                 + (f"；session A 平均 {a.out_frac.mean():.3f}" if len(a) else ""))
        if c.edge_frac.max() > 0.05:
            problems.append(f"有片段手貼邊的幀超過 5%（最大 {c.edge_frac.max():.0%}）：最終 session 前建議再調整座位，調了要重新記錄位置")
        L.append(f"   練習詞前 5 名命中（只確認工具，不計分）：{int((c.rank2000 <= 5).sum())}/{len(c)} 段")
    pos = read_csv(OUT / "position.csv")
    rec = pos[(pos.event == "record") & pos.position.fillna("").str.strip().ne("")] if len(pos) else pos
    L.append("")
    L.append(f"== 座位記錄：{rec.iloc[-1].position + '（' + rec.iloc[-1].time + '）' if len(rec) else '（沒有，或描述是空白）'}")
    if not len(rec):
        problems.append("座位沒有記錄或描述是空白：用 --position 重新記錄（最終 session 要照描述坐回同一個位置）")
    sp = read_csv(OUT / "laptop_speed.csv")
    if len(sp):
        s = sp.iloc[-1]
        L.append(f"== 筆電速度：{s.median_ms} ms（{s.n_models} 個模型，{s.machine}）→ "
                 + ("≤ 200 ms，可用 6 個模型" if s.median_ms <= SPEED_LIMIT_MS else "超過 200 ms：請在最終 session 前決定（--decide）"))
    else:
        problems.append("outputs/v2_verify/laptop_speed.csv 沒有筆電速度")
    notes = read_csv(OUT / f"notes_{session}.csv")
    if len(notes) and notes.note.fillna("").str.len().gt(0).any():
        L.append("== 備註：" + "；".join(f"{r.word}: {r.note}" for r in notes.itertuples() if isinstance(r.note, str) and r.note))
    L.append("")
    L.append("== 結論：" + ("沒有發現問題，可以錄最終 session" if not problems else "有問題，請先處理："))
    L += [f"   - {p}" for p in problems]
    txt = "\n".join(L)
    (OUT / f"practice_check_{session}.txt").write_text(txt + "\n")
    print(txt)
    return not problems


# ---------- 正式評估 ----------
def word_table(clips, words, col):
    """每詞：3 次中 top-1／top-5 命中次數（缺的次數算沒命中）與是否通過。"""
    out = []
    for w in words:
        x = clips[clips.gloss == w]
        r = x[col].to_numpy()
        out.append(dict(gloss=w, n_clips=len(x), top1_hits=int((r == 1).sum()), top5_hits=int((r <= 5).sum()),
                        passed=int((r <= 5).sum()) >= 2, passed_top1=int((r == 1).sum()) >= 2))
    return pd.DataFrame(out)


def boot_attempt_rate(clips, words, col, k, rng):
    """150 次的命中率，以詞為單位 bootstrap（缺的次數算沒命中）。"""
    per = np.array([[int((clips[(clips.gloss == w)][col] <= k).sum()), REPS] for w in words], float)
    est = per[:, 0].sum() / per[:, 1].sum()
    bs = [per[i, 0].sum() / per[i, 1].sum() for i in (rng.integers(0, len(per), len(per)) for _ in range(N_BOOT))]
    return est, *np.percentile(bs, [2.5, 97.5])


def corr_ci(x, y, rng):
    from scipy.stats import pearsonr, spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(y) == 0 or np.ptp(x) == 0:
        return None
    res = {}
    for name, fn in [("點二系列 r", lambda a, b: pearsonr(a, b)[0]), ("Spearman ρ", lambda a, b: spearmanr(a, b).statistic)]:
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
                bs.append(fn(x[i], y[i]))
        res[name] = (fn(x, y), *np.nanpercentile(bs, [2.5, 97.5]))
    return res, len(x)


def summarize(clips, words, ref_src, decision, extra6=None):
    rng = np.random.default_rng(0)
    L = []
    main = word_table(clips, words, "rank2000")
    k, n = int(main.passed.sum()), len(main)
    L.append("== 主要結果（2000 詞裡選）：通過 = 3 次中至少 2 次在前 5 名")
    L.append(f"   通過 {fmt(k, n)}；推估 778 個可驗證詞在 webcam 上的通過比例同此（不做有限母體校正，區間偏保守）")
    L.append("")
    L.append("== 次要結果")
    k1 = int(main.passed_top1.sum())
    L.append(f"   top-1 通過（3 次中至少 2 次第一名）：{fmt(k1, n)}")
    for kk, name in [(1, "top-1"), (5, "top-5")]:
        e, lo, hi = boot_attempt_rate(clips, words, "rank2000", kk, rng)
        L.append(f"   {n * REPS} 次的 {name}：{e:.1%}（以詞 bootstrap 95% CI {lo:.1%}–{hi:.1%}）")
    m778 = word_table(clips, words, "rank778")
    L.append(f"   只在 778 詞裡選（**因選詞方式而偏高**）：通過 {fmt(int(m778.passed.sum()), n)}；top-1 通過 {fmt(int(m778.passed_top1.sum()), n)}")
    for src in ["val", "train"]:
        g = main[main.gloss.map(ref_src) == src]
        L.append(f"   {src} 參考（{len(g)} 詞）：通過 {fmt(int(g.passed.sum()), len(g))}")
    if extra6 is not None:
        L.append(f"   （decisions = {decision}）6 個模型的結果：通過 {fmt(int(extra6.passed.sum()), len(extra6))}")
    miss = main[main.n_clips < REPS]
    L.append(f"   缺片段的詞：{'、'.join(f'{r.gloss}（{r.n_clips}/{REPS}）' for r in miss.itertuples()) if len(miss) else '沒有'}（缺的次數算沒命中）")
    L.append("")
    return main, L, rng


def final_eval(signer, force=False):
    from webcam_eval import reextract
    fdir = OUT / "final_eval"
    if (fdir / "summary.txt").exists() and not force:
        sys.exit(f"{fdir / 'summary.txt'} 已存在：依登記只評估一次，不重跑")
    fw = read_csv(OUT / "final_words.csv")
    dec = read_csv(OUT / "decisions.csv")
    if not len(fw) or not len(dec):
        sys.exit("缺 outputs/v2_verify/final_words.csv（--review）或 decisions.csv（--decide）；最終 session 還沒準備好")
    words = list(fw.sort_values("session_order").gloss)
    files = clip_files(signer, "v2final", words)
    if not files:
        sys.exit("data/webcam/<signer>/sessionv2final 沒有任何片段，還不能評估")
    decision = dec.iloc[-1].value
    ref = pd.read_csv(ROOT / "data/reference_v2/reference.csv")
    ref_src = dict(zip(ref.gloss, ref.source))
    ver = set(pd.read_csv(ROOT / "docs/v2_verifiable_words.csv").gloss)
    sets = {decision: load_models(decision)}
    if decision == "seed0":
        sets["all"] = load_models("all")
    glosses = next(iter(sets[decision].values()))[4]
    mask = np.array([g in ver for g in glosses])
    rows = []
    for (w, r), f in sorted(files.items()):
        kp = reextract(f)
        row = dict(file=f.stem, gloss=w, rep=r, ref_source=ref_src.get(w, ""), **clip_features(kp))
        for name, models in sets.items():
            p = probs(models, kp)
            sfx = "" if name == decision else "_6models"
            row["rank2000" + sfx] = rank_of(p, glosses.index(w))
            row["rank778" + sfx] = rank_of(p, glosses.index(w), mask)
            row["top5" + sfx] = " | ".join(glosses[i] for i in np.argsort(-p)[:5])
        rows.append(row)
    clips = pd.DataFrame(rows)
    fdir.mkdir(parents=True, exist_ok=True)
    clips.to_csv(fdir / "clips.csv", index=False)
    extra6 = word_table(clips, words, "rank2000_6models") if decision == "seed0" else None
    main, L, rng = summarize(clips, words, ref_src, decision, extra6)

    # 關係（只描述）
    amp = pd.read_csv(VS / "amplitude_word.csv")[["gloss", "amplitude"]].rename(columns={"amplitude": "amp_wlasl"})
    inv = pd.read_csv(VS / "inventory.csv")[["gloss", "n_available"]]
    wc = clips.groupby("gloss").agg(amp_webcam_nightly=("amp_nightly", "median"), amp_webcam_visible=("amp_visible", "median"),
                                    detect_any_trim=("detect_any_trim", "mean"), edge_frac=("edge_frac", "mean")).reset_index()
    words_df = main.merge(amp, on="gloss", how="left").merge(inv, on="gloss", how="left").merge(wc, on="gloss", how="left")
    words_df["ref_source"] = words_df.gloss.map(ref_src)
    words_df.to_csv(fdir / "words.csv", index=False)
    L.append("== 通過與否 vs 各因素（只描述；50 個詞，不下「沒有關係」的結論）")
    for c, name in [("amp_wlasl", "WLASL 動作幅度"), ("amp_webcam_nightly", "webcam 幅度（夜間定義）"),
                    ("amp_webcam_visible", "webcam 幅度（看得見的手腕）"), ("n_available", "WLASL 可用影片數")]:
        res = corr_ci(words_df[c], words_df.passed.astype(float), rng)
        if res is None:
            L.append(f"   {name}：無法計算（通過與否全部相同或資料不足）"); continue
        r, nn = res
        L.append(f"   {name}：" + "；".join(f"{k} {v[0]:+.2f}（{v[1]:+.2f}～{v[2]:+.2f}）" for k, v in r.items()) + f"，n = {nn}")
    L.append("")
    sl, _ = speed_analysis(clips)
    L += sl
    L.append("== 每詞")
    L.append(words_df[["gloss", "ref_source", "n_clips", "top1_hits", "top5_hits", "passed", "amp_wlasl", "amp_webcam_visible",
                       "n_available"]].round(2).to_string(index=False))
    head = [f"v2 webcam 驗證：正式評估（{signer}、{len(words)} 詞、{len(files)}/{len(words) * REPS} 段；伺服器重抽；"
            f"模型 = {'6 個' if decision == 'all' else 'seed 0 的 2 個'}（decisions.csv）)", ""]
    txt = "\n".join(head + L)
    (fdir / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", default="chuyi")
    ap.add_argument("--check-practice", action="store_true")
    ap.add_argument("--session", default="v2practice", help="--check-practice 的資料夾（第二輪：v2practice2）")
    ap.add_argument("--force", action="store_true", help="（不要用）登記只評估一次；只有程式錯誤需要重跑時才用，並記成事後變更")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check_practice:
        sys.exit(0 if check_practice(a.signer, a.session) else 1)
    final_eval(a.signer, a.force)
