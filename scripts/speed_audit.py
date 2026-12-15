"""速度稽核（STATUS.md「速度稽核：事先登記」）的便宜部分：只用 CPU、只讀檔，不訓練。

  python scripts/speed_audit.py --speed      # 第 1 節：每支影片的逐幀速度（WLASL 全部、session A）→ video_speed.csv、webcam_speed.csv
  python scripts/speed_audit.py --subsample  # 第 3(b) 節：test 每 k 幀取 1 幀（夜間 2000 詞 seed 0 模型）
  python scripts/speed_audit.py --mechanism  # 第 3(c) 節：Pose 快幀附近的 Hands 偵測率與點的不一致、單手消失再出現
  python scripts/speed_audit.py --webcam     # 第 3(d) 節：session A vs WLASL 同詞速度、pizza 名次
  python scripts/speed_audit.py --shape      # 第 4 節：pizza 與混淆詞的手形／位置／軌跡距離 vs 隨機詞對
輸出：/home/chuyi/cv_project/outputs/speed_audit/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.preprocess import FINGER_CHAINS, PrepConfig  # noqa: E402

OUT = Path("/home/chuyi/cv_project/outputs/speed_audit")
VS = Path("/home/chuyi/cv_project/outputs/vocab_scale")
KP = ROOT / "data/keypoints"
WEBCAM_A = ROOT / "data/webcam_reextract/chuyi/sessionA"
L_SH, R_SH, L_WR, R_WR = 11, 12, 15, 16
WRIST, MID_MCP = 0, 9
TRIM = PrepConfig().trim_margin
RNG_SEED = 0


def scaled(kp):
    w, h = (float(v) for v in kp["size"])
    ar = np.array([w / h, 1.0])
    hands = kp["hands"][..., :2].astype(np.float64) * ar
    pose = kp["pose"][..., :2].astype(np.float64) * ar
    return hands, pose, ar


def shoulder_width(pose):
    d = np.linalg.norm(pose[:, L_SH] - pose[:, R_SH], axis=-1)
    d = d[~np.isnan(d)]
    return float(np.median(d)) if len(d) else np.nan


def trim_span(kp):
    present = ~np.isnan(kp["hands"][:, :, 0, 0])
    if not present.any():
        return 0, len(present)
    idx = np.flatnonzero(present.any(1))
    return max(idx[0] - TRIM, 0), min(idx[-1] + TRIM + 1, len(present))


def hand_speeds(kp):
    """第 1 節：逐幀速度。回傳 dict(slot -> list of (t+1, 速度))、主要動作手 slot、肩寬。
    緊鄰兩幀都有偵測到才算；t 與 t+1 的手依手腕距離總和最小配對（Left/Right 標籤會跳）。"""
    hands, pose, _ = scaled(kp)
    sw = shoulder_width(pose)
    fps = float(kp["fps"]) or 25.0
    wr = hands[:, :, WRIST]  # (T, 2, 2)
    det = ~np.isnan(wr[:, :, 0])
    sp = {0: [], 1: []}
    if not np.isfinite(sw) or sw <= 0:
        return sp, None, sw
    for t in range(len(wr) - 1):
        a = [s for s in range(2) if det[t, s]]
        b = [s for s in range(2) if det[t + 1, s]]
        if not a or not b:
            continue
        if len(a) == 2 and len(b) == 2:
            same = np.linalg.norm(wr[t + 1, 0] - wr[t, 0]) + np.linalg.norm(wr[t + 1, 1] - wr[t, 1])
            swap = np.linalg.norm(wr[t + 1, 0] - wr[t, 1]) + np.linalg.norm(wr[t + 1, 1] - wr[t, 0])
            pairs = [(0, 0), (1, 1)] if same <= swap else [(1, 0), (0, 1)]
        else:  # 一邊只有一隻手：配給距離最近的那隻
            pairs = []
            for sb in b:
                sa = min(a, key=lambda s: np.linalg.norm(wr[t + 1, sb] - wr[t, s]))
                pairs.append((sa, sb))
            if len(pairs) == 2 and pairs[0][0] == pairs[1][0]:  # 兩隻配到同一隻：只留較近的
                pairs = [min(pairs, key=lambda p: np.linalg.norm(wr[t + 1, p[1]] - wr[t, p[0]]))]
        for sa, sb in pairs:
            sp[sb].append((t + 1, float(np.linalg.norm(wr[t + 1, sb] - wr[t, sa])) / sw * fps))
    tot = {s: sum(v for _, v in sp[s]) for s in sp}
    valid = [s for s in sp if len(sp[s]) >= 3]
    main = max(valid, key=lambda s: tot[s]) if valid else None
    return sp, main, sw


def video_speed_row(kp):
    sp, main, sw = hand_speeds(kp)
    det_any = float((~np.isnan(kp["hands"][:, :, 0, 0])).any(1).mean()) if len(kp["hands"]) else np.nan
    if main is None:
        return dict(speed_med=np.nan, speed_p90=np.nan, speed_max=np.nan, n_speed=0, main_slot=-1, detect_any=det_any), []
    v = np.array([x for _, x in sp[main]])
    return dict(speed_med=float(np.median(v)), speed_p90=float(np.percentile(v, 90)), speed_max=float(v.max()),
                n_speed=len(v), main_slot=main, detect_any=det_any), v


def run_speed():
    from vocab_inventory import wlasl_instances
    df = wlasl_instances()
    df = df[df.available].reset_index(drop=True)
    rows, allv = [], {}
    for v in df.video_id:
        r, vals = video_speed_row(dict(np.load(KP / f"{v}.npz")))
        rows.append(r); allv[v] = vals
    vs = pd.concat([df[["video_id", "gloss", "gloss_idx", "split", "signer_id"]], pd.DataFrame(rows)], axis=1)
    pooled = np.concatenate([x for x in allv.values() if len(x)])
    thr = float(np.percentile(pooled, 90))
    vs["fast_frac"] = [float((allv[v] > thr).mean()) if len(allv[v]) else np.nan for v in vs.video_id]
    amp = pd.read_csv(VS / "amplitude_video.csv", dtype={"video_id": str})[["video_id", "amplitude"]]
    vs = vs.merge(amp, on="video_id", how="left")
    vs.to_csv(OUT / "video_speed.csv", index=False)
    json.dump(dict(fast_threshold=thr, n_pooled=int(len(pooled))), open(OUT / "speed_threshold.json", "w"))
    from scipy.stats import spearmanr
    ok = vs.dropna(subset=["speed_p90", "amplitude"])
    dur = []
    for v in ok.video_id:
        kp = dict(np.load(KP / f"{v}.npz")); a, b = trim_span(kp); dur.append((b - a) / (float(kp["fps"]) or 25.0))
    ok = ok.assign(trim_seconds=dur)
    L = ["第 1 節：逐幀速度（肩寬／秒；主要動作手；緊鄰兩幀都偵測到才算）", ""]
    L.append(f"影片 {len(vs)}；速度缺值 {vs.speed_p90.isna().sum()}（有效位移少於 3 個）；快幀門檻（全資料 90 百分位）= {thr:.2f} 肩寬／秒（{len(pooled)} 個位移）")
    L.append("影片 90 百分位速度分布：" + vs.speed_p90.describe(percentiles=[.1, .5, .9]).round(2).to_string().replace("\n", "；"))
    for a, b, name in [("speed_p90", "amplitude", "90 百分位速度 vs 夜間總路程"), ("speed_med", "amplitude", "速度中位數 vs 總路程"),
                       ("amplitude", "trim_seconds", "總路程 vs 裁切後秒數"), ("speed_p90", "trim_seconds", "90 百分位速度 vs 裁切後秒數")]:
        L.append(f"Spearman {name}：ρ = {spearmanr(ok[a], ok[b]).statistic:.2f}（n = {len(ok)}）")
    txt = "\n".join(L)
    (OUT / "speed_summary.txt").write_text(txt + "\n")
    print(txt)


# ---------- 3(b) 每 k 幀取 1 幀 ----------
def subsample_kp(kp, k):
    T = len(kp["hands"])
    idx = np.unique(np.round(np.arange(0, T, k)).astype(int))
    idx = idx[idx < T]
    out = {key: (kp[key][idx] if key in ("hands", "hand_score", "pose") else kp[key]) for key in kp}
    out["fps"] = np.float32(float(kp["fps"]) / k)
    return out


def run_subsample():
    import torch
    torch.set_num_threads(12)
    from aslcv.preprocess import preprocess
    from aslcv.v2 import load_v2, probs_from_features
    models = load_v2(["2000_nopt_gru_seed0.pt", "2000_nopt_tf_seed0.pt"])
    cfg = next(iter(models.values()))[1]
    vs = pd.read_csv(OUT / "video_speed.csv", dtype={"video_id": str})
    te = vs[vs.split == "test"].reset_index(drop=True)
    y = te.gloss_idx.to_numpy()
    rng = np.random.default_rng(RNG_SEED)
    rows, hits = [], {}
    for k in [1, 1.5, 2, 3]:
        X = np.stack([preprocess(subsample_kp(dict(np.load(KP / f"{v}.npz")), k), cfg) for v in te.video_id])
        p = probs_from_features(models, X)
        order = np.argsort(-p, 1)
        h1, h5 = order[:, 0] == y, (order[:, :5] == y[:, None]).any(1)
        hits[k] = (h1, h5)
        rows.append(dict(k=k, top1=h1.mean(), top5=h5.mean()))
    L = [f"第 3(b) 節：WLASL 官方 test（{len(te)} 支）每 k 幀取 1 幀，夜間 2000 詞 seed 0 GRU + Transformer 機率平均（模型沒看過 test）", ""]
    for r in rows:
        k = r["k"]
        d1 = hits[k][0].astype(float) - hits[1][0]; d5 = hits[k][1].astype(float) - hits[1][1]
        bs1 = [d1[i].mean() for i in (rng.integers(0, len(d1), len(d1)) for _ in range(2000))]
        bs5 = [d5[i].mean() for i in (rng.integers(0, len(d5), len(d5)) for _ in range(2000))]
        L.append(f"k = {k}：top-1 {r['top1']:.1%}（vs k=1 {d1.mean() * 100:+.1f} 點，95% CI {np.percentile(bs1, 2.5) * 100:+.1f}～{np.percentile(bs1, 97.5) * 100:+.1f}）；"
                 f"top-5 {r['top5']:.1%}（{d5.mean() * 100:+.1f}，{np.percentile(bs5, 2.5) * 100:+.1f}～{np.percentile(bs5, 97.5) * 100:+.1f}）")
    from scipy.stats import spearmanr
    te["drop_top5_k2"] = hits[1][1].astype(float) - hits[2][1]
    ok = te.dropna(subset=["speed_p90"])
    L.append("")
    L.append(f"k = 2 時「top-5 有沒有掉」vs 影片 90 百分位速度：Spearman ρ = {spearmanr(ok.speed_p90, ok.drop_top5_k2).statistic:.3f}（n = {len(ok)}）")
    q = pd.qcut(ok.speed_p90, 5, labels=["最慢 1/5", "2", "3", "4", "最快 1/5"])
    g = ok.assign(q=q, h1_k1=hits[1][0][ok.index], h1_k2=hits[2][0][ok.index]).groupby("q", observed=False)[["h1_k1", "h1_k2"]].mean()
    L.append("依影片速度五等分的 top-1（k=1 → k=2）：" + "；".join(f"{i} {r.h1_k1:.1%} → {r.h1_k2:.1%}" for i, r in g.iterrows()))
    pd.DataFrame(rows).to_csv(OUT / "subsample.csv", index=False)
    txt = "\n".join(L)
    (OUT / "subsample_summary.txt").write_text(txt + "\n")
    print(txt)


# ---------- 3(c) 機制二 ----------
def pose_speed(kp):
    """Pose 手腕逐幀速度（visibility ≥ 0.5、緊鄰兩幀都有）；回傳 (T,) 兩手取大，沒有的幀為 NaN。"""
    _, pose, _ = scaled(kp)
    vis = kp["pose"][:, :, 3]
    sw = shoulder_width(pose)
    fps = float(kp["fps"]) or 25.0
    T = len(pose)
    out = np.full(T, np.nan)
    for j in (L_WR, R_WR):
        ok = (vis[:, j] >= 0.5) & ~np.isnan(pose[:, j, 0])
        d = np.linalg.norm(np.diff(pose[:, j], axis=0), axis=-1) / sw * fps
        v = np.where(ok[1:] & ok[:-1], d, np.nan)
        out[1:] = np.fmax(out[1:], v)
    return out


def dropout_events(det, max_gap=5):
    """偵測到 → 漏抓 1～max_gap 幀 → 再偵測到 的次數（每隻手分開算再相加）。"""
    n = 0
    for s in range(det.shape[1]):
        d = det[:, s]
        t = 0
        while t < len(d):
            if not d[t] and t > 0 and d[t - 1]:
                e = t
                while e < len(d) and not d[e]:
                    e += 1
                if e < len(d) and e - t <= max_gap:
                    n += 1
                t = e
            else:
                t += 1
    return n


def run_mechanism():
    vs = pd.read_csv(OUT / "video_speed.csv", dtype={"video_id": str})
    per_video, frames = [], []
    for r in vs.itertuples():
        kp = dict(np.load(KP / f"{r.video_id}.npz"))
        a, b = trim_span(kp)
        ps = pose_speed(kp)[a:b]
        hands, pose, _ = scaled(kp)
        sw = shoulder_width(pose)
        det = ~np.isnan(kp["hands"][a:b, :, 0, 0])
        # Hands 手腕與 Pose 手腕的距離（兩個獨立估計的不一致）：每隻偵測到的手配最近的 Pose 手腕
        hw, pw = hands[a:b, :, WRIST], pose[a:b][:, [L_WR, R_WR]]
        dis = np.full(b - a, np.nan)
        for t in range(b - a):
            ds = [np.nanmin(np.linalg.norm(pw[t] - hw[t, s], axis=-1)) for s in range(2) if det[t, s]]
            if ds:
                dis[t] = min(ds) / sw
        fps = float(kp["fps"]) or 25.0
        acc = np.nan
        sp, main, _ = hand_speeds(kp)
        if main is not None:
            v = dict(sp[main])
            ts = sorted(v)
            acc_list = [abs(v[t2] - v[t1]) * fps for t1, t2 in zip(ts[:-1], ts[1:]) if t2 == t1 + 1]
            acc = float(np.median(acc_list)) if acc_list else np.nan
        frames.append(pd.DataFrame(dict(video_id=r.video_id, pose_speed=ps, det_any=det.any(1), discrepancy=dis)))
        per_video.append(dict(video_id=r.video_id, dropouts_per_s=dropout_events(det) / max((b - a) / fps, 1e-6),
                              accel_median=acc, fast_frac=r.fast_frac))
    fr = pd.concat(frames, ignore_index=True)
    thr = float(np.nanpercentile(fr.pose_speed, 90))
    fr["fast"] = fr.pose_speed > thr
    pv = pd.DataFrame(per_video)
    pv.to_csv(OUT / "mechanism_video.csv", index=False)
    rng = np.random.default_rng(RNG_SEED)

    def boot_diff(x, y, stat=np.mean, n=2000):
        x, y = np.asarray(x, float), np.asarray(y, float)
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        bs = [stat(x[rng.integers(0, len(x), len(x))]) - stat(y[rng.integers(0, len(y), len(y))]) for _ in range(n)]
        return stat(x) - stat(y), *np.percentile(bs, [2.5, 97.5])
    L = ["第 3(c) 節：快幀附近的偵測與點的一致性（快幀 = Pose 手腕速度超過全資料 90 百分位；只看裁切範圍內）", ""]
    L.append(f"Pose 快幀門檻 {thr:.2f} 肩寬／秒；幀數：快 {int(fr.fast.sum())}、其他 {int((~fr.fast & fr.pose_speed.notna()).sum())}")
    f, s = fr[fr.fast], fr[~fr.fast & fr.pose_speed.notna()]
    d = boot_diff(f.det_any, s.det_any)
    L.append(f"Hands 偵測率（至少一隻手）：快幀 {f.det_any.mean():.1%}、其他 {s.det_any.mean():.1%}，差 {d[0] * 100:+.1f} 點（95% CI {d[1] * 100:+.1f}～{d[2] * 100:+.1f}，以幀重抽）")
    d = boot_diff(f.discrepancy, s.discrepancy, np.median)
    L.append(f"Hands 手腕與 Pose 手腕的距離（肩寬）中位數：快幀 {f.discrepancy.median():.3f}、其他 {s.discrepancy.median():.3f}，差 {d[0]:+.3f}（{d[1]:+.3f}～{d[2]:+.3f}）")
    # 每支影片配對：同一支影片內快幀 vs 其他幀的偵測率差
    g = fr[fr.pose_speed.notna()].groupby(["video_id", "fast"]).det_any.mean().unstack().dropna()
    dd = (g[True] - g[False]).to_numpy()
    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
    L.append(f"同一支影片內配對（{len(dd)} 支）：快幀偵測率 − 其他幀 = {dd.mean() * 100:+.1f} 點（95% CI {np.percentile(bs, 2.5) * 100:+.1f}～{np.percentile(bs, 97.5) * 100:+.1f}）")
    hi = pv.fast_frac > pv.fast_frac.median()
    for c, name, st in [("dropouts_per_s", "單手消失再出現（次／秒）", np.mean), ("accel_median", "手腕加速度中位數（肩寬／秒²）", np.median)]:
        d = boot_diff(pv[hi][c], pv[~hi][c], st)
        L.append(f"{name}：快幀比例高的影片 {st(pv[hi][c].dropna()):.2f}、低的 {st(pv[~hi][c].dropna()):.2f}，差 {d[0]:+.2f}（{d[1]:+.2f}～{d[2]:+.2f}）")
    y = Path("/home/chuyi/cv_project/outputs/yolo_eval/n640/summary.txt")
    if y.exists():
        L.append("")
        L.append("YOLO 評估的模糊實驗（指標 2，MediaPipe）：")
        L += [ln for ln in y.read_text().splitlines() if ln.strip().startswith("mediapipe k=")]
    txt = "\n".join(L)
    (OUT / "mechanism_summary.txt").write_text(txt + "\n")
    print(txt)


# ---------- 3(d) webcam ----------
def run_webcam():
    from scipy.stats import spearmanr
    vs = pd.read_csv(OUT / "video_speed.csv", dtype={"video_id": str})
    rows = []
    for f in sorted(WEBCAM_A.glob("*.npz")):
        r, _ = video_speed_row(dict(np.load(f)))
        rows.append(dict(file=f.stem, gloss=f.stem.rsplit("_", 1)[0], **r))
    wc = pd.DataFrame(rows)
    wc.to_csv(OUT / "webcam_speed.csv", index=False)
    ev = pd.read_csv(ROOT / "outputs/webcam/eval_chuyi_A.csv")
    ev = ev[(ev.source == "reextract") & (ev.model == "機率平均")]
    acc = ev.groupby("gloss")["rank"].apply(lambda r: (r == 1).mean())
    old = pd.read_csv("/home/chuyi/cv_project/outputs/webcam_audit/words.csv").set_index("gloss")
    w = wc.groupby("gloss").agg(webcam_p90=("speed_p90", "median"), webcam_med=("speed_med", "median")).join(
        vs[vs.gloss.isin(wc.gloss)].groupby("gloss").agg(wlasl_p90=("speed_p90", "median"), wlasl_med=("speed_med", "median")))
    w["ratio_p90"], w["ratio_med"] = w.webcam_p90 / w.wlasl_p90, w.webcam_med / w.wlasl_med
    w["top1_sessionA"] = acc
    w["old_speed_ratio"] = old.speedv_ratio
    w = w.sort_values("ratio_p90")
    w.to_csv(OUT / "webcam_words.csv")
    rng = np.random.default_rng(RNG_SEED)
    bs = [np.median(w.ratio_p90.to_numpy()[rng.integers(0, len(w), len(w))]) for _ in range(2000)]
    L = ["第 3(d) 節：session A（30 詞 × 5 段）vs WLASL 同詞，逐幀速度（第 1 節定義）", ""]
    L.append(f"每詞 webcam ÷ WLASL（90 百分位速度）：30 詞中位數 {w.ratio_p90.median():.2f}（bootstrap 95% CI {np.percentile(bs, 2.5):.2f}～{np.percentile(bs, 97.5):.2f}），"
             f"> 1 的詞 {(w.ratio_p90 > 1).sum()}/30；速度中位數的比 {w.ratio_med.median():.2f}")
    L.append(f"舊說法（webcam_audit「看得見的手腕」總路程 ÷ 裁切秒數）的比：中位數 {w.old_speed_ratio.median():.2f}；"
             f"新舊兩種比在 30 詞上的 Spearman ρ = {spearmanr(w.ratio_p90, w.old_speed_ratio).statistic:.2f}")
    rho = spearmanr(w.webcam_p90, w.top1_sessionA).statistic
    bsr = []
    for _ in range(2000):
        i = rng.integers(0, len(w), len(w))
        if w.top1_sessionA.iloc[i].nunique() > 1:
            bsr.append(spearmanr(w.webcam_p90.iloc[i], w.top1_sessionA.iloc[i]).statistic)
    L.append(f"（探索性）每詞 webcam 速度 vs session A top-1：ρ = {rho:+.2f}（{np.nanpercentile(bsr, 2.5):+.2f}～{np.nanpercentile(bsr, 97.5):+.2f}）")
    pz = w.loc["pizza"]
    L.append(f"PIZZA：webcam 90 百分位 {pz.webcam_p90:.2f}、WLASL {pz.wlasl_p90:.2f}（比 {pz.ratio_p90:.2f}）；"
             f"webcam 速度在 30 詞中由快到慢第 {int((w.webcam_p90 > pz.webcam_p90).sum()) + 1}；比值由大到小第 {int((w.ratio_p90 > pz.ratio_p90).sum()) + 1}；"
             f"WLASL 速度在 30 詞中由快到慢第 {int((w.wlasl_p90 > pz.wlasl_p90).sum()) + 1}")
    L.append("")
    L.append(w.round(2).to_string())
    txt = "\n".join(L)
    (OUT / "webcam_summary.txt").write_text(txt + "\n")
    print(txt)


# ---------- 4 手形 ----------
def angles3d(h3):
    out = []
    for ch in FINGER_CHAINS:
        for j in range(1, 4):
            u, v = h3[ch[j - 1]] - h3[ch[j]], h3[ch[j + 1]] - h3[ch[j]]
            c = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-8)
            out.append(np.arccos(np.clip(c, -1, 1)) / np.pi)
    return np.array(out)


def video_shape_feats(kp):
    """主要動作手：手形（每幀 15 角度 + 10 指尖位置的中位數）、平均位置、16 點軌跡。主要手不明時回傳 None。"""
    _, main, _ = hand_speeds(kp)
    if main is None:
        return None
    w, h = (float(v) for v in kp["size"])
    ar = np.array([w / h, 1.0, w / h])
    h3 = kp["hands"][:, main].astype(np.float64) * ar  # (T, 21, 3)，z 與 x 同尺度
    _, pose, _ = scaled(kp)
    sw = shoulder_width(pose)
    center = np.nanmedian(pose[:, [L_SH, R_SH]].mean(1), 0)
    mirror = -1.0 if main == 0 else 1.0
    det = ~np.isnan(h3[:, 0, 0])
    shapes, wrists = [], []
    for t in np.flatnonzero(det):
        p = h3[t]
        ang = angles3d(p)
        rel = (p[:, :2] - p[WRIST, :2])
        up = rel[MID_MCP]
        L = np.linalg.norm(up)
        if L < 1e-6:
            continue
        th = np.arctan2(up[0], -up[1])  # 旋轉成手腕→中指根部朝上（-y）
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        loc = (rel @ R.T) / L
        loc[:, 0] *= mirror
        shapes.append(np.concatenate([ang, loc[[4, 8, 12, 16, 20]].ravel()]))
        wp = (p[WRIST, :2] - center) / sw
        wp[0] *= mirror
        wrists.append(wp)
    if len(shapes) < 3:
        return None
    wrists = np.array(wrists)
    traj = wrists - wrists.mean(0)
    src = np.linspace(0, len(traj) - 1, 16)
    traj16 = np.stack([np.interp(src, np.arange(len(traj)), traj[:, i]) for i in range(2)], 1)
    return dict(shape=np.median(np.array(shapes), 0), pos=wrists.mean(0), traj=traj16)


def run_shape():
    from vocab_inventory import wlasl_instances
    df = wlasl_instances()
    df = df[df.available]
    cnt = df.gloss.value_counts()
    words = sorted(cnt[cnt >= 2].index)
    feats = {}
    for r in df[df.gloss.isin(words)].itertuples():
        f = video_shape_feats(dict(np.load(KP / f"{r.video_id}.npz")))
        if f is not None:
            feats.setdefault(r.gloss, []).append(f)
    words = [w for w in words if len(feats.get(w, [])) >= 1]
    # 手形特徵標準化：角度 15 維與位置 10 維各自以全部影片的標準差縮放，兩組各佔一半權重
    allshape = np.array([f["shape"] for w in words for f in feats[w]])
    sd = allshape.std(0) + 1e-6

    def dshape(a, b):
        z = (a - b) / sd
        return np.sqrt((z[:15] ** 2).mean() + (z[15:] ** 2).mean())

    def word_dist(a, b):
        out = {"shape": [], "pos": [], "traj": []}
        for fa in feats[a]:
            for fb in feats[b]:
                out["shape"].append(dshape(fa["shape"], fb["shape"]))
                out["pos"].append(np.linalg.norm(fa["pos"] - fb["pos"]))
                out["traj"].append(np.linalg.norm(fa["traj"] - fb["traj"], axis=1).mean())
        return {k: float(np.mean(v)) for k, v in out.items()}

    rng = np.random.default_rng(RNG_SEED)
    rand = []
    for _ in range(2000):
        a, b = rng.choice(len(words), 2, replace=False)
        rand.append(word_dist(words[a], words[b]))
    rand = pd.DataFrame(rand)
    rand.to_csv(OUT / "shape_random_pairs.csv", index=False)
    targets = ["no", "candy", "deaf", "yes"]
    cvf = OUT / "cv_pizza_confusions.txt"
    if cvf.exists():
        targets += [w for w in cvf.read_text().split() if w not in targets]
    rows = []
    for t in ["pizza"] + targets:
        if t not in feats:
            continue
        d = word_dist("pizza", t)
        rows.append(dict(pair=f"pizza–{t}", **{k: round(v, 3) for k, v in d.items()},
                         **{f"{k}_pct": round(float((rand[k] < v).mean() * 100), 1) for k, v in d.items()}))
    # session A 的 pizza 片段 vs WLASL 各詞
    wa = []
    for f in sorted(WEBCAM_A.glob("pizza_*.npz")):
        x = video_shape_feats(dict(np.load(f)))
        if x is not None:
            wa.append(x)
    feats["pizza(sessionA)"] = wa
    for t in ["pizza"] + targets:
        if t in feats and wa:
            d = word_dist("pizza(sessionA)", t)
            rows.append(dict(pair=f"pizza(session A)–{t}", **{k: round(v, 3) for k, v in d.items()},
                             **{f"{k}_pct": round(float((rand[k] < v).mean() * 100), 1) for k, v in d.items()}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "shape_pizza.csv", index=False)

    def verdict(p):
        return "混淆不是因為手形相似" if p > 25 else ("手形相似（只描述）" if p <= 10 else "手形中等相似")
    L = [f"第 4 節：pizza 與混淆詞的距離（詞對 = 跨詞影片對的平均）；百分位 = 在 2,000 個隨機詞對（{len(words)} 詞）中比它近的比例；"
         "百分位小 = 比一般詞對更相似", ""]
    L.append(res.to_string(index=False))
    L.append("")
    L.append("判讀（登記：手形百分位 > 25 → 混淆不是因為手形相似；≤ 10 → 手形相似；其間 → 中等）：")
    for r in res.itertuples():
        if r.pair.startswith("pizza–") and r.pair != "pizza–pizza":
            L.append(f"   {r.pair}：手形 {r.shape_pct:.0f}、位置 {r.pos_pct:.0f}、軌跡 {r.traj_pct:.0f} 百分位 → {verdict(r.shape_pct)}")
    L.append(f"參考：pizza 自己的影片之間（pizza–pizza）手形百分位 {res[res.pair == 'pizza–pizza'].shape_pct.iloc[0]:.0f}"
             f"（同一個詞不同人比，距離有多近）；session A 的 pizza 片段 vs WLASL pizza 見上表")
    txt = "\n".join(L)
    (OUT / "shape_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["speed", "subsample", "mechanism", "webcam", "shape"]:
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.speed:
        run_speed()
    if a.subsample:
        run_subsample()
    if a.mechanism:
        run_mechanism()
    if a.webcam:
        run_webcam()
    if a.shape:
        run_shape()
