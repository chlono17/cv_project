"""v2-B：YOLO vs MediaPipe 指標 1～3 與登記的判定（aslcv 環境；只讀推論結果，不跑模型）。

指標 1 掉幀救回率、指標 2 動作模糊耐受度、指標 3 一致性；定義見 STATUS.md「v2-B … 事先登記」。
  python scripts/yolo_metrics.py --tag n640
輸出：/home/chuyi/cv_project/outputs/yolo_eval/<tag>/summary.txt、metric1_instances.csv、metric2.csv、metric3_hands.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from yolo_mediapipe import KERNELS, MID_MCP, WRIST, dropped_instances, px  # noqa: E402

OUT = Path("/home/chuyi/cv_project/outputs/yolo_eval")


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


def greedy_match(a, b):
    """a: (m, 2)、b: (n, 2) 手腕座標 → 依距離由小到大一對一配對 [(i, j, d)]。"""
    if len(a) == 0 or len(b) == 0:
        return []
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    out, ua, ub = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if i not in ua and j not in ub:
            out.append((int(i), int(j), float(d[i, j]))); ua.add(i); ub.add(j)
    return out


def palm(h):
    return np.linalg.norm(h[..., WRIST, :] - h[..., MID_MCP, :], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    D = OUT / a.tag
    ev = pd.read_csv(OUT / "eval_videos.csv", dtype={"video_id": str})
    m1, m3, notes = [], [], []
    for r in ev.itertuples():
        mpf = OUT / f"mp/{r.video_id}.npz"
        src = "rerun"
        if not mpf.exists():
            mpf, src = ROOT / f"data/keypoints/{r.video_id}.npz", "v1_npz"
        kp = dict(np.load(mpf))
        yz = dict(np.load(D / f"video/{r.video_id}.npz"))
        T = min(len(kp["hands"]), int(yz["n_frames"]))
        if len(kp["hands"]) != int(yz["n_frames"]):
            notes.append(f"{r.video_id}: MediaPipe {len(kp['hands'])} 幀、YOLO {int(yz['n_frames'])} 幀，取前 {T} 幀")
        det = ~np.isnan(kp["hands"][:T, :, 0, 0])
        h = px(kp["hands"][:T], kp["size"])
        yk = [yz["kpts"][yz["frame"] == t][:, :, :2] for t in range(T)]
        for t, s, fa, fb in dropped_instances(det):
            wa, wb = h[fa, s, WRIST], h[fb, s, WRIST]
            w = wa + (t - fa) / (fb - fa) * (wb - wa)
            pl = (palm(h[fa, s]) + palm(h[fb, s])) / 2
            dist = np.linalg.norm(yk[t][:, WRIST] - w, axis=-1) if len(yk[t]) else np.array([])
            m1.append(dict(video_id=r.video_id, gloss=r.gloss, group=r.group, frame=t, slot=s, palm_px=pl,
                           n_yolo=len(yk[t]), min_dist_palm=(dist.min() / pl) if len(dist) else np.nan,
                           rescued=bool(len(dist) and dist.min() <= pl), mp_source=src))
        for t in range(T):
            slots = [s for s in range(2) if det[t, s]]
            for i, j, _ in greedy_match(h[t, slots, WRIST], yk[t][:, WRIST] if len(yk[t]) else np.zeros((0, 2))):
                s = slots[i]
                err = np.linalg.norm(yk[t][j] - h[t, s], axis=-1)
                m3.append(dict(video_id=r.video_id, gloss=r.gloss, group=r.group, frame=t, slot=s,
                               median_err_palm=float(np.median(err) / palm(h[t, s])), wrist_err_palm=float(err[0] / palm(h[t, s]))))
        m3_cov = (det.sum(), sum(min(len(yk[t]), int(det[t].sum())) for t in range(T)))
        notes.append(f"COVER {r.video_id} {m3_cov[0]} {m3_cov[1]}")
    m1, m3 = pd.DataFrame(m1), pd.DataFrame(m3)
    m1.to_csv(D / "metric1_instances.csv", index=False)
    m3.to_csv(D / "metric3_hands.csv", index=False)

    L = [f"v2-B YOLO（{a.tag}）vs MediaPipe：指標 1～3（{len(ev)} 支影片，{ev.gloss.nunique()} 詞）", ""]
    L.append("== 指標 1：掉幀救回率（MediaPipe 在第 t 幀漏抓、前後 2 幀內有抓到；YOLO 手腕在內插位置 1 個手掌長內）")
    k, n = int(m1.rescued.sum()), len(m1)
    R, (lo, hi) = (k / n if n else np.nan), wilson(k, n)
    L.append(f"   全部：{fmt(k, n)}；掉幀實例來自 {m1.video_id.nunique() if n else 0} 支影片")
    for name, g in [("大幅度組", m1[m1.group == "large"]), ("小幅度組", m1[m1.group == "small"]), ("pizza", m1[m1.gloss == "pizza"])]:
        L.append(f"   {name}：{fmt(int(g.rescued.sum()), len(g))}")
    L.append(f"   該幀 YOLO 有任何偵測的比例：{fmt(int((m1.n_yolo > 0).sum()), n)}")
    L.append("")
    L.append("== 指標 3：一致性（兩者都抓到的手，21 點距離中位數 ÷ MediaPipe 手掌長）")
    E = m3.median_err_palm.median() if len(m3) else np.nan
    q = m3.median_err_palm.quantile([.25, .75]).values if len(m3) else [np.nan, np.nan]
    L.append(f"   全部：中位數 {E:.3f}（四分位 {q[0]:.3f}–{q[1]:.3f}），n = {len(m3)} 隻手‧幀；手腕點誤差中位數 {m3.wrist_err_palm.median():.3f}")
    for name, g in [("大幅度組", m3[m3.group == "large"]), ("小幅度組", m3[m3.group == "small"]), ("pizza", m3[m3.gloss == "pizza"])]:
        L.append(f"   {name}：中位數 {g.median_err_palm.median():.3f}，n = {len(g)}")
    cov = [x.split() for x in notes if x.startswith("COVER")]
    mp_h, matched = sum(int(c[2]) for c in cov), sum(int(c[3]) for c in cov)
    L.append(f"   MediaPipe 抓到的手中，YOLO 同幀也有配對到的：{fmt(matched, mp_h)}")
    L.append("")

    bf = pd.read_csv(OUT / "blur_frames.csv", dtype={"video_id": str})
    mpb = np.load(OUT / "mp_blur.npz")["kpts"]
    yb = np.load(D / "blur.npz")
    yk, ynb = yb["kpts"][..., :2], yb["n_boxes"]
    bf["n_mp"] = (~np.isnan(mpb[:, :, 0, 0])).sum(1)
    bf["n_yolo"] = np.minimum(ynb, 2)
    rows = []
    for (vid, fr), g in bf.groupby(["video_id", "frame"]):
        i0 = g.index[g.k == 0][0]
        for model, K in [("mediapipe", mpb), ("yolo", yk)]:
            ref = K[i0][~np.isnan(K[i0][:, 0, 0])]
            for i in g.index:
                cur = K[i][~np.isnan(K[i][:, 0, 0])]
                errs = [float(np.median(np.linalg.norm(cur[jj] - ref[ii], axis=-1)) / palm(ref[ii]))
                        for ii, jj, _ in greedy_match(ref[:, WRIST], cur[:, WRIST])]
                rows.append(dict(video_id=vid, frame=fr, k=bf.k[i], model=model, n_det=int(len(cur)),
                                 n_ref=len(ref), n_matched=len(errs), err_median=np.median(errs) if errs else np.nan))
    m2 = pd.DataFrame(rows)
    m2.to_csv(D / "metric2.csv", index=False)
    L.append(f"== 指標 2：動作模糊耐受度（{bf.groupby(['video_id', 'frame']).ngroups} 個幀 × 5 種核長；偵測率 = 抓到的手數／2）")
    for model in ["mediapipe", "yolo"]:
        g = m2[m2.model == model]
        for kk in KERNELS:
            gk = g[g.k == kk]
            L.append(f"   {model:9s} k={kk:2d}：偵測率 {fmt(int(gk.n_det.clip(upper=2).sum()), 2 * len(gk))}；"
                     f"與自己 k=0 的關鍵點誤差中位數 {gk.err_median.median():.3f} 手掌長（{int(gk.n_matched.sum())} 隻手）")
    L.append("")
    L.append("== 依登記規則的判定（指標 1 全部的救回率與 Wilson 95% CI、指標 3 全部的中位誤差）")
    if n and R >= 0.5 and lo >= 0.3 and E <= 0.2:
        verdict = "值得在 v2 用 YOLO 補關鍵點"
    elif n and hi < 0.3:
        verdict = "不值得"
    else:
        verdict = "無法判斷，需要人工標註"
    L.append(f"   救回率 {R:.1%}（CI {lo:.1%}–{hi:.1%}）、一致性中位誤差 {E:.3f} → 「{verdict}」")
    L.append("")
    L += [x for x in notes if not x.startswith("COVER")]
    txt = "\n".join(L)
    (D / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
