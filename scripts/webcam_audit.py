"""webcam 上「大動作詞是否比較難」的分析（只用 CPU、只讀檔；不改任何模型或設定）。

資料：session A（驗證集，允許分析），伺服器 mediapipe 1.0.1 從 .mp4 重抽的關鍵點（data/webcam_reextract/chuyi/sessionA/）。
不用 session B（最終測試）。X7 記錄只有詞序列、沒有關鍵點，伺服器上也還沒有，所以不用。
對 30 個 demo 詞、每段影片計算：
  - 動作幅度：與夜間 v2-A 同一個定義（scripts/motion_amplitude.py：Pose 手腕、裁頭尾休息幀、兩手取大、÷ 肩寬），
    另算速度 = 幅度 ÷ 裁切後秒數；並與同一詞在 WLASL 全部可用影片的中位數比較
  - MediaPipe 手部偵測率（整段、裁切後）、手跑到畫面邊緣的比例、切段開頭／結尾是否可能切到手語
  - v1 凍結模型（GRU + Transformer 機率平均，sha256 與凍結點相同）的 top-1、top-3
每詞取 5 段的中位數（偵測率等取平均），再算每詞正確率與各因素的 Spearman 相關與 bootstrap 95% 信賴區間（重抽詞）。
  CUDA_VISIBLE_DEVICES="" python scripts/webcam_audit.py
輸出：/home/chuyi/cv_project/outputs/webcam_audit/clips.csv、words.csv、summary.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.data import DEMO30  # noqa: E402
from aslcv.preprocess import PrepConfig, preprocess  # noqa: E402
from motion_amplitude import amplitude  # noqa: E402
from msasl_eval import FROZEN_SHA, sha256  # noqa: E402
from webcam_eval import MODELS, load_model, softmax  # noqa: E402

KP_DIR = ROOT / "data/webcam_reextract/chuyi/sessionA"
OUT = Path("/home/chuyi/cv_project/outputs/webcam_audit")
AMP_WORD = Path("/home/chuyi/cv_project/outputs/vocab_scale/amplitude_word.csv")
AMP_VIDEO = Path("/home/chuyi/cv_project/outputs/vocab_scale/amplitude_video.csv")
EDGE = 0.02          # 距畫面邊緣 2% 以內（正規化座標）算「在邊緣」
TRIM = PrepConfig().trim_margin
L_SH, R_SH, L_WR, R_WR, L_IDX, R_IDX = 11, 12, 15, 16, 19, 20
N_BOOT = 5000


def trim_span(kp):
    """與 preprocess 相同的裁切：手出現區段前後各 TRIM 幀。回傳 (a, b)。"""
    present = ~np.isnan(kp["hands"][:, :, 0, 0])
    if not present.any():
        return 0, len(present)
    idx = np.flatnonzero(present.any(1))
    return max(idx[0] - TRIM, 0), min(idx[-1] + TRIM + 1, len(present))


def amp_visible(kp, vis=0.5):
    """「看得見的手腕」版幅度：與夜間定義相同（Pose 手腕、裁休息幀、兩手取大、÷ 肩寬），但只用 visibility ≥ vis 且在畫面內的手腕點，
    而且只累加相鄰兩幀都看得見的位移（不跨缺口補值）。webcam 畫面只到胸口，放在畫面外的手 MediaPipe 仍會外推一個晃動的位置，
    夜間定義會把這個晃動算進去。回傳 (幅度, 左手路徑, 右手路徑, 兩手各自看得見的幀比例)。"""
    w, h = (float(v) for v in kp["size"])
    a, b = trim_span(kp)
    pose = kp["pose"][a:b].astype(np.float64)
    xy = pose[:, :, :2] * np.array([w / h, 1.0])
    inside = ((pose[:, :, :2] >= 0) & (pose[:, :, :2] <= 1)).all(-1) & (pose[:, :, 3] >= vis)
    sh = xy[:, L_SH] - xy[:, R_SH]
    ok = ~np.isnan(sh).any(1)
    sw = np.median(np.linalg.norm(sh[ok], axis=-1)) if ok.any() else np.nan
    paths, fracs = [], []
    for j in (L_WR, R_WR):
        v = inside[:, j]
        both = v[1:] & v[:-1]
        d = np.linalg.norm(np.diff(xy[:, j], axis=0), axis=-1)
        paths.append(float(d[both].sum()))
        fracs.append(float(v.mean()) if len(v) else 0.0)
    return max(paths) / sw, paths[0], paths[1], fracs


def clip_stats(kp):
    hands, pose = kp["hands"], kp["pose"]
    T = len(hands)
    present = ~np.isnan(hands[:, :, 0, 0])
    a, b = trim_span(kp)
    amp = amplitude(kp)[0]
    fps = float(kp["fps"]) or 30.0
    # 手在畫面邊緣（兩種，都只算裁切後的幀）：
    #   edge_frac：偵測到的手有任一點距畫面邊緣 < EDGE（手被畫面切到一部分）
    #   out_frac：主手（看得見的手腕路徑較長的一側）的 Pose 手腕在畫面外或 visibility < 0.5；
    #   不看另一隻手：單手詞時另一隻手放在畫面外是正常的
    xy = np.where(present[..., None, None], hands[..., :2], 0.5)
    edge = (np.minimum(xy, 1 - xy).min(axis=(2, 3)) < EDGE).any(1)
    amp_v, path_l, path_r, fracs = amp_visible(kp)
    dom = 0 if path_l >= path_r else 1  # 看得見的路徑較長的那隻手 = 主手
    j = L_WR if dom == 0 else R_WR
    pw = pose[:, j]
    pose_out = (pw[:, 0] < 0) | (pw[:, 0] > 1) | (pw[:, 1] < 0) | (pw[:, 1] > 1) | (pw[:, 3] < 0.5)
    # 切段開頭／結尾：第一幀（最後一幀）就有手，而且手腕已經舉到肩膀下方 1 個肩寬以內（比劃空間）→ 可能切到手語
    # （webcam 的畫面只到胸口，手放下時就出畫面，所以「第一幀有手」幾乎都同時是「舉著」）
    sh_y = np.nanmedian(pose[:, [L_SH, R_SH], 1])
    sw = np.nanmedian(np.abs(pose[:, L_SH, 0] - pose[:, R_SH, 0]))

    def raised(t):
        wr = hands[t, :, 0, 1]
        return bool(present[t].any() and np.nanmin(np.where(present[t], wr, np.inf)) < sh_y + sw)
    return dict(n_frames=T, seconds=T / fps, trim_frames=b - a, trim_seconds=(b - a) / fps, amplitude=amp,
                speed=amp / max((b - a) / fps, 1e-6), amp_vis=amp_v, speed_vis=amp_v / max((b - a) / fps, 1e-6),
                detect_any=present.any(1).mean(), detect_any_trim=present[a:b].any(1).mean(), detect_both_trim=present[a:b].all(1).mean(),
                edge_frac=edge[a:b].mean(), out_frac=pose_out[a:b].mean(),
                hand_at_start=bool(present[0].any()), hand_at_end=bool(present[-1].any()),
                start_cut=raised(0), end_cut=raised(T - 1))


def spearman_ci(x, y, rng):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    rho = spearmanr(x, y).statistic
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi, len(x)


def main():
    torch.set_num_threads(4)
    for name, rel in MODELS.items():
        assert sha256(ROOT / rel).startswith(FROZEN_SHA[name]), f"{rel} 與凍結點不同"
    models = {k: load_model(ROOT / v) for k, v in MODELS.items()}
    glosses = next(iter(models.values()))[4]
    rows = []
    for f in sorted(KP_DIR.glob("*.npz")):
        gloss = f.stem.rsplit("_", 1)[0]
        kp = dict(np.load(f))
        ps = []
        for net, cfg, mu, sd, _ in models.values():
            with torch.no_grad():
                ps.append(softmax(net(torch.tensor((preprocess(kp, cfg) - mu) / sd, dtype=torch.float32)[None])[0].numpy()))
        p = np.mean(ps, 0)
        names = np.array(glosses)[np.argsort(-p)]
        rank = int(np.flatnonzero(names == gloss)[0]) + 1
        rows.append(dict(file=f.stem, gloss=gloss, rank=rank, pred=names[0], **clip_stats(kp)))
    clips = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    # 與既有的 session A 評估核對（凍結模型、機率平均、伺服器重抽）
    ev = pd.read_csv(ROOT / "outputs/webcam/eval_chuyi_A.csv")
    ev = ev[(ev.source == "reextract") & (ev.model == "機率平均")].assign(file=lambda d: d.file.str.replace(".mp4", "", regex=False))
    chk = clips.merge(ev[["file", "rank"]], on="file", suffixes=("", "_old"))
    clips.to_csv(OUT / "clips.csv", index=False)

    wl = pd.read_csv(AMP_WORD)
    wv = pd.read_csv(AMP_VIDEO, dtype={"video_id": str})
    wv = wv[wv.gloss.isin(DEMO30)]
    # WLASL 的速度：同一個定義（幅度 ÷ 裁切後秒數），用關鍵點檔重算
    sp, av, sv = [], [], []
    for v in wv.video_id:
        kp = dict(np.load(ROOT / f"data/keypoints/{v}.npz"))
        a, b = trim_span(kp)
        dur = max((b - a) / (float(kp["fps"]) or 25.0), 1e-6)
        sp.append(amplitude(kp)[0] / dur)
        av.append(amp_visible(kp)[0]); sv.append(av[-1] / dur)
    wv = wv.assign(speed=sp, amp_vis=av, speed_vis=sv)
    words = clips.groupby("gloss").agg(
        top1=("rank", lambda r: (r == 1).mean()), top3=("rank", lambda r: r.between(1, 3).mean()),
        amp_webcam=("amplitude", "median"), speed_webcam=("speed", "median"), seconds=("trim_seconds", "median"),
        ampv_webcam=("amp_vis", "median"), speedv_webcam=("speed_vis", "median"),
        detect_any_trim=("detect_any_trim", "mean"), detect_both_trim=("detect_both_trim", "mean"),
        edge_frac=("edge_frac", "mean"), out_frac=("out_frac", "mean"), start_cut=("start_cut", "mean"), end_cut=("end_cut", "mean"),
        hand_at_start=("hand_at_start", "mean"), hand_at_end=("hand_at_end", "mean"),
        top_wrong=("pred", lambda s: s.value_counts().index[0])).reset_index()
    words = words.merge(wl[["gloss", "amplitude", "n_videos"]].rename(columns={"amplitude": "amp_wlasl"}), on="gloss")
    words = words.merge(wv.groupby("gloss").agg(speed_wlasl=("speed", "median"), ampv_wlasl=("amp_vis", "median"),
                                                speedv_wlasl=("speed_vis", "median")), on="gloss")
    words["amp_ratio"] = words.amp_webcam / words.amp_wlasl
    words["speed_ratio"] = words.speed_webcam / words.speed_wlasl
    words["ampv_ratio"] = words.ampv_webcam / words.ampv_wlasl
    words["speedv_ratio"] = words.speedv_webcam / words.speedv_wlasl
    words = words.sort_values("top1")
    words.to_csv(OUT / "words.csv", index=False)

    rng = np.random.default_rng(0)
    L = ["webcam 稽核（session A，30 詞 × 5 段，伺服器重抽關鍵點；v1 凍結模型機率平均）", ""]
    L.append(f"核對：重算的名次與 outputs/webcam/eval_chuyi_A.csv 相同 {int((chk['rank'] == chk.rank_old).sum())}/{len(chk)} 段；"
             f"top-1 {(clips['rank'] == 1).mean():.1%}、top-3 {clips['rank'].between(1, 3).mean():.1%}")
    L.append("")
    L.append("== 使用者比得比較大、比較快嗎？（每詞 webcam 中位數 ÷ WLASL 中位數）")
    L.append("   兩種幅度：夜間定義（Pose 手腕、缺的幀補值）與「看得見的手腕」版（visibility ≥ 0.5、在畫面內、不跨缺口）。")
    L.append("   webcam 畫面只到胸口，放在畫面外的手 Pose 仍會外推、而且會晃，夜間定義在 webcam 上會被灌大 → 以「看得見」版為主")
    for c, name in [("ampv_ratio", "幅度比（看得見版，主要）"), ("speedv_ratio", "速度比（看得見版，主要）"),
                    ("amp_ratio", "幅度比（夜間定義）"), ("speed_ratio", "速度比（夜間定義）")]:
        L.append(f"   {name}：30 詞中位數 {words[c].median():.2f}（範圍 {words[c].min():.2f}–{words[c].max():.2f}）；"
                 f"> 1 的詞 {(words[c] > 1).sum()}/30")
    L.append(f"   webcam 幅度 vs WLASL 幅度（同詞，看得見版）Spearman：ρ = {spearman_ci(words.ampv_webcam, words.ampv_wlasl, rng)[0]:.2f}")
    L.append("")
    L.append("== 偵測與切段（150 段）")
    L.append(f"   手部偵測率（裁切後，至少一隻手）中位數 {clips.detect_any_trim.median():.2f}；兩隻手 {clips.detect_both_trim.median():.2f}")
    L.append(f"   偵測到的手貼到畫面邊緣（2% 內）：有這種幀的段 {(clips.edge_frac > 0).sum()}/150，幀比例平均 {clips.edge_frac.mean():.3f}")
    L.append(f"   動作較大那隻手的 Pose 手腕／食指在畫面外：有這種幀的段 {(clips.out_frac > 0).sum()}/150，幀比例平均 {clips.out_frac.mean():.3f}")
    L.append(f"   第一幀就有手：{clips.hand_at_start.sum()}/150（其中手已舉到比劃空間：{clips.start_cut.sum()}）；"
             f"最後一幀還有手：{clips.hand_at_end.sum()}/150（舉著：{clips.end_cut.sum()}）")
    L.append("")
    L.append("== 每詞 top-1（5 段）與各因素的關係：Spearman ρ（bootstrap 95% CI，30 詞重抽；只有 30 詞，CI 寬，不據此下「沒有關係」的結論）")
    for c, name in [("ampv_webcam", "webcam 幅度（看得見）"), ("ampv_wlasl", "WLASL 幅度（看得見）"), ("amp_wlasl", "WLASL 幅度（夜間定義）"),
                    ("speedv_webcam", "webcam 速度（看得見）"), ("ampv_ratio", "幅度比（看得見）"), ("speedv_ratio", "速度比（看得見）"),
                    ("amp_webcam", "webcam 幅度（夜間定義）"), ("detect_any_trim", "手部偵測率"),
                    ("detect_both_trim", "雙手偵測率"), ("edge_frac", "手貼邊幀比例"), ("out_frac", "主手出畫面幀比例"), ("start_cut", "開頭可能切到的比例"),
                    ("end_cut", "結尾可能切到的比例"), ("n_videos", "WLASL 可用影片數")]:
        rho, lo, hi, n = spearman_ci(words[c], words.top1, rng)
        L.append(f"   {name:18s} ρ = {rho:+.2f}（{lo:+.2f} ～ {hi:+.2f}），n = {n}")
    L.append("")
    cols = ["gloss", "top1", "top3", "ampv_webcam", "ampv_wlasl", "ampv_ratio", "speedv_ratio", "amp_webcam", "amp_wlasl", "detect_any_trim", "detect_both_trim",
            "edge_frac", "out_frac", "start_cut", "end_cut", "n_videos", "top_wrong"]
    L.append("== 每詞（依 top-1 由低到高）")
    L.append(words[cols].round(2).to_string(index=False))
    L.append("")
    pz = words[words.gloss == "pizza"].iloc[0]
    L.append("== PIZZA")
    L.append(f"   top-1 {pz.top1:.0%}、top-3 {pz.top3:.0%}；最常被認成 {pz.top_wrong}")
    L.append(f"   幅度（看得見版）webcam {pz.ampv_webcam:.2f} vs WLASL {pz.ampv_wlasl:.2f}（比 {pz.ampv_ratio:.2f}，30 詞中由小到大第 "
             f"{int((words.ampv_ratio < pz.ampv_ratio).sum()) + 1}）；速度比 {pz.speedv_ratio:.2f}（第 {int((words.speedv_ratio < pz.speedv_ratio).sum()) + 1}）；"
             f"夜間定義的幅度比 {pz.amp_ratio:.2f}")
    L.append(f"   偵測率 {pz.detect_any_trim:.2f}（30 詞中第 {int((words.detect_any_trim < pz.detect_any_trim).sum()) + 1} 低）、"
             f"雙手 {pz.detect_both_trim:.2f}；手貼邊 {pz.edge_frac:.3f}（30 詞中由高到低第 {int((words.edge_frac > pz.edge_frac).sum()) + 1}）、"
             f"主手出畫面 {pz.out_frac:.3f}（第 {int((words.out_frac > pz.out_frac).sum()) + 1}）；開頭／結尾可能切到 {pz.start_cut:.0%}／{pz.end_cut:.0%}")
    pc = clips[clips.gloss == "pizza"][["file", "rank", "pred", "amp_vis", "speed_vis", "amplitude", "detect_any_trim", "edge_frac", "out_frac", "start_cut", "end_cut"]]
    L.append(pc.round(2).to_string(index=False))
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
