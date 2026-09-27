"""NEED 錯誤分析（只分析、不修改任何設定）。全部用伺服器 mediapipe 1.0.1 的關鍵點：
WLASL 影片 = data/keypoints；錄製者 = data/webcam_reextract（從原始 .mp4 重抽）。

1. 手出現的時間：seconds × hand_detect（log.csv，預覽偵測率），另用伺服器關鍵點「偵測到手的幀數 ÷ 幀率」對照；比較 B 相對 A
2. 手的高度：依 preprocess 的方式以肩膀正規化（y − 肩中點 y）÷ 肩寬，0 = 肩線、負 = 較高；
   取「偵測到較多的那隻手」在有偵測到的幀中的中位數，手腕（0）與食指尖（8）
3. 錄製者 NEED 到 WLASL NEED 類與 DEAF 類的平均距離，依特徵群拆開（a2d 特徵）：
   位置 = 肩膀正規化的雙手座標（0:84）、手形 = hand_local（86:170）、角度 = 手指關節角度＋掌心法向量（170:206）
   以 WLASL NEED + DEAF 影片的平均／標準差標準化；距離取原版與鏡像的較小值
輸出 outputs/error_analysis/need_*.csv，並印出摘要。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aslcv.augment import augment  # noqa: E402
from aslcv.data import KP_DIR, load_meta  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, preprocess  # noqa: E402

GROUPS = {"位置（肩膀正規化座標）": slice(0, 84), "手形（hand_local）": slice(86, 170), "角度": slice(170, 206)}
MIR = dict(p_mirror=1.0, rot_deg=0, scale=(1, 1), shear=0, crop=0, keep_frames=(1, 1), noise=0, p_drop=0)
OUT = ROOT / "outputs/error_analysis"


def heights(kp):
    """回傳 (手腕, 食指尖) 高度的中位數，肩膀正規化；負 = 比肩線高。"""
    hands, pose = kp["hands"].astype(float), kp["pose"].astype(float)
    present = ~np.isnan(hands[:, :, 0, 0])
    idx = np.flatnonzero(present.any(1))
    a, b = max(idx[0] - 2, 0), idx[-1] + 3
    hands, pose, present = hands[a:b], pose[a:b], present[a:b]
    w, h = kp["size"]; ar = w / h
    sh = pose[:, [11, 12], :2] * [ar, 1]
    ok = ~np.isnan(sh).any((1, 2))
    cy = np.median(sh[ok].mean(1)[:, 1]); width = np.median(np.linalg.norm(sh[ok, 0] - sh[ok, 1], axis=-1))
    s = int(present[:, 1].sum() >= present[:, 0].sum())
    m = present[:, s]
    return tuple(float(np.median((hands[m, s, j, 1] - cy) / width)) for j in (0, 8))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    ref = pd.read_csv(ROOT / "data/reference/reference.csv", dtype={"video_id": str}).set_index("gloss").video_id
    rec = {s: ROOT / f"data/webcam_reextract/chuyi/session{s}" for s in "AB"}

    # 1. 手出現的時間
    rows = []
    for s in "AB":
        log = pd.read_csv(ROOT / f"data/webcam/chuyi/session{s}/log.csv").drop_duplicates("file", keep="last")
        for r in log.itertuples():
            kp = np.load(rec[s] / f"{r.file}.npz")
            srv = float((~np.isnan(kp["hands"][:, :, 0, 0])).any(1).sum() / float(kp["fps"]))
            rows.append(dict(session=s, gloss=r.gloss, rep=r.rep, seconds=r.seconds, hand_time_log=r.seconds * r.hand_detect,
                             hand_time_server=srv))
    t = pd.DataFrame(rows)
    g = t.groupby(["gloss", "session"])[["seconds", "hand_time_log", "hand_time_server"]].median().unstack()
    rel = pd.DataFrame({c: g[(c, "B")] / g[(c, "A")] - 1 for c in ["seconds", "hand_time_log", "hand_time_server"]})
    rel.round(3).to_csv(OUT / "need_speed.csv")
    print("== B 相對 A 的變化（每詞 5 次的中位數）")
    print(rel.loc[["need", "mother", "want", "deaf"]].mul(100).round(0).to_string())
    print("30 詞中位數：", rel.median().mul(100).round(0).to_dict())

    # 2. 高度
    hrows = []
    for g_ in ["need", "deaf"]:
        for v in meta[meta.gloss == g_].video_id:
            wr, ix = heights(dict(np.load(KP_DIR / f"{v}.npz")))
            hrows.append(dict(source="WLASL 參考" if v == ref[g_] else "WLASL", gloss=g_, id=v, wrist=wr, index_tip=ix))
        for s in "AB":
            for k in range(1, 6):
                wr, ix = heights(dict(np.load(rec[s] / f"{g_}_{k}.npz")))
                hrows.append(dict(source=f"錄製 {s}", gloss=g_, id=f"{g_}_{k}", wrist=wr, index_tip=ix))
    H = pd.DataFrame(hrows); H.round(3).to_csv(OUT / "need_heights.csv", index=False)
    print("\n== 手的高度（肩寬正規化，0 = 肩線，負 = 較高；中位數）")
    for g_ in ["need", "deaf"]:
        x = H[H.gloss == g_]
        r0 = x[x.source == "WLASL 參考"].iloc[0]
        print(f"{g_.upper()} 參考 {r0.id}：手腕 {r0.wrist:+.2f}、食指尖 {r0.index_tip:+.2f}")
        for s in ["錄製 A", "錄製 B"]:
            y = x[x.source == s]
            print(f"   {s}：手腕 {y.wrist.median():+.2f}、食指尖 {y.index_tip.median():+.2f}（5 次中位數）")
        wl = x[x.source.str.startswith("WLASL")]
        print(f"   WLASL 全部 {len(wl)} 支：手腕 中位數 {wl.wrist.median():+.2f}（範圍 {wl.wrist.min():+.2f} ~ {wl.wrist.max():+.2f}）、"
              f"食指尖 中位數 {wl.index_tip.median():+.2f}（範圍 {wl.index_tip.min():+.2f} ~ {wl.index_tip.max():+.2f}）")

    # 3. 依特徵群拆開的距離
    cfg = FEATURE_SETS["a2d"]; rng = np.random.default_rng(0)
    cls = {g_: [dict(np.load(KP_DIR / f"{v}.npz")) for v in meta[meta.gloss == g_].video_id] for g_ in ["need", "deaf"]}
    Xc = {g_: np.stack([preprocess(k, cfg) for k in ks]) for g_, ks in cls.items()}
    allc = np.concatenate(list(Xc.values())); mu = allc.reshape(-1, allc.shape[-1]).mean(0); sd = allc.reshape(-1, allc.shape[-1]).std(0) + 1e-6
    Zc = {g_: (x - mu) / sd for g_, x in Xc.items()}
    drows = []
    for s in "AB":
        for k in range(1, 6):
            kp = dict(np.load(rec[s] / f"need_{k}.npz"))
            z = (preprocess(kp, cfg) - mu) / sd; zm = (preprocess(augment(kp, rng, **MIR), cfg) - mu) / sd
            for gname, sl in GROUPS.items():
                d = {g_: np.mean([min(np.linalg.norm(z[:, sl] - c[:, sl], axis=1).mean(),
                                      np.linalg.norm(zm[:, sl] - c[:, sl], axis=1).mean()) for c in Zc[g_]]) for g_ in Zc}
                drows.append(dict(session=s, rep=k, group=gname, to_need=d["need"], to_deaf=d["deaf"]))
    D = pd.DataFrame(drows); D.round(3).to_csv(OUT / "need_group_distance.csv", index=False)
    sm = D.groupby(["group", "session"])[["to_need", "to_deaf"]].mean()
    sm["deaf − need"] = sm.to_deaf - sm.to_need
    print("\n== 錄製者 NEED 到 NEED 類 / DEAF 類的平均距離（依特徵群；deaf − need < 0 代表這群比較像 DEAF）")
    print(sm.round(2).to_string())


if __name__ == "__main__":
    main()
