"""v2-B 真值版指標：用人工標註（scripts/annotate_hands.py 的 annotations.csv）檢查 MediaPipe 與 YOLO 誰說得對。
**標註完成之前不要跑**（2026-12-15 寫好，尚未執行）。只讀檔、只用 CPU。

真值：每張圖每隻看得到的手的手腕與中指根部（手掌長 = 兩點距離）；status = no_hand 表示沒有手；unsure 的圖不算。
預測：MediaPipe = outputs/yolo_eval/mp/<id>.npz（VIDEO 模式，與 v1 相同）該幀；YOLO = outputs/yolo_eval/<tag>/video/<id>.npz 該幀（conf 0.25）。
配對：真值手與預測手依手腕距離一對一配對（距離小的先配），距離 ≤ 1 個真值手掌長才算抓到（與指標 1 的門檻相同）。
範圍（標註前記錄）：偵測率分兩種算——全部 200 張、只算 in_model_range 的幀（scripts/yolo_model_range.py：
  依實際前處理，幀落在「手出現區段前後各 2 幀」的裁切範圍內才會進入模型）。標註時不依這點挑圖。
另外列出按 x（無法判斷）的張數與四類的分布。
指標（每個模型，全部與四類分開，95% Wilson 信賴區間）：
  - 偵測率 = 抓到的真值手／真值手；多報 = 沒配到真值的預測手數（含 no_hand 的圖）
  - 手腕誤差（抓到的手）÷ 真值手掌長：中位數與四分位距
  - 掉幀類（MediaPipe 漏抓、前後 2 幀有抓到）：真值裡手確實在的比例（「手應該在」的假設對不對），
    以及其中 YOLO 抓到的比例 =「真值版救回率」（與 summary.txt 的指標 1 對照）
用法：python scripts/yolo_gt_eval.py --tag n640
輸出：outputs/yolo_eval/<tag>/gt_summary.txt、gt_hands.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from yolo_metrics import greedy_match, wilson  # noqa: E402

OUT = ROOT / "outputs/yolo_eval"
CATS = ["dropped", "fast", "blur", "normal"]


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%}（95% CI {lo:.1%}–{hi:.1%}）" if n else "n = 0"


def predictions(video_id, frame, tag):
    """回傳 {'mediapipe': (m, 2) 手腕像素, 'yolo': (n, 2)}。"""
    kp = dict(np.load(OUT / f"mp/{video_id}.npz"))
    h = kp["hands"][frame, :, 0, :2] * np.asarray(kp["size"])
    mp = h[~np.isnan(h[:, 0])]
    yz = dict(np.load(OUT / f"{tag}/video/{video_id}.npz"))
    yo = yz["kpts"][yz["frame"] == frame][:, 0, :2]
    return {"mediapipe": mp, "yolo": yo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="n640")
    ap.add_argument("--annotations", default=str(OUT / "annotation/annotations.csv"))
    a = ap.parse_args()
    ann = pd.read_csv(a.annotations)
    key = pd.read_csv(OUT / "annotate/key.csv", dtype={"video_id": str}).set_index("image")
    assert "in_model_range" in key, "先跑 scripts/yolo_model_range.py"
    total = len(pd.read_csv(OUT / "annotation/frames_blind.csv"))
    status = ann.groupby("image").status.first()
    L = [f"v2-B 真值版指標（{a.tag}）：已標 {len(status)}/{total} 張；有手 {int((status == 'hands').sum())}、"
         f"沒有手 {int((status == 'no_hand').sum())}、看不清楚（x，不算） {int((status == 'unsure').sum())}", ""]
    ux = status[status == "unsure"].index
    L.append("== 按 x 的張數與分布：" + "、".join(f"{c} {int((key.loc[ux, 'category'] == c).sum())}/{int((key.category == c).sum())}"
                                         for c in CATS) + f"；in_model_range 內 {int(key.loc[ux, 'in_model_range'].sum())}、"
             f"外 {int((~key.loc[ux, 'in_model_range'].astype(bool)).sum())}")
    L.append("")
    rows, fp = [], []
    for img, g in ann.groupby("image"):
        if g.status.iloc[0] == "unsure":
            continue
        k = key.loc[img]
        gt = g[g.status == "hands"]
        gw = gt[["wrist_x", "wrist_y"]].to_numpy(float)
        palm = np.linalg.norm(gw - gt[["mcp_x", "mcp_y"]].to_numpy(float), axis=1)
        pred = predictions(k.video_id, int(k.frame), a.tag)
        for model, pw in pred.items():
            matched = {}
            for i, j, d in greedy_match(gw, pw):
                if d <= palm[i]:
                    matched[i] = d / palm[i]
            for i in range(len(gw)):
                rows.append(dict(image=img, category=k.category, in_model_range=bool(k.in_model_range), model=model, hand=i, found=i in matched,
                                 wrist_err_palm=matched.get(i, np.nan)))
            fp.append(dict(image=img, category=k.category, in_model_range=bool(k.in_model_range), model=model, n_pred=len(pw),
                           false_pos=len(pw) - len(matched)))
    d, f = pd.DataFrame(rows), pd.DataFrame(fp)
    d.to_csv(OUT / f"{a.tag}/gt_hands.csv", index=False)
    for scope, dd, ff in [("全部標註圖", d, f), ("只算 in_model_range", d[d.in_model_range], f[f.in_model_range])]:
        for model in ["mediapipe", "yolo"]:
            L.append(f"== {model}（{scope}）")
            for cat in ["全部"] + CATS:
                x = dd[(dd.model == model) & ((dd.category == cat) | (cat == "全部"))]
                y = ff[(ff.model == model) & ((ff.category == cat) | (cat == "全部"))]
                q = x.wrist_err_palm.quantile([.25, .5, .75]).values if x.found.any() else [np.nan] * 3
                L.append(f"   {cat:7s} 偵測率 {fmt(int(x.found.sum()), len(x))}；手腕誤差中位數 {q[1]:.3f}（{q[0]:.3f}–{q[2]:.3f}）手掌長；"
                         f"多報 {int(y.false_pos.sum())} 隻（{len(y)} 張）")
            L.append("")
    dr = status[status.index.isin(key[key.category == "dropped"].index)]
    L.append("== 掉幀類（MediaPipe 在這一幀漏抓、前後 2 幀有抓到）")
    L.append(f"   真值裡這一幀確實有手：{fmt(int((dr == 'hands').sum()), int(dr.isin(['hands', 'no_hand']).sum()))}")
    for scope, dd in [("全部", d), ("in_model_range", d[d.in_model_range])]:
        x = dd[(dd.model == "yolo") & (dd.category == "dropped")]
        L.append(f"   真值版救回率（真值手中 YOLO 抓到的；{scope}）：{fmt(int(x.found.sum()), len(x))}")
    L.append("   注意：掉幀類每張圖可能有兩隻真值手，其中一隻 MediaPipe 本來就有抓到；"
             "MediaPipe 在掉幀類的偵測率是「該幀所有真值手」的結果，不是只算漏掉的那隻")
    txt = "\n".join(L)
    (OUT / f"{a.tag}/gt_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
