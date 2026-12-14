"""雙手食指交叉 CROSS 的 G1c 分析（依 STATUS.md「雙手食指交叉 ✖ = 重比：事先登記」，commit 3220938）。

門檻 = 目前 gesture.py（S4 定案後，CURL 1.3）。每段當成在「等待確認」、加 --cross，從第 1 幀開始、不加 0.5 秒等待（與 X1、S4 相同）。
  漏抓：整段沒有觸發 CROSS（Wilson 95% CI）
  交叉成形前先觸發：第一個觸發是 1/2/3/讚 → 一步 = 直接加了詞（確認），兩步 = 1/2/3 只反白、讚 = 確認
  誤觸：G1idle 10 段觸發 CROSS 的段數；G1 的 one（單手比 1）觸發 CROSS 的段數（登記要求不可觸發）；G1b、G1L 的 one 只列出
  另外只描述（未登記）：手語資料（webcam A、MS-ASL、WLASL；B 只列出）在等待確認加 --cross 時觸發 CROSS 的片段比例
不載入任何辨識模型。
  nice python scripts/gesture_cross_eval.py --jobs 12
輸出：outputs/gesture_cross/clips_g1c.csv、sign.csv、summary.txt
"""
import argparse
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import aslcv.gesture as G  # noqa: E402
from gesture_false_trigger import list_clips, wilson  # noqa: E402

LAP = ROOT / "data/webcam_laptop/chuyi"
CONFIRM_STEP1 = {G.ONE, G.TWO, G.THREE, G.THUMB}   # 一步：任一個都直接確認
CONFIRM_STEP2 = {G.THUMB}                          # 兩步：只有讚確認，1/2/3 只反白


def triggers(path):
    z = np.load(path)
    hands, fps, size = z["hands"], float(z["fps"]) or 25.0, tuple(z["size"])
    tr = G.GestureTracker(size, cross=True)           # = ControlState(cross=True) 在等待確認時的追蹤器
    out = []
    for i, h in enumerate(hands):
        g = tr.update(h, i / fps)
        if g is not None:
            out.append((g, i / fps))
    det = ~np.isnan(hands[:, :, 0, 0])
    return out, float(det.all(1).sum() / max(det.any(1).sum(), 1))


def g1c_row(args):
    path, rep = args
    trig, both = triggers(path)
    seq = [g for g, _ in trig]
    first = seq[0] if seq else ""
    before = seq[:seq.index(G.CROSS)] if G.CROSS in seq else seq
    return dict(rep=rep, cond="平常" if rep <= 12 else "遠距離" if rep <= 16 else "換上下",
                triggers=";".join(seq), caught=G.CROSS in seq,
                t_cross=next((t for g, t in trig if g == G.CROSS), np.nan), first=first,
                pre_step1=any(g in CONFIRM_STEP1 for g in before[:1]), pre_step2=any(g in CONFIRM_STEP2 for g in before[:1]),
                pre_select=bool(before[:1]) and before[0] in (G.ONE, G.TWO, G.THREE), both_ratio=both)


def cross_hit(path):
    trig, _ = triggers(path)
    return G.CROSS in [g for g, _ in trig]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "outputs/gesture_cross"))
    ap.add_argument("--no-sign", action="store_true", help="不跑手語資料（只描述的部分）")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} 已有檔案，換一個 --out（不覆蓋舊結果）")
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    log = pd.read_csv(ROOT / "data/webcam/chuyi/sessionG1c/log.csv").drop_duplicates("file", keep="last")
    with ProcessPoolExecutor(a.jobs) as ex:
        df = pd.DataFrame(list(ex.map(g1c_row, [(LAP / "sessionG1c" / f"{f}.npz", int(r)) for f, r in zip(log.file, log.rep)])))
        df.insert(0, "file", log.file.values)
        df.to_csv(out / "clips_g1c.csv", index=False)
        others = {}
        for name, sess, gl in (("G1idle", "G1idle", "idle"), ("G1 one", "G1", "one"), ("G1b one", "G1b", "one"), ("G1L one", "G1L", "one")):
            lg = pd.read_csv(ROOT / f"data/webcam/chuyi/session{sess}/log.csv").drop_duplicates("file", keep="last")
            files = [LAP / f"session{sess}" / f"{f}.npz" for f in lg[lg.gloss == gl].file]
            others[name] = (sum(ex.map(cross_hit, files)), len(files))
        sign = None
        if not a.no_sign:
            parts = []
            for n in ("webcam", "msasl", "wlasl"):
                c = list_clips(n)
                c["set"] = c.part.map({"sessionA": "webcam_A", "sessionB": "webcam_B"}) if n == "webcam" else n
                parts.append(c)
            sc = pd.concat(parts, ignore_index=True)
            sc["cross"] = list(ex.map(cross_hit, sc.path, chunksize=32))
            sc.drop(columns="path").to_csv(out / "sign.csv", index=False)
            sign = sc
    with redirect_stdout(buf):
        n, k = len(df), int(df.caught.sum())
        lo, hi = wilson(n - k, n)
        print(f"==== G1c：{n} 段（門檻 CURL={G.CURL}、HOLD_S={G.HOLD_S}、STILL={G.STILL}）")
        print(f"漏抓：{n - k}/{n} = {(n - k) / n:.0%}  Wilson 95% [{lo:.0%}, {hi:.0%}]；抓到時觸發時間中位數 {df.t_cross.median():.2f} 秒（從第 1 幀起算）")
        for c in ("平常", "遠距離", "換上下"):
            d = df[df.cond == c]
            print(f"  {c}（{d.rep.min()}~{d.rep.max()}）：抓到 {int(d.caught.sum())}/{len(d)}")
        print(f"交叉成形前先觸發（第一個觸發是 1/2/3/讚）：{int((df.pre_step1).sum())}/{n}")
        print(f"  一步模式：直接加了詞（確認）{int(df.pre_step1.sum())}/{n}")
        print(f"  兩步模式：讚確認 {int(df.pre_step2.sum())}/{n}；1/2/3 只反白 {int(df.pre_select.sum())}/{n}")
        print("第一個觸發的分布：" + "、".join(f"{g or '（無）'} {c}" for g, c in df["first"].value_counts().items()))
        print(f"兩手同時偵測到的幀比例（手出現的幀中），每段中位數 {df.both_ratio.median():.0%}，最低 {df.both_ratio.min():.0%}")
        miss = df[~df.caught]
        if len(miss):
            print("漏抓的段：" + "、".join(f"{r.file}（{r.cond}；觸發 {r.triggers or '無'}；兩手 {r.both_ratio:.0%}）" for r in miss.itertuples()))
        print("\n==== 誤觸（CROSS）")
        for name, (h, m) in others.items():
            note = "（登記：不可觸發）" if name == "G1 one" else "（只列出）" if "one" in name else ""
            print(f"  {name}：{h}/{m}{note}")
        if sign is not None:
            print("\n==== 只描述（未登記）：手語在等待確認加 --cross 時觸發 CROSS 的片段比例")
            for st in ("webcam_A", "msasl", "wlasl", "webcam_B"):
                d = sign[sign.set == st]
                lo, hi = wilson(int(d.cross.sum()), len(d))
                print(f"  {st}：{int(d.cross.sum())}/{len(d)} = {d.cross.mean():.2%}  Wilson [{lo:.2%}, {hi:.2%}]")
            hit = sign[sign.cross]
            if len(hit):
                print("  觸發最多的詞：" + "、".join(f"{g} {c}" for g, c in hit.gloss.value_counts().head(8).items()))
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
