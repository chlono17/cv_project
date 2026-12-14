"""S4（X4）手勢門檻調整（依 STATUS.md「S4（X4）手勢門檻調整：事先登記」）。

dev：G1（平常 140 段）、G1b（遠距離 56 段）、G1idle（10 段），筆電 mediapipe 1.0.0 關鍵點。
每段從第 1 幀開始，看第一個觸發：等於標籤 = 認出、別的手勢 = 認錯、沒有觸發 = 漏掉。
  one two three thumb wave → 等待確認：GestureTracker(fist=False)；prayer fist → 閒置：GestureTracker(fist=True)
候選門檻一次改一個（其餘維持登記值）；有改善的再算手語誤觸（webcam A、MS-ASL、WLASL；B 只列出）與 G1idle，
通過的依多認出的段數貪婪合併。不載入任何辨識模型，辨識系統不受影響；session B、G2 不參與決定。

  nice python scripts/gesture_tune.py --jobs 16
輸出：outputs/gesture_tune/dev_<設定>.csv、sign_<設定>.csv、summary.txt

--dev G1L（STATUS.md「G1L 慢速手勢補錄 + S4 重跑：事先登記」）：決定只用 G1L 70 段（7 種 × 10，遠距離不分開報告）＋ G1idle；
  不調 = 每種 ≥ 9/10 且認錯 ≤ 1；有改善 = 多認出 ≥ 2 段、認錯沒有增加；候選表、手語誤觸限制、貪婪合併都與原登記相同。
  G1、G1b 只列出（登記值與最後的門檻），不參與決定。
  nice python scripts/gesture_tune.py --jobs 16 --dev G1L --out outputs/gesture_tune_g1l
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
from gesture_false_trigger import list_clips  # noqa: E402

GESTS = ["one", "two", "three", "thumb", "wave", "prayer", "fist"]
IDLE_LABELS = ("prayer", "fist")
CANDIDATES = [  # (參數, 候選值)；登記值見 gesture.py
    ("HOLD_S", 0.3), ("HOLD_S", 0.4), ("HOLD_S", 0.6),
    ("STILL", 0.8), ("STILL", 1.0),
    ("UP", 0.3), ("UP", 0.4),
    ("EXT", 1.4), ("CURL", 1.3),
    ("THUMB_EXT", 0.7), ("THUMB_IN", 0.6),
    ("PRAYER_CENTER", 1.0), ("PRAYER_CENTER", 1.2),
    ("PRAYER_TIP", 0.8), ("PRAYER_TIP", 1.0),
    ("WAVE_AMP", 0.3), ("WAVE_AMP", 0.4),
    ("WAVE_REV", 2), ("WAVE_DET", 0.6), ("WAVE_OPEN", 0.4),
    ("FIST_HOLD_S", 0.7),
]
MIN_GAIN = 2              # 有改善：多認出 ≥ 2 段、認錯沒有增加
AWAIT_PP, PRAYER_PP, FIST_MAX = 2.0, 1.0, 0.05
DEVS = {  # dev 資料：(session, 條件)；idle = 日常動作（誤觸）
    "G1G1b": [("G1", "平常"), ("G1b", "遠距離"), ("G1idle", "idle")],
    "G1L": [("G1L", "G1L"), ("G1idle", "idle")],
}
NO_TUNE = {"G1G1b": (26, 2), "G1L": (9, 1)}  # 不調：每種手勢合併 ≥ 門檻、合計認錯 ≤ 門檻
# A1／A1 擴充登記值（S4 的起點）。寫死，不從 gesture.py 讀：gesture.py 的 CURL 已依 S4 改成 1.3（2026-12-14 事後變更）
REGISTERED = dict(HOLD_S=0.5, STILL=0.6, UP=0.5, EXT=1.5, CURL=1.2, THUMB_EXT=0.8, THUMB_IN=0.5, PRAYER_CENTER=0.8,
                  PRAYER_TIP=0.6, WAVE_AMP=0.5, WAVE_REV=3, WAVE_DET=0.8, WAVE_OPEN=0.6, FIST_HOLD_S=1.0)
AWAIT = {"one", "two", "three", "thumb", "wave"}


def apply(cfg):
    for k, v in REGISTERED.items():
        setattr(G, k, v)
    for k, v in cfg.items():
        setattr(G, k, v)


def tracker(size, fist, only=None):
    return G.GestureTracker(size, hold_s=G.HOLD_S, still=G.STILL, fist=fist, only=only)


def load(path):
    z = np.load(path)
    return z["hands"], float(z["fps"]) or 25.0, tuple(z["size"])


def first_trigger(hands, fps, size, fist):
    tr = tracker(size, fist)
    det = np.where(~np.isnan(hands[:, :, 0, 0]).all(1))[0]
    t0 = det[0] / fps if len(det) else np.nan
    for i, h in enumerate(hands):
        g = tr.update(h, i / fps)
        if g is not None:
            return g, i / fps - t0
    return None, np.nan


def run_dev(args):
    path, label, cfg = args
    apply(cfg)
    hands, fps, size = load(path)
    if label == "idle":
        ga, _ = first_trigger(hands, fps, size, False)
        gi, _ = first_trigger(hands, fps, size, True)
        return dict(trig_await=ga or "", trig_idle=gi or "", outcome="false" if (ga or gi) else "ok", t=np.nan, trig="")
    g, t = first_trigger(hands, fps, size, label in IDLE_LABELS)
    return dict(trig=g or "", t=t, outcome="miss" if g is None else "hit" if g == label else "wrong")


def run_sign(args):
    path, cfg = args
    apply(cfg)
    hands, fps, size = load(path)
    tr = tracker(size, False)
    fired = {f for i, h in enumerate(hands) if (f := tr.update(h, i / fps)) is not None}
    tf = tracker(size, True, only=(G.FIST,))
    fist = any(tf.update(h, i / fps) == G.FIST for i, h in enumerate(hands))
    return dict(any_await=bool(fired & AWAIT), prayer="prayer" in fired, fist=fist)


def dev_clips(dev):
    rows = []
    for sess, cond in DEVS[dev]:
        log = pd.read_csv(ROOT / f"data/webcam/chuyi/session{sess}/log.csv").drop_duplicates("file", keep="last")
        for r in log.itertuples():
            rows.append((ROOT / f"data/webcam_laptop/chuyi/session{sess}/{r.file}.npz", r.gloss, int(r.rep), cond))
    return pd.DataFrame(rows, columns=["path", "gloss", "rep", "cond"])


def cfg_name(cfg):
    return "registered" if not cfg else "+".join(f"{k}={v}" for k, v in sorted(cfg.items()))


class Runner:
    def __init__(self, jobs, out, dev="G1G1b"):
        self.ex, self.out = ProcessPoolExecutor(jobs), out
        self.devname, self.dev = dev, dev_clips(dev)
        sign = {n: list_clips(n) for n in ("webcam", "msasl", "wlasl")}
        sign["webcam"]["set"] = sign["webcam"].part.map({"sessionA": "webcam_A", "sessionB": "webcam_B"})
        sign["msasl"]["set"], sign["wlasl"]["set"] = "msasl", "wlasl"
        self.sign = pd.concat(sign.values(), ignore_index=True)
        self.cache_dev, self.cache_sign = {}, {}

    def dev_eval(self, cfg, dev=None):
        """dev 不指定 = 用來決定的 dev；指定別的（例如 G1L 模式下的 G1G1b）= 只列出，檔名加前綴。"""
        n = cfg_name(cfg)
        key = n if dev in (None, self.devname) else f"{dev}_{n}"
        if key not in self.cache_dev:
            clips = self.dev if dev in (None, self.devname) else dev_clips(dev)
            res = list(self.ex.map(run_dev, [(p, g, cfg) for p, g in zip(clips.path, clips.gloss)], chunksize=4))
            df = pd.concat([clips.drop(columns="path"), pd.DataFrame(res)], axis=1)
            df.to_csv(self.out / f"dev_{key}.csv", index=False)
            self.cache_dev[key] = df
        return self.cache_dev[key]

    def sign_eval(self, cfg):
        n = cfg_name(cfg)
        if n not in self.cache_sign:
            res = list(self.ex.map(run_sign, [(p, cfg) for p in self.sign.path], chunksize=32))
            df = pd.concat([self.sign[["set", "gloss", "signer"]], pd.DataFrame(res)], axis=1)
            df.to_csv(self.out / f"sign_{n}.csv", index=False)
            self.cache_sign[n] = df.groupby("set")[["any_await", "prayer", "fist"]].mean()
        return self.cache_sign[n]


def dev_score(df):
    g = df[df.cond != "idle"]
    return dict(hit=int((g.outcome == "hit").sum()), wrong=int((g.outcome == "wrong").sum()),
                miss=int((g.outcome == "miss").sum()), idle_false=int((df[df.cond == "idle"].outcome == "false").sum()))


def print_dev(df, title):
    g = df[df.cond != "idle"]
    conds = list(dict.fromkeys(g.cond))
    split = len(conds) > 1
    print(f"\n-- {title}：每種手勢認出（{'、'.join(conds)}{'、合併' if split else ''}）；認錯、漏掉；觸發時間中位數（秒）")
    for k in GESTS:
        ab = g[g.gloss == k]
        parts = "  ".join(f"{c} {(ab[ab.cond == c].outcome == 'hit').sum():2d}/{(ab.cond == c).sum()}" for c in conds) if split else ""
        wrong = ab[ab.outcome == "wrong"].trig.value_counts()
        print(f"  {k:6s} {parts}{'  合併 ' if split else ''}{(ab.outcome == 'hit').sum():2d}/{len(ab)}"
              f"  認錯 {(ab.outcome == 'wrong').sum():2d}{'（' + '、'.join(f'{x} {c}' for x, c in wrong.items()) + '）' if len(wrong) else ''}"
              f"  漏掉 {(ab.outcome == 'miss').sum():2d}  時間 {ab[ab.outcome == 'hit'].t.median():.2f}")
    s = dev_score(df)
    detail = "（" + "、".join(f"{c} {(g[g.cond == c].outcome == 'hit').sum()}/{(g.cond == c).sum()}" for c in conds) + "）" if split else ""
    print(f"  合計認出 {s['hit']}/{len(g)}{detail}、"
          f"認錯 {s['wrong']}、漏掉 {s['miss']}；G1idle 誤觸 {s['idle_false']}/{(df.cond == 'idle').sum()}")
    idle = df[df.cond == "idle"]
    if (idle.outcome == "false").any():
        print("  G1idle 誤觸：" + "、".join(f"idle_{r.rep}（等待 {r.trig_await or '-'}／閒置 {r.trig_idle or '-'}）"
                                         for r in idle[idle.outcome == "false"].itertuples()))


def sign_ok(cfg, base, s, d_idle, base_idle):
    why = []
    for st in ("webcam_A", "msasl", "wlasl"):
        if 100 * (s.loc[st, "any_await"] - base.loc[st, "any_await"]) > AWAIT_PP:
            why.append(f"{st} 等待確認 +{100 * (s.loc[st, 'any_await'] - base.loc[st, 'any_await']):.2f}pp")
        if 100 * (s.loc[st, "prayer"] - base.loc[st, "prayer"]) > PRAYER_PP:
            why.append(f"{st} 合掌 +{100 * (s.loc[st, 'prayer'] - base.loc[st, 'prayer']):.2f}pp")
        if s.loc[st, "fist"] > FIST_MAX:  # 每個候選都檢查（比登記的「影響握拳的參數」嚴）
            why.append(f"{st} 握拳 {s.loc[st, 'fist']:.2%}")
    if d_idle > base_idle:
        why.append(f"G1idle 誤觸 {d_idle} > {base_idle}")
    return why


def fmt_sign(s):
    return "；".join(f"{st} 等待 {s.loc[st, 'any_await']:.2%} 合掌 {s.loc[st, 'prayer']:.2%} 握拳 {s.loc[st, 'fist']:.2%}"
                    for st in ("webcam_A", "msasl", "wlasl", "webcam_B"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "outputs/gesture_tune"))
    ap.add_argument("--dev", default="G1G1b", choices=list(DEVS), help="用來決定的 dev（預設 = 12/10 的 G1＋G1b）")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f"{out} 已經有檔案；換一個 --out，不覆蓋舊的結果")
    NO_TUNE_MIN, NO_TUNE_WRONG = NO_TUNE[a.dev]
    R, buf = Runner(a.jobs, out, a.dev), io.StringIO()
    with redirect_stdout(buf):
        base_dev = R.dev_eval({})
        print_dev(base_dev, "登記值")
        b = dev_score(base_dev)
        g = base_dev[base_dev.cond != "idle"]
        per = {k: int(((g.gloss == k) & (g.outcome == "hit")).sum()) for k in GESTS}
        base_sign = R.sign_eval({})
        print(f"\n手語誤觸（登記值，至少觸發一次的片段比例）：{fmt_sign(base_sign)}")
        print("  檢查：應與 A1／X2 相同（webcam A+B 等待 14.33%、MS-ASL 25.00%、WLASL 15.4%；握拳 A 2.67%、MS-ASL 0.89%、WLASL 0.50%）")
        n_per = len(g[g.gloss == GESTS[0]])
        print(f"\n==== dev = {a.dev}（每種 {n_per} 段，共 {len(g)} 段）")
        cfg = {}
        if min(per.values()) >= NO_TUNE_MIN and b["wrong"] <= NO_TUNE_WRONG:
            print(f"\n==== 判定：每種手勢合併都 ≥ {NO_TUNE_MIN}/{n_per}、認錯 {b['wrong']} ≤ {NO_TUNE_WRONG} → **不調**，門檻維持登記值")
        else:
            low = [k for k, v in per.items() if v < NO_TUNE_MIN]
            print(f"\n==== 判定：要調（低於 {NO_TUNE_MIN}/{n_per}：{('、'.join(f'{k} {per[k]}' for k in low)) or '無'}；認錯 {b['wrong']}）")
            print("\n候選（一次改一個）：認出、認錯、漏掉、G1idle 誤觸；與登記值比")
            best = {}
            for k, v in CANDIDATES:
                s = dev_score(R.dev_eval({k: v}))
                gain = s["hit"] - b["hit"]
                ok = gain >= MIN_GAIN and s["wrong"] <= b["wrong"]
                print(f"  {k}={v}: 認出 {s['hit']}（{gain:+d}）認錯 {s['wrong']} 漏掉 {s['miss']} idle {s['idle_false']}  {'有改善' if ok else ''}")
                if ok and (k not in best or gain > best[k][1] or
                           (gain == best[k][1] and abs(v - REGISTERED[k]) < abs(best[k][0] - REGISTERED[k]))):
                    best[k] = (v, gain)
            passed = []
            for k, (v, gain) in best.items():
                s = R.sign_eval({k: v}); di = dev_score(R.dev_eval({k: v}))["idle_false"]
                why = sign_ok({k: v}, base_sign, s, di, b["idle_false"])
                print(f"\n  {k}={v}（+{gain}）手語誤觸：{fmt_sign(s)}\n    → {'通過' if not why else '淘汰：' + '、'.join(why)}")
                if not why:
                    passed.append((gain, k, v))
            cfg, cur = {}, b["hit"]
            for gain, k, v in sorted(passed, key=lambda x: (-x[0], x[1])):
                trial = {**cfg, k: v}
                s = dev_score(R.dev_eval(trial))
                why = sign_ok(trial, base_sign, R.sign_eval(trial), s["idle_false"], b["idle_false"])
                if s["wrong"] > b["wrong"]:
                    why.append(f"認錯 {s['wrong']} > {b['wrong']}")
                add = s["hit"] > cur and not why
                print(f"\n  貪婪：加入 {k}={v} → 認出 {s['hit']}（目前 {cur}）認錯 {s['wrong']}  {'加入' if add else '不加：' + ('、'.join(why) or '認出沒有變多')}")
                if add:
                    cfg, cur = trial, s["hit"]
            if cfg:
                print(f"\n==== 新門檻：{cfg_name(cfg)}")
                print_dev(R.dev_eval(cfg), "新門檻")
                print(f"\n手語誤觸（新門檻）：{fmt_sign(R.sign_eval(cfg))}")
            else:
                print("\n==== 在候選範圍內調不出來，門檻維持登記值")
        if a.dev == "G1L":
            print("\n==== 只列出、不參與決定：G1（平常）、G1b（遠距離）、G1idle")
            print_dev(R.dev_eval({}, "G1G1b"), "G1／G1b，登記值")
            if cfg:
                print_dev(R.dev_eval(cfg, "G1G1b"), f"G1／G1b，最後的門檻 {cfg_name(cfg)}")
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
