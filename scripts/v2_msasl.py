"""v2 候選模型：WLASL 30 詞 ＋ MS-ASL train 訓練，MS-ASL val 選模型，MS-ASL test 只評估一次。
登記：STATUS.md「MS-ASL 資料擴充（30 詞）：事先登記」（正式版 commit 17dba3f）。凍結的 v1 完全不動。

  CUDA_VISIBLE_DEVICES=0 python scripts/v2_msasl.py --phase select   # 訓練候選、在 val 上依登記規則選模型、訓練 WLASL-only 參考模型
  CUDA_VISIBLE_DEVICES=0 python scripts/v2_msasl.py --phase test     # MS-ASL test 只跑一次（outputs/v2_msasl/TEST_DONE 存在就拒絕）
  python scripts/v2_msasl.py --phase select --dry-run                # 小資料、2 epoch 試跑流程；試跑的 test 改用 val 代替，不碰 test

選模型規則（登記）：
  - 預設 v1 設定：GRU 256、Transformer 128、100 epoch；另一種大小（GRU 128、Transformer 256）只有在 val top-1
    「3 seed 平均高 ≥1 個百分點，且 3 個 seed 中至少 2 個贏」才換
  - 組合：預設 GRU＋Transformer softmax 平均；單一模型 val top-1（3 seed 平均）比機率平均高 ≥5 點才改用單一模型
  - 最終 v2 = 選定設定的 seed 0；val 不併入訓練
輸出：outputs/v2_msasl/（selection.json、val_summary.txt、test_summary.txt、eval_test.csv）；模型 models/v2/msasl/（都不進 git）
"""
import argparse
import dataclasses
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.augment import augment  # noqa: E402
from aslcv.data import DEMO30, load_augmented, load_dataset  # noqa: E402
from aslcv.models import TorchModel  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, preprocess  # noqa: E402
from msasl_eval import report  # noqa: E402  與 v1 外部測試相同的彙總格式

FEAT = "a2d"
V1_SIZE = {"gru": 256, "transformer": 128}
ALT_SIZE = {"gru": 128, "transformer": 256}
LR = {"gru": 1e-3, "transformer": 5e-4}
NAME = {"gru": "GRU", "transformer": "Transformer"}
MAIN = "機率平均"
SEEDS = (0, 1, 2)
SWITCH_POINTS, SWITCH_WINS, SINGLE_POINTS = 1.0, 2, 5.0


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load_msasl(split, glosses, cfg, limit=None, skip=0):
    """split = train／val（data/msasl/trainval/）或 test（v1 外部測試的 112 段與關鍵點快取）。"""
    if split == "test":
        lst, kp_dir = ROOT / "data/msasl/clips_pad10_20.csv", ROOT / "data/msasl_kp/clips_pad10_20"
    else:
        lst = ROOT / f"data/msasl/trainval/{split}/clips_pad10_20.csv"
        kp_dir = ROOT / f"data/msasl_kp/trainval/{split}"
    d = pd.read_csv(lst, encoding="utf-8-sig", dtype={"signer_id": str, "youtube_id": str})
    d = d[d.ok == 1].reset_index(drop=True)
    if limit:
        d = d[[(kp_dir / (Path(f).stem + ".npz")).exists() for f in d.file]].iloc[skip:skip + limit].reset_index(drop=True)
    missing = [f for f in d.file if not (kp_dir / (Path(f).stem + ".npz")).exists()]
    if missing:
        sys.exit(f"{split}：{len(missing)} 段沒有關鍵點（例如 {missing[:2]}），先跑 msasl_extract.py")
    kps = [dict(np.load(kp_dir / (Path(f).stem + ".npz"))) for f in d.file]
    vocab = {g: i for i, g in enumerate(glosses)}
    X = np.stack([preprocess(kp, cfg) for kp in kps])
    return X, d.word.map(vocab).to_numpy(), d, kps


def train(net, size, seed, data, use_msasl, epochs):
    X, y, Xa = data["wl"]
    if use_msasl:
        Xm, ym, Xma = data["ms"]
        X, y, Xa = np.concatenate([X, Xm]), np.concatenate([y, ym]), np.concatenate([Xa, Xma])
    tag = f"h{size}e60" if net == "gru" else f"tf{size}e60"
    m = TorchModel(len(data["glosses"]), seed, init=str(ROOT / f"models/pretrain/rest_{FEAT}_{tag}.pt"),
                   enc_lr_mult=0.3, epochs=epochs, lr=LR[net])
    return m.fit(X, y, Xa)


def save(m, path, glosses, cfg, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=m.net.state_dict(), arch=dict(net=m.net_kind, hidden=m.hidden, layers=m.layers),
                    mu=m.mu, sd=m.sd, cfg=dataclasses.asdict(cfg), feat=FEAT, glosses=glosses, **meta), path)


def load_scores(path, X):
    from webcam_eval import load_model
    net, _, mu, sd, _ = load_model(path)
    with torch.no_grad():
        return net(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()


def top1(p, y):
    return float((p.argmax(1) == y).mean() * 100)


def phase_select(a, out, mdir, data, val):
    Xv, yv, _, _ = val
    log, probs = [], {}
    for net in ("gru", "transformer"):
        for size in (V1_SIZE[net], ALT_SIZE[net]):
            for seed in a.seeds:
                t0 = time.time()
                m = train(net, size, seed, data, True, a.epochs)
                p = softmax(m.scores(Xv))
                probs[(net, size, seed)] = p
                save(m, mdir / f"{net}_h{size}_s{seed}_v2.pt", data["glosses"], data["cfg"],
                     dict(n_wlasl=len(data["wl"][0]), n_msasl=len(data["ms"][0]), seed=seed, epochs=a.epochs))
                log.append(dict(net=NAME[net], size=size, seed=seed, val_top1=round(top1(p, yv), 2),
                                seconds=round(time.time() - t0, 1)))
                print(f"  {NAME[net]} 大小 {size} seed {seed}：val top-1 {log[-1]['val_top1']}%（{log[-1]['seconds']} 秒）", flush=True)
    runs = pd.DataFrame(log)

    choice, lines = {}, []
    for net in ("gru", "transformer"):
        base = runs[(runs.net == NAME[net]) & (runs["size"] == V1_SIZE[net])].set_index("seed").val_top1
        alt = runs[(runs.net == NAME[net]) & (runs["size"] == ALT_SIZE[net])].set_index("seed").val_top1
        diff, wins = alt.mean() - base.mean(), int((alt > base).sum())
        switch = diff >= SWITCH_POINTS and wins >= min(SWITCH_WINS, len(a.seeds))
        choice[net] = ALT_SIZE[net] if switch else V1_SIZE[net]
        lines.append(f"{NAME[net]}：v1 大小 {V1_SIZE[net]} 平均 {base.mean():.2f}、另一大小 {ALT_SIZE[net]} 平均 {alt.mean():.2f}"
                     f"（差 {diff:+.2f} 點、{wins}/{len(a.seeds)} 個 seed 贏）→ {'換成' if switch else '維持'} {choice[net]}")

    ens = {s: (probs[("gru", choice["gru"], s)] + probs[("transformer", choice["transformer"], s)]) / 2 for s in a.seeds}
    acc = {MAIN: np.mean([top1(ens[s], yv) for s in a.seeds])}
    for net in ("gru", "transformer"):
        acc[NAME[net]] = np.mean([top1(probs[(net, choice[net], s)], yv) for s in a.seeds])
    best_single = max(("GRU", "Transformer"), key=lambda k: acc[k])
    combo = best_single if acc[best_single] - acc[MAIN] >= SINGLE_POINTS else MAIN
    lines.append(f"組合（val top-1，{len(a.seeds)} seed 平均）：機率平均 {acc[MAIN]:.2f}、GRU {acc['GRU']:.2f}、Transformer {acc['Transformer']:.2f}"
                 f" → 用 {combo}（單一模型需高 ≥{SINGLE_POINTS:g} 點才改）")
    ens_range = [round(top1(ens[s], yv), 2) for s in a.seeds]
    lines.append(f"機率平均各 seed：{ens_range}")

    # 參考：同一組設定只用 WLASL 訓練（區分「加了 MS-ASL 資料」與「重新選設定」）
    for net in ("gru", "transformer"):
        for seed in a.seeds:
            m = train(net, choice[net], seed, data, False, a.epochs)
            save(m, mdir / f"{net}_h{choice[net]}_s{seed}_wlasl.pt", data["glosses"], data["cfg"],
                 dict(n_wlasl=len(data["wl"][0]), n_msasl=0, seed=seed, epochs=a.epochs))
            print(f"  參考（只用 WLASL）{NAME[net]} 大小 {choice[net]} seed {seed} 完成", flush=True)

    sel = dict(choice=choice, combo=combo, seeds=list(a.seeds), epochs=a.epochs, val_acc=acc, ens_val_by_seed=ens_range,
               time=time.strftime("%F %T"), dry_run=a.dry_run)
    (out / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    runs.to_csv(out / "val_runs.csv", index=False)
    text = (f"== MS-ASL val 選模型（{len(yv)} 段、{val[2].signer_id.nunique()} 人；訓練 WLASL {len(data['wl'][0])} ＋ MS-ASL train {len(data['ms'][0])}）\n"
            + runs.to_string(index=False) + "\n\n" + "\n".join(lines) + "\n")
    (out / "val_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def per_clip(probs, y, d, kps, glosses, model):
    rows = []
    for p, yi, r, kp in zip(probs, y, d.itertuples(), kps):
        order = np.argsort(-p)
        hands = kp["hands"]
        rows.append(dict(model=model, file=r.file, signer_id=r.signer_id, gloss=glosses[yi], pred=glosses[order[0]],
                         rank=int(np.flatnonzero(order == yi)[0]) + 1, frames=len(hands),
                         hand_frames=int((~np.isnan(hands[:, :, 0, 0])).any(1).sum()) if len(hands) else 0))
    return pd.DataFrame(rows)


def phase_test(a, out, mdir, data, test):
    lock = out / "TEST_DONE"
    if lock.exists():
        sys.exit(f"test 已經跑過（{lock.read_text(encoding='utf-8').strip()}），依登記只能跑一次")
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    Xt, yt, dt, kt = test
    gl, choice, combo = data["glosses"], sel["choice"], sel["combo"]

    def model_probs(kind, seed):
        p = {NAME[n]: softmax(load_scores(mdir / f"{n}_h{choice[n]}_s{seed}_{kind}.pt", Xt)) for n in ("gru", "transformer")}
        p[MAIN] = (p["GRU"] + p["Transformer"]) / 2
        return p

    v2 = {s: model_probs("v2", s) for s in sel["seeds"]}
    ref = {s: model_probs("wlasl", s) for s in sel["seeds"]}
    df = pd.concat([per_clip(v2[0][k], yt, dt, kt, gl, k) for k in (MAIN, "GRU", "Transformer")])
    # 報表全部算完、寫好檔案才上鎖：中途出錯時沒有任何結果被印出，修好可以重跑（照實記錄）

    rng = np.random.default_rng(0)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"### v2（WLASL＋MS-ASL train；選定 GRU {choice['gru']}、Transformer {choice['transformer']}；主要結果用「{combo}」；seed 0）")
        print("注意：v2 訓練用了 MS-ASL train，MS-ASL test 對 v2 是「同資料集、沒看過的比劃者」，不是外部資料集\n")
        d_main = df[df.model == combo].assign(model=MAIN) if combo != MAIN else df
        rbuf = io.StringIO()
        with redirect_stdout(rbuf):
            report(d_main if combo == MAIN else pd.concat([d_main, df[df.model != MAIN]]), dt.iloc[0:0], gl, rng)
        # report() 是 v1 外部測試的格式；對 v2 而言 MS-ASL test 不是外部資料集，標題改掉以免誤讀
        print(rbuf.getvalue().replace("MS-ASL 外部測試（", "v2 在 MS-ASL test（同資料集、沒看過的比劃者；"))

        if a.dry_run:
            print("\n（試跑：沒有 v1 可配對，略過 v2 − v1）")
            v1 = None
        else:
            v1 = pd.read_csv(ROOT / "outputs/msasl/eval_test.csv", dtype={"signer_id": str})
    text = buf.getvalue()
    if v1 is not None:
        with redirect_stdout(buf):
            compare_v1(v1, df, combo, rng)
    with redirect_stdout(buf):
        print("\n== 參考與穩定性（test top-1 %）")
        for s in sel["seeds"]:
            print(f"  seed {s}：v2 {combo} {top1(v2[s][combo], yt):.1f}；只用 WLASL（同設定）{combo} {top1(ref[s][combo], yt):.1f}")
        if v1 is not None:
            print(f"  v1（凍結，外部測試）機率平均 {(v1[v1.model == MAIN]['rank'] == 1).mean() * 100:.1f}")
    text = buf.getvalue()
    df.to_csv(out / "eval_test.csv", index=False)
    (out / "test_summary.txt").write_text(text, encoding="utf-8")
    lock.write_text(f"{time.strftime('%F %T')}，選定 {choice}、{combo}", encoding="utf-8")
    print(text)


def compare_v1(v1, df, combo, rng):
    """v2 − v1：同一批片段配對，以比劃者為單位 bootstrap 差值的 95% 區間。"""
    v1 = v1[v1.model == MAIN].set_index("file")
    cur = df[df.model == combo].set_index("file").loc[v1.index]
    signers = sorted(v1.signer_id.unique())
    print(f"\n== v2 − v1（同 {len(v1)} 段配對，{combo} vs v1 機率平均；以比劃者為單位 bootstrap 10,000 次）")
    for k, name in ((1, "top-1"), (3, "top-3")):
        a1, a2 = (v1["rank"] <= k).astype(float), (cur["rank"] <= k).astype(float)
        dlt = a2 - a1
        by = {s: dlt[v1.signer_id == s].to_numpy() for s in signers}
        boots = []
        for _ in range(10_000):
            pick = rng.choice(len(signers), len(signers), replace=True)
            boots.append(np.concatenate([by[signers[j]] for j in pick]).mean() * 100)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        verdict = "這個樣本量無法判斷" if lo <= 0 <= hi else ("v2 較高" if lo > 0 else "v2 較低")
        print(f"  {name}：v1 {a1.mean() * 100:.1f}%、v2 {a2.mean() * 100:.1f}%，差 {dlt.mean() * 100:+.1f} 點 [{lo:+.1f}, {hi:+.1f}] → {verdict}")
        print(f"    v2 對、v1 錯 {int(((a2 == 1) & (a1 == 0)).sum())} 段；v1 對、v2 錯 {int(((a1 == 1) & (a2 == 0)).sum())} 段")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["select", "test"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.seeds = SEEDS if not a.dry_run else (0, 1)
    a.epochs = 100 if not a.dry_run else 2
    out = ROOT / ("outputs/v2_msasl_dryrun" if a.dry_run else "outputs/v2_msasl")
    mdir = ROOT / ("models/v2/msasl_dryrun" if a.dry_run else "models/v2/msasl")
    out.mkdir(parents=True, exist_ok=True)
    lim = 40 if a.dry_run else None

    cfg = FEATURE_SETS[FEAT]
    X, y, meta, glosses = load_dataset(cfg, DEMO30)
    assert glosses == list(DEMO30)
    refs = set(pd.read_csv(ROOT / "data/reference/reference.csv", dtype={"video_id": str}).video_id)
    keep = ~meta.video_id.isin(refs).to_numpy()
    X, y, meta = X[keep], y[keep], meta[keep].reset_index(drop=True)
    if a.dry_run:
        X, y, meta = X[:lim], y[:lim], meta.head(lim)
    data = dict(glosses=glosses, cfg=cfg, wl=(X, y, load_augmented(meta, cfg, k=10)))
    print(f"WLASL {len(X)} 支（排除參考影片）", flush=True)

    if a.phase == "select":
        Xm, ym, dm, kps = load_msasl("train", glosses, cfg, lim)
        rng = np.random.default_rng(0)
        Xma = np.stack([np.stack([preprocess(augment(kp, rng), cfg) for _ in range(10)]) for kp in kps])
        data["ms"] = (Xm, ym, Xma)
        print(f"MS-ASL train {len(Xm)} 段、{dm.signer_id.nunique()} 人", flush=True)
        # 試跑時 val 的關鍵點可能還沒抽好，改用 train 裡沒拿來訓練的另一段代替
        val = load_msasl("train", glosses, cfg, 30, skip=lim) if a.dry_run else load_msasl("val", glosses, cfg)
        phase_select(a, out, mdir, data, val)
    else:
        test = load_msasl("train", glosses, cfg, 30, skip=lim) if a.dry_run else load_msasl("test", glosses, cfg)  # 試跑不碰 test
        phase_test(a, out, mdir, data, test)


if __name__ == "__main__":
    main()
