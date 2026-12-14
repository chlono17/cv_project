"""v2-A 詞彙規模：官方 WLASL100/300/1000/2000（扣掉缺片）、官方切分，GRU 256 + Transformer 128（a2d）與機率平均。
設定見 STATUS.md「v2-A 詞彙規模：事先登記」。train 訓練、val 只用來挑 epoch（early stopping）、只在 test 報告。

  python scripts/vocab_scale.py --prep                       # 全部 11,880 支的特徵與 10 個增強版本 → 快取（CPU）
  python scripts/vocab_scale.py --timing                     # WLASL100 上 GRU、Transformer 各 1 epoch 的秒數（不存模型、不看準確率）
  python scripts/vocab_scale.py --rung 300 --seed 0          # 不預訓練；--pretrain 只能配 --rung 100
  python scripts/vocab_scale.py --summary                    # 階梯表、每詞準確率、可驗證詞、動作幅度與影片數分析
輸出（不進 git）：/home/chuyi/cv_project/outputs/vocab_scale/、模型 /home/chuyi/cv_project/models/v2/vocab_scale/
"""
import argparse
import dataclasses
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.augment import augment  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, feature_dim, preprocess  # noqa: E402
from vocab_inventory import KP, OUT, wlasl_instances  # noqa: E402

MODELS = Path("/home/chuyi/cv_project/models/v2/vocab_scale")
CACHE = OUT / "cache"
FEAT, K_AUG = "a2d", 10
CFG = FEATURE_SETS[FEAT]
HIDDEN = {"gru": 256, "transformer": 128}
TAG = {"gru": "gru", "transformer": "tf"}
PRETRAIN = {"gru": ROOT / "models/pretrain/rest_a2d_h256e60.pt", "transformer": ROOT / "models/pretrain/rest_a2d_tf128e60.pt"}
RUNGS = [100, 300, 1000, 2000]


# ---------- 特徵快取 ----------
def _feat(v):
    kp = dict(np.load(KP / f"{v}.npz"))
    rng = np.random.default_rng([0, int(v)])  # 增強亂數：seed 0，每支影片各自一條亂數流（才能平行）
    return preprocess(kp, CFG), np.stack([preprocess(augment(kp, rng), CFG) for _ in range(K_AUG)])


def prep(workers):
    meta = wlasl_instances()
    meta = meta[meta.available].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    D = feature_dim(CFG)
    X = np.lib.format.open_memmap(CACHE / "X.tmp.npy", "w+", np.float32, (len(meta), CFG.length, D))
    Xa = np.lib.format.open_memmap(CACHE / "Xa.tmp.npy", "w+", np.float32, (len(meta), K_AUG, CFG.length, D))
    t = time.time()
    with Pool(workers) as p:
        for i, (x, xa) in enumerate(p.imap(_feat, meta.video_id, chunksize=16)):
            X[i], Xa[i] = x, xa
            if i % 2000 == 0:
                print(f"prep {i}/{len(meta)} {time.time() - t:.0f}s", flush=True)
    X.flush(); Xa.flush(); del X, Xa
    meta.to_csv(CACHE / "meta.csv", index=False)
    os.replace(CACHE / "X.tmp.npy", CACHE / "X.npy"); os.replace(CACHE / "Xa.tmp.npy", CACHE / "Xa.npy")
    print(f"prep done {len(meta)} videos, D={D}, {time.time() - t:.0f}s")


def load_rung(rung):
    meta = pd.read_csv(CACHE / "meta.csv", dtype={"video_id": str})
    sel = np.flatnonzero((meta.gloss_idx < rung).to_numpy())
    X = np.load(CACHE / "X.npy", mmap_mode="r")
    Xa = np.load(CACHE / "Xa.npy", mmap_mode="r")
    m = meta.iloc[sel].reset_index(drop=True)
    glosses = [e["gloss"] for e in json.load(open(ROOT / "data/meta/WLASL_v0.3.json"))][:rung]  # 含沒有影片的詞
    return np.asarray(X[sel]), np.asarray(Xa[sel]), m.gloss_idx.to_numpy(), m, glosses


# ---------- 訓練（v1 TorchModel 的流程，加上每 epoch 在 val 上挑最佳權重） ----------
def fit_es(X, y, Xa, Xv, yv, n_classes, net, seed, pretrain, timing=False, batch=32, dev="cuda"):
    import torch
    from torch import nn

    from aslcv.models import NETS
    torch.manual_seed(seed)
    if pretrain:
        ckpt = torch.load(PRETRAIN[net], map_location="cpu", weights_only=False)
        mu, sd = ckpt["mu"], ckpt["sd"]
        arch = ckpt["arch"]
        assert arch.get("net", "gru") == net and arch["hidden"] == HIDDEN[net], arch
        hidden, layers = arch["hidden"], arch.get("layers", 4 if net == "transformer" else 2)
        epochs, enc_mult, lr = 100, 0.3, (5e-4 if net == "transformer" else 1e-3)
    else:
        ckpt = None
        mu = X.reshape(-1, X.shape[-1]).mean(0)
        sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        hidden, layers = HIDDEN[net], (4 if net == "transformer" else 2)
        epochs, enc_mult, lr = 150, 1.0, 1e-3
    Xall = np.concatenate([X[:, None], Xa], 1)
    Xt = torch.tensor((Xall - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, device=dev)
    Xvt = torch.tensor((Xv - mu) / sd, dtype=torch.float32, device=dev)
    yvt = torch.tensor(yv, device=dev)
    model = NETS[net](X.shape[-1], n_classes, hidden=hidden, layers=layers).to(dev)
    if ckpt is not None:
        enc = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("head.")}
        missing, unexpected = model.load_state_dict(enc, strict=False)
        assert all(k.startswith("head.") for k in missing) and not unexpected, (missing, unexpected)
    head = list(model.head.parameters())
    enc_params = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    lrs = [lr * enc_mult, lr]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lrs[0]}, {"params": head, "lr": lrs[1]}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=epochs * -(-len(X) // batch))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = (-1.0, np.inf, -1, None)  # val top1, val loss, epoch, state
    t0 = time.time()
    for ep in range(1 if timing else epochs):
        model.train()
        for idx in torch.randperm(len(X), generator=g).split(batch):
            opt.zero_grad()
            v = torch.randint(0, Xt.shape[1], (len(idx),), generator=g)
            loss_fn(model(Xt[idx, v]), yt[idx]).backward()
            opt.step(); sched.step()
        if timing:
            if dev == "cuda":
                torch.cuda.synchronize()
            return time.time() - t0
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(Xvt[i:i + 512]) for i in range(0, len(Xvt), 512)])
            vt1 = (out.argmax(1) == yvt).float().mean().item()
            vl = nn.functional.cross_entropy(out, yvt).item()
        if vt1 > best[0] or (vt1 == best[0] and vl < best[1]):
            best = (vt1, vl, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if not np.isfinite(vl):
            raise FloatingPointError(f"val loss {vl} at epoch {ep + 1}")
    model.load_state_dict(best[3])
    model.eval()
    info = dict(batch=batch, best_epoch=best[2], val_top1=best[0], val_loss=best[1], max_epochs=epochs, fit_s=round(time.time() - t0, 1),
                hidden=hidden, layers=layers, lr=lr, enc_lr_mult=enc_mult)
    return model, mu, sd, info


def predict(model, X, mu, sd):
    import torch
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        out = torch.cat([model(Xt[i:i + 512]) for i in range(0, len(Xt), 512)])
    return torch.softmax(out.float(), 1).cpu().numpy()


def topk(p, y, k):
    top = np.argsort(-p, 1)[:, :k]
    return (top == y[:, None]).any(1)


def metrics(p, y):
    hit1 = topk(p, y, 1)
    per_class = pd.Series(hit1).groupby(y).mean()
    return dict(top1=hit1.mean(), top5=topk(p, y, 5).mean(), top10=topk(p, y, 10).mean(),
                per_class_top1=per_class.mean(), n_test_classes=len(per_class))


def timing(dev):
    import torch
    torch.set_num_threads(8 if dev == "cpu" else 4)
    X, Xa, y, m, glosses = load_rung(100)
    tr, va = (m.split == "train").to_numpy(), (m.split == "val").to_numpy()
    rows = []
    for net in ["gru", "transformer"]:
        s = fit_es(X[tr], y[tr], Xa[tr], X[va], y[va], len(glosses), net, 0, False, timing=True, dev=dev)
        rows.append(dict(device=dev, net=net, n_train=int(tr.sum()), epoch_s=round(s, 2), time=time.strftime("%F %T")))
        print(f"timing WLASL100 {net} ({dev}): 1 epoch {s:.2f}s（{tr.sum()} 支 train）", flush=True)
    f = OUT / "timing.csv"
    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)


def run(rung, seed, pretrain, batch=32):
    import torch
    torch.set_num_threads(4)
    assert not pretrain or rung == 100, "原預訓練只用在 WLASL100（其他階的詞和預訓練的詞重疊）"
    pt = "pt" if pretrain else "nopt"
    key = f"{rung}_{pt}_seed{seed}"
    runs = OUT / "runs.csv"
    if runs.exists() and key in set(pd.read_csv(runs).key):
        print(f"{key} already done"); return
    X, Xa, y, m, glosses = load_rung(rung)
    tr, va, te = ((m.split == s).to_numpy() for s in ["train", "val", "test"])
    assert not set(m.video_id[tr]) & set(m.video_id[te])
    if pretrain:  # 預訓練詞（WLASL100 以外）不可和 100 詞重疊
        for net in PRETRAIN:
            ck = torch.load(PRETRAIN[net], map_location="cpu", weights_only=False)
            assert not set(ck["glosses"]) & set(glosses), "預訓練詞與目標詞重疊"
    MODELS.mkdir(parents=True, exist_ok=True)
    probs, rows = {}, []
    started = time.strftime("%F %T")
    for net in ["gru", "transformer"]:
        for attempt in range(2):  # 中斷或 NaN：同設定重跑一次
            try:
                model, mu, sd, info = fit_es(X[tr], y[tr], Xa[tr], X[va], y[va], len(glosses), net, seed, pretrain, batch=batch)
                break
            except FloatingPointError as e:
                print(f"{key} {net} attempt {attempt}: {e}", flush=True)
                if attempt == 1:
                    raise
        torch.save(dict(state_dict=model.state_dict(), arch=dict(net=net, hidden=info["hidden"], layers=info["layers"]),
                        mu=mu, sd=sd, cfg=dataclasses.asdict(CFG), feat=FEAT, glosses=glosses, info=info,
                        pretrain=str(PRETRAIN[net]) if pretrain else None),
                   MODELS / f"{rung}_{pt}_{TAG[net]}_seed{seed}.pt")
        probs[net] = predict(model, X[te], mu, sd)
        rows.append(dict(net=TAG[net], **info, **metrics(probs[net], y[te])))
        print(f"{key} {net}: best epoch {info['best_epoch']} val {info['val_top1']:.3f} "
              f"test top1 {rows[-1]['top1']:.3f} ({info['fit_s']}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    ens = (probs["gru"] + probs["transformer"]) / 2
    rows.append(dict(net="ens", **metrics(ens, y[te])))
    np.savez_compressed(OUT / f"probs_{key}.npz", video_id=m.video_id[te].to_numpy(), y=y[te],
                        p_gru=probs["gru"].astype(np.float16), p_tf=probs["transformer"].astype(np.float16))
    df = pd.DataFrame(rows).assign(key=key, rung=rung, pretrain=pt, seed=seed, n_classes=len(glosses),
                                   n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                                   started=started, finished=time.strftime("%F %T"))
    df.to_csv(runs, mode="a", header=not runs.exists(), index=False)
    print(df[["net", "top1", "top5", "top10", "per_class_top1"]].round(3).to_string(index=False))


# ---------- 彙整 ----------
def per_word(rung, keys):
    """每詞 test 準確率（機率平均）：keys 為同一階的多個 run，回傳每個 run 一欄與平均。"""
    meta = pd.read_csv(CACHE / "meta.csv", dtype={"video_id": str})
    glosses = [e["gloss"] for e in json.load(open(ROOT / "data/meta/WLASL_v0.3.json"))][:rung]
    cols = {}
    for k in keys:
        z = np.load(OUT / f"probs_{k}.npz")
        p = (z["p_gru"].astype(np.float32) + z["p_tf"].astype(np.float32)) / 2
        y = z["y"]
        cols[f"top1_{k}"] = pd.Series(topk(p, y, 1)).groupby(y).mean()
        cols[f"top5_{k}"] = pd.Series(topk(p, y, 5)).groupby(y).mean()
        cols[f"n_test"] = pd.Series(y).value_counts()
    w = pd.DataFrame(cols)
    w.index.name = "gloss_idx"
    w = w.reset_index()
    w["gloss"] = w.gloss_idx.map(lambda i: glosses[i])
    w["top1_mean"] = w[[c for c in w if c.startswith("top1_")]].mean(1)
    return w


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def summary():
    from scipy.stats import spearmanr
    r = pd.read_csv(OUT / "runs.csv")
    lines = ["v2-A 詞彙規模結果（官方切分、扣掉缺片，不是完整 benchmark；test 上的 %）", ""]
    agg = r.groupby(["rung", "pretrain", "net"]).agg(
        n_seeds=("seed", "nunique"), seeds=("seed", lambda s: ",".join(map(str, sorted(s)))),
        top1=("top1", "mean"), top1_min=("top1", "min"), top1_max=("top1", "max"),
        top5=("top5", "mean"), top10=("top10", "mean"), per_class_top1=("per_class_top1", "mean"),
        n_classes=("n_classes", "first"), n_train=("n_train", "first"), n_test=("n_test", "first"),
        best_epoch=("best_epoch", "mean")).reset_index()
    for c in ["top1", "top1_min", "top1_max", "top5", "top10", "per_class_top1"]:
        agg[c] = (agg[c] * 100).round(1)
    agg.to_csv(OUT / "summary_ladder.csv", index=False)
    lines.append(agg.to_string(index=False))
    lines.append("")

    inv = pd.read_csv(OUT / "inventory.csv")
    amp = pd.read_csv(OUT / "amplitude_word.csv")
    ens = r[(r.net == "ens") & (r.pretrain == "nopt")]
    top = int(ens.rung.max())
    keys0 = [f"{top}_nopt_seed0"]
    keys_all = sorted(ens[ens.rung == top].key)
    w = per_word(top, keys_all)
    w.to_csv(OUT / f"per_word_{top}.csv", index=False)
    for rung in sorted(ens.rung.unique()):
        if rung != top:
            per_word(rung, sorted(ens[ens.rung == rung].key)).to_csv(OUT / f"per_word_{rung}.csv", index=False)

    # 可驗證詞：資料條件 + 最大一階 seed 0 機率平均的前 5 名 ≥ 50%
    v = inv[inv.gloss_idx < top].merge(w[["gloss_idx", f"top5_{keys0[0]}", "n_test"]], on="gloss_idx", how="left")
    v["top5_seed0"] = v[f"top5_{keys0[0]}"]
    v["status"] = np.where(~v.data_verifiable, "資料上無法驗證",
                           np.where(v.top5_seed0 >= 0.5, "可驗證", "模型未命中（前 5 名 < 50%）"))
    v[["gloss_idx", "gloss", "n_available", "n_signers", "train", "val", "test", "data_verifiable",
       "unverifiable_reason", "top5_seed0", "status"]].to_csv(OUT / f"verifiable_words_{top}.csv", index=False)
    lines.append(f"== 可驗證詞（WLASL{top}，seed 0 機率平均）：" + "、".join(f"{k} {n}" for k, n in v.status.value_counts().items()))
    lines.append(f"   清單：outputs/vocab_scale/verifiable_words_{top}.csv")
    lines.append("")

    # 動作幅度、影片數 vs 每詞準確率
    for label, keys in [("seed 0", keys0)] + ([("seed 平均", keys_all)] if len(keys_all) > 1 else []):
        col = f"top1_{keys[0]}" if len(keys) == 1 else "top1_mean"
        d = w[["gloss_idx", "gloss", col, "n_test"]].merge(amp[["gloss_idx", "amplitude", "n_videos"]], on="gloss_idx")
        rho, pv = spearmanr(d.amplitude, d[col])
        lines.append(f"== WLASL{top} 機率平均（{label}）：有 test 的詞 {len(d)} 個")
        lines.append(f"   Spearman（詞幅度 vs 詞 test top-1）ρ = {rho:.3f}，n = {len(d)}，p = {pv:.3g}（只供描述）")
        d["amp_group"] = pd.qcut(d.amplitude, 5, labels=["1 最小", "2", "3", "4", "5 最大"])
        d["k"] = d[col] * d.n_test
        for gname, gcol in [("幅度五等分", "amp_group"), ("可用影片數分組", "cnt_group")]:
            if gcol == "cnt_group":
                d["cnt_group"] = pd.cut(d.n_videos, [0, 1, 2, 4, 9, 10**6], labels=["1", "2", "3–4", "5–9", "≥10"])
            gg = d.groupby(gcol, observed=False).agg(words=("gloss", "size"), n_test=("n_test", "sum"), k=("k", "sum"),
                                                     amp_lo=("amplitude", "min"), amp_hi=("amplitude", "max"))
            lines.append(f"   {gname}（合併 per-instance test top-1，95% Wilson）：")
            for name, g in gg.iterrows():
                lo, hi = wilson(g.k, g.n_test)
                acc = g.k / g.n_test if g.n_test else np.nan
                lines.append(f"     {name}: 詞 {g.words}、test {g.n_test:.0f} 支、top-1 {acc:.1%}（{lo:.1%}–{hi:.1%}），幅度 {g.amp_lo:.2f}–{g.amp_hi:.2f}")
        d.to_csv(OUT / f"amplitude_vs_acc_{top}_{label.replace(' ', '')}.csv", index=False)
        lines.append("")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--rung", type=int, choices=RUNGS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="--timing 用 CPU 量（GPU 不能用時的估計）")
    ap.add_argument("--batch", type=int, default=32, help="v1 設定 32；只有 GPU 記憶體不足時才減半重試（記成偏離）")
    a = ap.parse_args()
    if a.prep:
        prep(a.workers)
    elif a.timing:
        timing("cpu" if a.cpu else "cuda")
    elif a.summary:
        summary()
    else:
        run(a.rung, a.seed, a.pretrain, a.batch)
