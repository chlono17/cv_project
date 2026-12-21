"""loss 曲線（登記見 STATUS.md「loss 曲線：事先登記」）：只描述，不用來改任何設定；模型不存檔，不改 src/aslcv/。

設定與 scripts/ablation3d.py 的 outer 相同：a2d、demo30、signer 5 折、10 個增強版本、從比劃者獨立預訓練
（models/pretrain/strict_a2d_{h256,tf128}e60/demo30_fold<k>.pt）微調 100 epoch（encoder 學習率 ×0.3；Transformer 學習率 5e-4）、seed 0。
LossTrackingModel 繼承 TorchModel、複製 fit 迴圈（訓練步驟與亂數消耗順序不變），每個 epoch 結束時多記：
  train_loss      該 epoch 所有 batch 的平均（label smoothing 0.1、隨機增強版本、dropout 開，即實際最小化的量）
  heldout_loss    留出折（原版影片、eval 模式）的 loss，同樣 label smoothing 0.1
  heldout_ce      留出折不含 smoothing 的交叉熵
  heldout_top1    留出折 top-1
檢查：最後一個 epoch 的留出折 top-1 與 ablation3d 的 seed 0 outer 每折結果差 ≤ 1.5 點、5 折平均差 ≤ 1.0 點，不通過就不畫圖。
  CUDA_VISIBLE_DEVICES=0 nice python scripts/loss_curve.py          # 訓練 + 檢查 + 畫圖
  python scripts/loss_curve.py --plot-only                          # 只用已存的 epochs.csv 檢查 + 畫圖
輸出：outputs/loss_curve/epochs.csv（已存在就停，不覆蓋）、outputs/figures/loss_curve.png
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ablation3d import FINETUNE, strict_ckpt  # noqa: E402
from aslcv.data import DEMO30, load_augmented, load_dataset, signer_folds  # noqa: E402
from aslcv.models import NETS, TorchModel  # noqa: E402
from aslcv.preprocess import FEATURE_SETS  # noqa: E402

OUT = ROOT / "outputs/loss_curve"
FIG = ROOT / "outputs/figures/loss_curve.png"
FEAT, VOCAB, SEED = "a2d", "demo30", 0
NETS_RUN = [("gru", 256, "GRU 256", "a2d"), ("transformer", 128, "Transformer 128", "a2d_tf")]


class LossTrackingModel(TorchModel):
    """TorchModel.fit 的複製，只在每個 epoch 結束時多評估留出折；訓練部分逐行相同。"""

    def fit(self, X, y, X_aug=None, X_eval=None, y_eval=None, log=None):
        torch.manual_seed(self.seed)
        ckpt = torch.load(self.init, map_location="cpu", weights_only=False) if self.init else None
        if ckpt is not None:
            self.mu, self.sd = ckpt["mu"], ckpt["sd"]
            arch = ckpt.get("arch", {})
            self.net_kind = arch.get("net", "gru")
            self.hidden = arch.get("hidden", 128)
            self.layers = arch.get("layers", 4 if self.net_kind == "transformer" else 2)
        else:
            self.mu = X.reshape(-1, X.shape[-1]).mean(0)
            self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xall = X[:, None] if X_aug is None else np.concatenate([X[:, None], X_aug], 1)
        Xt = torch.tensor((Xall - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        yt = torch.tensor(y, device=self.device)
        Xe = torch.tensor((X_eval - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        ye = torch.tensor(y_eval, device=self.device)
        self.net = NETS[self.net_kind](X.shape[-1], self.n_classes, hidden=self.hidden, layers=self.layers).to(self.device)
        if ckpt is not None:
            enc = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("head.")}
            self.net.load_state_dict(enc, strict=False)
        head = list(self.net.head.parameters())
        enc_params = [p for n, p in self.net.named_parameters() if not n.startswith("head.")]
        lrs = [self.lr * self.enc_lr_mult, self.lr]
        opt = torch.optim.AdamW([{"params": enc_params, "lr": lrs[0]}, {"params": head, "lr": lrs[1]}], weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=self.epochs * -(-len(X) // self.batch))
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        ce = nn.CrossEntropyLoss()
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.net.train()
        for ep in range(self.epochs):
            tot, n = 0.0, 0
            for idx in torch.randperm(len(X), generator=g).split(self.batch):
                opt.zero_grad()
                v = torch.randint(0, Xt.shape[1], (len(idx),), generator=g)
                loss = loss_fn(self.net(Xt[idx, v]), yt[idx])
                loss.backward()
                opt.step(); sched.step()
                tot += loss.item() * len(idx); n += len(idx)
            self.net.eval()
            with torch.no_grad():
                out = self.net(Xe).float()
                log.append(dict(epoch=ep + 1, train_loss=tot / n, heldout_loss=loss_fn(out, ye).item(),
                                heldout_ce=ce(out, ye).item(), heldout_top1=(out.argmax(1) == ye).float().mean().item()))
            self.net.train()
        return self


def train():
    csv = OUT / "epochs.csv"
    if csv.exists():
        sys.exit(f"{csv} 已存在，不覆蓋（只畫圖請加 --plot-only）")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = FEATURE_SETS[FEAT]
    X, y, meta, glosses = load_dataset(cfg, DEMO30)
    Xa = load_augmented(meta, cfg, k=10)
    folds = signer_folds(y, meta.signer_id.to_numpy(), seed=0)
    rows = []
    for net, hidden, name, _ in NETS_RUN:
        kw = dict(FINETUNE, lr=5e-4) if net == "transformer" else FINETUNE
        for fold, (tr, te) in enumerate(folds):
            t, log = time.time(), []
            LossTrackingModel(len(glosses), SEED, init=str(strict_ckpt(FEAT, hidden, VOCAB, fold, net)), **kw).fit(
                X[tr], y[tr], Xa[tr], X_eval=X[te], y_eval=y[te], log=log)
            for r in log:
                rows.append(dict(model=name, fold=fold, n_train=len(tr), n_test=len(te), **r))
            print(f"{name} fold{fold}: 最後 epoch 留出折 top-1 {log[-1]['heldout_top1'] * 100:.1f}（{time.time() - t:.0f} 秒）", flush=True)
    pd.DataFrame(rows).to_csv(csv, index=False)


def check(d):
    ok = True
    for _, _, name, label in NETS_RUN:
        hidden = 256 if label == "a2d" else 128
        reg = pd.read_csv(ROOT / f"outputs/ablation3d/{VOCAB}_{label}.csv")
        reg = reg[(reg.split == "outer") & (reg.hidden == hidden) & (reg.seed == SEED)].set_index("fold").top1 * 100
        last = d[(d.model == name) & (d.epoch == d.epoch.max())].set_index("fold").heldout_top1 * 100
        diff = (last - reg).dropna()
        good = len(diff) == 5 and diff.abs().max() <= 1.5 and abs(diff.mean()) <= 1.0
        ok &= good
        print(f"{name}：本次 {last.round(1).tolist()} vs 登記 {reg.round(1).tolist()}；"
              f"每折最大差 {diff.abs().max():.2f}、平均差 {diff.mean():+.2f} → {'通過' if good else '不通過'}")
    return ok


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if not Path(cjk).exists():
        sys.exit("沒有中文字型，請改用英文標籤")
    fm.fontManager.addfont(cjk)
    plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (_, _, name, _) in zip(axes, NETS_RUN):
        g = d[d.model == name]
        for col, ls, c, lab in (("train_loss", "-", "#2E7D74", "train loss"), ("heldout_loss", "--", "#C8553D", "留出折 loss")):
            for _, f in g.groupby("fold"):
                ax.plot(f.epoch, f[col], ls=ls, color=c, lw=0.8, alpha=0.35)
            m = g.groupby("epoch")[col].mean()
            ax.plot(m.index, m.values, ls=ls, color=c, lw=2.5, label=f"{lab}（5 折平均）")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(color="#E0E0E0")
    axes[0].set_ylabel("loss（交叉熵，label smoothing 0.1）")
    axes[0].legend(loc="upper right")
    fig.suptitle("30 詞微調的 loss 曲線：signer 5 折、seed 0（淡線 = 各折，粗線 = 平均）")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=200)
    print("wrote", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        train()
    d = pd.read_csv(OUT / "epochs.csv")
    if not check(d):
        sys.exit("檢查不通過，停止、不畫圖")
    plot(d)
