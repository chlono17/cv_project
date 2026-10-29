"""分類器：RF、SVM（攤平特徵）、雙向 GRU / LSTM、1D-CNN、Transformer。介面統一為 fit(X, y) / scores(X) -> (N, C)。"""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn


class SkModel:
    def __init__(self, kind, n_classes, seed=0):
        self.n_classes, self.kind = n_classes, kind
        if kind == "rf":
            self.m = RandomForestClassifier(n_estimators=500, n_jobs=16, random_state=seed)
        elif kind == "svm":
            self.m = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", random_state=seed))
        else:
            raise ValueError(kind)

    def fit(self, X, y):
        self.m.fit(X.reshape(len(X), -1), y)
        return self

    def scores(self, X):
        Xf = X.reshape(len(X), -1)
        s = self.m.predict_proba(Xf) if self.kind == "rf" else self.m.decision_function(Xf)
        out = np.full((len(X), self.n_classes), -np.inf, np.float32)
        out[:, self.m.classes_] = s  # train 缺少的詞保持 -inf
        return out


class GRUNet(nn.Module):
    def __init__(self, d_in, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values], 1))


class TransformerNet(nn.Module):
    """只用 encoder 的 Transformer，架構依 Roh et al. 2024（LREC-COLING SLTAT，§4.3）：
    4 層 vanilla encoder、可學習的位置編碼、串接一個 class token，最後對 class token 接線性層。
    論文沒寫的超參數事先固定：heads = 4、前饋 = 4 × d_model、dropout = 0.1、pre-LN；d_model 由內層驗證選。
    每一幀是一個 token（32 幀 → 32 個 token + 1 個 class token）。"""

    def __init__(self, d_in, n_classes, hidden=128, layers=4, heads=4, dropout=0.1, max_len=64):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h = self.inp(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, : h.shape[1] + 1]
        return self.head(self.norm(self.enc(h))[:, 0])


class LSTMNet(GRUNet):
    """與 GRUNet 完全相同（輸入層、雙向 2 層、平均 + 最大池化、分類層），只把 GRU 換成 LSTM。"""

    def __init__(self, d_in, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__(d_in, n_classes, hidden, layers, dropout)
        self.gru = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)


class CNN1DNet(nn.Module):
    """時間軸 1D 卷積（2026-10-29 事先固定、未調）：輸入層同 GRUNet，接 3 層 kernel 5 的卷積
    （Conv1d → BatchNorm → GELU → Dropout，各層加殘差），感受野 13 幀（全長 32 幀），只看局部；
    最後對整段做平均 + 最大池化，接分類層。"""

    def __init__(self, d_in, n_classes, hidden=128, layers=3, dropout=0.3, kernel=5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2), nn.BatchNorm1d(hidden), nn.GELU(),
                          nn.Dropout(dropout)) for _ in range(layers))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h = self.inp(x).transpose(1, 2)  # (N, hidden, L)
        for b in self.blocks:
            h = h + b(h)
        return self.head(torch.cat([h.mean(2), h.max(2).values], 1))


NETS = {"gru": GRUNet, "transformer": TransformerNet, "lstm": LSTMNet, "cnn": CNN1DNet}
DEFAULT_LAYERS = {"gru": 2, "lstm": 2, "cnn": 3, "transformer": 4}


class TorchModel:
    """固定 epoch 數訓練（不看 test 做 early stopping），特徵以 train 的平均/標準差標準化。"""

    def __init__(self, n_classes, seed=0, epochs=150, lr=1e-3, batch=32, device=None, init=None, enc_lr_mult=1.0,
                 hidden=128, layers=None, net="gru"):
        """init: 預訓練檔（scripts/pretrain.py 產生）。有給時載入 encoder 權重與其標準化參數，只重新初始化分類層，
        GRU 大小也改用檔案裡記錄的；enc_lr_mult: encoder 學習率相對分類層的倍數（微調時通常 < 1）。"""
        self.n_classes, self.seed, self.epochs, self.lr, self.batch = n_classes, seed, epochs, lr, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.init, self.enc_lr_mult = init, enc_lr_mult
        self.net_kind = net
        self.hidden, self.layers = hidden, layers if layers is not None else DEFAULT_LAYERS[net]

    def fit(self, X, y, X_aug=None):
        """X_aug: (N, k, L, D) 增強版本；有給時每個 batch 對每筆隨機選原版或其中一個增強版。"""
        torch.manual_seed(self.seed)
        ckpt = torch.load(self.init, map_location="cpu", weights_only=False) if self.init else None
        if ckpt is not None:  # 沿用預訓練時的標準化與 GRU 大小，encoder 的輸入尺度和權重形狀才一致
            self.mu, self.sd = ckpt["mu"], ckpt["sd"]
            arch = ckpt.get("arch", {})  # 較早的預訓練檔沒有記錄，即預設的 128 / 2
            self.net_kind = arch.get("net", "gru")
            self.hidden = arch.get("hidden", 128)
            self.layers = arch.get("layers", DEFAULT_LAYERS[self.net_kind])
        else:
            self.mu = X.reshape(-1, X.shape[-1]).mean(0)
            self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xall = X[:, None] if X_aug is None else np.concatenate([X[:, None], X_aug], 1)
        Xt = torch.tensor((Xall - self.mu) / self.sd, dtype=torch.float32, device=self.device)  # (N, V, L, D)
        yt = torch.tensor(y, device=self.device)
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
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X), generator=g).split(self.batch):
                opt.zero_grad()
                v = torch.randint(0, Xt.shape[1], (len(idx),), generator=g)
                loss_fn(self.net(Xt[idx, v]), yt[idx]).backward()
                opt.step(); sched.step()
        return self

    @torch.no_grad()
    def scores(self, X):
        self.net.eval()
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        return self.net(Xt).float().cpu().numpy()


def make_model(kind, n_classes, seed=0):
    return TorchModel(n_classes, seed) if kind == "gru" else SkModel(kind, n_classes, seed)


def topk_acc(scores, y, k):
    top = np.argsort(-scores, 1)[:, :k]
    return float((top == y[:, None]).any(1).mean())
