"""資料集載入、詞彙子集、signer 分組切分。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .augment import augment
from .preprocess import PrepConfig, preprocess

ROOT = Path(__file__).resolve().parents[2]
KP_DIR = ROOT / "data/keypoints"
META = ROOT / "data/meta/wlasl100.csv"

DEMO_CORE = ["want", "pizza", "what", "need", "doctor", "mother", "like", "who", "go", "school"]
# 暫定的 20 個干擾詞：提案候選中影片數 ≥ 7 的，加上影片數多、可用於即興造句的詞。之後可替換。
DEMO_DISTRACTORS = ["eat", "drink", "help", "tell", "family", "work", "time",
                    "yes", "no", "later", "before", "man", "dog", "apple", "candy",
                    "computer", "play", "walk", "deaf", "basketball"]
DEMO30 = DEMO_CORE + DEMO_DISTRACTORS


def load_meta():
    m = pd.read_csv(META, dtype={"video_id": str})
    return m[m.in_hf & m.video_id.map(lambda v: (KP_DIR / f"{v}.npz").exists())].reset_index(drop=True)


def load_dataset(cfg=PrepConfig(), glosses=None):
    """回傳 X (N, L, D)、y（在 glosses 內重新編號）、meta DataFrame、詞表 list。"""
    meta = load_meta()
    if glosses is None:
        glosses = list(meta.sort_values("label").gloss.unique())
    meta = meta[meta.gloss.isin(glosses)].reset_index(drop=True)
    vocab = {g: i for i, g in enumerate(glosses)}
    X = np.stack([preprocess(dict(np.load(KP_DIR / f"{v}.npz")), cfg) for v in meta.video_id])
    y = meta.gloss.map(vocab).to_numpy()
    return X, y, meta, list(glosses)


def load_augmented(meta, cfg=PrepConfig(), k=10, seed=0):
    """每支影片預先產生 k 個增強版本，回傳 (N, k, L, D)。只可拿 train 索引的部分來訓練。"""
    rng = np.random.default_rng(seed)
    out = []
    for v in meta.video_id:
        kp = dict(np.load(KP_DIR / f"{v}.npz"))
        out.append(np.stack([preprocess(augment(kp, rng), cfg) for _ in range(k)]))
    return np.stack(out)


def signer_folds(y, signers, n_splits=5, seed=0):
    """依 signer 分組、盡量保持各詞比例的 k-fold；同一位比劃者不會同時出現在 train 與 test。"""
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, signers))


def official_split(meta):
    tr = np.flatnonzero(meta.split.isin(["train", "val"]).to_numpy())
    te = np.flatnonzero((meta.split == "test").to_numpy())
    return tr, te
