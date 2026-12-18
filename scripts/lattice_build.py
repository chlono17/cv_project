"""建立 LLM 從前三名造句的評估 lattice（只在伺服器或本機跑；結果留在 outputs/，不可送外部 API）。登記見 STATUS.md「LLM 從前三名造句：事先登記」。

  python scripts/lattice_build.py --set dev     # docs/llm_dev_set.csv × WLASL 交叉驗證 out-of-fold 預測 → outputs/lattice/dev_lattices.jsonl
  python scripts/lattice_build.py --set test    # docs/llm_lattice_test_set.csv × webcam session A 預測 → outputs/lattice/test_lattices.jsonl

dev：outputs/final/probs/demo30_gru_h256.npz 與 demo30_transformer_h128.npz（save_probs.py；部署的大小），seed 0 的 5 折
     out-of-fold 機率，GRU 與 Transformer 平均（= demo 的機率平均）。每個詞隨機抽一支「同詞」影片，取它的前三名與機率。
test：outputs/webcam/eval_chuyi_A.csv（webcam_eval.py），model = 機率平均、source = laptop（筆電抽的關鍵點，與 demo 相同）。
      session B 是最終測試，不用。
每個序列抽 --draws 次（預設 5）；dev seed 0、test seed 1，固定。同一個 lattice 裡同一支影片不重複用。
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def oof_probs(npz_path, seed=0):
    """save_probs.py 的輸出 → (每支影片的 out-of-fold 機率 (n, C), 標籤, 詞表, video_id)。"""
    d = np.load(npz_path, allow_pickle=False)
    y, glosses = d["y"], [str(g) for g in d["glosses"]]
    P = np.full((len(y), len(glosses)), np.nan, np.float32)
    folds = sorted(int(k.split("_f")[1]) for k in d.files if k.startswith("te_f"))
    for f in folds:
        P[d[f"te_f{f}"]] = d[f"p_s{seed}_f{f}"]
    assert not np.isnan(P).any(), f"{npz_path}：有影片沒有 out-of-fold 機率"
    # save_probs.py 把 video_id 存成 object 陣列（字串），只有這一欄用 allow_pickle 讀（伺服器自己產生的檔案）
    vid = np.load(npz_path, allow_pickle=True)["video_id"]
    return P, y, glosses, [str(v) for v in vid]


def top3(p, glosses):
    o = np.argsort(-p)[:3]
    return [dict(gloss=glosses[i].upper(), p=round(float(p[i]), 4)) for i in o]


def dev_pool(probs_dir, gru="demo30_gru_h256.npz", tf="demo30_transformer_h128.npz"):
    """每個詞 → [(影片編號, 前三名)]（GRU 與 Transformer 機率平均）。"""
    Pg, y, gl, vid = oof_probs(Path(probs_dir) / gru)
    Pt, y2, gl2, vid2 = oof_probs(Path(probs_dir) / tf)
    assert gl == gl2 and (y == y2).all() and vid == vid2, "兩個模型的詞表或影片順序不同"
    P = (Pg + Pt) / 2
    pool = {}
    for i, lab in enumerate(y):
        pool.setdefault(gl[lab].upper(), []).append((vid[i], top3(P[i], gl)))
    return pool


def test_pool(csv_path, model="機率平均", source="laptop"):
    pool = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["model"] != model or r["source"] != source:
            continue
        names, ps = r["top3"].split("|"), [float(x) for x in r["top3_p"].split("|")]
        pool.setdefault(r["gloss"].upper(), []).append((r["file"], [dict(gloss=n.upper(), p=p) for n, p in zip(names, ps)]))
    return pool


def build(sequences, pool, draws, seed):
    rng = random.Random(seed)
    out = []
    for sid, seq in sequences:
        words = seq.split()
        missing = [w for w in words if w not in pool]
        assert not missing, f"{seq}：這些詞沒有預測可抽 {missing}"
        for k in range(draws):
            used, pos, src = set(), [], []
            for w in words:
                choices = [c for c in pool[w] if c[0] not in used] or pool[w]
                v, t3 = rng.choice(choices)
                used.add(v); pos.append(t3); src.append(v)
            out.append(dict(id=f"{sid}_{k}", seq_id=sid, draw=k, sequence=seq, positions=pos, source=src))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "test"])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--probs-dir", default=str(ROOT / "outputs/final/probs"))
    ap.add_argument("--webcam-csv", default=str(ROOT / "outputs/webcam/eval_chuyi_A.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs/lattice"))
    a = ap.parse_args()
    seqf = ROOT / ("docs/llm_dev_set.csv" if a.set == "dev" else "docs/llm_lattice_test_set.csv")
    sequences = [(r["id"], r["sequence"]) for r in csv.DictReader(open(seqf, encoding="utf-8"))]
    pool = dev_pool(a.probs_dir) if a.set == "dev" else test_pool(a.webcam_csv)
    lat = build(sequences, pool, a.draws, seed=0 if a.set == "dev" else 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.set}_lattices.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        for x in lat:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(lat)} 個 lattice（{len(sequences)} 序列 × {a.draws}）→ {f}")
    print("每個詞可抽的影片數：" + "、".join(f"{w} {len(v)}" for w, v in sorted(pool.items())))


if __name__ == "__main__":
    main()
