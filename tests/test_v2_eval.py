"""v2 驗證評估程式的單元測試：python tests/test_v2_eval.py（合成資料；不讀任何 webcam 錄影、不跑模型）"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import v2_verify_eval as ve  # noqa: E402


def clips_from(ranks):
    """ranks: {詞: [第 1、2、3 次的名次]}；None = 缺那一次。"""
    rows = [dict(gloss=w, rep=i + 1, rank2000=r, rank778=max(1, r - 1) if r else None)
            for w, rs in ranks.items() for i, r in enumerate(rs) if r is not None]
    return pd.DataFrame(rows)


def test_pass_rule_and_missing_counts_as_fail():
    c = clips_from({"a": [1, 3, 9], "b": [6, 7, 2], "c": [1, None, None], "d": [1, 1, 20]})
    t = ve.word_table(c, ["a", "b", "c", "d"], "rank2000").set_index("gloss")
    assert t.passed.to_dict() == {"a": True, "b": False, "c": False, "d": True}  # c 只有 1 次，缺的 2 次算沒命中
    assert t.passed_top1.to_dict() == {"a": False, "b": False, "c": False, "d": True}
    assert t.loc["c", "n_clips"] == 1


def test_wilson_matches_known_value():
    lo, hi = ve.wilson(30, 50)
    assert abs(lo - 0.4618) < 1e-3 and abs(hi - 0.7239) < 1e-3


def test_attempt_rate_counts_missing():
    c = clips_from({"a": [1, 1, 1], "b": [1, None, None]})
    est, lo, hi = ve.boot_attempt_rate(c, ["a", "b"], "rank2000", 1, np.random.default_rng(0))
    assert abs(est - 4 / 6) < 1e-9 and lo <= est <= hi


def test_rank_of_with_mask():
    p = np.array([0.5, 0.3, 0.2])
    assert ve.rank_of(p, 2) == 3 and ve.rank_of(p, 2, np.array([False, True, True])) == 2


def test_final_eval_refuses_without_session():
    r = subprocess.run([sys.executable, "scripts/v2_verify_eval.py"], cwd=ROOT, capture_output=True, text=True,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and ("還沒準備好" in r.stderr or "沒有任何片段" in r.stderr), r.stderr
    assert not (ve.OUT / "final_eval/summary.txt").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
