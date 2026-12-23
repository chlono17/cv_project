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
    """正式評估只能跑一次：還沒準備好時拒絕、已經評估過（summary.txt 存在，2026-12-20 之後的伺服器）也拒絕，而且都不寫檔。"""
    summ = ve.OUT / "final_eval/summary.txt"
    before = summ.stat().st_mtime if summ.exists() else None
    r = subprocess.run([sys.executable, "scripts/v2_verify_eval.py"], cwd=ROOT, capture_output=True, text=True,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and any(m in r.stderr for m in ["還沒準備好", "沒有任何片段", "已存在"]), r.stderr
    assert (summ.stat().st_mtime if summ.exists() else None) == before  # 沒有寫入或覆蓋


def test_speed_analysis_rules():
    words = ["drink", "computer", "before", "chair", "go", "clothes", "who", "candy", "cousin", "deaf"]
    rng = np.random.default_rng(0)
    rows = []
    for w in words:
        for r in range(3):
            sp = rng.uniform(1, 4)
            rows.append(dict(gloss=w, rep=r + 1, speed_p90=sp, rank2000=1 if sp < 2.5 else 50,
                             edge_frac=rng.random() * .1, out_frac=rng.random() * .2, detect_any_trim=.9))
    L, v = ve.speed_analysis(pd.DataFrame(rows), n_boot=300)
    assert v.startswith("支持"), (v, L)  # 快的都沒中 → 係數為負、CI 在負值
    rows2 = [dict(r, rank2000=1) for r in rows]
    assert ve.speed_analysis(pd.DataFrame(rows2), n_boot=50)[1] == "無法判斷"  # 全部命中無法估計


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
