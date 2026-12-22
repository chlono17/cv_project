"""E5 執行程式的單元測試（假模型；只用 dev 集，不讀評估集內容）。  python tests/test_e5.py"""
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e5_run as E  # noqa: E402
import e5_score as SC  # noqa: E402


def fake(words, model, host, options=None, think=None):
    assert model == "qwen3.5:4b" and options == dict(temperature=0, seed=0, num_ctx=2048) and think is False
    if words == ["want", "pizza"]:
        return "I want pizza.", "我想要披薩。", [{}]
    if "no" in words:
        return None, "", [{}, {}]  # 兩次都不合 → 退回
    return " ".join(words).capitalize() + ".", "測試。", [{}]


def test_locks_pass_on_checkout():
    assert E.check_locks() == [], E.check_locks()


def test_lock_mismatch_stops():
    old = E.LOCK_EVAL
    E.LOCK_EVAL = "0" * 64
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                E.main(["--machine", "t", "--dry-run", "--out", d], make=fake)
                raise AssertionError("sha256 不同要停止")
            except SystemExit as e:
                assert "鎖定核對失敗" in str(e)
    finally:
        E.LOCK_EVAL = old


def test_dry_run_outputs_and_shuffle():
    with tempfile.TemporaryDirectory() as d:
        E.main(["--machine", "t", "--dry-run", "--out", d], make=fake)
        runs = list(csv.DictReader(open(Path(d) / "runs_t.csv", encoding="utf-8-sig")))
        sheet = list(csv.DictReader(open(Path(d) / "judge_t.csv", encoding="utf-8-sig")))
        meta = json.loads((Path(d) / "meta_t.json").read_text(encoding="utf-8"))
        assert len(runs) == len(sheet) == 20 and meta["source"].endswith("llm_dev_set.csv") and not meta["final"]
        assert [r["sequence"] for r in runs] != [s["詞序列"] for s in sheet], "評分表要打亂"
        assert sorted(meta["judge_order_ids"]) == sorted(r["id"] for r in runs)
        assert "id" not in sheet[0] and "type" not in sheet[0], "評分表不給 id 與題型"
        wp = next(r for r in runs if r["sequence"] == "WANT PIZZA")
        assert wp["exact"] == "1" and wp["fallback"] == "0"
        nla = next(r for r in runs if r["sequence"] == "NO LIKE APPLE")
        assert nla["fallback"] == "1" and nla["en"] == "NO LIKE APPLE" and nla["exact"] == "0" and nla["retries"] == "1"
        # 評分表沒填完不能統計；填完可以
        try:
            SC.main(["--machine", "t", "--dir", d])
            raise AssertionError("有空格要停止")
        except SystemExit as e:
            assert "空格" in str(e)
        for s in sheet:
            s.update(意思=s["意思"] or "0", 通順度="4", 繁中="1")
        E.write_csv(Path(d) / "judge_t.csv", sheet)
        SC.main(["--machine", "t", "--dir", d])


def test_final_refuses_second_run_before_reading_eval_set():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "STARTED_t.txt").write_text("x")
        called = []
        try:
            E.main(["--machine", "t", "--final", "--out", d], make=lambda *a, **k: called.append(1))
            raise AssertionError("已開始過要拒絕")
        except SystemExit as e:
            assert "只能跑一次" in str(e) and not called and not (Path(d) / "runs_t.csv").exists()


def test_wilson():
    lo, hi = SC.wilson(20, 30)
    assert 0.48 < lo < 0.49 and 0.80 < hi < 0.81


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1
    print(f"OK {n} 組")
