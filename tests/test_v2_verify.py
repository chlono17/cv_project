"""v2 webcam 驗證工具的單元測試：python tests/test_v2_verify.py（不需要攝影機或視窗；v2 模型與參考影片不在時相關測試會跳過）"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import v2_verify_run as vr  # noqa: E402

HAVE_V2 = (ROOT / "models/v2/vocab_scale/2000_nopt_gru_seed0.pt").exists()


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def test_v1_demo_state_unchanged():
    import demo
    st = demo.DemoState()
    assert st.k == 3
    st.set_pending(["a", "b", "c", "d", "e"], [.5, .2, .1, .1, .1])
    assert st.pending["names"] == ["a", "b", "c"]  # v1 仍只顯示前三名
    assert st.confirm(None) and st.words[0]["word"] == "a"
    st5 = demo.DemoState(k=5)
    st5.set_pending(["a", "b", "c", "d", "e"], [.5, .2, .1, .1, .1])
    assert len(st5.pending["names"]) == 5 and st5.confirm(4) and st5.words[0]["rank"] == 5


def test_v1_demo_uses_frozen_predict():
    src = (ROOT / "scripts/demo.py").read_text()
    assert "model, classify = load_models(a.model), predict" in src  # 不加 --model-set 時仍用凍結點的 predict


def test_v1_recorder_rejects_v2_flags():
    r = run("scripts/webcam_record.py", "--signer", "t", "--session", "t", "--practice-first")
    assert r.returncode != 0 and "只能配 --model-set v2" in r.stderr
    r = run("scripts/webcam_record.py", "--model-set", "v2", "--signer", "t", "--session", "t")
    assert r.returncode != 0 and "需要 --words" in r.stderr


def test_v2_vocab_loads():
    if not HAVE_V2:
        print("  （沒有 v2 模型，跳過）"); return
    import numpy as np
    from aslcv.v2 import V2_MODELS, load_v2, predict_kp
    import demo
    m = load_v2()
    assert len(m) == len(V2_MODELS) == 6
    glosses = next(iter(m.values()))[4]
    assert len(glosses) == 2000 and glosses[0] == "book"
    mask = demo.v2_mask(m)
    assert mask.sum() == 778
    ref = ROOT / "data/reference_v2"
    f = next(iter(sorted(ref.glob("*.npz"))), None) if ref.exists() else None
    if f is not None:
        names, p = predict_kp(m, dict(np.load(f)), mask)
        assert len(names) == 2000 and abs(p.sum() - 1) < 1e-4 and all(mask[glosses.index(n)] for n in names[:5])


def test_guide_dry_run():
    r = run("scripts/v2_verify_run.py", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "練習 session" in r.stdout and "最終 session" in r.stdout


def test_record_commands():
    fin = vr.record_cmd("bedroom", "chuyi", "v2final", "1", practice=False, python="python")
    assert fin[1:] == [str(ROOT / "scripts/webcam_record.py"), "--model-set", "v2", "--signer", "chuyi", "--session", "v2final",
                       "--words", "bedroom", "--reps", "3", "--practice-first", "--camera", "1"]
    assert "--show-pred" not in fin and "--edge-check" not in fin  # 最終 session 不顯示辨識結果
    prac = vr.record_cmd("but", "chuyi", "v2practice", "1", practice=True)
    assert "--show-pred" in prac and "--edge-check" in prac


def test_words_file():
    assert len(vr.words_by_role("formal")) == 50 and len(vr.words_by_role("backup")) == 10 and len(vr.words_by_role("practice")) == 5
    assert len(set(vr.words_by_role("formal") + vr.words_by_role("backup") + vr.words_by_role("practice"))) == 65


def test_final_checks_block_until_ready():
    old = vr.OUT
    with tempfile.TemporaryDirectory() as t:
        vr.OUT = Path(t)
        assert len(vr.final_checks()) == 3
        vr.append_csv(vr.OUT / "position.csv", dict(time="t", session="v2practice", event="record", position=""))
        vr.append_csv(vr.OUT / "decisions.csv", dict(time="t", item="v2_models", value="all", laptop_speed=""))
        (vr.OUT / "final_words.csv").write_text("session_order,gloss,original\n1,a,a\n")
        assert len(vr.final_checks()) == 1  # 座位描述空白不算記錄
        vr.append_csv(vr.OUT / "position.csv", dict(time="t", session="v2practice", event="record", position="x"))
        vr.append_csv(vr.OUT / "decisions.csv", dict(time="t", item="v2_models", value="all", laptop_speed=""))
        (vr.OUT / "final_words.csv").write_text("session_order,gloss,original\n1,a,a\n")
        assert vr.final_checks() == [] and vr.final_words() == ["a"]
    vr.OUT = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
