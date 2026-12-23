"""--model-set msasl、筆電自我檢查與 demo 切換評估的單元測試：python tests/test_msasl.py（不需要攝影機；模型檔不在時相關測試會跳過）"""
import csv
import datetime as dt
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import demo  # noqa: E402
import msasl_selfcheck  # noqa: E402
import v2msasl_demo_switch as sw  # noqa: E402
import webcam_record  # noqa: E402
from aslcv import msasl  # noqa: E402
from aslcv.data import DEMO30  # noqa: E402

HAVE = all((ROOT / rel).exists() for rel, _ in msasl.MSASL_MODELS.values())


class Stop(Exception):
    pass


def start_demo(*args):
    """跑 demo.main() 到開攝影機為止，回傳哪個載入函式被叫到。"""
    calls = []

    def fake(name):
        return lambda *a: calls.append((name, a)) or {"GRU": None, "Transformer": None}
    with mock.patch.object(sys, "argv", ["demo.py", *args]), mock.patch.object(demo, "load_models", fake("v1")), \
            mock.patch.object(demo, "load_msasl_set", fake("msasl")), mock.patch.object(demo, "load_v2_set", fake("v2")), \
            mock.patch.object(demo, "LiveCapture", side_effect=Stop):
        try:
            demo.main()
        except Stop:
            pass
    return calls


def test_demo_default_is_v1():
    assert start_demo() == [("v1", (None,))]
    assert start_demo("--model", "x.pt") == [("v1", ("x.pt",))]


def test_demo_msasl():
    assert start_demo("--model-set", "msasl") == [("msasl", ())]
    try:
        with mock.patch("sys.stderr"):
            start_demo("--model-set", "msasl", "--model", "x.pt")
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("--model 不能配 msasl")


def test_recorder_model_set():
    for args, want in (([], "v1"), (["--model-set", "msasl"], "msasl")):
        with mock.patch.object(sys, "argv", ["webcam_record.py", "--self-check", *args]), \
                mock.patch.object(webcam_record, "self_check", return_value=True) as sc:
            try:
                webcam_record.main()
            except SystemExit as e:
                assert e.code == 0
        assert sc.call_args.kwargs["model_set"] == want and sc.call_args.kwargs["words"] is None


def test_wrong_sha_stops():
    with tempfile.TemporaryDirectory() as d:
        for rel, _ in msasl.MSASL_MODELS.values():
            p = Path(d) / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x")
        try:
            msasl.load_msasl(d)
        except ValueError as e:
            assert "sha256" in str(e)
        else:
            raise AssertionError("sha256 不符應該停止")


def test_selfcheck_compare():
    exp = [("a", .5), ("b", .3), ("c", .1)]
    assert msasl_selfcheck.compare(["a", "b", "c"], [.501, .299, .1], exp, .005)
    assert not msasl_selfcheck.compare(["b", "a", "c"], [.5, .3, .1], exp, .005)
    assert not msasl_selfcheck.compare(["a", "b", "c"], [.52, .3, .1], exp, .005)


def test_fake_input_matches_expected():
    if not HAVE:
        print("  （沒有模型檔，跳過）"); return
    names, probs = demo.predict(demo.load_msasl_set(), msasl.fake_kp())
    assert msasl_selfcheck.compare(names, probs, msasl.EXPECTED, msasl.TOL)


def make_session(d, skip=(), when="2026-12-24 09:00:00", extra=()):
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "gloss", "rep", "time"])
        for g in DEMO30:
            for r in range(1, 4):
                s = f"{g}_{r}"
                if s not in skip:
                    w.writerow([s, g, r, when]); (d / f"{s}.mp4").write_bytes(b"v")
        for s in extra:
            w.writerow([s, "x", 1, when]); (d / f"{s}.mp4").write_bytes(b"v")


def test_readiness():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        assert not sw.readiness(d)[0]
        make_session(d); assert sw.readiness(d)[0]
        (d / "want_3.mp4").unlink(); ok, msg, _ = sw.readiness(d); assert not ok and "89/90" in msg  # log 有、影片還沒傳到
    for kw in (dict(when="2026-09-29 20:16:24"), dict(extra=["want_4"]), dict(skip=["who_1"])):
        with tempfile.TemporaryDirectory() as t:
            make_session(Path(t), **kw); assert not sw.readiness(t)[0], kw


def test_watch():
    clock = [dt.datetime(2026, 12, 24, 12, 50)]

    def sleep(s):
        clock[0] += dt.timedelta(seconds=s)
    kw = dict(now=lambda: clock[0], sleep=sleep)
    with tempfile.TemporaryDirectory() as t:
        d, out = Path(t) / "c", Path(t) / "o"; d.mkdir()
        run = mock.Mock(return_value="r")
        assert sw.watch(d, out, run=run, **kw) == "deadline" and not run.called and clock[0] >= sw.DEADLINE
        clock[0] = dt.datetime(2026, 12, 24, 9, 0); make_session(d)
        assert sw.watch(d, out, run=run, **kw) == "evaluated" and run.call_count == 1
        assert clock[0] == dt.datetime(2026, 12, 24, 9, 2)  # 第二次檢查大小不變才評估
        assert sw.watch(d, out, run=mock.Mock(side_effect=ValueError("x")), **kw) == "error"
        (out / "DONE").write_text("x"); assert sw.watch(d, out, run=run, **kw) == "done" and run.call_count == 1


def frame(correct):
    return pd.DataFrame([dict(file=f"{g}_{r}", gloss=g, pred=g if correct(i, r) else "zzz", rank=1 if correct(i, r) else 4, top3="")
                         for i, g in enumerate(DEMO30) for r in range(1, 4)])


def test_report_and_rule():
    assert sw.condition1(-4.99) and not sw.condition1(-5.0)
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        same = frame(lambda i, r: r < 3)
        s = sw.report(same, same, out); assert "+0.0 點 | [+0.0, +0.0]" in s and "條件 1 **成立**" in s
        s = sw.report(frame(lambda i, r: True), frame(lambda i, r: i > 9), out); assert "條件 1 **不成立**" in s and "**demo 留 v1**" in s
        assert len(pd.read_csv(out / "clips.csv")) == 90 and (out / "STATUS_draft.md").exists()


def test_evaluate_once_with_stubs():
    models = {"M": (None, None, None, None, list(DEMO30))}
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "o"
        with mock.patch.object(demo, "load_models", return_value=models), mock.patch.object(msasl, "load_msasl", return_value=models), \
                mock.patch("webcam_eval.reextract", return_value={}), \
                mock.patch.object(demo, "predict", side_effect=lambda m, kp: (np.array(DEMO30), np.linspace(1, 0, 30))):
            assert "（90 段）" in sw.evaluate(t, out)
            try:
                sw.evaluate(t, out)
            except SystemExit as e:
                assert "只跑一次" in str(e)
            else:
                raise AssertionError("不能重跑")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
