"""手機錄製試辦版的單元測試：python tests/test_crowd.py（不需要 pytest、不需要資料或模型）"""
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aslcv.crowd import UploadError, list_clips, load_approved, parse_upload, review, save_upload  # noqa: E402
from aslcv.preprocess import FEATURE_SETS, preprocess  # noqa: E402

WORDS = ["want", "pizza"]


def sample(T=40, hand_frames=30, **kw):
    """像手機網頁送出的 JSON：前 hand_frames 幀有右手，其餘為 null。"""
    rng = np.random.default_rng(0)
    hand = lambda: rng.uniform(0.3, 0.7, (21, 3)).round(4).tolist()  # noqa: E731
    none = [[None] * 3 for _ in range(21)]
    obj = dict(consent=True, contributor="s01", word="want", fps=30, size=[720, 1280],
               hands=[[none, hand() if t < hand_frames else none] for t in range(T)],
               hand_score=[[0, 0.9 if t < hand_frames else 0] for t in range(T)],
               pose=[rng.uniform(0.2, 0.8, (33, 4)).round(4).tolist() for _ in range(T)],
               client="test", mediapipe_js="tasks-vision@0.10.14")
    obj.update(kw)
    return obj


def raises(fn, text):
    try:
        fn()
    except UploadError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"應該失敗：{text}")


def test_parse_ok_and_preprocess():
    kp, meta = parse_upload(sample(), WORDS)
    assert kp["hands"].shape == (40, 2, 21, 3) and kp["pose"].shape == (40, 33, 4)
    assert np.isnan(kp["hands"][0, 0]).all() and not np.isnan(kp["hands"][0, 1]).any()
    assert meta["frames"] == 40 and meta["hand_rate"] == 0.75
    x = preprocess(kp, FEATURE_SETS["a2d"])  # 格式要能直接進現有的前處理
    assert x.shape[0] == 32 and np.isfinite(x).all()


def test_parse_rejects():
    raises(lambda: parse_upload(sample(consent=False), WORDS), "同意")
    raises(lambda: parse_upload(sample(contributor="王小明"), WORDS), "代號")
    raises(lambda: parse_upload(sample(word="doctor"), WORDS), "不在詞表")
    raises(lambda: parse_upload(sample(T=5, hand_frames=5), WORDS), "幀數")
    raises(lambda: parse_upload(sample(hand_frames=4), WORDS), "偵測到手")
    bad = sample(); bad["pose"] = bad["pose"][:-1]
    raises(lambda: parse_upload(bad, WORDS), "不一致")
    bad = sample(); bad["hands"][0] = [[[0.1, 0.2]] * 21] * 2
    raises(lambda: parse_upload(bad, WORDS), "格式錯誤")


def test_save_review_load():
    with tempfile.TemporaryDirectory() as d:
        a = save_upload(d, *parse_upload(sample(), WORDS))
        b = save_upload(d, *parse_upload(sample(word="pizza", contributor="s02"), WORDS))
        assert len(list_clips(d)) == 2
        review(d, a, "approved", "tester")
        try:
            review(d, b, "rejected", "tester")
            raise AssertionError("退回沒寫原因應該失敗")
        except ValueError:
            pass
        review(d, b, "rejected", "tester", "比成別的詞")
        try:
            review(d, a, "rejected", "tester", "x")
            raise AssertionError("已審核的不可再審")
        except ValueError:
            pass
        got = load_approved(d, set(WORDS))
        assert [m["id"] for _, m in got] == [a] and got[0][0]["hands"].shape == (40, 2, 21, 3)
        log = (Path(d) / "review_log.csv").read_text(encoding="utf-8").splitlines()
        assert len(log) == 3 and "比成別的詞" in log[2]


def test_server_end_to_end():
    import crowd_server
    with tempfile.TemporaryDirectory() as d:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), crowd_server.make_handler("tok", d, WORDS))
        srv.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None, token="tok"):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"X-Crowd-Token": token, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        try:
            assert call("/api/words")[0] == 200 and json.loads(call("/api/words")[1])["words"] == WORDS
            assert call("/api/words", token="wrong")[0] == 403
            assert call("/api/upload", sample(), token="wrong")[0] == 403
            code, body = call("/api/upload", sample(word="doctor"))
            assert code == 400 and "不在詞表" in json.loads(body)["error"]
            code, body = call("/api/upload", sample())
            assert code == 200 and json.loads(body)["frames"] == 40
            assert len(list_clips(d)) == 1
            assert call("/../STATUS.md")[0] == 404 and call("/data/crowd")[0] == 404  # 只提供白名單檔案
            assert call("/")[0] == 200 and b"ASL" in call("/")[1]
        finally:
            srv.shutdown(); srv.server_close()


def test_server_extra_words():
    """彩蛋詞：網頁看得到、上傳收得下，但存到另一個資料夾，不進訓練池。"""
    import crowd_server
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as ex:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), crowd_server.make_handler("tok", d, WORDS, ["doctor"], ex))
        srv.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"X-Crowd-Token": "tok", "Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()

        try:
            assert json.loads(call("/api/words")[1])["words"] == WORDS + ["doctor"]
            assert call("/api/upload", sample(word="doctor"))[0] == 200
            assert call("/api/upload", sample())[0] == 200
            assert len(list_clips(d)) == 1 and len(list_clips(ex)) == 1
            assert list_clips(ex)[0]["word"] == "doctor" and list_clips(d)[0]["word"] != "doctor"
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
