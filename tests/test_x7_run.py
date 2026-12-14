"""X7 引導程式的單元測試：python tests/test_x7_run.py（不需要攝影機、模型或 OpenCV 視窗）"""
import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import x7_run  # noqa: E402

# docs/gesture_recording_guide.md 第 4 節的順序表（登記）
TABLE = {1: ("WANT PIZZA", 1), 2: ("WANT PIZZA", 2), 3: ("WHAT WANT", 1), 4: ("WHAT WANT", 2),
         5: ("WANT COMPUTER", 1), 6: ("WANT COMPUTER", 2), 7: ("MOTHER LIKE PIZZA", 1), 8: ("MOTHER LIKE PIZZA", 2),
         9: ("WHO GO SCHOOL", 1), 10: ("WHO GO SCHOOL", 2), 11: ("WANT PIZZA", 2), 12: ("WANT PIZZA", 1),
         13: ("WHAT WANT", 2), 14: ("WHAT WANT", 1), 15: ("WANT COMPUTER", 2), 16: ("WANT COMPUTER", 1),
         17: ("MOTHER LIKE PIZZA", 2), 18: ("MOTHER LIKE PIZZA", 1), 19: ("WHO GO SCHOOL", 2), 20: ("WHO GO SCHOOL", 1)}


def test_schedule_matches_registered_table():
    assert [r[0] for r in x7_run.SCHEDULE] == list(range(1, 21))
    assert {n: (s, k) for n, s, k in x7_run.SCHEDULE} == TABLE


def test_demo_command_matches_registration():
    cmd = x7_run.demo_cmd(3, "WHAT WANT", 1, "1", python="python")
    assert cmd[1:] == [str(x7_run.ROOT / "scripts/demo.py"), "--gestures", "--steps", "1", "--fist", "--cross",
                       "--camera", "1", "--log", "outputs/x7/run03_step1.csv", "--target", "WHAT WANT"]
    assert x7_run.demo_cmd(20, "WHO GO SCHOOL", 1, "1")[10] == "outputs/x7/run20_step1.csv"


def test_practice_words_cover_all_sentences():
    used = {w for s in x7_run.SENTENCES for w in x7_run.words_of(s)}
    assert used == set(x7_run.PRACTICE_WORDS)


def test_last_send():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "log.csv"
        assert x7_run.last_send(p) is None
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "event", "mode", "detail", "words"])
            w.writerow([0, "meta", "", "target=WANT PIZZA", ""])
            w.writerow([5, "confirm", "await", "gesture #1 want", "want"])
        assert x7_run.last_send(p) is None
        with open(p, "a", newline="") as f:
            csv.writer(f).writerow([9, "send", "idle", "I want pizza.", "want pizza"])
        assert x7_run.last_send(p) == ("I want pizza.", "want pizza")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"全部通過（{len(tests)} 組）")
