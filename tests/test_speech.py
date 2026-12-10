"""demo 語音輸出（--speak）的單元測試：python tests/test_speech.py（不需要 pytest，也不需要 say 指令）"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.speech import Speaker, plan  # noqa: E402


def test_plan():
    assert plan("I want pizza.", "我想要披薩。") == [("Samantha", "I want pizza."), ("Meijia", "我想要披薩。")]
    assert plan("I want pizza.", None) == [("Samantha", "I want pizza.")]  # 英文沒通過檢查時繁中是 None
    assert plan("[LLM unavailable] WANT PIZZA", None) == []                # LLM 連不到：不念
    assert plan(None, None) == [] and plan("", "") == []
    assert plan("Hi.", "嗨。", "Alex", "Tingting") == [("Alex", "Hi."), ("Tingting", "嗨。")]


def test_order_and_background():
    said, done = [], threading.Event()

    def runner(voice, text):
        said.append((voice, text))
        if len(said) == 2:
            done.set()

    sp = Speaker(runner=runner)
    t0 = time.monotonic()
    items = sp.speak("What do you want?", "你想要什麼？")
    assert time.monotonic() - t0 < 0.5  # 背景播放，不卡住畫面
    assert done.wait(2.0)
    assert said == items == [("Samantha", "What do you want?"), ("Meijia", "你想要什麼？")]
    sp.stop()


def test_new_sentence_stops_old():
    said, gate = [], threading.Event()

    def runner(voice, text):
        said.append(text)
        if text == "Old sentence.":
            gate.wait(2.0)  # 模擬英文還在念的時候，新句子就送出了

    sp = Speaker(runner=runner)
    sp.speak("Old sentence.", "舊的句子。")
    time.sleep(0.1)
    gate.set()
    sp.speak("New sentence.", "新的句子。")
    sp._thread.join(2.0)
    assert "舊的句子。" not in said, said  # 舊句子的繁中被取消
    assert said[-2:] == ["New sentence.", "新的句子。"], said


def test_unavailable_and_disabled():
    said = []
    sp = Speaker(runner=lambda v, t: said.append(t))
    assert sp.speak("[LLM unavailable] WANT", None) == []
    off = Speaker(enabled=False, runner=lambda v, t: said.append(t))
    assert off.speak("I want pizza.", "我想要披薩。") == []
    time.sleep(0.1)
    assert said == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"全部通過（{len(tests)} 組）")
