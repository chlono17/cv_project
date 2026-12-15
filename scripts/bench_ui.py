"""demo 畫面的預覽與量測：用合成畫面畫出每個狀態、量每幀繪圖時間、存截圖（不需要攝影機、模型、Ollama）。

  python scripts/bench_ui.py                          # 量 scripts/demo.py 的 render() + draw_gestures()，截圖存 outputs/ui_bench/
  python scripts/bench_ui.py --show                   # 開視窗逐一看每個狀態（n / 空白 = 下一個，p = 上一個，q = 離開）
  python scripts/bench_ui.py --size 640x480           # 小畫面
  python scripts/bench_ui.py --demo old_demo.py --tag old   # 量另一份 demo.py（例如 master 的舊版）做比較
  python scripts/bench_ui.py --bg photo.jpg           # 用一張照片當背景（預設是合成的漸層背景；不要用有人臉的照片做截圖）

量的是「畫面已經是鏡像預覽之後」demo 自己加上的繪圖（狀態、卡片、手勢說明、進度圈），
不含 MediaPipe、攝影機讀取與 cv2.imshow。每個情境重複 --n 次，印平均、p95、最大值（毫秒）。
「選一個句子」用合成的句子候選（LLM 線還沒接上；資料格式見 demo.py 的 choosing()）。
只是畫面工具：不載入模型，不影響辨識、手勢判斷或 LLM。這台電腦沒有 mediapipe / pandas 時用假模組代替。
"""
import argparse
import importlib.util
import inspect
import os
import sys
import time
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def load_demo(path):
    """載入 demo.py；這台電腦沒有 mediapipe / pandas 時用假模組代替（繪圖用不到它們）。"""
    for name in ("mediapipe", "mediapipe.tasks", "mediapipe.tasks.python", "pandas"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = mock.MagicMock()
    spec = importlib.util.spec_from_file_location("demo_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_hand(cx, cy, s=0.12, curl=(), tilt=0.0):
    """合成一隻手（21 點，正規化座標）；curl 裡的手指（1..4 = 食～小指）彎曲；tilt 整隻手旋轉（度）。"""
    pts = np.zeros((21, 3), np.float32)
    pts[0] = (cx, cy + s, 0)
    for f, ang in enumerate((-60, -20, -5, 10, 25)):
        a = np.deg2rad(ang - 90 + tilt)
        base = 1 + 4 * f
        for j in range(4):
            r = s * (0.35 + 0.22 * j) if f else s * (0.3 + 0.2 * j)
            if f in curl and j >= 2:
                r = s * (0.45 - 0.1 * (j - 2))
            pts[base + j] = (cx + r * np.cos(a), cy + s * 0.4 + r * np.sin(a), 0)
    return pts


def background(w, h, path=None):
    if path:
        return cv2.resize(cv2.imread(str(path)), (w, h))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([90 + 60 * x / w, 110 + 40 * y / h, 130 + 30 * (1 - x / w)], -1)
    cv2.circle(img, (w // 2, h // 2 - 40), h // 4, (150, 160, 180), -1)  # 當作人的位置
    return img.astype(np.uint8)


def W(word, rank=1):
    return dict(word=word, rank=rank, top1=word)


def scenarios(d):
    """每個情境：名稱、DemoState、是否錄製、手勢、提示用的旗標、手勢清單的狀態（ctx）、按住中的手勢與進度、用哪組手。"""
    S, out = d.DemoState, []

    def add(name, st, rec=False, ges=False, ctx=None, prog=None, auto=False, cross=False, steps=2, hands="two", flash=False):
        out.append(dict(name=name, st=st, rec=rec, ges=ges, ctx=ctx, prog=prog, auto=auto, cross=cross, steps=steps, hands=hands,
                        flash=flash))

    add("ready", S())
    st = S(); st.words = [W("want")]
    add("ready_auto", st, ges=True, ctx="idle", auto=True, cross=True)
    add("recording", st, rec=True)
    st = S(); st.words = [W("want")]
    add("recording_auto", st, rec=True, ges=True, ctx="sign", auto=True, prog=("PRAYER", 0.35), hands="open")
    st = S(); st.words = [W("want")]; st.set_pending(["pizza", "pink", "what"], [0.62, 0.20, 0.04]); st.sel = 1
    add("await_two_step", st, ges=True, ctx="await", cross=True, prog=("TWO", 0.6))
    st = S(); st.words = [W("want")]; st.set_pending(["pizza", "pink", "what"], [0.62, 0.20, 0.04])
    add("await_cross", st, ges=True, ctx="await", cross=True, steps=1, prog=("CROSS", 0.5), hands="cross")
    st = S(); st.words = [W("mother")]; st.set_pending(["school", "go", "who"], [0.48, 0.31, 0.09])
    add("await_keys", st)
    st = S(); st.words = [W("want"), W("pizza", 2)]
    st.candidates = [dict(en="I want pizza.", zh="我想要披薩。", words=["want", "pizza"], ranks=[1, 1]),
                     dict(en="I want a pink one.", zh="我想要粉紅色的。", words=["want", "pink"], ranks=[1, 2]),
                     dict(en="What do you want?", zh="你想要什麼？", words=["what", "want"], ranks=[2, 1])]
    st.sel = 0
    add("choose_sentence", st, ges=True, ctx="choose", cross=True, prog=("ONE", 0.4))
    st = S(); st.words = [W("i"), W("want"), W("pizza", 2)]; st.redos = 1
    st.sentence, st.zh = "I want pizza.", "我想要披薩。"
    add("done", st, ges=True, ctx="idle", cross=True)
    st = S(); st.words = [W("mother"), W("go", 3), W("school")]
    st.sentence = "[LLM unavailable] " + " ".join(w["word"].upper() for w in st.words)
    add("llm_unavailable", st)
    st = S(); st.words = [W("want"), W("pizza")]
    add("just_confirmed", st, flash=True)
    st = S(); st.words = [W(w, 1 + (i % 3 == 2)) for i, w in enumerate("i want pizza mother doctor school deaf like who what need go family pink".split())]
    st.sentence, st.zh = ("Mother wants pizza, and I like to go to school with my deaf family, who need a doctor.",
                          "媽媽想要披薩，我喜歡和需要看醫生的聾人家人一起去上學。")
    add("long_text", st)
    return out


def hand_sets():
    none = np.full((2, 21, 3), np.nan, np.float32)
    two = none.copy(); two[0] = fake_hand(0.62, 0.42, curl=(3, 4))                    # 舉兩根手指（原始座標，未鏡像）
    opn = none.copy(); opn[0] = fake_hand(0.62, 0.42)                                 # 張開的手
    crs = none.copy(); crs[0] = fake_hand(0.55, 0.45, curl=(2, 3, 4), tilt=35)        # 兩隻食指交叉
    crs[1] = fake_hand(0.45, 0.45, curl=(2, 3, 4), tilt=-35)
    return dict(none=none, two=two, open=opn, cross=crs)


def draw(d, frame, sc, size, hands, motion, live=False):
    """依情境畫一幀（新版：render 之後畫手勢層；master 舊版：先畫手勢層），回傳 (畫面, 毫秒)。"""
    st, w, h = sc["st"], size[0], size[1]
    rk = {k: v for k, v in dict(auto=sc["auto"], cross=sc["cross"]).items() if k in inspect.signature(d.render).parameters}
    new = hasattr(d, "shown_gestures")
    prog = None
    if sc["prog"]:
        g, frac = sc["prog"]
        prog = (getattr(d, g), frac, (0.62 * w, 0.42 * h) if sc["hands"] != "cross" else (0.5 * w, 0.45 * h))
    if motion is not None and not live:  # 只有「剛確認」情境讓最後一個詞閃；錄製情境當作已錄 1.4 秒
        motion.n_words = len(st.words) - bool(sc["flash"]); motion.flash_t = -1e9
        motion.rec_t0 = time.monotonic() - 1.4 if sc["rec"] else None
    view = frame.copy()
    t0 = time.perf_counter()
    if sc["ges"] and not new:  # master 舊版只認得 await / idle 的手勢清單
        valid = {"await": (d.ONE, d.TWO, d.THREE, d.THUMB, d.WAVE), "idle": (d.PRAYER,)}.get(sc["ctx"], ())
        view = d.draw_gestures(view, hands, size, valid, prog if prog and prog[0] in valid else None, sc["steps"])
    view = d.render(view, st, sc["rec"], "qwen3.5:4b", gestures=sc["ges"], clf="gru + transformer avg", steps=sc["steps"], **rk)
    if sc["ges"] and new:
        base = {"await": (d.ONE, d.TWO, d.THREE, d.THUMB, d.WAVE) + ((d.CROSS,) if sc["cross"] else ()),
                "idle": (d.PRAYER,)}.get(sc["ctx"], ())
        shown = d.shown_gestures(base, sc["ctx"], sc["steps"], st.strict, sc["cross"])
        view = d.draw_gestures(view, hands, size, shown, prog if prog and prog[0] in shown else None, sc["steps"], sc["ctx"], st.strict)
    return view, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=str(ROOT / "scripts" / "demo.py"))
    ap.add_argument("--tag", default="new")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--bg")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "ui_bench"))
    ap.add_argument("--show", action="store_true", help="開視窗逐一預覽每個狀態（不量時間、不存檔）")
    a = ap.parse_args()
    d = load_demo(a.demo)
    w, h = map(int, a.size.split("x"))
    bg = background(w, h, a.bg)
    hs = hand_sets()
    motion = getattr(d, "_MOTION", None)
    ui = sys.modules.get("aslcv.ui")
    if ui is not None and hasattr(ui, "font_names"):
        print("字型：", ui.font_names())
    scs = scenarios(d)
    if a.show:
        i = 0
        while True:
            sc = scs[i]
            view, ms = draw(d, d.draw_preview(bg, hs[sc["hands"]]), sc, (w, h), hs[sc["hands"]], motion, live=True)
            cv2.imshow("ASL demo UI preview", view)
            cv2.setWindowTitle("ASL demo UI preview", f"{i + 1}/{len(scs)} {sc['name']}  ({ms:.2f} ms)  n/space = next, p = prev, q = quit")
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("n"), ord(" ")):
                i = (i + 1) % len(scs)
            elif key == ord("p"):
                i = (i - 1) % len(scs)
        cv2.destroyAllWindows()
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{a.tag}: {a.demo}  ({w}x{h}, {a.n} 次/情境)")
    print(f"{'情境':<18}{'平均 ms':>9}{'p95 ms':>9}{'最大 ms':>9}")
    allt = []
    for sc in scs:
        frame = d.draw_preview(bg, hs[sc["hands"]])  # 鏡像預覽 + 手部骨架（不計時，demo 裡也是在 render 之前畫）
        ts = []
        for _ in range(a.n):
            view, ms = draw(d, frame, sc, (w, h), hs[sc["hands"]], motion)
            ts.append(ms)
        ts = np.array(ts[min(10, len(ts) // 3):])  # 去掉暖機
        allt.append(ts)
        print(f"{sc['name']:<18}{ts.mean():>9.2f}{np.percentile(ts, 95):>9.2f}{ts.max():>9.2f}")
        cv2.imwrite(str(out / f"{a.tag}_{sc['name']}.png"), view)
    t = np.concatenate(allt)
    print(f"{'全部':<18}{t.mean():>9.2f}{np.percentile(t, 95):>9.2f}{t.max():>9.2f}")
    print(f"截圖：{out}")


if __name__ == "__main__":
    main()
