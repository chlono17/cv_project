"""量 demo 畫面每幀的繪圖時間，並存各狀態的截圖（不需要攝影機、模型、mediapipe 或 Ollama）。

  python scripts/bench_ui.py                          # 量 scripts/demo.py 的 render() + draw_gestures()，截圖存 outputs/ui_bench/
  python scripts/bench_ui.py --demo old_demo.py --tag old   # 量另一份 demo.py（例如 master 的舊版）做比較
  python scripts/bench_ui.py --bg photo.jpg           # 用一張照片當背景（預設是合成的漸層背景）

量的是「畫面已經是鏡像預覽之後」demo 自己加上的繪圖（狀態列、面板、卡片、手勢說明、進度圈），
不含 MediaPipe、攝影機讀取與 cv2.imshow。每個情境重複 --n 次，印平均、p95、最大值（毫秒）。
只是畫面量測工具：不載入模型，不影響辨識、手勢判斷或 LLM。
"""
import argparse
import importlib.util
import inspect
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


def fake_hand(cx, cy, s=0.12, curl=()):
    """合成一隻張開的手（21 點，正規化座標）；curl 裡的手指（1..4 = 食～小指）彎曲。"""
    pts = np.zeros((21, 3), np.float32)
    pts[0] = (cx, cy + s, 0)
    for f, ang in enumerate((-60, -20, -5, 10, 25)):
        a = np.deg2rad(ang - 90)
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


def scenarios(d):
    """(名稱, 狀態, rec, 是否手勢, 手勢說明與進度)。"""
    S = d.DemoState
    out = []
    st = S(); out.append(("idle_empty", st, False, False, None))
    st = S(); st.words = [dict(word="want", rank=1, top1="want")]; out.append(("recording", st, True, False, None))
    st = S(); st.words = [dict(word="want", rank=1, top1="want")]
    st.set_pending(["pizza", "pink", "what"], [0.62, 0.20, 0.04]); st.sel = 1
    out.append(("await_gestures", st, False, True, "await"))
    st = S(); st.words = [dict(word="i", rank=1, top1="i"), dict(word="want", rank=1, top1="want"), dict(word="pizza", rank=2, top1="pink")]
    st.redos = 1; st.sentence, st.zh = "I want pizza.", "我想要披薩。"
    out.append(("sentence_zh", st, False, True, "idle"))
    st = S(); st.words = [dict(word="mother", rank=1, top1="mother"), dict(word="go", rank=3, top1="what"), dict(word="school", rank=1, top1="school")]
    st.sentence = "[LLM unavailable] " + " ".join(w["word"].upper() for w in st.words)
    out.append(("llm_unavailable", st, False, False, None))
    st = S(); st.words = [dict(word="want", rank=1, top1="want"), dict(word="pizza", rank=1, top1="pizza")]
    out.append(("just_confirmed", st, False, False, None))
    st = S(); st.words = [dict(word=w, rank=1 + (i % 3 == 2), top1=w) for i, w in enumerate(
        "i want pizza mother doctor school deaf like who what need go family pink".split())]
    out.append(("many_words", st, False, False, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=str(ROOT / "scripts" / "demo.py"))
    ap.add_argument("--tag", default="new")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--bg")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "ui_bench"))
    a = ap.parse_args()
    d = load_demo(a.demo)
    w, h = map(int, a.size.split("x"))
    bg = background(w, h, a.bg)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hands = np.full((2, 21, 3), np.nan, np.float32)
    hands[0] = fake_hand(0.62, 0.42, curl=(3, 4))  # 原始（未鏡像）座標：舉兩根手指
    valid = {"await": (d.ONE, d.TWO, d.THREE, d.THUMB, d.WAVE), "idle": (d.PRAYER,)}
    print(f"{a.tag}: {a.demo}  ({w}x{h}, {a.n} 次/情境)")
    print(f"{'情境':<18}{'平均 ms':>9}{'p95 ms':>9}{'最大 ms':>9}")
    has_hands = "hands" in inspect.signature(d.render).parameters  # 舊版 render 沒有 hands 參數
    motion = getattr(d, "_MOTION", None)
    allt = []
    for name, st, rec, ges, gm in scenarios(d):
        prog = (d.TWO, 0.6, (0.62 * w, 0.42 * h)) if gm == "await" else None
        hk = dict(hands=hands) if has_hands else {}
        frame = d.draw_preview(bg, hands)  # 鏡像預覽 + 手部骨架（不計時，demo 裡也是在 render 之前畫）
        ts = []
        for _ in range(a.n):
            view = frame.copy()
            t0 = time.perf_counter()
            if motion is not None:  # 畫面的時間狀態：只有「剛確認」情境讓最後一個詞閃；錄製情境當作已錄 1.4 秒
                motion.n_words = len(st.words) - (name == "just_confirmed")
                motion.flash_t = -1e9
                motion.rec_t0 = time.monotonic() - 1.4 if rec else None
            if not has_hands and ges:  # 舊版：先畫手勢層再 render
                view = d.draw_gestures(view, hands, (w, h), valid[gm], prog, 2)
            view = d.render(view, st, rec, "qwen3.5:4b", gestures=ges, clf="gru + transformer avg", steps=2, **hk)
            if has_hands and ges:  # 新版：render 之後畫手勢層（與 demo.py 主迴圈相同）
                view = d.draw_gestures(view, hands, (w, h), valid[gm], prog, 2)
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts[10:])  # 去掉暖機
        allt.append(ts)
        print(f"{name:<18}{ts.mean():>9.2f}{np.percentile(ts, 95):>9.2f}{ts.max():>9.2f}")
        cv2.imwrite(str(out / f"{a.tag}_{name}.png"), view)
    t = np.concatenate(allt)
    print(f"{'全部':<18}{t.mean():>9.2f}{np.percentile(t, 95):>9.2f}{t.max():>9.2f}")
    print(f"截圖：{out}")


if __name__ == "__main__":
    main()
