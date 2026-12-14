"""X7 引導程式（筆電）：照登記的順序跑 20 次 demo，每次開 demo 前先說明操作、播放要比的詞的參考影片。
登記見 STATUS.md「X7 練習階段與引導程式：補登記」與「X7 補登記（--cross）」。

  python scripts/x7_run.py --practice   # 練習階段：依序看 9 個詞的參考影片並照著比（不開 demo、不記錄）
  python scripts/x7_run.py              # 正式：從還沒做的那一次開始，做完一次問備註，Enter 進下一次
  python scripts/x7_run.py --dry-run    # 只列出 20 次的指令與進度，不開任何視窗

- demo 指令與登記完全相同：--gestures --steps 1|2 --fist --cross --camera 1 --log outputs/x7/runNN_stepK.csv --target "<句子>"
- 已有記錄檔的那一次會跳過（不覆蓋）；中途要停：在提示時按 q，下次再執行會從下一個沒做的開始
- 某一次程式當掉要重跑：--redo NN，舊檔改名為 runNN_stepK_aborted<k>.csv 保留，備註會記下
- 參考影片視窗：空白鍵 = 重看，Enter = 開 demo，q = 結束（英文顯示；中文說明在終端機）
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/x7"
REF = ROOT / "data/reference"

# 登記的順序表（docs/gesture_recording_guide.md 第 4 節）：(流水號, 句子, 模式)
SENTENCES = ["WANT PIZZA", "WHAT WANT", "WANT COMPUTER", "MOTHER LIKE PIZZA", "WHO GO SCHOOL"]
SCHEDULE = ([(2 * i + 1, s, 1) for i, s in enumerate(SENTENCES)] + [(2 * i + 2, s, 2) for i, s in enumerate(SENTENCES)]
            + [(2 * i + 11, s, 2) for i, s in enumerate(SENTENCES)] + [(2 * i + 12, s, 1) for i, s in enumerate(SENTENCES)])
SCHEDULE.sort()
PRACTICE_WORDS = ["want", "pizza", "what", "computer", "mother", "like", "who", "go", "school"]

COMMON = """  比一個詞：手放下 → 空白鍵 → 比手語 → 手放下 → 空白鍵
  手勢都要停到進度圈滿再放手（G1L 的經驗：太快會抓不到）
  三個都不對：雙手食指交叉 ✖（或按 r）→ 再比一次這個詞
  已經確認錯的詞：詞與詞之間握拳停 1 秒 = 刪除上一個詞
  全部比完：雙手合掌 → 等句子出現 → 按 q 離開"""
MODE = {
    1: """  【一步】★ 手指直接確認，不用再比讚
    第 1 名對 → 比讚，或舉 1 根手指
    ★ 第 2 名對 → 舉 2 根手指（直接確認）
    ★ 第 3 名對 → 舉 3 根手指（直接確認）""",
    2: """  【兩步】★ 手指只是框起來，要再比讚才確認
    第 1 名對 → 比讚
    ★ 第 2 名對 → 舉 2 根手指（框起來，黃框）→ 再比讚
    ★ 第 3 名對 → 舉 3 根手指（框起來，黃框）→ 再比讚""",
}


def log_path(n, steps):
    return OUT / f"run{n:02d}_step{steps}.csv"


def demo_cmd(n, sentence, steps, camera, python=sys.executable):
    return [python, str(ROOT / "scripts/demo.py"), "--gestures", "--steps", str(steps), "--fist", "--cross",
            "--camera", str(camera), "--log", str(log_path(n, steps).relative_to(ROOT)), "--target", sentence]


def words_of(sentence):
    return [w.lower() for w in sentence.split()]


def last_send(path):
    """記錄檔最後一次送出：(句子, 詞序列)；沒有送出回傳 None。"""
    if not path.exists():
        return None
    sent = None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("event") == "send":
                sent = (row.get("detail", ""), row.get("words", ""))
    return sent


def card(lines, w=960, h=540):
    import numpy as np
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    for i, (text, scale, color) in enumerate(lines):
        cv2.putText(img, text, (40, 80 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return img


def show_refs(words, header, window="X7 reference"):
    """依序播放 words 的參考影片；播完顯示提示卡。回傳 'go'（Enter）或 'quit'（q）。空白鍵 = 從頭重看。"""
    import cv2
    from aslcv.live import play_reference
    while True:
        for i, w in enumerate(words, 1):
            path = REF / f"{w}.mp4"
            if path.exists():
                play_reference(path, window, f"{w.upper()}  ({i}/{len(words)})")
            else:
                cv2.imshow(window, card([(f"no reference video: {w}", 1.0, (0, 0, 255))]))
                cv2.waitKey(1500)
        cv2.imshow(window, card([(header, 1.0, (0, 255, 255)),
                                 ("  ->  ".join(x.upper() for x in words), 1.3, (255, 255, 255)),
                                 ("SPACE = watch again", 0.9, (200, 200, 200)),
                                 ("ENTER = start", 0.9, (0, 255, 0)),
                                 ("q = quit", 0.9, (0, 0, 255))]))
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (13, 10):
                cv2.destroyWindow(window); cv2.waitKey(1)
                return "go"
            if k in (ord("q"), 27):
                cv2.destroyWindow(window); cv2.waitKey(1)
                return "quit"
            if k == ord(" "):
                break


def practice():
    print("練習階段（不記錄、不算 X7）：每個詞看完參考影片後，照著比 3～5 次。")
    print("視窗裡：空白鍵 = 重看，Enter = 下一個詞，q = 結束練習\n")
    for i, w in enumerate(PRACTICE_WORDS, 1):
        print(f"  {i}/{len(PRACTICE_WORDS)}  {w.upper()}")
        if show_refs([w], f"practice {i}/{len(PRACTICE_WORDS)}") == "quit":
            break
    print("\n練習結束。準備好就執行：python scripts/x7_run.py")


def append_note(row):
    path = OUT / "notes.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(n, sentence, steps, camera, redo_tag=""):
    print("\n" + "=" * 64)
    print(f"第 {n:02d} 次 / 20    句子：{sentence}    模式：{'一步' if steps == 1 else '兩步'}（--steps {steps}）")
    print("=" * 64)
    print(MODE[steps])
    print(COMMON)
    print(f"\n要比的詞（依序）：{'  →  '.join(sentence.split())}")
    print("先看參考影片（視窗裡：空白鍵 重看、Enter 開 demo、q 結束）……")
    if show_refs(words_of(sentence), f"run {n:02d}/20  {'ONE-step' if steps == 1 else 'TWO-step'}") == "quit":
        return "quit"
    cmd = demo_cmd(n, sentence, steps, camera)
    print("\n開 demo：" + " ".join(c if " " not in c else f'"{c}"' for c in cmd[1:]))
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    sent = last_send(log_path(n, steps))
    target = " ".join(words_of(sentence))
    if sent is None:
        print(f"\n⚠ 記錄檔裡沒有送出（return code {rc}）。如果是當掉，之後用 --redo {n:02d} 重跑。")
    else:
        ok = sent[1].strip() == target
        print(f"\n送出：{sent[1] or '(空)'}  →  {'✓ 與目標相同' if ok else '✗ 與目標不同（目標 ' + target + '）'}")
        print(f"句子：{sent[0]}")
    note = input("有沒有特別狀況（沒做卻觸發、做了沒反應等）？直接 Enter = 沒有：").strip()
    append_note(dict(run=f"{n:02d}", sentence=sentence, steps=steps, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                     seconds=round(time.time() - t0, 1), returncode=rc, sent=("" if sent is None else sent[1]),
                     redo=redo_tag, note=note))
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="1")
    ap.add_argument("--practice", action="store_true", help="練習階段：只看參考影片，不開 demo、不記錄")
    ap.add_argument("--dry-run", action="store_true", help="只列出指令與進度")
    ap.add_argument("--redo", type=int, help="重跑這一次（舊記錄檔改名保留）")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    if a.practice:
        return practice()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.redo:
        n, sentence, steps = next(r for r in SCHEDULE if r[0] == a.redo)
        old = log_path(n, steps)
        tag = ""
        if old.exists():
            k = 1
            while (OUT / f"run{n:02d}_step{steps}_aborted{k}.csv").exists():
                k += 1
            old.rename(OUT / f"run{n:02d}_step{steps}_aborted{k}.csv")
            tag = f"aborted{k}"
            print(f"舊檔改名為 run{n:02d}_step{steps}_aborted{k}.csv")
        run_one(n, sentence, steps, a.camera, redo_tag=tag or "redo")
        return
    todo = [r for r in SCHEDULE if not log_path(r[0], r[2]).exists()]
    print(f"X7：已完成 {20 - len(todo)}/20" + ("" if todo else "，全部完成"))
    if a.dry_run:
        for n, s, k in SCHEDULE:
            cmd = demo_cmd(n, s, k, a.camera, "python")
            cmd[1] = "scripts/demo.py"
            print(("✓ " if log_path(n, k).exists() else "  ") + " ".join(c if " " not in c else f'"{c}"' for c in cmd))
        return
    if not todo:
        print("同步：rsync -av outputs/x7 at:cv_project/outputs/")
        return
    for n, sentence, steps in todo:
        if run_one(n, sentence, steps, a.camera) == "quit":
            print("已暫停；下次執行會從還沒做的那一次開始。")
            return
        left = sum(not log_path(r[0], r[2]).exists() for r in SCHEDULE)
        if left and input(f"\n還剩 {left} 次。Enter = 下一次，q = 先停：").strip().lower() == "q":
            print("已暫停；下次執行會從還沒做的那一次開始。")
            return
    print("\n20 次都做完了。同步：rsync -av outputs/x7 at:cv_project/outputs/")


if __name__ == "__main__":
    main()
