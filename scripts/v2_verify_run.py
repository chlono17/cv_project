"""v2 webcam 驗證的引導程式（筆電）。依 STATUS.md「v2 webcam 驗證：事先登記」；結構仿 scripts/x7_run.py。

  python scripts/v2_verify_run.py --dry-run        # 只列出詞、進度與指令，不開任何視窗
  python scripts/v2_verify_run.py --practice       # 練習 session：5 個練習詞 × 3 次（取景檢查、顯示前 5 名）→ 記錄座位 → 量筆電速度
  python scripts/v2_verify_run.py --practice --practice-session v2practice2   # 調整座位後再練一輪（另存資料夾，不覆蓋第一輪）
  python scripts/v2_verify_run.py --position       # 只重新記錄座位（文字描述，不能空白）
  python scripts/v2_verify_run.py --review         # 最終 session 前：逐支看正式詞的參考影片，決定要不要換（看不到辨識結果）
  python scripts/v2_verify_run.py --decide all     # 最終 session 前：用 6 個模型（all）或 seed 0 的 2 個（seed0），依練習 session 的速度決定
  python scripts/v2_verify_run.py                  # 最終 session：50 詞 × 3 次（不顯示辨識結果）；可中途 q 停，下次從沒錄完的詞接著做
  python scripts/v2_verify_run.py --redo bedroom   # 某個詞要重錄（當掉、按錯）：舊檔移到 aborted/ 保留，備註會記下
  python scripts/v2_verify_run.py --bench          # 只量筆電速度
  python scripts/v2_verify_run.py --self-check     # 同步後檢查：v2 模型 sha256、65 支參考影片、攝影機、MediaPipe、v2 推論（用練習詞，不碰正式詞）

每個詞：先播參考影片（空白鍵重看、Enter 開始、q 停）→ 錄製程式裡先練習（不錄，Enter 結束）→ 正式比 3 次（每次前都播參考影片，同 session A/B）。
錄製程式：scripts/webcam_record.py --model-set v2 --words <詞> --reps 3 --practice-first（練習 session 另加 --edge-check --show-pred）。
已錄完 3 次的詞會跳過（不覆蓋）。檔案：data/webcam/<signer>/sessionv2practice/、sessionv2final/；記錄：outputs/v2_verify/。
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v2_verify"
WORDS = ROOT / "docs/v2_verify_words.csv"
REF = ROOT / "data/reference_v2"
REPS = 3
SPEED_LIMIT_MS = 200


def read_csv(path):
    return list(csv.DictReader(open(path, newline=""))) if Path(path).exists() else []


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def words_by_role(role):
    rows = [r for r in read_csv(WORDS) if r["role"] == role]
    key = (lambda r: float(r["session_order"])) if role in ("formal", "practice") else (lambda r: int(r["draw"]))
    return [r["gloss"] for r in sorted(rows, key=key)]


def final_words():
    """最終 session 的詞（依 session 順序）：有 --review 的結果就用替換後的清單，否則是原本的 50 個正式詞。"""
    rows = read_csv(OUT / "final_words.csv")
    return [r["gloss"] for r in rows] if rows else words_by_role("formal")


def session_dir(signer, session):
    return ROOT / f"data/webcam/{signer}/session{session}"


def n_done(signer, session, w):
    return sum((session_dir(signer, session) / f"{w}_{r}.mp4").exists() for r in range(1, REPS + 1))


def record_cmd(w, signer, session, camera, practice, models="all", python=sys.executable):
    cmd = [python, str(ROOT / "scripts/webcam_record.py"), "--model-set", "v2", "--signer", signer, "--session", session,
           "--words", w, "--reps", str(REPS), "--practice-first", "--camera", str(camera)]
    if practice:
        cmd += ["--edge-check", "--show-pred", "--v2-models", models]
    return cmd


def show_ref(w, header, window="v2 reference"):
    """播參考影片；回傳 'go'（Enter）、'quit'（q）或 ('problem')（x，只在 --review）。空白鍵 = 重看。"""
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from aslcv.live import play_reference
    while True:
        if (REF / f"{w}.mp4").exists():
            play_reference(REF / f"{w}.mp4", window, w.upper())
        img = np.zeros((480, 960, 3), np.uint8)
        for k, (t, sc, col) in enumerate([(header, 0.9, (0, 255, 255)), (w.upper(), 1.6, (255, 255, 255)),
                                          ("SPACE = watch again", 0.8, (200, 200, 200)), ("ENTER = OK / start", 0.8, (0, 255, 0)),
                                          ("x = problem (review only)   q = quit", 0.8, (0, 0, 255))]):
            cv2.putText(img, t, (40, 80 + 70 * k), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
        cv2.imshow(window, img)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (13, 10, ord("x"), ord("q"), 27):
                cv2.destroyWindow(window); cv2.waitKey(1)
                return {13: "go", 10: "go", ord("x"): "problem"}.get(k, "quit")
            if k == ord(" "):
                break


def run_word(w, i, n, signer, session, camera, practice, models="all", redo_tag=""):
    print("\n" + "=" * 64)
    print(f"{'練習' if practice else '正式'} {i}/{n}：{w.upper()}（已錄 {n_done(signer, session, w)}/{REPS}）")
    print("=" * 64)
    print("  1. 看參考影片（空白鍵重看，Enter 開始，q 停）")
    print("  2. 錄製視窗：先練習幾次（不錄），準備好按 Enter")
    print(f"  3. 正式比 {REPS} 次：每次先播參考影片 → 空白鍵開始 → 比 → 空白鍵結束")
    if practice:
        print("  ※ 練習 session：預覽畫出邊界，手碰到邊緣框會變紅；每段存檔後顯示手貼邊的比例與前 5 名")
    else:
        print("  ※ 最終 session：不顯示辨識結果；r 只用在按錯鍵、人沒入鏡")
    if show_ref(w, f"{'practice' if practice else 'final'} {i}/{n}") == "quit":
        return "quit"
    t0 = time.time()
    rc = subprocess.run(record_cmd(w, signer, session, camera, practice, models), cwd=ROOT).returncode
    done = n_done(signer, session, w)
    note = input(f"\n{w.upper()}：已錄 {done}/{REPS}。有沒有特別狀況？直接 Enter = 沒有：").strip()
    append_csv(OUT / f"notes_{session}.csv", dict(word=w, time=time.strftime("%F %T"), seconds=round(time.time() - t0, 1),
                                                  returncode=rc, n_done=done, redo=redo_tag, note=note))
    return "ok"


def bench(models="all"):
    """筆電速度：每詞分類時間（前處理 + 模型，不含 MediaPipe），每支參考影片的關鍵點跑 20 次取中位數。"""
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from aslcv.v2 import SEED0, load_v2, predict_kp
    m = load_v2(SEED0 if models == "seed0" else None)
    ts = []
    for f in sorted(REF.glob("*.npz")):
        kp = dict(np.load(f))
        predict_kp(m, kp)  # 暖機
        for _ in range(20):
            t = time.perf_counter(); predict_kp(m, kp); ts.append((time.perf_counter() - t) * 1000)
    med = float(np.median(ts))
    import platform
    row = dict(time=time.strftime("%F %T"), machine=platform.machine(), system=platform.platform(), models=models, n_models=len(m),
               n_refs=len(list(REF.glob("*.npz"))), median_ms=round(med, 1), p90_ms=round(float(np.percentile(ts, 90)), 1))
    append_csv(OUT / "laptop_speed.csv", row)
    print(f"每詞分類時間中位數 {med:.1f} ms（{len(m)} 個模型，{row['n_refs']} 支參考影片 × 20 次）→ "
          + ("≤ 200 ms，用 6 個模型即可" if med <= SPEED_LIMIT_MS else "超過 200 ms：最終 session 前請決定是否改用 seed 0 的 2 個模型"))
    return med


def record_position(session):
    while True:
        desc = input("  例如「椅背離桌緣 60 cm、筆電螢幕往前壓到約 100 度、眼睛到鏡頭約 90 cm，畫面下緣到腰」：").strip()
        if desc:
            break
        print("  不能空白：最終 session 要照這個描述坐回同一個位置")
    append_csv(OUT / "position.csv", dict(time=time.strftime("%F %T"), session=session, event="record", position=desc))


def practice(signer, camera, session="v2practice"):
    words = words_by_role("practice")
    print("練習 session（不計分）：確認流程、工具與取景；做完會請你記錄座位，最後量筆電速度。")
    print("取景：比的時候雙手要一直在畫面內（框不能變紅）；常變紅就把椅子往後移、或調整螢幕角度，再比一次。\n")
    for i, w in enumerate(words, 1):
        if n_done(signer, session, w) >= REPS:
            print(f"{w.upper()} 已錄完，跳過"); continue
        if run_word(w, i, len(words), signer, session, camera, practice=True) == "quit":
            print("已暫停；下次執行 --practice 會接著做。"); return
    print("\n請記錄現在的座位（最終 session 要坐在同一個位置）：")
    record_position(session)
    bench()
    print("\n練習完成。下一步：python scripts/v2_verify_run.py --review，再 --decide，最後正式開始。")


def review():
    if any(n_done(a, "v2final", w) for a in [ARGS.signer] for w in words_by_role("formal") + words_by_role("backup")):
        sys.exit("最終 session 已經開始錄了，依登記不能再替換")
    formal, backups = words_by_role("formal"), words_by_role("backup")
    print(f"逐支看 {len(formal)} 個正式詞的參考影片（看不到辨識結果）。Enter = 可以照著比；x = 有問題（之後在終端機寫原因）。")
    print("有問題的詞會依備用詞順序遞補，遞補的詞也要看過。\n")
    final, used = [], 0
    for i, w in enumerate(formal, 1):
        cand = w
        while True:
            r = show_ref(cand, f"review {i}/{len(formal)}")
            if r == "quit":
                print("中止；沒有存任何結果，下次重新開始 --review"); return
            if r == "go":
                final.append(dict(session_order=i, gloss=cand, original=w)); break
            reason = input(f"  {cand.upper()} 的問題（例如需要道具、動作在畫面外、影片看不清楚）：").strip()
            append_csv(OUT / "replacements.csv", dict(time=time.strftime("%F %T"), gloss=cand, original_slot=w, reason=reason))
            if used >= len(backups):
                print("  備用詞用完了，這個位置空著（依登記照實報告實際詞數）"); break
            cand, used = backups[used], used + 1
            print(f"  → 改用備用詞 {cand.upper()}")
    with open(OUT / "final_words.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_order", "gloss", "original"]); w.writeheader(); w.writerows(final)
    print(f"\n最終詞表 {len(final)} 個 → {OUT / 'final_words.csv'}（替換 {used} 個）")


def decide(models):
    append_csv(OUT / "decisions.csv", dict(time=time.strftime("%F %T"), item="v2_models", value=models,
                                           laptop_speed=(read_csv(OUT / "laptop_speed.csv") or [{}])[-1].get("median_ms", "")))
    print(f"已記錄：最終 session 與評估用 {'6 個模型' if models == 'all' else 'seed 0 的 2 個模型'}")


def final_checks():
    """最終 session 開始前必須完成的事（登記第 6 點）。回傳缺的項目。"""
    miss = []
    if not (OUT / "final_words.csv").exists():
        miss.append("--review（參考影片替換檢查）")
    if not [r for r in read_csv(OUT / "position.csv") if r["event"] == "record" and r["position"].strip()]:
        miss.append("--practice 或 --position（取景與座位記錄，描述不能空白）")
    if not read_csv(OUT / "decisions.csv"):
        miss.append("--decide all|seed0（筆電速度的決定）")
    return miss


def final(signer, camera):
    miss = final_checks()
    if miss:
        sys.exit("最終 session 開始前還沒做：" + "、".join(miss))
    pos = [r for r in read_csv(OUT / "position.csv") if r["event"] == "record" and r["position"].strip()][-1]
    print(f"練習 session 記錄的座位：{pos['position']}（{pos['time']}）")
    if input("現在坐在同一個位置嗎？y = 是：").strip().lower() != "y":
        sys.exit("請先回到記錄的位置（登記：最終 session 沿用同一個位置）")
    append_csv(OUT / "position.csv", dict(time=time.strftime("%F %T"), session="v2final", event="confirm", position=pos["position"]))
    words = final_words()
    todo = [w for w in words if n_done(signer, "v2final", w) < REPS]
    print(f"最終 session：已完成 {len(words) - len(todo)}/{len(words)} 詞；不顯示辨識結果。")
    for w in todo:
        i = words.index(w) + 1
        if run_word(w, i, len(words), signer, "v2final", camera, practice=False) == "quit":
            print("已暫停；下次執行會從還沒錄完的詞開始。"); return
        left = sum(n_done(signer, "v2final", x) < REPS for x in words)
        if left and input(f"\n還剩 {left} 詞。Enter = 下一個，q = 先停（休息）：").strip().lower() == "q":
            print("已暫停；下次執行會從還沒錄完的詞開始。"); return
    print("\n最終 session 完成。同步回伺服器（在筆電上執行）：")
    print(f"  rsync -av {ROOT}/data/webcam/{signer}/sessionv2final at:/home/chuyi/cv_project/data/webcam/{signer}/")
    print(f"  rsync -av {ROOT}/outputs/v2_verify at:/home/chuyi/cv_project/outputs/")


def redo(w, signer, camera):
    d = session_dir(signer, "v2final")
    old = [p for r in range(1, REPS + 1) for p in (d / f"{w}_{r}.mp4", d / f"{w}_{r}_ts.npy") if p.exists()]
    k = 1
    while (d / "aborted" / f"{w}_redo{k}").exists():
        k += 1
    if old:
        dst = d / "aborted" / f"{w}_redo{k}"
        dst.mkdir(parents=True)
        for p in old:
            p.rename(dst / p.name)
        print(f"舊檔移到 {dst}")
    words = final_words()
    run_word(w, words.index(w) + 1 if w in words else 0, len(words), signer, "v2final", camera, practice=False, redo_tag=f"redo{k}")


def self_check(camera):
    words = words_by_role("practice") + words_by_role("formal") + words_by_role("backup")  # 推論測試只用第一個（練習詞）
    cmd = [sys.executable, str(ROOT / "scripts/webcam_record.py"), "--self-check", "--model-set", "v2", "--camera", str(camera), "--words", *words]
    return subprocess.run(cmd, cwd=ROOT).returncode


def dry_run(signer, camera):
    print(f"詞表：{WORDS.relative_to(ROOT)}；參考影片：{REF.relative_to(ROOT)}（{len(list(REF.glob('*.mp4')))} 支）")
    print(f"最終 session 前的檢查：{'全部完成' if not final_checks() else '還沒做 ' + '、'.join(final_checks())}")
    for title, session, words, prac in [("練習", "v2practice", words_by_role("practice"), True),
                                        ("最終", "v2final", final_words(), False)]:
        done = sum(n_done(signer, session, w) >= REPS for w in words)
        print(f"\n== {title} session（{session}）：{done}/{len(words)} 詞完成")
        for i, w in enumerate(words, 1):
            ref = "" if (REF / f"{w}.mp4").exists() else "  ⚠ 沒有參考影片"
            cmd = record_cmd(w, signer, session, camera, prac, python="python")
            cmd[1] = "scripts/webcam_record.py"
            print(f"  {'✓' if n_done(signer, session, w) >= REPS else ' '} {i:2d} {w:12s} {n_done(signer, session, w)}/{REPS}{ref}   "
                  + (" ".join(cmd) if i == 1 else ""))


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", default="chuyi")
    ap.add_argument("--camera", default="1")
    ap.add_argument("--practice", action="store_true")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--decide", choices=["all", "seed0"])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo", help="重錄這個詞（最終 session）")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--practice-session", default="v2practice", help="練習 session 的資料夾名稱（調整座位後再練一輪用 v2practice2）")
    ap.add_argument("--position", action="store_true", help="只重新記錄座位")
    ARGS = a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.self_check:
        sys.exit(self_check(a.camera))
    if a.dry_run:
        dry_run(a.signer, a.camera)
    elif a.practice:
        if not a.practice_session.startswith("v2practice"):
            sys.exit("--practice-session 要以 v2practice 開頭（避免和最終 session 混在一起）")
        practice(a.signer, a.camera, a.practice_session)
    elif a.position:
        record_position("manual")
    elif a.review:
        review()
    elif a.decide:
        decide(a.decide)
    elif a.bench:
        bench()
    elif a.redo:
        redo(a.redo, a.signer, a.camera)
    else:
        final(a.signer, a.camera)


ARGS = None

if __name__ == "__main__":
    main()
