"""v2-B 人工標註小工具（筆電用；只需要 Python 3 與 opencv-python（會一起裝 numpy），不連網、不上傳）。

200 幀（掉幀、快速、模糊、正常各 50）要人工標出「手在哪裡」，之後在伺服器用 scripts/yolo_gt_eval.py 算真值版指標，
檢查 MediaPipe 與 YOLO 誰說得對。**盲標**：圖檔改成匿名編號、順序打亂，標的時候看不出是哪一類、也看不到任何模型的結果；
對照表（key.csv）只留在伺服器。

伺服器（打包，只做一次）：
  python scripts/annotate_hands.py --pack      # outputs/yolo_eval/annotate/ → outputs/yolo_eval/annotation/（images/、frames_blind.csv）
筆電（標註）：
  python scripts/annotate_hands.py             # 預設讀 outputs/yolo_eval/annotation/
每張圖：每隻要標的手，先點「手腕」（紅點）、再點「中指根部」（藍點），兩點一隻手；
  Enter／n = 存檔換下一張　0 = 這張沒有要標的手　x = 整張無法判斷　u = 復原上一點　b = 回上一張　q = 離開
標註標準（2026-12-15 標註開始前記錄，STATUS.md「v2-B 人工標註」；每張圖都用同一套標準，不因為類別或位置挑圖）：
  - 只標比手語者的手
  - 看得出是手、大概在哪就標（含動作拖影、部分遮擋）
  - 手掌一半以上在畫面內就標；看不到的點標在推測的位置，或最近的畫面邊緣
  - 只露出指尖、或完全看不到的手不標
  - 手腕 = 手掌與前臂交界的中點；中指根部 = 中指的掌指關節
  - 整張無法判斷才按 x；單張超過 30 秒還無法決定就按 x
結果：<dir>/annotations.csv（image, status, hand, wrist_x, wrist_y, mcp_x, mcp_y；座標為原圖像素），隨時可中斷、下次接著標。
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

FIELDS = ["image", "status", "hand", "wrist_x", "wrist_y", "mcp_x", "mcp_y"]
RULES = __doc__.split("標註標準")[1].split("結果：")[0].strip()  # 啟動時印出標註標準
SRC = Path("outputs/yolo_eval/annotate")      # 伺服器：yolo_mediapipe.py --annot 的輸出（含分類，不給標註者看）
DST = Path("outputs/yolo_eval/annotation")    # 打包後要同步到筆電的資料夾
MAX_W, MAX_H = 1280, 760                      # 顯示視窗上限（原圖從 288×192 到 1920×1080 都有）


def pack(src=SRC, dst=DST, seed=0):
    """把 200 張圖改成匿名編號、打亂順序；對照表 key.csv 留在 src（伺服器），不放進 dst。"""
    rows = list(csv.DictReader(open(src / "frames.csv")))
    random.Random(seed).shuffle(rows)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    key, blind = [], []
    for i, r in enumerate(rows, 1):
        name = f"a{i:03d}.png"
        shutil.copy(src / "frames" / r["image"], dst / "images" / name)
        key.append(dict(image=name, video_id=r["video_id"], frame=r["frame"], category=r["category"], original=r["image"]))
        blind.append(dict(order=i, image=name))
    for path, data in [(src / "key.csv", key), (dst / "frames_blind.csv", blind)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f"打包 {len(rows)} 張 → {dst}（對照表 {src / 'key.csv'} 只留在伺服器）")


def load_done(f):
    done = {}
    if f.exists():
        for r in csv.DictReader(open(f)):
            done.setdefault(r["image"], []).append(r)
    return done


def save_all(f, done):
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for rows in done.values():
            w.writerows(rows)
    tmp.replace(f)


def annotate(d):
    import cv2
    images = [r["image"] for r in csv.DictReader(open(d / "frames_blind.csv"))]
    out = d / "annotations.csv"
    done = load_done(out)
    i = next((k for k, im in enumerate(images) if im not in done), len(images))
    pts, view = [], {"scale": 1.0}
    win = "annotate hands"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda e, x, y, f, p: pts.append((x / view["scale"], y / view["scale"]))
                         if e == cv2.EVENT_LBUTTONDOWN else None)
    print(RULES)
    print(f"已標 {len(done)}/{len(images)}，從第 {i + 1} 張開始")
    while 0 <= i < len(images):
        img = cv2.imread(str(d / "images" / images[i]))
        h, w = img.shape[:2]
        view["scale"] = min(MAX_W / w, MAX_H / h, 3.0)
        while True:
            s = view["scale"]
            show = cv2.resize(img, (int(w * s), int(h * s)))
            for k, (x, y) in enumerate(pts):
                color = (0, 0, 255) if k % 2 == 0 else (255, 120, 0)
                cv2.circle(show, (int(x * s), int(y * s)), 5, color, -1)
                if k % 2 == 1:
                    px, py = pts[k - 1]
                    cv2.line(show, (int(px * s), int(py * s)), (int(x * s), int(y * s)), (0, 255, 0), 1)
            nxt = "wrist" if len(pts) % 2 == 0 else "middle-finger base"
            for txt, y0, col in [(f"{i + 1}/{len(images)}  hands={len(pts) // 2}  next click: {nxt}", 24, (255, 255, 255)),
                                 ("Enter=save  0=no hand  x=unsure  u=undo  b=back  q=quit", 48, (0, 255, 255))]:
                cv2.putText(show, txt, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(show, txt, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
            cv2.imshow(win, show)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("u") and pts:
                pts.pop()
            elif key in (13, 10, ord("n")):
                if len(pts) % 2:
                    continue  # 點了手腕、還沒點中指根部
                hands = [pts[k:k + 2] for k in range(0, len(pts), 2)]
                done[images[i]] = [dict(image=images[i], status="hands", hand=n, wrist_x=round(a[0], 1), wrist_y=round(a[1], 1),
                                        mcp_x=round(b[0], 1), mcp_y=round(b[1], 1)) for n, (a, b) in enumerate(hands)] \
                    or [dict(image=images[i], status="no_hand", hand="")]
                break
            elif key == ord("0"):
                done[images[i]] = [dict(image=images[i], status="no_hand", hand="")]
                break
            elif key == ord("x"):
                done[images[i]] = [dict(image=images[i], status="unsure", hand="")]
                break
            elif key == ord("b"):
                i -= 2
                break
            elif key == ord("q"):
                save_all(out, done)
                cv2.destroyAllWindows()
                print(f"已存：{len(done)}/{len(images)} 張（{out}）")
                return
        save_all(out, done)
        pts.clear()
        i = max(i + 1, 0)
    save_all(out, done)
    cv2.destroyAllWindows()
    print(f"完成：{len(done)}/{len(images)} 張，存在 {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(DST))
    ap.add_argument("--pack", action="store_true", help="伺服器：打包成盲標版本")
    a = ap.parse_args()
    if a.pack:
        pack()
    else:
        annotate(Path(a.dir))


if __name__ == "__main__":
    main()
