"""v2-B 人工標註小工具（本機用，需要有視窗的 OpenCV；不連網、不上傳）。

標 outputs/yolo_eval/annotate/frames.csv 的 200 幀（掉幀、快速、模糊、正常各 50）：每隻看得到的手，先點手腕、再點中指根部（MCP）。
用來之後檢查 MediaPipe 與 YOLO 誰說得對（手在不在、手腕位置），標註時看不到任何模型的結果。
  python scripts/annotate_hands.py [--dir outputs/yolo_eval/annotate]
按鍵：左鍵 = 依序點「手腕、中指根部」（兩點一隻手）；u = 復原上一點；Enter／n = 存檔換下一張；
      0 = 這張看不到任何手（直接存）；x = 看不清楚、無法判斷（存成 unsure）；b = 回上一張；q = 離開（已標的都已存）
結果：<dir>/annotations.csv（image, status, hand, wrist_x, wrist_y, mcp_x, mcp_y；座標為原圖像素），可中斷後續標。
"""
import argparse
import csv
from pathlib import Path

import cv2

FIELDS = ["image", "status", "hand", "wrist_x", "wrist_y", "mcp_x", "mcp_y"]


def load_done(f):
    done = {}
    if f.exists():
        for r in csv.DictReader(open(f)):
            done.setdefault(r["image"], []).append(r)
    return done


def save_all(f, done):
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for rows in done.values():
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/yolo_eval/annotate")
    ap.add_argument("--scale", type=float, default=2.0, help="顯示放大倍數（WLASL 影片多為小解析度）")
    a = ap.parse_args()
    d = Path(a.dir)
    images = [r["image"] for r in csv.DictReader(open(d / "frames.csv"))]
    out = d / "annotations.csv"
    done = load_done(out)
    i = next((k for k, im in enumerate(images) if im not in done), len(images))
    pts = []
    win = "annotate (wrist, then middle MCP; Enter=save, 0=no hand, x=unsure, u=undo, b=back, q=quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda e, x, y, f, p: pts.append((x / a.scale, y / a.scale)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while 0 <= i < len(images):
        img = cv2.imread(str(d / "frames" / images[i]))
        while True:
            show = cv2.resize(img, None, fx=a.scale, fy=a.scale)
            for k, (x, y) in enumerate(pts):
                color = (0, 0, 255) if k % 2 == 0 else (255, 160, 0)
                cv2.circle(show, (int(x * a.scale), int(y * a.scale)), 5, color, -1)
                if k % 2 == 1:
                    px, py = pts[k - 1]
                    cv2.line(show, (int(px * a.scale), int(py * a.scale)), (int(x * a.scale), int(y * a.scale)), (0, 255, 0), 1)
            cv2.putText(show, f"{i + 1}/{len(images)}  hands={len(pts) // 2}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(win, show)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("u") and pts:
                pts.pop()
            elif key in (13, ord("n")):
                if len(pts) % 2:
                    continue  # 手腕點了但中指根部還沒點
                hands = [pts[k:k + 2] for k in range(0, len(pts), 2)]
                done[images[i]] = [dict(image=images[i], status="hands" if hands else "no_hand", hand=h,
                                        wrist_x=round(w[0], 1), wrist_y=round(w[1], 1), mcp_x=round(m[0], 1), mcp_y=round(m[1], 1))
                                   for h, (w, m) in enumerate(hands)] or [dict(image=images[i], status="no_hand", hand="")]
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
                return
        save_all(out, done)
        pts.clear()
        i = max(i + 1, 0)
    save_all(out, done)
    print(f"完成：{len(done)}/{len(images)} 張，存在 {out}")


if __name__ == "__main__":
    main()
