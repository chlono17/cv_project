"""即時擷取的共用元件（錄製工具與 demo 共用，README §3.3）。

- LiveCapture：開攝影機、每幀跑 Extractor（未鏡像的原始畫面送進 MediaPipe，與 WLASL 一致）
- Segment：空白鍵開始／結束之間的一段；kp() 回傳與 data/keypoints/*.npz 相同格式的 dict，可直接給 preprocess()
- save_segment：存 .npz（關鍵點）與 .mp4（原始畫面）
- draw_preview：鏡像預覽並畫手部骨架；play_reference：在同一個視窗播放參考影片
需要有畫面的 OpenCV（opencv-python，不是 headless 版）。
"""
import time

import cv2
import numpy as np

from .keypoints import Extractor

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
COLORS = {0: (0, 200, 255), 1: (255, 120, 0)}  # BGR：slot 0 = MediaPipe Left、slot 1 = Right


class LiveCapture:
    def __init__(self, camera="0", width=1280, height=720):
        self.cap = cv2.VideoCapture(int(camera) if str(camera).isdigit() else camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ex = Extractor()
        self.t0 = time.monotonic()

    def read(self):
        """回傳 (frame, hands, hand_score, pose)；讀不到畫面時回傳 None。"""
        ok, frame = self.cap.read()
        if not ok:
            return None
        hands, score, pose = self.ex.process_frame(frame, (time.monotonic() - self.t0) * 1000)
        return frame, hands, score, pose

    def close(self):
        self.cap.release()
        self.ex.close()


class Segment:
    def __init__(self):
        self.frames, self.hands, self.score, self.pose = [], [], [], []
        self.t = time.monotonic()

    def add(self, frame, hands, score, pose, keep_frame=True):
        if keep_frame:
            self.frames.append(frame.copy())
        self.hands.append(hands); self.score.append(score); self.pose.append(pose)

    def __len__(self):
        return len(self.hands)

    def seconds(self):
        return time.monotonic() - self.t

    def kp(self, size):
        """size = (寬, 高)。格式與 keypoints.Extractor.process_video() 相同。"""
        return dict(hands=np.stack(self.hands), hand_score=np.stack(self.score), pose=np.stack(self.pose),
                    fps=np.float32(len(self) / max(self.seconds(), 1e-6)), size=np.array(size, np.float32))

    def hand_detect_rate(self):
        return float((~np.isnan(np.stack(self.hands)[:, :, 0, 0])).any(1).mean())


def save_segment(stem, seg):
    h, w = seg.frames[0].shape[:2]
    kp = seg.kp((w, h))
    vw = cv2.VideoWriter(str(stem.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), float(kp["fps"]), (w, h))
    for f in seg.frames:
        vw.write(f)
    vw.release()
    np.savez_compressed(stem.with_suffix(".npz"), **kp)
    return kp


def draw_preview(frame, hands, lines=(), rec=False):
    """鏡像後的預覽畫面（只有顯示鏡像，送進 MediaPipe 的仍是原始畫面）。"""
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]
    for s, col in COLORS.items():
        if np.isnan(hands[s, 0, 0]):
            continue
        pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in hands[s]]
        for a, b in HAND_EDGES:
            cv2.line(view, pts[a], pts[b], col, 2)
    for k, text in enumerate(lines):
        cv2.putText(view, text, (20, 40 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9 if k == 0 else 0.6,
                    (0, 0, 255) if (rec and k == 0) else (0, 200, 0) if k == 0 else (255, 255, 255), 2 if k == 0 else 1)
    if rec:
        cv2.circle(view, (w - 30, 30), 12, (0, 0, 255), -1)
    return view


POSE_ARM_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]  # 肩膀、手肘、手腕；不畫臉


def draw_skeleton_view(frame, hands, pose, bg=(40, 40, 40)):
    """--skeleton-only：不顯示攝影機畫面（沒有臉），只在純色背景上畫鏡像後的上半身骨架與雙手 21 點。
    只改顯示；送進 MediaPipe 和模型的仍是原始畫面。"""
    h, w = frame.shape[:2]
    view = np.empty((h, w, 3), np.uint8)
    view[:] = bg
    if pose is not None and not np.isnan(pose[11, 0]):
        pts = {i: (int((1 - pose[i, 0]) * w), int(pose[i, 1] * h)) for i in range(11, 17) if not np.isnan(pose[i, 0])}
        for a, b in POSE_ARM_EDGES:
            if a in pts and b in pts:
                cv2.line(view, pts[a], pts[b], (200, 200, 200), 3)
        for q in pts.values():
            cv2.circle(view, q, 5, (200, 200, 200), -1)
    for s, col in COLORS.items():
        if np.isnan(hands[s, 0, 0]):
            continue
        pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in hands[s]]
        for a, b in HAND_EDGES:
            cv2.line(view, pts[a], pts[b], col, 2)
        for q in pts:
            cv2.circle(view, q, 3, (255, 255, 255), -1)
    return view


def play_reference(path, window, title, max_w=960):
    """在 window 播放參考影片一次（鏡像，方便照著比）；播放中按任意鍵可跳過。"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.flip(f, 1)
        if f.shape[1] > max_w:
            f = cv2.resize(f, (max_w, int(f.shape[0] * max_w / f.shape[1])))
        cv2.putText(f, f"reference: {title}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow(window, f)
        if cv2.waitKey(int(1000 / fps)) & 0xFF != 255:
            break
    cap.release()


class RecordingCapture:
    """錄製用：背景執行緒以鏡頭原本的幀率讀取，錄製中每一幀都直接寫進影片（不經過 MediaPipe）；
    主執行緒只拿最新的一幀跑 MediaPipe 畫預覽（跑不及就跳幀）。關鍵點之後再從存下的影片離線抽。"""

    def __init__(self, camera="0", width=1280, height=720):
        import threading
        self.cap = cv2.VideoCapture(int(camera) if str(camera).isdigit() else camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.nominal_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.lock, self.latest, self.writer, self.stamps = threading.Lock(), None, None, None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.005); continue
            t = time.monotonic()
            with self.lock:
                self.latest = (f, t)
                if self.writer is not None:
                    self.writer.write(f); self.stamps.append(t)

    def latest_frame(self, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.lock:
                if self.latest is not None:
                    return self.latest
            time.sleep(0.01)
        return None

    def start(self, path):
        """開始把每一幀寫到 path（.mp4）；影片標頭用鏡頭回報的幀率，實際時間戳另外回傳。"""
        f, _ = self.latest_frame()
        h, w = f.shape[:2]
        with self.lock:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.nominal_fps, (w, h))
            self.stamps = []

    def stop(self):
        """停止錄製，回傳每一幀的時間戳（秒）。"""
        with self.lock:
            w, st, self.writer, self.stamps = self.writer, self.stamps, None, None
        if w is not None:
            w.release()
        return st or []

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        self.stop()
        self.cap.release()
