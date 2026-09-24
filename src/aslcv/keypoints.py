"""MediaPipe Tasks 關鍵點抽取（訓練與 demo 共用）。

每幀輸出：
  hands: (2, 21, 3)  slot 0 = MediaPipe 標為 "Left" 的手，slot 1 = "Right"；沒偵測到為 NaN
  hand_score: (2,)   handedness 信心，沒偵測到為 0
  pose: (33, 4)      x, y, z, visibility；沒偵測到為 NaN

注意：handedness 標籤依 MediaPipe 慣例（假設畫面為鏡像）。訓練影片與 webcam
必須用相同的鏡像設定，否則左右手會對調。
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[2]
HAND_MODEL = ROOT / "models/mediapipe/hand_landmarker.task"
POSE_MODEL = ROOT / "models/mediapipe/pose_landmarker_full.task"
SLOT = {"Left": 0, "Right": 1}


class Extractor:
    """VIDEO 模式的 Hand + Pose landmarker，可連續處理多支影片。"""

    def __init__(self):
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO))
        # VIDEO 模式要求時間戳嚴格遞增，跨影片也一樣
        self._last_ts = -1

    def process_frame(self, bgr, ts_ms):
        ts = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        hr = self.hand.detect_for_video(image, ts)
        pr = self.pose.detect_for_video(image, ts)

        hands = np.full((2, 21, 3), np.nan, np.float32)
        score = np.zeros(2, np.float32)
        for lms, cats in zip(hr.hand_landmarks, hr.handedness):
            s = SLOT[cats[0].category_name]
            if cats[0].score > score[s]:  # 兩隻手被標成同一邊時取信心高者
                hands[s] = [(p.x, p.y, p.z) for p in lms]
                score[s] = cats[0].score
        pose = np.full((33, 4), np.nan, np.float32)
        if pr.pose_landmarks:
            pose[:] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
        return hands, score, pose

    def process_video(self, path):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        base = self._last_ts + 1000
        hands, scores, poses = [], [], []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, s, p = self.process_frame(frame, base + i * 1000.0 / fps)
            hands.append(h); scores.append(s); poses.append(p)
            i += 1
        cap.release()
        return dict(
            hands=np.stack(hands) if hands else np.zeros((0, 2, 21, 3), np.float32),
            hand_score=np.stack(scores) if scores else np.zeros((0, 2), np.float32),
            pose=np.stack(poses) if poses else np.zeros((0, 33, 4), np.float32),
            fps=np.float32(fps), size=np.array([width, height], np.float32),
        )

    def close(self):
        self.hand.close()
        self.pose.close()
