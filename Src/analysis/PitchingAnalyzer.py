from collections import deque

import numpy as np
from Src.analysis.pitch_hand import pitch_joints


class PitchingAnalyzer:
    """Live pitch trigger on the side camera: knee lift → arm up in a stride → arm down.

    Thresholds are fractions of the lead-leg length L (hip–knee + knee–ankle, median of
    recent frames), like the replay event rules, so they hold at any camera distance.
    Live poses arrive at a few tens of frames per second at best, so "arm above the
    neck" and "feet in a stride" are remembered once seen during the knee lift instead
    of having to fall on the same sampled frame.
    """
    KNEE_UP = 0.2        # lead knee within 0.2 L below the pivot hip → knee lift
    STRIDE = 0.55        # ankles more than 0.55 L apart horizontally (as in pitch_events)
    ARM_DOWN = 0.08      # throwing wrist below pivot hip − 0.08 L → arm down, pitch done
    LEG_HISTORY = 30     # frames of leg length kept for the median

    def __init__(self, hand='right', log=True):
        self.hand = hand
        self.log = log  # print the state changes (the 2D tab's own trigger, which starts recordings)
        self.state = "IDLE"
        self.is_active = False
        self.frame_count = 0  # 帧计数器
        self.init_frames = 10  # 開始偵測前先略過的幀數（讓追蹤先鎖定投手）
        self.follow_frame_count = 0  # 帧计数器
        self.follow_frames = 5  # 後續帧数
        self.legs = deque(maxlen=self.LEG_HISTORY)
        self.arm_up = self.striding = False

    def set_hand(self, hand):
        pitch_joints(hand)
        if hand != self.hand:
            self.hand = hand
            self.reset()

    def _leg_length(self, points, joints):
        """Median lead-leg length over recent frames; None until one is seen."""
        leg = points[[joints.hip, joints.knee, joints.ankle]]
        if np.isfinite(leg[:, :3]).all() and (leg[:, 2] >= .6).all():
            length = (np.linalg.norm(leg[0, :2] - leg[1, :2]) + np.linalg.norm(leg[1, :2] - leg[2, :2]))
            if length > 1:
                self.legs.append(length)
        return float(np.median(self.legs)) if self.legs else None

    def process(self, keypoints):
        """
        輸入：PoseEstimater 輸出的 keypoints (26, 4)
        輸出：action_signal ("START" 抬腿、"PITCHED" 手落下＝投完、"STOP" 回到待機, None)
        """
        if keypoints is None:
            return None

        # 初始化缓冲期：跳过前10帧
        if self.frame_count < self.init_frames:
            self.frame_count += 1
            return None

        joints = pitch_joints(self.hand)
        points = np.asarray(keypoints, dtype=float)
        if points.ndim != 2 or points.shape[0] < 26 or points.shape[1] < 3:
            return None
        leg = self._leg_length(points, joints)
        if leg is None:
            return None
        required = {'IDLE': [joints.knee, joints.rear_hip],
                    'KNEEUP': [joints.wrist, 18, joints.ankle, joints.rear_ankle],
                    'DELIVERY': [joints.wrist, joints.rear_hip]}.get(self.state, [])
        if required and (not np.isfinite(points[required, :3]).all()
                         or (points[required, 2] < .6).any()):
            return None
        wrist_y = points[joints.wrist, 1]
        hip_y = points[joints.rear_hip, 1]

        signal = None

        # 狀態機切換邏輯
        if self.state == "IDLE":
            # 偵測抬腿 (膝蓋向上移動，y 值變小)
            if points[joints.knee, 1] < hip_y + self.KNEE_UP * leg:
                self.state = "KNEEUP"
                self.is_active = True
                self.arm_up = self.striding = False
                signal = "START"
                if self.log:
                    print("[Action] 偵測到抬腿，開始錄影...")

        elif self.state == "KNEEUP":
            # 手舉過脖子、雙腳跨開：兩者都出現過就進入投球階段（不必剛好在同一張畫面）
            self.arm_up |= bool(wrist_y < points[18, 1])
            self.striding |= bool(abs(points[joints.ankle, 0] - points[joints.rear_ankle, 0]) > self.STRIDE * leg)
            if self.arm_up and self.striding:
                self.state = "DELIVERY"

        elif self.state == "DELIVERY":
            # 偵測到手部落下，動作結束
            if wrist_y > hip_y - self.ARM_DOWN * leg:
                self.state = "FOLLOW"
                self.follow_frame_count = 0
                # 放球剛過（約 0.3 秒）：錄影由這裡觸發，往回取整個投球動作
                signal = "PITCHED"
                if self.log:
                    print("[Action] 偵測到手部落下，投球完成，往回取影片...")

        elif self.state == "FOLLOW":
            self.follow_frame_count += 1
            if self.follow_frame_count >= self.follow_frames:
                self.state = "IDLE"
                self.is_active = False
                signal = "STOP"
                if self.log:
                    print("[Action] 投球結束，準備存檔回傳。")
                self.follow_frame_count = 0

        return signal

    def reset(self):
        self.state = "IDLE"
        self.is_active = False
        self.frame_count = 0  # 重置帧计数器
        self.follow_frame_count = 0  # 重置後續帧计数器
        self.legs.clear()
        self.arm_up = self.striding = False
