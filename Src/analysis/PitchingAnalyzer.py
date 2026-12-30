from collections import deque
import time

import numpy as np
from Src.analysis.pitch_hand import pitch_joints


class PitchingAnalyzer:
    """Live pitch trigger on the side camera: knee lift → arm up in a stride → arm down.

    Thresholds are fractions of the lead-leg length L (hip–knee + knee–ankle, median of
    recent frames), like the replay event rules, so they hold at any camera distance.
    Live poses arrive at a few tens of frames per second at best, so "arm above the
    neck" and "feet in a stride" are remembered once seen during the knee lift instead
    of having to fall on the same sampled frame.

    A knee lift that is not followed by a pitch (stepping off the mound, a stretch) is
    forgotten once the knee has been down for KNEE_DOWN_SECONDS, so a stride and a glove
    raised for the return throw seconds later do not complete it into a false pitch.
    """
    KNEE_UP = 0.2        # lead knee within 0.2 L below the pivot hip → knee lift
    STRIDE = 0.55        # ankles more than 0.55 L apart horizontally (as in pitch_events)
    ARM_DOWN = 0.08      # throwing wrist below pivot hip − 0.08 L → arm down, pitch done
    LEG_HISTORY = 30     # frames of leg length kept for the median
    # From the lead knee coming down to the throwing arm coming down takes well under a second.
    # Seconds, not frames: live skeletons arrive at a GPU-dependent rate. A knee held up (a long
    # balance point) never times out: the clock runs only while the knee is seen down, not
    # while it is hidden.
    KNEE_DOWN_SECONDS = 2.0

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
        self._knee_down_for = 0.  # seconds the lead knee was seen down since its lift
        self._knee_down_at = None  # time of the previous frame, when that one showed it down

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

    def _knee_lifted(self, points, joints, leg):
        """None when the knee or the hip was not seen well enough to tell."""
        knee, hip = points[joints.knee], points[joints.rear_hip]
        if not np.isfinite([knee[1], knee[2], hip[1], hip[2]]).all() or min(knee[2], hip[2]) < .6:
            return None
        return bool(knee[1] < hip[1] + self.KNEE_UP * leg)

    def _restart_knee_clock(self):
        self._knee_down_for = 0.
        self._knee_down_at = None

    def _forget_knee_lift(self):
        self.state = "IDLE"
        self.is_active = False
        self.arm_up = self.striding = False
        self._restart_knee_clock()

    def process(self, keypoints, now=None):
        """
        輸入：PoseEstimater 輸出的 keypoints (26, 4)；now 是這一幀的時間（秒，預設 time.monotonic()）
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
        now = time.monotonic() if now is None else now
        if self.state in ("KNEEUP", "DELIVERY"):
            lifted = self._knee_lifted(points, joints, leg)
            if lifted:
                self._restart_knee_clock()
            elif lifted is None:
                self._knee_down_at = None  # the clock stands still
            else:
                if self._knee_down_at is not None:
                    self._knee_down_for += now - self._knee_down_at
                self._knee_down_at = now
            if self._knee_down_for > self.KNEE_DOWN_SECONDS:
                # 抬腿後很久都沒有投球（走下投手丘、伸展）：回到待機，這一幀照待機判斷
                self._forget_knee_lift()
                if self.log:
                    print("[Action] 抬腿後沒有投球，回到待機。")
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
            if self._knee_lifted(points, joints, leg):
                self.state = "KNEEUP"
                self.is_active = True
                self.arm_up = self.striding = False
                self._restart_knee_clock()
                signal = "START"
                if self.log:
                    print("[Action] 偵測到抬腿，開始錄影...")

        elif self.state == "KNEEUP":
            # 手舉過脖子、雙腳跨開：兩者都出現過就進入投球階段（不必剛好在同一張畫面）
            self.arm_up |= bool(wrist_y < points[18, 1])
            self.striding |= bool(abs(points[joints.ankle, 0] - points[joints.rear_ankle, 0]) > self.STRIDE * leg)
            if self.arm_up and self.striding:
                self.state = "DELIVERY"
                self._knee_down_for = 0.  # the arm gets the whole time to come down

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
        self._restart_knee_clock()
