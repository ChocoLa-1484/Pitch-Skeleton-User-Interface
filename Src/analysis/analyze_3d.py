import numpy as np
import pandas as pd
from Src.analysis.joint_speed import speed_at
from Src.analysis.pitch_hand import estimator_hand, pitch_joints
from Src.pose.detect_skeleton import PoseEstimater
from Src.UI_Control.viewers.triangulate_3d_viewer import Triangulate3DViewer

VALUE_NAMES = ('left_knee_3d', 'ankle_speed', 'ankle_speed_2d', 'ankle_x_diff', 'shoulder_angle',
               'wrist_speed', 'wrist_speed_2d', 'shoulder_hiple_angle')


class PoseAnalyzer:
    def __init__(self, pose_estimater:PoseEstimater, K_L, K_R, F):
        self.pose_estimater = pose_estimater
        self.viewer3D = Triangulate3DViewer(K_L, K_R, F)
        self.angle_dict = self.pose_estimater.joints['haple']['angle_dict']
        self.analyze_info = []
        self.analyze_df = pd.DataFrame()
        self.processed_frames = set()
        # 添加查询缓存，避免重复 DataFrame 查找
        self._frame_data_cache = {}
        self._pixels = {}       # frame -> the pitcher's keypoints, for the speeds on the picture

    def addAnalyzeInfo(self, frame_num: int, frame_L, frame_R):
        """Analyze information for each frame up to the current frame."""
        if frame_num in self.processed_frames:
            return
        # if self.pose_estimater.person_id is None:
        #     return pd.DataFrame()
        
        person_kpt = self.pose_estimater.getPersonDf(frame_num= frame_num, is_select= True,is_kpt=True)
        
        if person_kpt is None:
            return
        self._pixels[frame_num] = person_kpt
        self.viewer3D.add_2d_keypoints(frame_L, frame_R, frame_num= frame_num)
        info = self._frame_values(frame_num, person_kpt)

        self.processed_frames.add(frame_num)
        self.analyze_info.append(info)
        # 性能優化：使用 concat 而非重建整個 DataFrame
        if self.analyze_df.empty:
            self.analyze_df = pd.DataFrame([info])
        else:
            self.analyze_df = pd.concat([self.analyze_df, pd.DataFrame([info])], ignore_index=True)
            # 只在需要時排序（每10幀或查詢時）
            if len(self.analyze_df) % 10 == 0:
                self.analyze_df = self.analyze_df.sort_values(by='frame_number').reset_index(drop=True)

    def _frame_values(self, frame_num, person_kpt):
        # 手腕、肩外旋取投球手，膝、腳踝取前腳：右投為右手左腳，左投為左手右腳。
        # 欄位名稱沿用舊存檔，left_knee_3d 其實是前腳膝角（髖 → 膝 → 腳踝）
        hand = estimator_hand(self.pose_estimater)
        joints = pitch_joints(hand)
        return {
            'frame_number': frame_num,
            'angle': self._update_analyze_information(person_kpt),
            'left_knee_3d': self.joint_angle_3d(frame_num, joints.hip, joints.knee, joints.ankle),
            'ankle_speed': self.viewer3D.joint_speed(joints.ankle, frame_num),
            'ankle_speed_2d': self._pixel_speed(joints.ankle, frame_num),
            'ankle_x_diff': self.viewer3D.compute_ankle_x_diff(frame_num, left_idx=15, right_idx=16, absolute=False),
            'shoulder_angle': self.viewer3D.arm_cocking_angle(frame_num, hand),
            'wrist_speed': self.viewer3D.joint_speed(joints.wrist, frame_num),
            'wrist_speed_2d': self._pixel_speed(joints.wrist, frame_num),
            'shoulder_hiple_angle': self.viewer3D.calculate_angle_between_shoulder_hip_lines_signed(frame_num, hand)
        }

    def restore(self, rows):
        """Show a saved result's per-frame values instead of calculating them."""
        self._clear_values()
        self.analyze_info = rows
        self.analyze_df = pd.DataFrame(rows)
        for name in VALUE_NAMES:
            if name in self.analyze_df:
                # JSON stores an unmeasured value as null; a column of only null cannot be plotted.
                self.analyze_df[name] = pd.to_numeric(self.analyze_df[name], errors='coerce')
        self.processed_frames = {int(row['frame_number']) for row in rows}

    def recalculate(self):
        """Every per-frame value again, from the 3D joints the viewer already holds.

        Also needed after a scan: a speed uses the frames around it, which are not
        there yet when the frame itself is analysed.
        """
        self._clear_values()
        for frame_num in sorted(self.viewer3D.all_3d_frames):
            points = self.pose_estimater.getPersonDf(frame_num=frame_num, is_select=True, is_kpt=True)
            if points is not None:
                self._pixels[frame_num] = points
        self.analyze_info = [self._frame_values(frame, points) for frame, points in self._pixels.items()]
        self.analyze_df = pd.DataFrame(self.analyze_info)
        self.processed_frames = set(self._pixels)

    def _pixel_speed(self, joint, frame_num):
        """Speed of a joint on the first camera's picture in px/s, NaN when it was not measured."""
        def position(number):
            points = self._pixels.get(number)
            return points[joint][:2] if points is not None and points[joint][2] >= .3 else None
        return speed_at(position, frame_num, self.viewer3D.fps)

    def _calculate_angle(self, A, B, C):
        """Calculate the angle between three points A, B, and C."""
        BA = np.array(A) - np.array(B)
        BC = np.array(C) - np.array(B)
        dot_product = np.dot(BA, BC)
        magnitude_BA = np.linalg.norm(BA)
        magnitude_BC = np.linalg.norm(BC)
        mag = magnitude_BA * magnitude_BC
        if mag == 0 or np.isnan(mag):
            return float('nan')
        cos_angle = dot_product / mag
        angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return np.degrees(angle_rad)

    def _calculate_angle_3d(self, A, B, C):
        """Calculate the 3D angle at point B formed by points A-B-C (degrees).
        
        A, B, C are 3D points (x,y,z). Returns NaN when vectors are degenerate.
        """
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        C = np.asarray(C, dtype=float)
        
        BA = A - B
        BC = C - B
        mag = np.linalg.norm(BA) * np.linalg.norm(BC)
        if mag == 0 or np.isnan(mag):
            return float('nan')
        cos_angle = np.dot(BA, BC) / mag
        angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return int(np.degrees(angle_rad))

    def joint_angle_3d(self, frame_num, first, middle, last):
        """The 3D angle at the ``middle`` joint in degrees (180 = straight), NaN when a joint was not measured."""
        points = self.viewer3D.all_3d_frames.get(frame_num)
        if points is None or max(first, middle, last) >= len(points):
            return float('nan')
        return self._calculate_angle_3d(points[first], points[middle], points[last])

    def _update_analyze_information(self, person_kpt):
        """Update and return analyze information for the given keypoints."""
        info = {}
        for angle_name, kpt_list in self.angle_dict.items():
            A = person_kpt[kpt_list[0]][:2]
            B = person_kpt[kpt_list[1]][:2]
            C = person_kpt[kpt_list[2]][:2]
            info[angle_name] = [self._calculate_angle(A, B, C), [np.array(A), np.array(B), np.array(C)]]

            if angle_name == "右腋窩":
                A = person_kpt[kpt_list[0]][:2]
                B = person_kpt[kpt_list[1]][:2]
                C = [person_kpt[kpt_list[1]][0], person_kpt[kpt_list[2]][1]]
                info[angle_name] = [self._calculate_angle(A, B, C), [np.array(A), np.array(B), np.array(C)]]
        return info

    def get_frame_angleOrSpeed_data(self, frame_num: int = None, angle_name: str = None, speed_name: str = None):
        if self.analyze_df.empty:
            return pd.DataFrame(), []
        
        # 如果指定了 frame_num，先查询缓存
        if frame_num is not None:
            cache_key = (frame_num, angle_name, speed_name)
            if cache_key in self._frame_data_cache:
                return self._frame_data_cache[cache_key]
        
        condition = pd.Series([True] * len(self.analyze_df))

        # 根據 frame_num 過濾數據
        if frame_num is not None:
            condition &= (self.analyze_df['frame_number'] == frame_num)

        data = self.analyze_df.loc[condition]
        
        # 如果數據為空則返回
        if data.empty:
            return None, []

        result = None
        if angle_name is not None:
            # 如果指定了 angle_name 且有特定幀數，返回該幀的角度數據
            if frame_num is not None:
                angle_value = data['angle'].iloc[0][angle_name]
                result = (data, angle_value)
            else:
                # 如果未指定 frame_num，則返回該 angle_name 的所有幀數及對應角度
                frame_numbers = self.analyze_df['frame_number'].unique()
                angles = [row['angle'][angle_name][0] for _, row in self.analyze_df.iterrows() if angle_name in row['angle']]
                result = (frame_numbers, angles)
            
        if speed_name is not None:
            if frame_num is not None:
                speed_value = data[speed_name].iloc[0]
                if isinstance(speed_value, np.ndarray):
                    if speed_value.size == 1:
                        speed_value = float(speed_value)
                    else:
                        speed_value = speed_value.tolist()
                result = (data, speed_value)
            else:
                frame_numbers = self.analyze_df['frame_number'].unique()
                speeds = []
                for val in self.analyze_df[speed_name]:
                    if isinstance(val, np.ndarray):
                        if val.size == 1:
                            val = float(val)
                        else:
                            val = val.tolist()
                    speeds.append(val)
                result = (frame_numbers, speeds)
        
        if result is None:
            result = (data, [])
        
        # 緩存結果（僅當指定 frame_num 時）
        if frame_num is not None and angle_name is not None or speed_name is not None:
            cache_key = (frame_num, angle_name, speed_name)
            self._frame_data_cache[cache_key] = result
        
        return result

    def reset(self):
        self.viewer3D.reset()
        self._clear_values()

    def _clear_values(self):
        self.analyze_info = []
        self.analyze_df = pd.DataFrame()
        self.processed_frames = set()
        self._frame_data_cache.clear()
        self._pixels.clear()
