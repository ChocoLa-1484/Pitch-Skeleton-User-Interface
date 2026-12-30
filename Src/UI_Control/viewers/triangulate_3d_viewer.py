import numpy as np
import cv2
import json
from Src.analysis.analysis_io import atomic_json
from Src.analysis.body_angles import arm_plane_angle, separation_angle
from Src.analysis.joint_speed import speed_at
from vispy import scene, app
from vispy.scene.visuals import Arrow
import os
from scipy.spatial.transform import Rotation

FEET = (15, 16, 20, 21, 22, 23, 24, 25)
GRID_M = .5              # one square of the ground
WRIST_PATH_S = .25       # length of the drawn path of the throwing hand
VIEWS = (('oblique', '斜前'), ('front', '正面'), ('side', '側面'), ('top', '上方'))


def _level(axis, up):
    """The horizontal part of a viewing direction as a unit vector."""
    flat = np.asarray(axis, float) - np.dot(axis, up) * np.asarray(up, float)
    length = np.linalg.norm(flat)
    return flat / length if length > 1e-6 else np.array([0., 0., 1.])


class Triangulate3DViewer:
    # E has a baseline of length 1: one unit is the distance between both cameras,
    # 21.56 m with the old rig. Every distance and speed uses this one scale.
    metres_per_unit = 21.56
    fps = 60.

    def __init__(self, K_L, K_R, F, extrinsics_path=None, swap_inputs=False):
        # swap_inputs：呼叫端送進來的第一支是正面 CF 時設 True，內部先對調成「L＝側面」再三角化，
        # 讓 3D 座標維持學姊原本的側面相機座標（預設視角、地面與舊 3D 檔都以此為準）
        self.swap_inputs = swap_inputs
        # self.json_path_L = json_path_L
        # self.json_path_R = json_path_R
        self.K_L = K_L
        self.K_R = K_R
        self.F = F
        
        # 外參相關變量
        self.R_ext = None  # 旋轉矩陣
        self.t_ext = None  # 平移向量
        self.use_extrinsics = False  # 是否使用外參
        
        # 加載外參（如果指定了）
        if extrinsics_path:
            self.load_extrinsics(extrinsics_path)

        self.head_links = [[0, 1], [0, 2], [1, 3], [2, 4]]
        self.left_links = [[5, 18], [5, 7], [7, 9], [19, 11], [11, 13], [13, 24]]
        self.right_links = [[6, 18], [6, 8], [8, 10], [19, 12], [12, 14], [14, 25]]
        self.trunk_links = [[17, 18], [18, 19]]

        self.all_3d_frames = {}
        self.frame_idx = 0
        self.wrist = 10             # throwing hand, for the drawn path
        self.view_name = 'oblique'

        self.canvas = scene.SceneCanvas(keys='interactive', show=False, bgcolor='white')
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(fov=35, azimuth=110, elevation=12, up='-y')
        self.ground_lines = scene.visuals.Line(connect='segments', color=(.78, .81, .85, 1.), width=1, parent=self.view.scene)
        self.ground_lines.visible = False
        self.y_axis_arrow = Arrow(color='orange', width=2, parent=self.view.scene)
        self.plane_normal_arrow = Arrow(color='magenta', width=2, parent=self.view.scene)

        self.release_marker = scene.visuals.Markers(parent=self.view.scene)
        self.release_marker.visible = False
        self.head_lines = scene.visuals.Line(connect='segments', color='orange', width=3, parent=self.view.scene)
        self.left_lines = scene.visuals.Line(connect='segments', color='red', width=3, parent=self.view.scene)
        self.right_lines = scene.visuals.Line(connect='segments', color='blue', width=3, parent=self.view.scene)
        self.trunk_lines = scene.visuals.Line(connect='segments', color='orange', width=3, parent=self.view.scene)

        self.wrist_path = scene.visuals.Line(connect='segments', color=(0., .59, .53, 1.), width=2, parent=self.view.scene)

        self.timer = app.Timer(interval=0.2, connect=self.update, start=False)

        self.save_json_path = "all_3d_frames.json"  # 儲存 json 的路徑
        self._camera_range_initialized = False

        self.arm_plane_mesh = scene.visuals.Mesh(
            vertices=np.zeros((3, 3)), 
            faces=np.array([[0, 1, 2]]), 
            color=(0, 1, 1, 0.3), # 青色，半透明
            parent=self.view.scene # 確保加入到你的場景 view 中
        )

    def set_release_point(self, frame, wrist=10, visible=True):
        points = self.all_3d_frames.get(frame)
        valid = visible and points is not None and np.isfinite(points[wrist]).all()
        self.release_marker.visible = bool(valid)
        if valid:
            self.release_marker.set_data(pos=np.asarray(points[wrist:wrist + 1], dtype=float),
                                         face_color='gold', edge_color='red', size=14)

    def load_extrinsics(self, extrinsics_path):
        """加載你標定的外參 JSON 檔案
        
        Args:
            extrinsics_path: extrinsics.json 的路徑
        """
        try:
            with open(extrinsics_path, 'r') as f:
                ext_data = json.load(f)
            
            # 從 JSON 中讀取上下面的外參
            # 假設前相機 (K_L) 為右相機，上相機 (K_R) 為上相機
            self.R_ext = np.array(ext_data['rotation_matrix_front'])
            self.t_ext = np.array(ext_data['translation_vector_front']).reshape(3, 1)
            
            self.use_extrinsics = True
            print(f"[成功] 已加載外參檔: {extrinsics_path}")
            print(f"  旋轉矩陣 shape: {self.R_ext.shape}")
            print(f"  平移向量 shape: {self.t_ext.shape}")
        except Exception as e:
            print(f"[錯誤] 加載外參失敗: {e}")
            self.use_extrinsics = False

    def setJsonPaths(self, folder_path: str, file_name: str):
        if file_name is not None:
            self.save_json_path = os.path.join(folder_path, f"{file_name}_3D.json")

    def draw_angle_on_xz_plane(self, frame_idx=None):
        if not self.all_3d_frames:
            return

        if frame_idx is None:
            frame_idx = self.frame_idx

        joints = self.all_3d_frames[frame_idx]
        
        # 使用你的關節索引
        left_shoulder = np.array(joints[5])
        right_shoulder = np.array(joints[6])
        left_hip = np.array(joints[11])
        right_hip = np.array(joints[12])

        # 1. 計算向量
        shoulder_line = right_shoulder - left_shoulder
        hip_line = right_hip - left_hip

        # 2. 投影到 XZ 平面
        shoulder_vector_xz = np.array([shoulder_line[0], 0, shoulder_line[2]])
        hip_vector_xz = np.array([hip_line[0], 0, hip_line[2]])

        # 3. 確定繪製起點 (例如，左右髖關節中點)
        origin_point = (left_hip + right_hip) / 2
        
        # 移除舊的視覺元素
        # 你可能需要為這些元素新增實例變數，以便後續刪除
        if hasattr(self, 'xz_angle_lines'):
            for line in self.xz_angle_lines:
                line.parent = None
        if hasattr(self, 'xz_angle_label'):
            self.xz_angle_label.parent = None
        self.xz_angle_lines = []
        
        # 4. 繪製投影向量
        shoulder_proj_line = scene.visuals.Line(
            pos=np.array([left_hip, left_hip + shoulder_vector_xz]), 
            color="#F10CE2", width=3, parent=self.view.scene
        )
        hip_proj_line = scene.visuals.Line(
            pos=np.array([left_hip, left_hip + hip_vector_xz]),
            color="#650ABA", width=3, parent=self.view.scene
        )
        self.xz_angle_lines.extend([shoulder_proj_line, hip_proj_line])
        
        # 5. 計算夾角
        angle_deg = self.calculate_angle_between_shoulder_hip_lines(frame_idx)
        
        # 6. 繪製角度文字
        label_pos = origin_point + (shoulder_vector_xz + hip_vector_xz) / 2
        self.xz_angle_label = scene.visuals.Text(
            f"{angle_deg:.2f}°", 
            color='black', font_size=1, pos=label_pos, parent=self.view.scene
        )

    def save_to_json(self, path=None):
        """Manually trigger saving 3D coordinates to JSON."""
        if not self.all_3d_frames:
            return
            
        target_path = path if path else self.save_json_path
        data_to_save = []
        sorted_frame_indices = sorted(self.all_3d_frames.keys())
        for idx in sorted_frame_indices:
            frame_data = self.all_3d_frames[idx] # 取出該幀的 3D 點
            
            # 每個點補齊 [x, y, z] 格式
            keypoints = [[float(x), float(y), float(z)] for x, y, z in frame_data]

            data_to_save.append({
                "keypoints": keypoints,
                "frame_number": idx  # 使用真實的 frame index
            })

        atomic_json(target_path, data_to_save)
        print(f"[Info] 3D coordinates saved to {target_path} (Total frames: {len(data_to_save)})")

    def compute_essential_matrix(self):
        E = self.K_R.T @ self.F @ self.K_L
        U, _, Vt = np.linalg.svd(E)
        S = [1, 1, 0]
        return U @ np.diag(S) @ Vt

    def decompose_essential_matrix(self, E):
        U, _, Vt = np.linalg.svd(E)
        if np.linalg.det(U @ Vt) < 0:
            Vt = -Vt
        W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        R1 = U @ W @ Vt
        R2 = U @ W.T @ Vt
        t = U[:, 2]
        return [(R1, t), (R1, -t), (R2, t), (R2, -t)]

    def add_2d_keypoints(self, frame_L, frame_R, frame_num:int):
        # Only reconstructs; set_frame draws. A frame that is already there is kept.
        if frame_num in self.all_3d_frames:
            return
        # frame_L, frame_R: dict, 需有 "keypoints" 欄位
        if self.swap_inputs:
            frame_L, frame_R = frame_R, frame_L
        kp_L = np.array(frame_L["keypoints"])[:, :2].T
        kp_R = np.array(frame_R["keypoints"])[:, :2].T
        if kp_L.shape[1] != 26 or kp_R.shape[1] != 26:
            print(f'Invalid keypoints shape: {kp_L.shape}, {kp_R.shape}')
            return

        # 根據是否使用外參或依 Essential Matrix 計算
        if self.use_extrinsics and self.R_ext is not None and self.t_ext is not None:
            # 使用你標定的外參直接進行三角測量
            P1 = self.K_L @ np.hstack((np.eye(3), np.zeros((3, 1))))
            P2 = self.K_R @ np.hstack((self.R_ext, self.t_ext))
            
            pts4d_h = cv2.triangulatePoints(P1, P2, kp_L, kp_R)
            best_3d = (pts4d_h[:3] / pts4d_h[3]).T
            
        else:
            # 原始方法：從 Essential Matrix 分解並篩選
            E = self.compute_essential_matrix()
            poses = self.decompose_essential_matrix(E)
            P1 = self.K_L @ np.hstack((np.eye(3), np.zeros((3, 1))))

            best_3d = None
            max_in_front = -1
            for R, t in poses:
                P2 = self.K_R @ np.hstack((R, t.reshape(3, 1)))
                pts4d_h = cv2.triangulatePoints(P1, P2, kp_L, kp_R)
                pts3d = (pts4d_h[:3] / pts4d_h[3]).T
                z1 = pts3d[:, 2]
                z2 = (R @ pts3d.T + t.reshape(3, 1))[2, :]
                in_front = np.sum((z1 > 0) & (z2 > 0))
                if in_front > max_in_front:
                    best_3d = pts3d
                    max_in_front = in_front
        if best_3d is not None:
            self.all_3d_frames[frame_num] = best_3d
            if not self._camera_range_initialized:
                self.fit_view()

    def draw_plane_normal(self, frame_idx=None):
        if not self.all_3d_frames:
            return
        if frame_idx is None:
            frame_idx = self.frame_idx
        joints = self.all_3d_frames[frame_idx]
        shoulder = np.array(joints[6])
        elbow = np.array(joints[8])
        wrist = np.array(joints[10])
        neck = np.array(joints[18])      # 頸
        hip = np.array(joints[19])       # 臀

        upper = shoulder - elbow
        forearm = wrist - elbow
        plane_normal = np.cross(upper, forearm)

        if hasattr(self, 'arm_plane_mesh'):
            # 頂點數據：肩膀 -> 手肘 -> 手腕
            plane_vertices = np.array([shoulder, elbow, wrist])
            # 面數據：連接頂點 0, 1, 2 形成三角形
            plane_faces = np.array([[0, 1, 2]])
            
            # 更新 Mesh 數據
            # 注意：如果你的庫不支援動態更新 faces，通常只需更新 vertices 即可
            self.arm_plane_mesh.set_data(vertices=plane_vertices, faces=plane_faces)

        if np.linalg.norm(plane_normal) == 0:
            self.plane_normal_arrow.set_data(pos=np.array([[elbow, elbow]]))  # 不顯示
            if hasattr(self, 'arm_plane_mesh'):
                 self.arm_plane_mesh.set_data(vertices=np.zeros((3, 3))) 
            return
        plane_normal /= np.linalg.norm(plane_normal)

        # 從肘部出發，畫出法向量
        arrow_tip = elbow + plane_normal * 0.01  # 0.1 可依座標比例調整
        self.plane_normal_arrow.set_data(pos=np.array([elbow, arrow_tip]))

        # 畫y軸向量
        y_axis = hip - neck
        y_axis /= np.linalg.norm(y_axis)
        y_tip = elbow + y_axis * 0.01
        self.y_axis_arrow.set_data(pos=np.array([elbow, y_tip]))

    def update(self, event=None):
        """Draw the current frame; joints and frames without a valid position stay empty."""
        points = self.all_3d_frames.get(self.frame_idx)
        points = np.full((26, 3), np.nan) if points is None else np.asarray(points, float)
        for visual, links in ((self.head_lines, self.head_links), (self.left_lines, self.left_links),
                              (self.right_lines, self.right_links), (self.trunk_lines, self.trunk_links)):
            self._draw_segments(visual, [points[pair] for pair in links])
        first = self.frame_idx - max(2, int(round(WRIST_PATH_S * self.fps)))
        path = [self.all_3d_frames[f][self.wrist] for f in range(first, self.frame_idx + 1) if f in self.all_3d_frames]
        self._draw_segments(self.wrist_path, list(zip(path[:-1], path[1:])))
        self.canvas.update()

    @staticmethod
    def _draw_segments(visual, segments):
        segments = [pair for pair in np.asarray(segments, float).reshape(-1, 2, 3) if np.isfinite(pair).all()]
        visual.visible = bool(segments)
        if segments:
            visual.set_data(pos=np.asarray(segments).reshape(-1, 3), connect='segments')

    def set_frame(self, frame_idx):
        self.frame_idx = frame_idx
        self.update()

    def camera_axes(self):
        """Directions in which the front and the side camera look, in the viewer's own axes."""
        if self.use_extrinsics:
            front = self.R_ext
        else:       # of both rotations E allows, the one that does not turn the front camera upside down
            front = max((R for R, _ in self.decompose_essential_matrix(self.compute_essential_matrix())),
                        key=lambda R: R[1, 1])
        return np.asarray(front, float)[2], np.array([0., 0., 1.])

    def ground_plane(self):
        """(up, point on the ground): straight up and the lowest foot unless a calibration knows better."""
        up = np.array([0., -1., 0.])
        feet = [np.asarray(points, float)[list(FEET)] for points in self.all_3d_frames.values()]
        feet = np.concatenate(feet) if feet else np.empty((0, 3))
        feet = feet[np.isfinite(feet).all(axis=1)]
        if not len(feet):
            return up, None
        # The 2 % point: one wrongly seen toe must not sink the ground.
        return up, np.median(feet, axis=0) + up * (np.percentile(feet @ up, 2.) - np.median(feet, axis=0) @ up)

    def set_view(self, name=None):
        """Look along the front or side camera, from between both, or straight down."""
        self.view_name = name or self.view_name
        up = self.ground_plane()[0]
        front, side = (_level(axis, up) for axis in self.camera_axes())
        look = {'front': front, 'side': side, 'top': front}.get(self.view_name, front + side)
        camera = self.view.camera
        # vispy, y pointing down: looking along (cos a, ., sin a); a positive elevation looks down.
        camera.azimuth = float(np.degrees(np.arctan2(look[2], look[0])))
        camera.elevation = {'oblique': 12., 'top': 90.}.get(self.view_name, 0.)
        self.canvas.update()

    def fit_view(self, first=None, last=None):
        """Show the movement from ``first`` to ``last`` on a ground of half-metre squares."""
        self.shown_frames = [np.asarray(points, float) for frame, points in self.all_3d_frames.items()
                             if (first is None or frame >= first) and (last is None or frame <= last)]
        joints = np.concatenate(self.shown_frames) if self.shown_frames else np.empty((0, 3))
        joints = joints[np.isfinite(joints).all(axis=1)]
        if not len(joints):
            return
        low, high = np.percentile(joints, [2., 98.], axis=0)
        space = .1 / self.metres_per_unit
        # vispy takes a margin of 0 for "none given" and adds 0.1 unit, 2 m with the F matrix.
        self.view.camera.set_range(margin=1e-6, **{axis: (float(a - space), float(b + space))
                                                   for axis, a, b in zip('xyz', low, high)})
        self._camera_range_initialized = True
        self._draw_ground()
        self.set_view()

    def _draw_ground(self):
        up, point = self.ground_plane()
        self.ground_lines.visible = point is not None
        if point is None:
            return
        along = _level(self.camera_axes()[0], up)
        across = np.cross(up, along)
        feet = np.concatenate([points[list(FEET)] for points in self.shown_frames])
        feet = feet[np.isfinite(feet).all(axis=1)]
        step = GRID_M / self.metres_per_unit
        lines = []
        spans = []
        for axis in (along, across):
            offsets = (feet - point) @ axis
            low, high = np.percentile(offsets, [2., 98.]) if len(offsets) else (0., 0.)
            spans.append((np.floor(low / step - 1.) * step, np.ceil(high / step + 1.) * step))
        for (axis, other), (low, high), (a, b) in zip(((along, across), (across, along)), spans, spans[::-1]):
            for offset in np.arange(low, high + step / 2., step):
                lines.append((point + axis * offset + other * a, point + axis * offset + other * b))
        self._draw_segments(self.ground_lines, lines)

    def get_canvas(self):
        return self.canvas

    def start(self):
        self.timer.start()

    def get_distance_between(self, idx1, idx2, frame_idx=None):
        """
        計算指定 frame 的 idx1 與 idx2 兩個 3D keypoint 之間的距離。
        若 frame_idx 為 None，則取目前 frame。
        """
        if not self.all_3d_frames:
            print("No 3D frames available.")
            return 0.0
        if frame_idx is None:
            frame_idx = self.frame_idx
            print(f"Using current frame index: {frame_idx}")
        if frame_idx not in self.all_3d_frames:
            # print(f"Invalid frame index: {frame_idx}. Must be between 0 and {len(self.all_3d_frames) - 1}.")
            return 0.0
        points_3d = self.all_3d_frames[frame_idx]
        if idx1 < 0 or idx2 < 0 or idx1 >= len(points_3d) or idx2 >= len(points_3d):
            # print(f"Invalid keypoint indices: {idx1}, {idx2}. Must be between 0 and {len(points_3d) - 1}.")
            return 0.0
        return np.linalg.norm(points_3d[idx1] - points_3d[idx2])

    def arm_cocking_angle(self, frame_idx=None, hand='right'):
        """投球手臂平面與軀幹的夾角（整數度）；hand 為投球手，無法計算時回傳 0。"""
        if not self.all_3d_frames:
            print("No 3D frames available.")
            return 0.0
        if frame_idx not in self.all_3d_frames:
            return 0.0
        angle = arm_plane_angle(self.all_3d_frames[frame_idx], hand)
        return int(angle) if np.isfinite(angle) else 0.0
    
    def calculate_angle_between_shoulder_hip_lines(self, frame_idx=None):
        if not self.all_3d_frames:
            print("No 3D frames available.")
            return 0.0

        joints = self.all_3d_frames[frame_idx]
        left_shoulder = np.array(joints[5])
        right_shoulder = np.array(joints[6])
        left_hip = np.array(joints[11])
        right_hip = np.array(joints[12])

        shoulder_line = right_shoulder - left_shoulder
        hip_line = right_hip - left_hip

        shoulder_vector_xz = np.array([shoulder_line[0], shoulder_line[2]])
        hip_vector_xz = np.array([hip_line[0], hip_line[2]])

        magnitude_shoulder = np.linalg.norm(shoulder_vector_xz)
        magnitude_hip = np.linalg.norm(hip_vector_xz)

        if magnitude_shoulder == 0 or magnitude_hip == 0:
            print("One of the lines has zero length; cannot compute angle.")
            return 0.0

        dot_val = np.dot(shoulder_vector_xz, hip_vector_xz) / (magnitude_shoulder * magnitude_hip)

        dot_val = np.clip(dot_val, -1.0, 1.0)
        angle = np.degrees(np.arccos(dot_val))

        # print(f"肩線與臀線夾角: {angle:.2f} 度")
        return int(angle)

    def calculate_angle_between_shoulder_hip_lines_signed(self, frame_idx=None, hand='right'):
        """肩髖分離角（整數度）：兩線投影到水平面 xz，肩還在髖後方為正，左右投同義；無法計算時回傳 0。"""
        if not self.all_3d_frames:
            print("No 3D frames available.")
            return 0.0
        # 座標以側面相機為原點，y 朝下，所以上方是 -y
        angle = separation_angle(self.all_3d_frames[frame_idx], (0., -1., 0.), hand)
        return int(angle) if np.isfinite(angle) else 0.0


    def joint_speed(self, joint, frame):
        """Speed of a joint in m/s at the recording's real frame rate, NaN when it was not measured."""
        def position(number):
            points = self.all_3d_frames.get(number)
            return None if points is None else points[joint]
        return speed_at(position, frame, self.fps) * self.metres_per_unit

    def compute_ankle_x_diff(self, frame_idx=None, left_idx=15, right_idx=16, absolute=False):
        """Compute left-right ankle X-axis difference in 3D.

        Args:
            frame_idx: target frame number; defaults to current frame.
            left_idx: left ankle keypoint index.
            right_idx: right ankle keypoint index.
            absolute: return absolute difference when True.

        Returns:
            float: left_x - right_x (or abs value). Returns 0.0 when data missing.
        """
        if not self.all_3d_frames:
            return 0.0

        if frame_idx is None:
            frame_idx = self.frame_idx

        if frame_idx not in self.all_3d_frames:
            return 0.0

        pts = self.all_3d_frames[frame_idx]
        if pts is None or max(left_idx, right_idx) >= len(pts):
            return 0.0

        left_x = float(pts[left_idx][0])
        right_x = float(pts[right_idx][0])
        diff = left_x - right_x
        return (abs(diff) if absolute else diff) * self.metres_per_unit

    def define_torso_frame(self, joints):
        """
        使用左右肩和左右髖關節定義軀幹參考座標系
        joints: 包含關節座標的陣列
        返回: 3x3旋轉矩陣，表示軀幹座標系
        """
        # 獲取關節座標
        right_shoulder = np.array(joints[6])  # 右肩
        left_shoulder = np.array(joints[5])   # 左肩
        right_hip = np.array(joints[12])      # 右髖
        left_hip = np.array(joints[11])       # 左髖

        # 計算軀幹中點
        shoulder_mid = (right_shoulder + left_shoulder) / 2
        hip_mid = (right_hip + left_hip) / 2

        # Z軸：沿軀幹縱軸（從髖部中點到肩部中點）
        z_axis = shoulder_mid - hip_mid
        if np.linalg.norm(z_axis) == 0:
            print("Torso Z-axis is zero; cannot define frame.")
            return np.identity(3)
        z_axis /= np.linalg.norm(z_axis)

        # X軸：沿左右肩的方向（右肩到左肩）
        x_axis = left_shoulder - right_shoulder
        if np.linalg.norm(x_axis) == 0:
            print("Torso X-axis is zero; cannot define frame.")
            return np.identity(3)
        x_axis /= np.linalg.norm(x_axis)

        # Y軸：與Z軸和X軸垂直（前後方向）
        y_axis = np.cross(z_axis, x_axis)
        if np.linalg.norm(y_axis) == 0:
            print("Torso Y-axis is zero; cannot define frame.")
            return np.identity(3)
        y_axis /= np.linalg.norm(y_axis)

        # 重新計算X軸，確保正交性
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)

        # 構建軀幹座標系的旋轉矩陣
        torso_frame = np.vstack([x_axis, y_axis, z_axis]).T
        return torso_frame

    def arm_cocking_angle_rotation(self, frame_idx=None):
        if not self.all_3d_frames:
            print("No 3D frames available.")
            return 0.0

        # 獲取關節座標
        joints = self.all_3d_frames[frame_idx]
        shoulder = np.array(joints[6])  # 投球側肩
        elbow = np.array(joints[8])     # 肘
        wrist = np.array(joints[10])    # 手腕

        # 計算上臂和前臂向量
        upper_arm = elbow - shoulder  # 上臂向量 (肩到肘)
        forearm = wrist - elbow       # 前臂向量 (肘到手腕)

        # 歸一化上臂向量，作為局部座標系的Z軸
        z_axis = upper_arm / np.linalg.norm(upper_arm)
        
        # 計算與上臂垂直的平面，使用前臂向量投影
        forearm_proj = forearm - np.dot(forearm, z_axis) * z_axis
        if np.linalg.norm(forearm_proj) == 0:
            print("Forearm projection is zero; cannot define plane.")
            return 0.0
        x_axis = forearm_proj / np.linalg.norm(forearm_proj)  # 局部座標系X軸

        # 計算Y軸（與X軸和Z軸垂直）
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)  # 歸一化

        # 構建上臂局部座標系的旋轉矩陣
        local_frame = np.vstack([x_axis, y_axis, z_axis]).T  # 3x3旋轉矩陣

        # 定義軀幹參考座標系（假設以世界座標系的Y軸為參考）
        ref_frame = self.define_torso_frame(joints)  # 世界座標系（X=[1,0,0], Y=[0,1,0], Z=[0,0,1]）

        # 計算從局部座標系到參考座標系的旋轉矩陣
        rotation_matrix = ref_frame.T @ local_frame

        # 將旋轉矩陣轉換為歐拉角（使用Y-X-Y順序，提取繞Y軸的旋轉，即外旋角度）
        rotation = Rotation.from_matrix(rotation_matrix)
        euler_angles = rotation.as_euler('yxy', degrees=True)
        external_rotation_angle = euler_angles[2]  # 繞Y軸的旋轉角度

        # 確保角度在合理範圍內（0到180度）
        external_rotation_angle = np.clip(external_rotation_angle, -180.0, 180.0)

        # print(f"肩外旋角度 (旋轉矩陣法): {external_rotation_angle:.2f} 度")
        return external_rotation_angle

    def signed_forearm_rotation_about_upperarm(self,frame_idx, eps=1e-8):
        """
        計算前臂在以 upper_arm 為軸的平面內，相對 ref_axis 的帶符號旋轉角（度）。
        參數:
        upper_arm: numpy array shape (3,)，上臂向量 (shoulder->elbow)
        forearm:   numpy array shape (3,)，前臂向量 (elbow->wrist)
        ref_axis:  numpy array shape (3,)，參考向量（例如 torso 的左右方向或肩連線）
        回傳:
        angle_deg: 帶符號角度（度），正為 ref_axis -> forearm 的右手定則方向（繞 upper_arm 軸）
        """
        # 獲取關節座標
        joints = self.all_3d_frames[frame_idx]
        shoulder = np.array(joints[6])  # 投球側肩
        left_shoulder = np.array(joints[5])  # 投球側肩
        elbow = np.array(joints[8])     # 肘
        wrist = np.array(joints[10])    # 手腕

        # 計算上臂和前臂向量
        upper_arm = elbow - shoulder  # 上臂向量 (肩到肘)
        forearm = wrist - elbow       # 前臂向量 (肘到手腕)
        ref_axis = left_shoulder - shoulder  # 參考向量 (左肩到右肩)

        # 1. z 軸: 上臂長軸（單位向量）
        z = np.array(upper_arm, dtype=float)
        zn = np.linalg.norm(z)
        if zn < eps:
            raise ValueError("upper_arm 長度接近 0")
        z /= zn

        # 2. 將前臂投影到垂直於 z 的平面
        f = np.array(forearm, dtype=float)
        f_proj = f - np.dot(f, z) * z
        fn = np.linalg.norm(f_proj)
        if fn < eps:
            # 投影太小，無法確定方向
            return 0.0

        f_proj /= fn

        # 3. 參考向量也投影到同一平面（並單位化）
        r = np.array(ref_axis, dtype=float)
        r_proj = r - np.dot(r, z) * z
        rn = np.linalg.norm(r_proj)
        if rn < eps:
            # 參考向量不可用
            raise ValueError("ref_axis 與 upper_arm 幾乎共線，請換一個參考向量（例如肩連線）")
        r_proj /= rn

        # 4. 在平面內計算帶符號角，使用 atan2( z · (r × f), r · f )
        cross_rf = np.cross(r_proj, f_proj)
        dot_rf = np.dot(r_proj, f_proj)
        # 符號由 z 與 cross 的投影決定（右手定則）
        sign_term = np.dot(z, cross_rf)
        angle_rad = np.arctan2(sign_term, dot_rf)
        angle_deg = np.degrees(angle_rad)

        # 把角度限制在 -180..180
        if angle_deg > 180.0:
            angle_deg -= 360.0
        elif angle_deg <= -180.0:
            angle_deg += 360.0

        return angle_deg

    def reset(self):
        self.all_3d_frames = {}
        self.release_marker.visible = False
        self.ground_lines.visible = False
        self.frame_idx = 0
        self._camera_range_initialized = False
        self.update()
