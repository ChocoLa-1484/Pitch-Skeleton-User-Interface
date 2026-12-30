"""3D reconstruction with a real-size calibration, in the CF camera frame (metres)."""
import hashlib
from pathlib import Path

import numpy as np

from Src.analysis.analysis_io import atomic_json
from Src.analysis.body_angles import NECK, MID_HIP, arm_plane_angle, separation_angle
from Src.calibration.chessboard_cross.chessboard_metric import triangulate
from Src.calibration.environment_check import rig_scene
from Src.analysis.metric_session import load_rig, DEFINITION
from Src.UI_Control.viewers.triangulate_3d_viewer import Triangulate3DViewer


MIN_CONFIDENCE = .5
MIN_RAY_ANGLE_DEG = 1.
# How far the joint may lie from the line of sight of either camera. A joint is not the same
# point of the body from the front and from the side (2-3 cm at the shoulder or hip): with the
# best rig of 2026-12-10 the former limit of 3 px, 7 mm on the mound, threw away half of all
# joints and most of the throwing hand; 40 mm keeps 95 % and still rejects mixed-up limbs.
MAX_JOINT_ERROR_MM = 40.


class MetricTriangulate3DViewer(Triangulate3DViewer):
    metric = True
    metres_per_unit = 1.

    def __init__(self, rig_path, first_camera, fps, reference_frame=0, heel=25):
        self.rig_path = Path(rig_path).resolve()
        self.rig = load_rig(self.rig_path)
        self.rig_sha256 = hashlib.sha256(self.rig_path.read_bytes()).hexdigest()
        if first_camera not in ('cf', 'cs') or not np.isfinite(fps) or fps <= 0:
            raise ValueError('需要 CF / CS 相機名稱及有效 FPS。')
        self.first_camera, self.fps = first_camera, float(fps)
        self.reference_frame, self.heel = int(reference_frame), int(heel)
        self.quality = {}
        self.R = np.asarray(self.rig['R_cs_from_cf'], float)
        self.t_mm = np.asarray(self.rig['t_cs_from_cf_mm'], float).reshape(3)
        self.focal_px = [float(np.asarray(self.rig['intrinsics'][role]['intrinsic_matrix'], float)[0, 0]) for role in ('cf', 'cs')]
        self.scene = rig_scene(self.rig)
        super().__init__(np.eye(3), np.eye(3), np.eye(3))

    def add_2d_keypoints(self, frame_L, frame_R, frame_num):
        if frame_num in self.all_3d_frames:
            return
        first, second = (np.asarray(f['keypoints'], float) for f in (frame_L, frame_R))
        cf, cs = (first, second) if self.first_camera == 'cf' else (second, first)
        if cf.ndim != 2 or cs.ndim != 2 or cf.shape[0] != 26 or cs.shape[0] != 26 or min(cf.shape[1], cs.shape[1]) < 3:
            raise ValueError('公制重建需要 HALPE 26 點及每點信心值。')
        candidates = np.flatnonzero(np.isfinite(cf[:, :3]).all(axis=1) & np.isfinite(cs[:, :3]).all(axis=1)
                                    & (cf[:, 2] >= MIN_CONFIDENCE) & (cs[:, 2] >= MIN_CONFIDENCE))
        xyz = np.full((26, 3), np.nan)
        pixels, error, angle = (np.full(26, np.nan) for _ in range(3))
        valid = np.zeros(26, bool)
        groups = [candidates] if len(candidates) else []
        while groups:
            index = groups.pop()
            try:
                points, positive, errors, angles = triangulate(
                    cf[index, :2], cs[index, :2], self.rig['intrinsics'], self.R, self.t_mm)
            except ValueError:
                # One degenerate correspondence must not discard other joints.
                if len(index) > 1:
                    groups.extend(index[i:i + 1] for i in range(len(index)))
                continue
            depths = points[:, 2], (points @ self.R.T + self.t_mm)[:, 2]
            millimetres = errors * np.maximum(*(depth / focal for depth, focal in zip(depths, self.focal_px)))
            with np.errstate(invalid='ignore'):
                accepted = (positive & np.isfinite(points).all(axis=1) & (millimetres <= MAX_JOINT_ERROR_MM)
                            & (angles >= MIN_RAY_ANGLE_DEG))
            xyz[index[accepted]] = points[accepted] / 1000.
            pixels[index], error[index], angle[index], valid[index] = errors, millimetres, angles, accepted
        self.all_3d_frames[frame_num] = xyz
        self.quality[frame_num] = {'valid': valid, 'reprojection_error_px': pixels, 'error_mm': error, 'ray_angle_deg': angle}
        if not self._camera_range_initialized:
            self.fit_view()

    def camera_axes(self):
        return np.array([0., 0., 1.]), self.R[2]

    def ground_plane(self):
        if self.scene is None:
            return super().ground_plane()
        return np.asarray(self.scene['up'], float), np.asarray(self.scene['ground'], float) / 1000.

    def reset(self):
        self.quality.clear()
        super().reset()

    def start_heel(self):
        """The rear heel at the reference frame, or in the nearest frame within 0.1 s that shows it."""
        for step in range(int(round(.1 * self.fps)) + 1):
            for frame in (self.reference_frame + step, self.reference_frame - step):
                points = self.all_3d_frames.get(frame)
                if points is not None and np.isfinite(points[self.heel]).all():
                    return points[self.heel]
        return None

    def displacement(self, frame_num, target_joint=None):
        origin = self.start_heel()
        target = self.all_3d_frames.get(frame_num)
        if origin is None or target is None:
            return None
        value = np.linalg.norm(target[self.heel if target_joint is None else target_joint] - origin)
        return float(value) if np.isfinite(value) else None

    def compute_ankle_x_diff(self, frame_idx=None, left_idx=15, right_idx=16, absolute=False):
        pts = self.all_3d_frames.get(self.frame_idx if frame_idx is None else frame_idx)
        if pts is None:
            return float('nan')
        value = pts[left_idx, 0] - pts[right_idx, 0]
        return float(abs(value) if absolute else value)

    def arm_cocking_angle(self, frame_idx=None, hand='right'):
        points = self.all_3d_frames.get(frame_idx)
        return float('nan') if points is None else arm_plane_angle(points, hand)

    def calculate_angle_between_shoulder_hip_lines_signed(self, frame_idx=None, hand='right'):
        points = self.all_3d_frames.get(frame_idx)
        return float('nan') if points is None else separation_angle(points, points[NECK] - points[MID_HIP], hand)

    calculate_angle_between_shoulder_hip_lines = calculate_angle_between_shoulder_hip_lines_signed

    def provenance(self):
        return {**getattr(self, 'analysis_context', {}),
                'method': self.rig['method'], 'units': 'm', 'coordinate_frame': 'CF camera',
                'calibration_path': str(self.rig_path), 'calibration_sha256': self.rig_sha256,
                'calibration_snapshot': self.rig, 'fps': self.fps, 'first_camera': self.first_camera,
                'reference_frame': self.reference_frame, 'heel_halpe_index': self.heel,
                'measurement_definition': DEFINITION, 'distance_type': '3D Euclidean; not ground-plane distance',
                'extension_definition': f"initial rear heel to release {'left' if self.heel == 24 else 'right'} wrist, 3D Euclidean",
                'velocity_definition': 'slope of a parabola through the accepted positions within 20 ms; m/s',
                'shoulder_angle_definition': 'forearm/upper-arm plane normal vs torso; not clinical external rotation',
                'shoulder_hip_angle_definition': 'signed angle projected perpendicular to torso axis; '
                                                 'positive while the shoulders are behind the hips, for either hand',
                'quality_limits': {'confidence_min': MIN_CONFIDENCE, 'error_max_mm': MAX_JOINT_ERROR_MM,
                                   'ray_angle_min_deg': MIN_RAY_ANGLE_DEG}}

    def save_to_json(self, path=None):
        atomic_json(path or self.save_json_path, {'schema': 'metric_pose_3d_v1', **self.provenance(),
                    'frames': [{'frame_number': key, 'keypoints': points, 'quality': self.quality[key]}
                               for key, points in sorted(self.all_3d_frames.items())]})
