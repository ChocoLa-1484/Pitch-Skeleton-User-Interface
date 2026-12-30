"""Sport-science values of one pitch from the side camera's skeleton (HALPE-26, no Qt).

Only what a side view can show is measured: times, lengths along the pitching direction
and angles in the plane the camera looks at squarely. Rotation about the spine, the arm
slot and elbow flexion need both cameras (3D page). Lengths are a share of the body height
in the same picture, so they need no calibration; centimetres need the side camera's scale.

The reference values are means of professional pitchers measured with 3D motion capture
(sources and the check against our own 3D values: docs/DEVELOPMENT.md). They tell the
usual size, not right from wrong.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from Src.analysis.joint_speed import speed_at
from Src.analysis.pitch_events import PoseSequence, clean_fps, leg_length, plate_direction
from Src.analysis.pitch_hand import pitch_joints

HEAD_TOP, NECK, MID_HIP = 17, 18, 19
FEET = [15, 16, 20, 21, 22, 23, 24, 25]
MIN_CONFIDENCE = .5
KNEE_WINDOW_S = .03
HIP_WINDOW_S = .05          # outside foot contact to release only every third frame is kept
# No knee bends this fast (deg/s): the skeleton took the other leg for a moment.
MAX_KNEE_SPEED = 1500.
# No pelvis moves this fast (body heights per second; 187 real pitches: below 5): the skeleton
# was on somebody else for a moment.
MAX_HIP_SPEED = 8.


@dataclass(frozen=True)
class Metric:
    key: str
    group: str
    title: str
    unit: str
    digits: int = 0
    reference: str = ''
    tip: str = ''


METRICS = (
    Metric('stride_time', '時間', '抬腿最高 → 著地', 's', 2),
    Metric('cocking_time', '時間', '著地 → 最大外旋', 'ms'),
    Metric('acceleration_time', '時間', '最大外旋 → 出手', 'ms'),
    Metric('delivery_time', '時間', '著地 → 出手', 'ms', 0, '約 145'),
    Metric('mer_timing', '時間', '最大外旋的時間點', '%', 0, '約 81', '前導腳著地為 0 %，出手為 100 %。'),
    Metric('stride_length', '下半身', '跨步長度（佔身高）', '%', 0, '77–86',
           '抬腿時的軸心腳踝到著地時前導腳踝的水平距離。'),
    Metric('knee_flexion_fc', '下半身', '前膝彎曲：著地', '°', 0, '47–49', '0° 為完全伸直。'),
    Metric('knee_flexion_br', '下半身', '前膝彎曲：出手', '°', 0, '32–48', '0° 為完全伸直。'),
    Metric('knee_extension', '下半身', '前膝伸直量', '°', 0, '5–17',
           '著地到出手之間伸直的角度，負值表示繼續彎曲。職業投手球速較高的一組平均 17°，較低的一組 5°。'),
    Metric('knee_extension_speed', '下半身', '前膝最快伸直', '°/s', 0, '297–419',
           '著地到出手之間最快的伸直速度。職業投手球速較高的一組平均 419°/s，較低的一組 297°/s。'),
    Metric('hip_speed', '下半身', '骨盆最快前移', 'm/s', 1, '', '抬腿到出手之間，髖部往本壘方向的最大速度。'),
    Metric('trunk_tilt_fc', '軀幹', '軀幹前傾：著地', '°', 0, '', '髖到頸的連線與垂直線的夾角，往本壘傾為正。'),
    Metric('trunk_tilt_br', '軀幹', '軀幹前傾：出手', '°', 0, '33–37', '髖到頸的連線與垂直線的夾角，往本壘傾為正。'),
    Metric('forearm_fc', '手臂', '前臂方向：著地', '°', 0, '',
           '側面看的前臂方向：0° 朝本壘，90° 垂直向上，大於 90° 已往後仰，負值還朝下。'),
    Metric('release_height', '手臂', '出手高度（佔身高）', '%', 0, '', '出手時手腕離地面的高度。'),
    Metric('release_extension', '手臂', '出手點距離（佔身高）', '%', 0, '',
           '抬腿時的軸心腳踝到出手時手腕的水平距離。'),
    Metric('wrist_speed', '手臂', '手腕速度：出手', 'm/s', 1),
)
BY_KEY = {metric.key: metric for metric in METRICS}
# Measured in body heights; the scale adds centimetres and turns body heights per second into m/s.
LENGTHS = ('stride_length', 'release_height', 'release_extension')
SPEEDS = ('hip_speed', 'wrist_speed')
AT_THE_WRIST = ('release_height', 'release_extension', 'wrist_speed')
# Frame by frame (side_view_curves); the speeds also as '<key>_heights'.
CURVES = ('knee_flexion', 'trunk_tilt', 'forearm', 'wrist_speed', 'hip_speed')


def value_parts(metric, values):
    """(number, unit) as shown: ('78', '%・139 cm'), ('17.6', 'm/s'), or ('9.9', '身高/s') when no
    scale is known; ('139', 'cm') when only the body height is missing; None without a value."""
    values = values or {}
    value, unit = values.get(metric.key), metric.unit
    if value is None and metric.key in SPEEDS:
        value, unit = values.get(metric.key + '_heights'), '身高/s'
    centimetres = values.get(metric.key + '_cm') if metric.key in LENGTHS else None
    if value is None:
        return None if centimetres is None else (number_text(centimetres), 'cm')
    if centimetres is not None:
        unit += f'・{centimetres:.0f} cm'
    return number_text(value, metric.digits), unit


def number_text(value, digits=0):
    text = f'{value:.{digits}f}'
    return text[1:] if text.startswith('-') and not float(text) else text   # no "-0"


def _with_unit(number, unit):
    return number + ('' if unit == '°' else ' ') + unit


def value_text(metric, values, empty='—'):
    parts = value_parts(metric, values)
    return empty if parts is None else _with_unit(*parts)


def reference_text(metric):
    return _with_unit(metric.reference, metric.unit) if metric.reference else ''


class _SideView:
    """One pitch's skeleton table and the joint angles and speeds every value is taken from."""

    def __init__(self, person_df, events, fps, hand, person_id=None):
        self.events, self.fps, self.joints = events, clean_fps(fps), pitch_joints(hand)
        self.frames, self.points, _ = PoseSequence(person_df, person_id).prefix(None)
        self.valid = np.isfinite(self.points).all(axis=2) & (self.points[:, :, 2] >= MIN_CONFIDENCE)
        self.row_of = {int(frame): row for row, frame in enumerate(self.frames)}

    def row(self, frame, *needed):
        """Row of a frame where all these joints were found, else None."""
        row = self.row_of.get(frame)
        return row if row is not None and self.valid[row, list(needed)].all() else None

    def at(self, joint, *axes):
        """frame -> this joint's x-y (or one coordinate), None where it was not found."""
        axes = axes[0] if axes else slice(2)
        return lambda frame: (self.points[self.row_of[frame], joint, axes]
                              if self.row(frame, joint) is not None else None)

    def span(self, seconds):
        return max(1, int(round(seconds * self.fps)))

    @cached_property
    def height(self):
        """Body height in pixels, None when the pitcher was never seen standing."""
        contact = self.events.fc if self.events.fc is not None else self.events.br
        return _body_height(self.frames, self.points, contact)

    @cached_property
    def toward(self):
        """+1 or -1: the direction of the plate in the image. None when nobody can tell."""
        events, leg = self.events, leg_length(self.points, self.valid, self.joints)
        anchor = next((self.row_of[f] for f in (events.br, events.mer, events.fc) if f in self.row_of), None)
        if not leg or anchor is None:
            return None
        return plate_direction(self.frames, self.points, self.valid, self.joints, leg, self.span)[anchor]

    @cached_property
    def knee_bend(self):
        """Lead knee flexion per row, NaN where the leg was not found."""
        knee = [self.joints.hip, self.joints.knee, self.joints.ankle]
        return np.where(self.valid[:, knee].all(axis=1), flexion(self.points, *knee), np.nan)

    @cached_property
    def knee_jumps(self):
        """Frames at which the leg changed faster than any knee bends."""
        with np.errstate(invalid='ignore'):
            jump = np.abs(np.diff(self.knee_bend)) > MAX_KNEE_SPEED * np.diff(self.frames) / self.fps
        return self.frames[1:][jump]

    def _direction(self, start, end):
        """(towards the plate, up) of the line between two joints per row; NaN where not found."""
        line = self.points[:, end, :2] - self.points[:, start, :2]
        line = np.where(self.valid[:, [start, end]].all(axis=1)[:, None], line, np.nan)
        return (self.toward or np.nan) * line[:, 0], -line[:, 1]

    @cached_property
    def trunk_tilt(self):
        ahead, up = self._direction(MID_HIP, NECK)
        return np.degrees(np.arctan2(ahead, up))

    @cached_property
    def forearm(self):
        ahead, up = self._direction(self.joints.elbow, self.joints.wrist)
        angle = np.degrees(np.arctan2(up, ahead))
        return np.where(angle < -90., angle + 360., angle)

    @cached_property
    def hip_jumps(self):
        """(last frame before, first frame after) every jump of the pelvis to or from somebody else."""
        seen = np.flatnonzero(self.valid[:, MID_HIP])
        frames, across = self.frames[seen], self.points[seen, MID_HIP, 0]
        jump = np.abs(np.diff(across)) > MAX_HIP_SPEED * (self.height or np.inf) * np.diff(frames) / self.fps
        return np.column_stack((frames[:-1][jump], frames[1:][jump]))

    def hip_speed(self, frame):
        """Pixels per second towards the plate; NaN where a jump would be part of the movement."""
        half, (before, after) = self.span(HIP_WINDOW_S), self.hip_jumps.T
        if ((before >= frame - half) & (after <= frame + half)).any():
            return float('nan')
        return (self.toward or np.nan) * slope_at(self.at(MID_HIP, 0), frame, self.fps, HIP_WINDOW_S)

    def wrist_speed(self, frame):
        """Pixels per second."""
        return speed_at(self.at(self.joints.wrist), frame, self.fps)

    def stretch(self, first, last):
        """The saved frames from first to last, both included."""
        return [int(frame) for frame in self.frames[(self.frames >= first) & (self.frames <= last)]]


def side_view_curves(person_df, events, fps, hand, values, person_id=None):
    """{key of CURVES: (frames, values)} of one pitch, measured like its ``values`` (side_view_metrics).

    A frame without the joints has NaN. The speeds cover the pitch only; their key is left out
    where the scale is missing, and nothing follows a hand that was out of sight at release.
    """
    view = _SideView(person_df, events, fps, hand, person_id)
    if not len(view.frames):
        return {}
    curves = {'knee_flexion': (view.frames, view.knee_bend)}
    if view.toward:
        curves.update(trunk_tilt=(view.frames, view.trunk_tilt), forearm=(view.frames, view.forearm))
    known = [frame for frame in (events.preparation, events.fc, events.mer, events.br) if frame is not None]
    if known:
        frames = view.stretch(min(known) - view.span(.1), max(known) + view.span(.2))
        speeds = {'hip_speed': view.hip_speed}
        if values.get('hand_seen', True):
            speeds['wrist_speed'] = view.wrist_speed
        for key, speed in speeds.items():
            pixels = np.array([speed(frame) for frame in frames])
            for name, factor in ((key, (values.get('cm_per_px') or 0) / 100.),
                                 (key + '_heights', 1. / values['height_px'] if values.get('height_px') else 0)):
                if factor:
                    curves[name] = (np.array(frames), pixels * factor)
    return {key: curve for key, curve in curves.items() if np.isfinite(curve[1]).any()}


def side_view_metrics(person_df, events, fps, hand, hand_seen=True, cm_per_px=None, height_cm=None,
                      person_id=None):
    """Every value of METRICS that this pitch allows, by key; None where it cannot be measured.

    ``events`` has preparation, fc, mer and br as frame numbers of ``person_df`` (None when not
    found). ``hand_seen`` is False when the release frame was calculated while the hand was out
    of sight: then nothing is measured at the wrist. The scale is ``cm_per_px`` or, without it,
    the pitcher's height. Lengths have '<key>_cm' beside them, speeds '<key>_heights' (body
    heights per second). height_px and pivot_x are the body height and the pivot ankle on the
    rubber in the picture.
    """
    values = dict.fromkeys(BY_KEY)
    values.update({key + '_cm': None for key in LENGTHS})
    values.update({key + '_heights': None for key in SPEEDS})
    values.update(height_px=None, pivot_x=None, cm_per_px=cm_per_px or None, hand_seen=hand_seen)
    view = _SideView(person_df, events, fps, hand, person_id)
    fc, mer, br = events.fc, events.mer, events.br

    def between(first, last, factor=1000.):
        return (last - first) / view.fps * factor if None not in (first, last) and last >= first else None

    values['stride_time'] = between(events.preparation, fc, 1.)
    values['cocking_time'] = between(fc, mer)
    values['acceleration_time'] = between(mer, br)
    values['delivery_time'] = between(fc, br)
    if values['delivery_time'] and None not in (values['cocking_time'], values['acceleration_time']):
        values['mer_timing'] = 100. * values['cocking_time'] / values['delivery_time']

    frames, points, valid, joints = view.frames, view.points, view.valid, view.joints
    if not len(frames):
        return values
    height = values['height_px'] = view.height
    if values['cm_per_px'] is None and height and height_cm:
        values['cm_per_px'] = height_cm / height
    scale = values['cm_per_px']

    def set_length(key, pixels):
        if height:
            values[key] = 100. * pixels / height
        if scale:
            values[key + '_cm'] = pixels * scale

    def set_speed(key, pixels):
        if height:
            values[key + '_heights'] = pixels / height
        if scale:
            values[key] = pixels * scale / 100.

    _measure_knee(values, view)
    if view.toward:
        for key, angles, frame in (('trunk_tilt_fc', view.trunk_tilt, fc), ('trunk_tilt_br', view.trunk_tilt, br),
                                   ('forearm_fc', view.forearm, fc)):
            if frame in view.row_of and np.isfinite(angles[view.row_of[frame]]):
                values[key] = float(angles[view.row_of[frame]])
        if None not in (events.preparation, br):
            hips = [view.hip_speed(frame) for frame in view.stretch(events.preparation, br)]
            hips = [speed for speed in hips if np.isfinite(speed)]
            if hips:
                set_speed('hip_speed', float(max(hips)))

    pivot = values['pivot_x'] = _pivot_ankle_x(frames, points, valid, joints, events.preparation)
    lead = view.row(fc, joints.ankle)
    if pivot is not None and lead is not None:
        set_length('stride_length', abs(float(points[lead, joints.ankle, 0]) - pivot))
    wrist = view.row(br, joints.wrist) if hand_seen else None
    if wrist is not None:
        if pivot is not None:
            set_length('release_extension', abs(float(points[wrist, joints.wrist, 0]) - pivot))
        ground = _ground_y(frames, points, valid, fc if fc is not None else br, br)
        if ground is not None:
            set_length('release_height', ground - float(points[wrist, joints.wrist, 1]))
        speed = view.wrist_speed(br)
        if np.isfinite(speed):
            set_speed('wrist_speed', speed)
    return values


def _measure_knee(values, view):
    """Lead knee flexion at both events, how far it straightened between them and how fast."""
    bend, row_of, jumps = view.knee_bend, view.row_of, view.knee_jumps
    fc, br = view.events.fc, view.events.br

    def steady(first, last):
        return not ((jumps >= first) & (jumps <= last)).any()

    for event, frame in (('fc', fc), ('br', br)):
        if (frame in row_of and steady(frame - view.span(.015), frame + view.span(.015))
                and np.isfinite(bend[row_of[frame]])):
            values['knee_flexion_' + event] = float(bend[row_of[frame]])
    at_fc, at_br = values['knee_flexion_fc'], values['knee_flexion_br']
    if at_fc is None or at_br is None or fc >= br:
        return
    values['knee_extension'] = at_fc - at_br
    if steady(fc, br):
        speeds = np.array([-slope_at(lambda f: bend[row_of[f]] if f in row_of else None, frame, view.fps, KNEE_WINDOW_S)
                           for frame in range(fc, br + 1)])
        if np.isfinite(speeds).mean() >= .8:
            values['knee_extension_speed'] = float(np.nanmax(speeds))


def flexion(points, joint, middle, end):
    """Bend at the middle joint in degrees, 0 when the three points are in line."""
    first = points[..., middle, :2] - points[..., joint, :2]
    second = points[..., end, :2] - points[..., middle, :2]
    cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    return np.degrees(np.abs(np.arctan2(cross, (first * second).sum(axis=-1))))


def slope_at(value, frame, fps, half_window_s):
    """Change per second of a number at one frame, smoothed like joint_speed.speed_at."""
    half = max(1, int(round(half_window_s * fps)))
    steps, found = [], []
    for step in range(-half, half + 1):
        number = value(frame + step)
        if number is not None and np.isfinite(number):
            steps.append(step)
            found.append(float(number))
    if 0 not in steps or len(steps) < 2:
        return float('nan')
    return float(np.polyfit(np.asarray(steps) / fps, found, 2 if steps[0] < 0 < steps[-1] else 1)[-2])


def _body_height(frames, points, limit):
    """Head top to the lowest foot point while the pitcher stands, in pixels; None if never seen.

    The 90th percentile up to foot contact: the pitcher stands upright in the set position and
    at the knee lift, and a single wrong joint does not decide it.
    """
    rows = points if limit is None else points[frames <= limit]
    if not len(rows):
        return None
    feet = np.where(rows[:, FEET, 2] >= MIN_CONFIDENCE, rows[:, FEET, 1], -np.inf).max(axis=1)
    seen = np.isfinite(feet) & (rows[:, HEAD_TOP, 2] >= MIN_CONFIDENCE)
    tall = (feet - rows[:, HEAD_TOP, 1])[seen]
    tall = tall[tall > 1]
    return float(np.percentile(tall, 90)) if len(tall) else None


def _pivot_ankle_x(frames, points, valid, joints, preparation):
    """Rear ankle on the rubber: in the frame nearest to the knee lift, else the first one seen."""
    rows = np.flatnonzero(valid[:, joints.rear_ankle])
    if not len(rows):
        return None
    target = frames[rows[0]] if preparation is None else preparation
    return float(points[rows[np.argmin(np.abs(frames[rows] - target))], joints.rear_ankle, 0])


def _ground_y(frames, points, valid, first, last):
    """Image height of the ground: the lowest foot point, median from contact to release."""
    rows = (frames >= first) & (frames <= last)
    feet = np.where(valid[rows][:, FEET], points[rows][:, FEET, 1], -np.inf).max(axis=1)
    feet = feet[np.isfinite(feet)]
    return float(np.median(feet)) if len(feet) else None
