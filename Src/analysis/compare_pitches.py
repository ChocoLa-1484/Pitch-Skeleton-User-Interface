"""What the 2D and the 3D page saved for one pitch, ready to be laid beside another one (no Qt).

Frame numbers are the front video's; at the same moment the side video shows its own frame
``frame - offset``. The pose model is never run and nothing is written; keyframes of older
rules are only found again from the saved skeleton, as the 2D page does when it opens a pitch.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from Src.analysis.analysis_io import read_optional_json
from Src.analysis.camera_sync import side_offset_of_pitch
from Src.analysis.coarse_fine import coarse_step
from Src.analysis.pitch_events import EVENT_METHOD, PitchEvents, detect_pitch_events, knee_lift_peak
from Src.analysis.pitch_hand import pitch_joints
from Src.analysis.pitch_metrics import LENGTHS, METRICS, SPEEDS, Metric, number_text, side_view_curves, side_view_metrics
from Src.analysis.pose_replay import PAIR_OFFSET, pose_timeline, remap_pose_rows
from Src.analysis.saved_pitch import (analysis_of, best_events, event_files, hand_labels, rapsodo_data, recorded_hand,
                                      results_3d, saved_keyframes, side_offset, values_outdated)
from Src.cameras.pitch_profiles import read_recording_context, side_cm_per_px
from Src.common.players import find_player, load_roster

EVENTS = ('preparation', 'fc', 'mer', 'br')
# 3D results with these calibrations are in real millimetres; 'legacy' is the F matrix, whose
# distances are defined differently.
REAL_SIZE = ('pnp', '8point')

BALL = (
    Metric('ball_velocity', '球路（Rapsodo）', '球速', 'kph', 1),
    Metric('ball_spin', '球路（Rapsodo）', '轉速', 'rpm'),
    Metric('ball_efficiency', '球路（Rapsodo）', '旋轉效率', '%', 1),
    Metric('ball_direction', '球路（Rapsodo）', '旋轉方向', '', 0, '', '球的旋轉軸，以時鐘的指針表示。'),
)
METRICS_3D = tuple(metric for metric in METRICS if metric.group == '時間') + (
    Metric('separation_fc', '前導腳著地', '肩髖分離角度', '°', 0, '', '從上方看肩線與髖線的夾角，肩還在髖後方為正。'),
    Metric('stride_fc', '前導腳著地', '跨步距離', 'cm', 0, '', 'F 矩陣的估計值：軸心腳到前導腳往本壘方向的距離。'),
    Metric('heel_fc', '前導腳著地', '同一後腳 3D 位移', 'cm', 0, '', '抬腿時的後腳腳跟到著地時同一隻腳跟的 3D 距離。'),
    Metric('knee_fc', '前導腳著地', '前膝彎曲', '°', 0, '', '0° 為完全伸直。'),
    Metric('shoulder_mer', '肩最大外旋', '肩外旋角度', '°', 0, '', 'F 矩陣的估計值：投球手臂平面與軀幹的夾角。'),
    Metric('arm_mer', '肩最大外旋', '手臂平面／軀幹角', '°', 0, '', '投球手臂平面與軀幹的夾角。'),
    Metric('wrist_br', '球離手', '手腕速度', 'm/s', 1),
    Metric('extension_br', '球離手', '出手點距離', 'cm', 0, '', 'F 矩陣的估計值：軸心腳到手腕往本壘方向的距離。'),
    Metric('hand_br', '球離手', '初始腳跟至手腕 3D 距離', 'cm', 0, '', '抬腿時的後腳腳跟到出手時手腕的 3D 距離。'),
    Metric('knee_br', '球離手', '前膝彎曲', '°', 0, '', '0° 為完全伸直。'),
)


@dataclass(frozen=True)
class Curve:
    key: str
    title: str
    unit: str
    digits: int = 0
    turns: bool = False         # a direction: it goes on at the other end of its 360 degrees


CURVES_2D = (
    Curve('knee_flexion', '前膝彎曲', '°'),
    Curve('trunk_tilt', '軀幹前傾', '°'),
    Curve('forearm', '前臂方向', '°', turns=True),
    Curve('wrist_speed', '手腕速度', 'm/s', 1),
    Curve('hip_speed', '骨盆前移速度', 'm/s', 1),
)
CURVES_3D = (
    Curve('separation', '肩髖分離角度', '°', turns=True),
    Curve('knee', '前膝彎曲', '°'),
    Curve('arm', '手臂平面／軀幹角', '°'),
    Curve('wrist', '手腕速度', 'm/s', 1),
    Curve('ankle', '前腳踝速度', 'm/s', 1),
)
# For every value: the moment it is measured at and the curve that shows it.
MOMENTS = {
    'stride_time': 'fc', 'cocking_time': 'mer', 'acceleration_time': 'br', 'delivery_time': 'br', 'mer_timing': 'mer',
    'stride_length': 'fc', 'knee_flexion_fc': 'fc', 'knee_flexion_br': 'br', 'knee_extension': 'br',
    'knee_extension_speed': 'br', 'hip_speed': 'fc', 'trunk_tilt_fc': 'fc', 'trunk_tilt_br': 'br', 'forearm_fc': 'fc',
    'release_height': 'br', 'release_extension': 'br', 'wrist_speed': 'br',
    'separation_fc': 'fc', 'stride_fc': 'fc', 'heel_fc': 'fc', 'knee_fc': 'fc', 'shoulder_mer': 'mer', 'arm_mer': 'mer',
    'wrist_br': 'br', 'extension_br': 'br', 'hand_br': 'br', 'knee_br': 'br',
}
SHOWN_BY = {
    'knee_flexion_fc': 'knee_flexion', 'knee_flexion_br': 'knee_flexion', 'knee_extension': 'knee_flexion',
    'knee_extension_speed': 'knee_flexion', 'hip_speed': 'hip_speed', 'trunk_tilt_fc': 'trunk_tilt',
    'trunk_tilt_br': 'trunk_tilt', 'forearm_fc': 'forearm', 'wrist_speed': 'wrist_speed',
    'separation_fc': 'separation', 'knee_fc': 'knee', 'knee_br': 'knee', 'shoulder_mer': 'arm', 'arm_mer': 'arm',
    'wrist_br': 'wrist',
}
TURNS = ('forearm_fc', 'separation_fc')         # angles that go on at the other end of their 360 degrees
DIRECTIONS = ('forearm_fc', 'ball_direction')   # neither of two directions is "more"
# How much a value usually differs from one pitcher to the next (robust standard deviation of
# the 44 labelled KCGH pitches); for the 3D and the Rapsodo values a sensible step. It only
# decides how long a difference bar is and what counts as a clear difference.
SPREAD = {
    'stride_time': .12, 'cocking_time': 33., 'acceleration_time': 8., 'delivery_time': 39., 'mer_timing': 5.5,
    'stride_length': 5.1, 'stride_length_cm': 9., 'knee_flexion_fc': 13.7, 'knee_flexion_br': 11.1,
    'knee_extension': 16., 'knee_extension_speed': 122., 'hip_speed': .24, 'hip_speed_heights': .134,
    'trunk_tilt_fc': 6., 'trunk_tilt_br': 7., 'forearm_fc': 43.6, 'release_height': 4.7, 'release_height_cm': 8.4,
    'release_extension': 7.4, 'release_extension_cm': 13., 'wrist_speed': 1.5, 'wrist_speed_heights': .86,
    'separation_fc': 10., 'stride_fc': 10., 'heel_fc': 10., 'knee_fc': 10., 'shoulder_mer': 10., 'arm_mer': 10.,
    'wrist_br': 2., 'extension_br': 10., 'hand_br': 10., 'knee_br': 10.,
    'ball_velocity': 5., 'ball_spin': 150., 'ball_efficiency': 5., 'ball_direction': 30.,
}


@dataclass
class ComparedPitch:
    folder: Path
    front: str                  # video names
    side: str
    fps: float
    total: int                  # frames of the front video
    offset: int = PAIR_OFFSET
    hand: str = 'right'
    method: str = None          # calibration of a 3D result, None for the side-view values
    events: PitchEvents = field(default_factory=PitchEvents)
    front_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    side_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    values: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)      # key of a Curve -> (frames, values)
    release_point: tuple = None                     # throwing hand at release in the side video
    rapsodo: dict = field(default_factory=dict)     # event file with the Rapsodo numbers
    remarks: list = field(default_factory=list)     # see notices
    player: dict = field(default_factory=dict)      # its line in the player list, {} when not there
    outdated: bool = False                          # a 3D result of older rules: no values
    loaded: tuple = None                            # (events, values) as they were saved

    @property
    def notices(self):
        """What to know about these values, with the keyframes as they are now."""
        saved = self.loaded[0] if self.loaded else self.events
        if self.events.br is not None and not self.events.br_confirmed:
            return self.remarks + ['出手時看不到投球手，出手幀是推算的，不計算手腕的數值']
        if self.method and saved.br is not None and not saved.br_confirmed:     # another frame was chosen here
            return self.remarks + ['3D 分析時看不到出手的手，沒有存手腕的數值']
        return self.remarks

    @property
    def pose_gap(self):
        """Frames between the skeletons the 2D page saves outside the delivery."""
        return coarse_step(self.fps) - 1

    @property
    def same_view_as(self):
        """Pitches of one session (venue and date) were filmed from the same place."""
        return self.folder.parent.parent


def load_pitch(folder, front, side, fps, total, three_d=False):
    """The saved results of one pitch: the side view's (2D page) or the reconstruction's (3D page)."""
    pitch = ComparedPitch(Path(folder), front, side, float(fps or 60), int(total or 0))
    pitch.player = _player(pitch.folder)
    files = event_files(folder, front, side)
    pitch.rapsodo = rapsodo_data(files)
    metrics = pitch.rapsodo.get('metrics')
    (_load_3d if three_d else _load_2d)(pitch, files)
    pitch.release_point = _release_point(pitch)
    pitch.values.update(_ball_values(metrics if isinstance(metrics, dict) else {}))
    pitch.loaded = pitch.events, dict(pitch.values)
    return pitch


def has_3d_result(folder, front, side):
    return _saved_3d(Path(folder), front, side) is not None


def _load_2d(pitch, files):
    data = files.get(best_events(files, pitch.folder), {})
    analysis = analysis_of(data)
    context = _context(pitch.folder)
    pitch.hand = recorded_hand(pitch.folder, files, context) or 'right'
    pitch.offset = side_offset_of_pitch(pitch.folder, pitch.front, pitch.side, pitch.fps, context).frames
    _load_rows(pitch)
    pitch.events = _saved_events(data, pitch.offset - side_offset(data, pitch.side) if data else 0, pitch.total)
    older = analysis.get('event_detection') != EVENT_METHOD
    if (older or analysis.get('manual_events')) and not pitch.side_rows.empty:
        # As in the 2D page: what today's rules find, then the frames in the label file.
        events = detect_pitch_events(pitch.side_rows, pitch.fps, pitch.hand)
        if _found(events) or not older or not _found(pitch.events):
            pitch.events = events
        else:
            pitch.remarks.append('關鍵幀是舊規則找的，現在的規則在這一球找不到')
    _use_labels(pitch)
    if not _found(pitch.events) and not pitch.side_rows.empty:
        pitch.remarks.append('找不到關鍵幀，可在「2D 投球分析」手動標註')
    _measure_side_view(pitch)


def _measure_side_view(pitch):
    scale = _side_scale(pitch.folder, pitch.hand)
    height = pitch.player.get('height_cm') if scale is None else None
    pitch.values = side_view_metrics(pitch.side_rows, pitch.events, pitch.fps, pitch.hand,
                                     hand_seen=pitch.events.br_confirmed, cm_per_px=scale, height_cm=height)
    pitch.curves = side_view_curves(pitch.side_rows, pitch.events, pitch.fps, pitch.hand, pitch.values)


def move_event(pitch, key, frame):
    """Try another frame (None: no frame) for one keyframe of this comparison; nothing is saved.

    The side-view values are measured again. Of a 3D result only the values that were saved for
    every frame are known at the new one.
    """
    kept = {metric.key: pitch.values.get(metric.key) for metric in BALL}
    (events, values), confirmed = pitch.loaded, key + '_confirmed'
    back = frame == getattr(events, key)            # at the saved frame again
    # A person saw the hand at the frame they chose.
    seen = {confirmed: getattr(events, confirmed) if back else True} if key in ('mer', 'br') else {}
    pitch.events = replace(pitch.events, **{key: frame}, **seen)
    if pitch.method is None:
        _measure_side_view(pitch)
    else:
        for name, moment in MOMENTS.items():
            if moment == key and name in pitch.values:
                shown_by = pitch.curves.get(SHOWN_BY.get(name))
                pitch.values[name] = (values[name] if back else
                                      None if shown_by is None or frame is None else value_at(shown_by, frame))
        if not pitch.outdated:
            pitch.values.update(_times(pitch.events, pitch.fps))
    pitch.values.update(kept)
    pitch.release_point = _release_point(pitch)


def turns_round(values):
    """Whether a direction went over the end of its 360 degrees between each two values."""
    with np.errstate(invalid='ignore'):
        return np.abs(np.diff(values)) > 180


def value_at(points, frame, gap=0, turns=False):
    """A curve's value at a frame, or between two saved ones at most ``gap`` frames apart; None without one."""
    frames, values = points
    after = int(np.searchsorted(frames, frame))
    if after < len(frames) and frames[after] == frame:
        return float(values[after]) if np.isfinite(values[after]) else None
    if 0 < after < len(frames) and frames[after] - frames[after - 1] <= gap + 1:
        if turns and turns_round(values[after - 1:after + 1])[0]:
            return None
        value = np.interp(frame, frames[after - 1:after + 1], values[after - 1:after + 1])
        return float(value) if np.isfinite(value) else None
    return None


def _found(events):
    return any(getattr(events, key) is not None for key in ('fc', 'mer', 'br'))


def _saved_events(data, shift, total):
    """The keyframes of a 2D event file on this page's timeline."""
    keyframes = data.get('Keyframes') if isinstance(data.get('Keyframes'), dict) else {}
    confirmed = {key + '_confirmed': bool((keyframes.get(key.upper()) or {}).get('confirmed', True)) for key in ('mer', 'br')}
    return PitchEvents(*(_moved(frame, shift, total) for frame in saved_keyframes(data).values()), **confirmed)


def _load_3d(pitch, files):
    saved = _saved_3d(pitch.folder, pitch.front, pitch.side)
    data, method, shift = saved or ({}, None, 0)
    analysis = analysis_of(data)
    pitch.method = method or 'legacy'
    own = analysis.get('pitch_hand') or {24: 'left', 25: 'right'}.get(analysis.get('heel_halpe_index'))
    pitch.hand = own if own in ('right', 'left') else recorded_hand(pitch.folder, files, _context(pitch.folder)) or 'right'
    offset = analysis.get('frame_offset')
    if type(offset) is int:
        pitch.offset = offset
    pitch.fps = float(analysis.get('fps') or data.get('fps') or pitch.fps)
    events = [data.get(name) if isinstance(data.get(name), dict) else {}
              for name in ('knee_up', 'foot_contact', 'max_shoulder_er', 'release')]
    pitch.events = PitchEvents(*(_moved(event.get('frame_number'), shift, pitch.total) for event in events),
                               mer_confirmed=analysis.get('mer_confirmed', True), br_confirmed=analysis.get('br_confirmed', True))
    pitch.outdated = saved is not None and values_outdated(analysis)
    pitch.values = {} if pitch.outdated else _times(pitch.events, pitch.fps)
    if saved is None:
        pitch.remarks.append('沒有 3D 分析結果，請先在「3D 骨架回放」開啟這一球')
    _load_rows(pitch, method)
    if saved is None:
        return
    if pitch.outdated:
        pitch.remarks.append('3D 數值是舊的算法，請先在「3D 骨架回放」開啟這一球更新')
        return
    if (analysis.get('event_detection') != EVENT_METHOD and not analysis.get('manual_events')
            or analysis.get('label_frames', {}) != _labels_in_3d(pitch)):
        pitch.remarks.append('3D 分析之後關鍵幀的規則或標註改過，請先在「3D 骨架回放」開啟這一球更新')
    _, fc, mer, br = events
    real = method in REAL_SIZE
    pitch.values.update({
        'separation_fc': _number(fc.get('shoulder_hip_angle_deg')),
        'heel_fc' if real else 'stride_fc': _number(fc.get('stride_distance_cm')),
        'arm_mer' if real else 'shoulder_mer': _number(mer.get('shoulder_angle_deg'))})
    if pitch.events.br_confirmed:       # else the hand was out of sight at release
        pitch.values.update({'wrist_br': _number(br.get('wrist_speed_mps')),
                             'hand_br' if real else 'extension_br': _number(br.get('extension_distance_cm'))})
    pitch.curves = _curves_3d(pitch, method)
    for key in ('fc', 'br'):
        frame = getattr(pitch.events, key)
        pitch.values['knee_' + key] = (value_at(pitch.curves['knee'], frame)
                                       if 'knee' in pitch.curves and frame is not None else None)


def _saved_3d(folder, front, side):
    """(keyframes, method, how far this page's frames are ahead) of the newest 3D result, or None."""
    for _, method, data in results_3d(folder, front):
        return data, method, 0
    # Before the methods; the first 3D page counted the side video's frames.
    for name, shift in ((front, 0), (side, PAIR_OFFSET)):
        data = _read(folder / f'{name}_keyframes.json')
        if isinstance(data, dict):
            return data, 'legacy', shift
    return None


def _curves_3d(pitch, method):
    """The values the 3D page saved for every frame, made with that pitch's own calibration."""
    data = _read(pitch.folder / f'{pitch.front}_{method}_analysis.json')
    rows = pd.DataFrame(data.get('frames') if isinstance(data, dict) else None)
    if rows.empty or 'frame_number' not in rows:
        return {}
    rows = rows.sort_values('frame_number')
    frames, curves = rows.frame_number.to_numpy(int), {}
    for key, name, turn in (('separation', 'shoulder_hiple_angle', None), ('knee', 'left_knee_3d', 180.),
                            ('arm', 'shoulder_angle', None), ('wrist', 'wrist_speed', None), ('ankle', 'ankle_speed', None)):
        if name in rows and (key != 'wrist' or pitch.events.br_confirmed):
            values = pd.to_numeric(rows[name], errors='coerce').to_numpy(float)
            if np.isfinite(values).any():
                curves[key] = (frames, values if turn is None else turn - values)     # joint angle -> bend
    return curves


def _load_rows(pitch, method=None):
    """Both cameras' skeletons; the 3D page saves its own set per method."""
    tables = []
    for role, name, offset in (('正面', pitch.front, 0), ('側面', pitch.side, pitch.offset)):
        data = _read(pitch.folder / f'{name}_{method}_poses.json') if method else None
        if isinstance(data, dict):      # on this result's own timeline
            rows, timeline, at = data.get('records'), {}, 0
        else:
            rows, at = _read(pitch.folder / f'{name}.json'), offset
            timeline = pose_timeline(pitch.folder, [name, pitch.front, pitch.side])
        table = remap_pose_rows(rows, timeline, name, at, pitch.total, pitch.total)
        if table.empty:
            pitch.remarks.append(f'缺少{role}骨架')
        elif len(table) < pitch.total / 10:         # the 2D page skips frames, but keeps every third
            pitch.remarks.append(f'{role}骨架只有 {len(table)} 幀，其他畫面看不到骨架')
        tables.append(table)
    pitch.front_rows, pitch.side_rows = tables


def _release_point(pitch):
    """(x, y) of the throwing hand at release in the side video, None when it was out of sight."""
    if pitch.events.br is None or not pitch.events.br_confirmed or pitch.side_rows.empty:
        return None
    for points in pitch.side_rows.keypoints[pitch.side_rows.frame_number == pitch.events.br][:1]:
        x, y, confidence = points[pitch_joints(pitch.hand).wrist][:3]
        if confidence >= .6:
            return x, y
    return None


def _labels(pitch):
    """{event: frame} labelled by hand in the 2D tab, which count the side video's own frames."""
    labels = {key: _moved(frame, pitch.offset, pitch.total)
              for key, frame in hand_labels(pitch.folder, pitch.side).items()}
    return {key: frame for key, frame in labels.items() if frame is not None}


def _labels_in_3d(pitch):
    """The labels as the 3D page writes them beside its result."""
    names = {'fc': 'foot_contact_frame', 'mer': 'max_shoulder_angle_frame', 'br': 'wrist_speed_frame'}
    return {names[key]: frame for key, frame in _labels(pitch).items()}


def _use_labels(pitch):
    """Labels replace the found keyframes; one on the wrong side of a label is dropped."""
    labels, frames = _labels(pitch), {}
    if 'fc' in labels and not pitch.side_rows.empty:        # the knee lift before it, as in the 2D page
        pitch.events = replace(pitch.events, preparation=knee_lift_peak(
            pitch.side_rows, pitch.fps, pitch.hand, before_frame=labels['fc']))
    for place, key in enumerate(EVENTS):
        frame = labels.get(key, getattr(pitch.events, key))
        wrong = key not in labels and frame is not None and any(
            frame >= label if place < EVENTS.index(name) else frame <= label for name, label in labels.items())
        frames[key] = None if wrong else frame
    pitch.events = replace(pitch.events, **frames, **{key + '_confirmed': True for key in ('mer', 'br') if key in labels})


def _read(path):
    try:
        return read_optional_json(path, None)
    except (OSError, ValueError) as exc:
        print(f'[Compare] 無法讀取 {path}：{exc}')
        return None


def _moved(frame, shift, total):
    """A saved frame number on this page's timeline, None when it is outside the video."""
    return frame + shift if type(frame) is int and 0 <= frame + shift < total else None


def _number(value):
    try:
        return float(value) if np.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def _context(folder):
    try:
        return read_recording_context(folder) or {}
    except (OSError, ValueError) as exc:
        print(f'[Compare] 無法讀取錄影資訊：{exc}')
        return {}


def _side_scale(folder, hand):
    """Centimetres per side pixel: the recording's own, else this venue's (like the 2D page)."""
    context = _context(folder)
    saved = _number(context.get('side_cm_per_px')) if context.get('pitch_hand') == hand else None
    return saved if saved and saved > 0 else side_cm_per_px(hand)


def _player(folder):
    try:
        return find_player(load_roster(), folder.parent.name) or {}
    except (OSError, ValueError) as exc:
        print(f'[Compare] 無法讀取選手名冊：{exc}')
        return {}


def _times(events, fps):
    """The 時間 values, which need no skeleton."""
    values = side_view_metrics(pd.DataFrame(), events, fps, 'right')
    return {metric.key: values[metric.key] for metric in METRICS if metric.group == '時間'}


def _ball_values(metrics):
    values = {key: _number(metrics.get(name)) for key, name in (
        ('ball_velocity', 'velocity_mph'),      # the screen shows kph
        ('ball_spin', 'total_spin_rpm'), ('ball_efficiency', 'spin_efficiency_pct'))}
    values['ball_direction'] = None
    try:
        hour, minute = (int(part) for part in str(metrics.get('spin_direction')).split(':'))
        if 0 <= hour <= 12 and 0 <= minute < 60:
            values['ball_direction'] = hour % 12 * 60 + minute
    except ValueError:
        pass
    return values


@dataclass(frozen=True)
class ComparedValue:
    """One line of the table."""
    metric: Metric
    texts: tuple                # A, B, difference (B - A)
    share: float = None         # the difference as a share of the usual one between pitchers
    more: bool = True           # whether the pitch with the larger number has more of it, unlike two directions


def clear_differences(lines, count=3):
    """The lines that differ more than pitchers usually do, the largest first."""
    clear = [line for line in lines if line.share is not None and abs(line.share) >= 1]
    return sorted(clear, key=lambda line: -abs(line.share))[:count]


def compared_values(first, second, three_d=False):
    """The table's lines, in one unit per line; what neither pitch has is left out where it does not apply."""
    lines = []
    for metric in BALL + (METRICS_3D if three_d else METRICS):
        numbers, key, unit, digits = _in_one_unit(metric, first.values, second.values)
        if numbers == (None, None) and (metric in BALL or metric.key in METHOD_VALUES and three_d):
            continue
        texts = [_text(metric, number, unit, digits) for number in numbers]
        share, more = None, metric.key not in DIRECTIONS
        if None in numbers:
            texts.append(EMPTY)
        else:
            difference = numbers[1] - numbers[0]
            if metric.key == 'ball_direction':
                difference = (difference + 360) % 720 - 360
                texts.append(f'{"-" if difference < 0 else "+"}{abs(difference) // 60}:{abs(difference) % 60:02d}')
            else:
                turns = metric.key in TURNS
                texts.append(difference_text(*numbers, digits, unit, turns))
                if turns and abs(difference) > 180:
                    difference, more = _shorter_way(difference), False
            share = difference / SPREAD[key]
        lines.append(ComparedValue(metric, tuple(texts), share, more))
    return lines


EMPTY = '—'
# Measured by only one kind of 3D result.
METHOD_VALUES = ('stride_fc', 'heel_fc', 'shoulder_mer', 'arm_mer', 'extension_br', 'hand_br')


def _in_one_unit(metric, first, second):
    """((A, B), key, unit, digits): both in the first unit that both pitches have, else in what there is."""
    ways = [(metric.key, metric.unit)]
    if metric.key in LENGTHS:
        ways.append((metric.key + '_cm', 'cm'))
    if metric.key in SPEEDS:
        ways.append((metric.key + '_heights', '身高/s'))
    found = [((first.get(key), second.get(key)), key, unit, metric.digits) for key, unit in ways]
    return max(found, key=lambda way: sum(number is not None for number in way[0]))     # the first of equals


def with_unit(number, unit):
    return number + ('' if unit == '°' or not unit else ' ') + unit


def _shorter_way(degrees):
    """A turn as at most half a circle: from -70 to 238 degrees it is -52, not 308."""
    return (degrees + 180.) % 360. - 180.


def difference_text(first, second, digits, unit, turns=False):
    """B - A of the numbers as they are shown: 46 and 53 differ by 7. ``turns``: they are directions."""
    difference = round(second, digits) - round(first, digits)
    number = number_text(_shorter_way(difference) if turns else difference, digits)
    return with_unit(('' if number.startswith('-') or not float(number) else '+') + number, unit)


def _text(metric, number, unit, digits):
    if number is None:
        return EMPTY
    if metric.key == 'ball_direction':
        return f'{number // 60 or 12}:{number % 60:02d}'
    return with_unit(number_text(number, digits), unit)


def curve_pair(curve, first, second):
    """(A's points, B's points, unit) of one curve; None for a pitch that has none in the common unit."""
    ways = [(curve.key, curve.unit)]
    if curve.key in SPEEDS:
        ways.append((curve.key + '_heights', '身高/s'))
    found = [(first.curves.get(key), second.curves.get(key), unit) for key, unit in ways]
    return max(found, key=lambda way: sum(points is not None for points in way[:2]))
