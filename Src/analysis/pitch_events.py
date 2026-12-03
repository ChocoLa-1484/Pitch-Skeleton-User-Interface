"""Shared CS-image event timing for 2D and 3D replay (HALPE-26).

These are image-based candidates, not a measurement of glenohumeral rotation
or ball separation. All distances scale with leg length; time windows use fps.

Release-anchored (v4): ball release is found first, as the throwing wrist's
speed peak while the hand is near or above shoulder height and the feet are in
a stride. Everything else is searched backwards from it, so knee lifts or arm
swings after the pitch cannot move the earlier events:
  - direction: the stride's sign at release (not a vote over all later frames)
  - MER: largest forearm lay-back within 150 ms before release
  - FC: start of the lead foot's last still, grounded period before MER
  - preparation: highest knee lift within 2 s before FC
"""
from dataclasses import dataclass, replace
import numpy as np
from Src.analysis.pitch_hand import pitch_joints

EVENT_METHOD = 'side_view_release_anchored_v4'


@dataclass
class PitchEvents:
    preparation: int = None
    fc: int = None
    mer: int = None
    br: int = None
    mer_confirmed: bool = False
    br_confirmed: bool = False


class _PoseSequence:
    """Parse a pose table once; prefix detection only takes NumPy views."""

    def __init__(self, person_df, person_id=None):
        self.frames = np.empty(0, dtype=int)
        self.points = np.empty((0, 26, 3), dtype=float)
        self.people = None
        self.bad_prefix = np.empty(0, dtype=int)
        self.person_prefix = np.empty(0, dtype=int)
        self.one_person = False
        if person_df is None or person_df.empty:
            return
        if not {'frame_number', 'person_id', 'keypoints'} <= set(person_df.columns):
            return
        rows = person_df
        if person_id is not None:
            rows = rows[rows.person_id == person_id]
        rows = rows.sort_values('frame_number')
        if rows.empty:
            return
        try:
            self.frames = rows.frame_number.to_numpy(dtype=int)
        except (ValueError, TypeError):
            return
        self.people = rows.person_id.reset_index(drop=True)
        self.person_prefix = np.cumsum(self.people.notna().to_numpy())
        self.one_person = self.people.nunique() == 1
        bad = np.zeros(len(rows), dtype=bool)
        keypoints = rows.keypoints.tolist()
        try:
            points = np.asarray(keypoints, dtype=float)
            if points.ndim != 3 or points.shape[1] != 26 or points.shape[2] < 3:
                raise ValueError('Expected HALPE-26 points')
            self.points = points[:, :, :3]
        except (ValueError, TypeError):
            # A corrupt later observation must not invalidate an earlier prefix.
            self.points = np.full((len(rows), 26, 3), np.nan)
            for index, value in enumerate(keypoints):
                try:
                    point = np.asarray(value, dtype=float)
                    if point.ndim != 2 or point.shape[0] != 26 or point.shape[1] < 3:
                        raise ValueError('Expected HALPE-26 points')
                    self.points[index] = point[:, :3]
                except (ValueError, TypeError):
                    bad[index] = True
        bad[1:] |= np.diff(self.frames) == 0
        self.bad_prefix = np.cumsum(bad)

    def prefix(self, through_frame):
        end = (len(self.frames) if through_frame is None else
               int(np.searchsorted(self.frames, through_frame, side='right')))
        if (not end or self.bad_prefix[end - 1] or not self.person_prefix[end - 1]
                or (not self.one_person and self.people.iloc[:end].nunique() != 1)):
            return self.frames[:0], self.points[:0], end
        return self.frames[:end], self.points[:end], end


class PitchEventDetector:
    """Reusable per-video cache for playback and growing inference tables.

    Dataframe replacement, row count, selected person and ``revision`` invalidate
    parsed coordinates. Callers editing an existing row or its nested keypoints
    must increment revision or call ``invalidate()``; object identity alone
    cannot detect an in-place list edit. Hand and FPS changes invalidate results.
    """

    def __init__(self):
        self.invalidate()

    def invalidate(self):
        self._source = None
        self._source_key = None
        self._sequence = None
        self._result_key = None
        self._result = None

    def detect(self, person_df, fps=60., throwing_hand='right', through_frame=None,
               person_id=None, revision=None):
        source_key = (len(person_df) if person_df is not None else 0, person_id, revision)
        if (person_df is not self._source or source_key != self._source_key
                or self._sequence is None):
            self._source = person_df  # Hold the object, so Python cannot reuse its id.
            self._source_key = source_key
            self._sequence = _PoseSequence(person_df, person_id)
            self._result_key = None
        frames, points, end = self._sequence.prefix(through_frame)
        result_key = (end, fps, throwing_hand)
        if result_key != self._result_key:
            self._result = _detect_arrays(frames, points, fps, throwing_hand)
            self._result_key = result_key
        # Events are mutable; do not let a consumer mutate the cached result.
        return replace(self._result)


def detect_pitch_events(person_df, fps=60., throwing_hand='right', through_frame=None,
                        person_id=None, cache=None, revision=None):
    if cache is not None:
        return cache.detect(person_df, fps, throwing_hand, through_frame, person_id, revision)
    if through_frame is not None and person_df is not None and not person_df.empty:
        person_df = person_df[person_df.frame_number <= through_frame]
    sequence = _PoseSequence(person_df, person_id)
    frames, points, _ = sequence.prefix(None)
    return _detect_arrays(frames, points, fps, throwing_hand)


def _clean_fps(fps):
    try:
        fps = float(fps or 60)
    except (ValueError, TypeError):
        return 60.
    return max(fps, 1.) if np.isfinite(fps) else 60.


def _leg_length(p, valid, joints):
    """Median lead-leg length (hip-knee + knee-ankle) in pixels; None without one."""
    hip, knee, ankle = joints.hip, joints.knee, joints.ankle
    leg_ok = valid[:, [hip, knee, ankle]].all(axis=1)
    lengths = np.linalg.norm(p[:, hip, :2] - p[:, knee, :2], axis=1) + np.linalg.norm(p[:, knee, :2] - p[:, ankle, :2], axis=1)
    lengths = lengths[leg_ok & (lengths > 1)]
    return float(np.median(lengths)) if len(lengths) else None


def _knee_lift_peak(frames, p, valid, joints, leg, limit, reach):
    """Highest lead-knee lift in [limit - reach, limit), or anywhere when limit is None."""
    lift = p[:, joints.hip, 1] - p[:, joints.knee, 1]
    raised = valid[:, [joints.hip, joints.knee]].all(axis=1) & (lift > -.2 * leg)
    scope = raised & ((frames < limit) & (frames >= limit - reach) if limit is not None else True)
    if scope.any():
        return int(frames[int(np.argmax(np.where(scope, lift, -np.inf)))])
    return None


def knee_lift_peak(person_df, fps=60., throwing_hand='right', before_frame=None, person_id=None):
    """Preparation frame for a given FC: the highest knee lift within 2 s before it.

    The 2D tab uses this when FC is labelled by hand, so the stride phase starts
    from a knee lift before that FC rather than before the automatic one.
    """
    frames, p, _ = _PoseSequence(person_df, person_id).prefix(None)
    if not len(frames):
        return None
    fps = _clean_fps(fps)
    joints = pitch_joints(throwing_hand)
    valid = np.isfinite(p).all(axis=2) & (p[:, :, 2] >= .6)
    leg = _leg_length(p, valid, joints)
    if leg is None:
        return None
    return _knee_lift_peak(frames, p, valid, joints, leg, before_frame,
                           max(1, int(round(2.0 * fps))))


def _detect_arrays(frames, p, fps, throwing_hand):
    result = PitchEvents()
    if not len(frames):
        return result
    fps = _clean_fps(fps)

    def span(seconds):
        return max(1, int(round(seconds * fps)))

    joints = pitch_joints(throwing_hand)
    ankle, rear = joints.ankle, joints.rear_ankle
    shoulder, elbow, wrist = joints.shoulder, joints.elbow, joints.wrist
    foot = list(joints.foot)
    valid = np.isfinite(p).all(axis=2) & (p[:, :, 2] >= .6)
    leg = _leg_length(p, valid, joints)
    if leg is None:
        return result

    # 1) Release: wrist speed peak with the hand high and the feet in a stride.
    speeds = np.full(len(frames), np.nan)
    consecutive = np.diff(frames) == 1
    speed_ok = consecutive & valid[1:, wrist] & valid[:-1, wrist]
    speeds[1:] = np.where(speed_ok, np.linalg.norm(np.diff(p[:, wrist, :2], axis=0), axis=1) * fps / leg, np.nan)
    stride = p[:, ankle, 0] - p[:, rear, 0]
    striding = valid[:, [ankle, rear]].all(axis=1) & (np.abs(stride) > .55 * leg)
    high_hand = valid[:, [wrist, shoulder]].all(axis=1) & (p[:, wrist, 1] <= p[:, shoulder, 1] + .15 * leg)
    candidate = striding & high_hand & np.isfinite(speeds)

    # Raised-arm lay-back. A backward swing below the elbow can also be near
    # 180 degrees, so the wrist must be above the elbow and the shoulder.
    arm_ok = valid[:, [shoulder, elbow, wrist]].all(axis=1)
    forearm = p[:, wrist, :2] - p[:, elbow, :2]
    norm = np.linalg.norm(forearm, axis=1)
    raised_arm = (arm_ok & (norm > .08 * leg)
                  & (p[:, wrist, 1] < p[:, elbow, 1] - .015 * leg)
                  & (p[:, wrist, 1] < p[:, shoulder, 1] - .05 * leg)
                  & (p[:, elbow, 1] < p[:, shoulder, 1] + .25 * leg))
    window = max(3, span(.045))
    best = None  # (finished peak, speed, br index, mer index, angle array)
    for index in np.flatnonzero(candidate):
        direction = 1. if stride[index] >= 0 else -1.
        angle = np.degrees(np.arccos(np.clip(direction * forearm[:, 0] / np.maximum(norm, 1e-9), -1, 1)))
        cocked = (raised_arm & (direction * forearm[:, 0] < 0)
                  & (frames < frames[index]) & (frames >= frames[index] - span(.15)))
        if not cocked.any():
            continue
        mer = int(np.argmax(np.where(cocked, angle, -np.inf)))
        # A release follows a lay-back that has already started to unwind.
        unwound = (frames > frames[mer]) & (frames <= frames[index]) & arm_ok & (angle < angle[mer] - 5)
        if not unwound.any():
            continue
        after = (frames > frames[index]) & (frames <= frames[index] + window) & np.isfinite(speeds)
        finished = bool(np.any(speeds[after] < .9 * speeds[index]))
        # A finished peak beats one that may still be rising.
        key = (finished, speeds[index])
        if best is None or key > best[0]:
            best = (key, index, mer)
    br = mer = None
    if best is not None:
        (finished, _), br, mer = best
        result.br, result.br_confirmed = int(frames[br]), finished
        result.mer, result.mer_confirmed = int(frames[mer]), True

    if br is not None:
        # 3) FC: walk back from MER through the lead foot's still, grounded
        # period; contact is where that period starts.
        anchor = mer
        foot_y = np.max(np.where(valid[:, foot], p[:, foot, 1], -np.inf), axis=1)
        foot_ok = np.isfinite(foot_y) & valid[:, ankle]
        near = foot_ok & (frames <= frames[anchor]) & (frames >= frames[anchor] - span(.03))
        if near.any() and anchor + 1 >= window:
            ground = float(np.median(foot_y[near]))
            rolling = np.lib.stride_tricks.sliding_window_view
            ends = np.arange(window - 1, anchor + 1)
            starts = ends - window + 1
            ok = (rolling(foot_ok, window)[starts].all(axis=1)
                  & (frames[ends] - frames[starts] == window - 1)
                  & (frames[starts] >= frames[anchor] - span(.6)))
            ankle_x = rolling(np.where(foot_ok, p[:, ankle, 0], np.nan), window)[starts]
            # The toe can touch while the heel and ankle are still coming down.
            ankle_y = rolling(np.where(foot_ok, p[:, ankle, 1], np.nan), window)[starts]
            feet = rolling(np.where(foot_ok, foot_y, np.nan), window)[starts]
            with np.errstate(invalid='ignore'):
                ok &= ((np.ptp(ankle_x, axis=1) <= .04 * leg) & (np.ptp(ankle_y, axis=1) <= .04 * leg)
                       & (np.ptp(feet, axis=1) <= .04 * leg)
                       & (np.min(feet, axis=1) >= ground - .03 * leg))
            if ok.any():
                last = int(np.flatnonzero(ok)[-1])
                first = last
                while first > 0 and ok[first - 1]:
                    first -= 1
                result.fc = int(frames[starts[first]])

    # 4) Preparation: highest knee lift before contact (or release), not the
    # global maximum, which a later step or follow-through can win.
    limit = result.fc if result.fc is not None else result.br
    reach = span(2.0) if result.fc is not None else span(2.5)
    result.preparation = _knee_lift_peak(frames, p, valid, joints, leg, limit, reach)
    return result
