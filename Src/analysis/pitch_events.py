"""Shared CS-image event timing for 2D and 3D replay (HALPE-26).

These are image-based candidates, not a measurement of glenohumeral rotation
or ball separation. All distances scale with leg length; time windows use fps.

Release-anchored (v6): ball release is found first and everything else is searched
backwards from it, so knee lifts or arm swings after the pitch cannot move the
earlier events:
  - direction to the plate: where the hips moved during the last 0.5 s
  - BR: the raised forearm turns forward past vertical with the hand ahead of the
    shoulder, after a lay-back
  - MER: largest forearm lay-back within 150 ms before release
  - FC: start of the lead foot's last still, grounded period before MER
  - preparation: highest knee lift within 2 s before FC

The side camera sees a left-hander's back, so the head hides the throwing arm from
lay-back to just before release. The pose model then loses the arm or puts it on the
glove arm, often with a high score. The rules therefore use where the forearm points
and never the wrist's speed peak: such a jump is faster than any pitch. When the hand
was out of sight at release, the frame is calculated back from where the arm came into
sight; ``br_confirmed`` is then False and nothing may be measured at the wrist there.
"""
from dataclasses import dataclass, replace
import numpy as np
from Src.analysis.pitch_hand import pitch_joints

EVENT_METHOD = 'side_view_release_anchored_v6'

# Side-view angle of the forearm: 0 = towards the plate, 90 = straight up, above 90 = laid
# back. Labelled pitches (KCGH, 180 fps) pass 75 degrees four frames before the label from
# every side, about when the ball leaves the hand.
RELEASE_ANGLE = 75.
MAX_WRIST_SPEED = 50.   # leg lengths per second; pitches reach about 35
FOREARM_TURN = 2700.    # degrees per second at release, median of the labelled pitches
MER_TO_RELEASE = .04    # s, median of the labelled pitches; used when the lay-back is hidden


@dataclass
class PitchEvents:
    preparation: int = None
    fc: int = None
    mer: int = None
    br: int = None
    mer_confirmed: bool = False
    br_confirmed: bool = False  # the hand was seen at release


class PoseSequence:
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
            self._sequence = PoseSequence(person_df, person_id)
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
    sequence = PoseSequence(person_df, person_id)
    frames, points, _ = sequence.prefix(None)
    return _detect_arrays(frames, points, fps, throwing_hand)


def clean_fps(fps):
    try:
        fps = float(fps or 60)
    except (ValueError, TypeError):
        return 60.
    return max(fps, 1.) if np.isfinite(fps) else 60.


def leg_length(p, valid, joints):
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
    frames, p, _ = PoseSequence(person_df, person_id).prefix(None)
    if not len(frames):
        return None
    fps = clean_fps(fps)
    joints = pitch_joints(throwing_hand)
    valid = np.isfinite(p).all(axis=2) & (p[:, :, 2] >= .6)
    leg = leg_length(p, valid, joints)
    if leg is None:
        return None
    return _knee_lift_peak(frames, p, valid, joints, leg, before_frame,
                           max(1, int(round(2.0 * fps))))


def plate_direction(frames, p, valid, joints, leg, span):
    """+1 or -1 per row: the image direction of the plate.

    The hips travel to the plate in every delivery, while the pivot foot can step past the
    lead foot before the arm comes through. Somebody throwing from a stand hardly moves; then
    the lead foot tells the direction.
    """
    stride = p[:, joints.ankle, 0] - p[:, joints.rear_ankle, 0]
    # A foot that was not found lies anywhere: keep the last direction both feet showed.
    feet = np.flatnonzero(valid[:, [joints.ankle, joints.rear_ankle]].all(axis=1))
    if len(feet):
        stride = stride[feet[np.maximum(np.searchsorted(feet, np.arange(len(frames)), side='right') - 1, 0)]]
    direction = np.where(stride >= 0, 1., -1.)
    hips = [joints.hip, joints.rear_hip]
    seen = np.flatnonzero(valid[:, hips].all(axis=1))
    if len(seen):
        x = p[seen][:, hips, 0].mean(axis=1)
        last = np.searchsorted(seen, np.arange(len(frames)), side='right') - 1
        first = np.minimum(np.searchsorted(frames[seen], frames - span(.5)), np.maximum(last, 0))
        moved = np.where(last >= 0, x[last] - x[first], 0.)
        direction = np.where(np.abs(moved) >= .2 * leg, np.sign(moved), direction)
    return direction


def _find_release(frames, p, valid, joints, leg, fps, span, blurred=False):
    """The fastest throw: (release frame, hand seen there, lay-back row, lay-back seen to its end).

    None without one. ``blurred`` also accepts an arm that motion blur hid until it had
    swung below the shoulder, common at 70 fps; used only when nothing else was found.
    """
    shoulder, elbow, wrist = joints.shoulder, joints.elbow, joints.wrist
    direction = plate_direction(frames, p, valid, joints, leg, span)
    # The feet were in a stride within the last 0.3 s; they can be together again at release.
    ankles = [joints.ankle, joints.rear_ankle]
    stride = valid[:, ankles].all(axis=1) & (np.abs(p[:, ankles[0], 0] - p[:, ankles[1], 0]) > .55 * leg)
    strides = np.concatenate([[0], np.cumsum(stride)])
    strode = strides[1:] > strides[np.searchsorted(frames, frames - span(.3))]

    hand = p[:, wrist, :2]
    forearm = hand - p[:, elbow, :2]
    length = np.linalg.norm(forearm, axis=1)
    angle = np.degrees(np.arctan2(-forearm[:, 1], direction * forearm[:, 0]))
    angle = np.where(angle < -90, angle + 360, angle)
    ahead = direction * (hand[:, 0] - p[:, shoulder, 0]) / leg
    above = (p[:, shoulder, 1] - hand[:, 1]) / leg
    seen = valid[:, [shoulder, elbow, wrist]].all(axis=1) & (length > .08 * leg)
    # Only a raised arm can be the throw. No arm drops and comes up again within a swing, so
    # lower positions between two raised ones are the glove arm, taken for the hidden one.
    raised = seen & strode & (above >= -.15)
    # Lay-back. A backward swing below the elbow can also be near 180 degrees, so the wrist
    # must be above the elbow and the shoulder.
    laid_back = (raised & (angle > 90) & (above > .05)
                 & (hand[:, 1] < p[:, elbow, 1] - .015 * leg)
                 & (p[:, elbow, 1] < p[:, shoulder, 1] + .25 * leg))
    behind = raised & ((angle >= RELEASE_ANGLE) | (ahead <= .1))
    front = raised & (angle <= 60) & (angle >= -30) & (ahead >= .2)
    if blurred:
        sight = np.flatnonzero(seen)
        after_gap = sight[1:][raised[sight[:-1]] & (np.diff(frames[sight]) > 1)]
        after_gap = after_gap[strode[after_gap] & (above[after_gap] < -.15) & (ahead[after_gap] >= .2)
                              & (angle[after_gap] <= 60)]
        front[after_gap] = raised[after_gap] = True
    # Frames without a person have no row. The coarse scan leaves out frames on purpose.
    step = max(1, int(round(fps / 60.)))

    def missing(first, last):
        return int(np.maximum(np.diff(frames[first:last + 1]) - step, 0).sum())

    def travel(row, others):
        """Distance (leg lengths) and time from one row to others, and whether a hand can do it.

        Joints exchanged between the arms jump more than a leg length between two frames. The
        distance is tested too, because old recordings name a higher frame rate than they have.
        """
        distance = np.linalg.norm(hand[others] - hand[row], axis=-1) / leg
        seconds = np.abs(frames[others] - frames[row]) / fps
        return distance, seconds, distance <= np.maximum(1., MAX_WRIST_SPEED * seconds)

    # A swing: the hand was behind and is in front within 0.2 s.
    rows = np.flatnonzero(raised)
    if not len(rows):
        return None
    at = frames[rows]
    last_behind = np.maximum.accumulate(np.where(behind[rows], np.arange(len(rows)), -1))
    ends = np.flatnonzero(front[rows] & (last_behind >= 0))
    ends = ends[at[ends] - at[last_behind[ends]] <= span(.2)]

    best = None
    for index in np.unique(last_behind[ends]):
        start, release = rows[index], rows[index + 1]
        # Walking back after the pitch turns the direction round, not the arm.
        if direction[start] != direction[release] or not travel(start, release)[2]:
            continue
        up = rows[np.searchsorted(at, frames[release] - span(.15)):index + 1]
        cocked = up[laid_back[up]]
        first = np.searchsorted(frames, frames[release] - span(.15))
        hidden = not len(up) or (release - first - len(up) + missing(max(first - 1, 0), release)
                                 >= span(.015))
        if not len(cocked) and not hidden:
            continue  # the hand came forward without a lay-back
        after = rows[index + 2:np.searchsorted(at, frames[release] + span(.04), side='right')]
        distance, seconds, possible = travel(release, after)
        fastest = (distance / seconds)[possible].max(initial=0.)
        if best is not None and fastest <= best[0]:
            continue
        frame = frames[release]
        if release - start > 1 or missing(start, release):
            # The hand came out from behind the head already turned further.
            frame = max(frames[start] + 1, frame - int(round((RELEASE_ANGLE - angle[release]) / FOREARM_TURN * fps)))
        if len(cocked):
            lay_back = cocked[np.argmax(angle[cocked])]
            # An arm that was hidden after this may have laid back further there.
            complete = bool(release - lay_back - np.sum(up >= lay_back) + missing(lay_back, release)
                            < span(.015))
        else:
            lay_back = max(0, np.searchsorted(frames, frame - span(MER_TO_RELEASE), side='right') - 1)
            complete = False
        best = (fastest, int(frame), bool(frame == frames[release]), lay_back, complete)
    return None if best is None else best[1:]


def _foot_contact(frames, p, valid, joints, leg, anchor, span):
    """Row where the lead foot's last still, grounded period before `anchor` (MER) starts."""
    ankle, foot = joints.ankle, list(joints.foot)
    window = max(3, span(.045))
    foot_y = np.max(np.where(valid[:, foot], p[:, foot, 1], -np.inf), axis=1)
    foot_ok = np.isfinite(foot_y) & valid[:, ankle]
    near = foot_ok & (frames <= frames[anchor]) & (frames >= frames[anchor] - span(.03))
    if not near.any() or anchor + 1 < window:
        return None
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
               & (np.min(feet, axis=1) >= ground - .04 * leg))
    if not ok.any():
        return None
    still = np.flatnonzero(ok)
    runs = np.split(still, np.flatnonzero(np.diff(still) > 1) + 1)
    # The pivot foot stepping past, or noise, can interrupt a contact: a foot that came to this
    # place long before was planted. Just before, it was the toe touching ahead of the heel.
    first = landed = runs[-1][0]
    for run in runs[-2::-1]:
        if abs(np.median(ankle_x[run[-1]]) - np.median(ankle_x[first])) > .1 * leg:
            break
        landed = run[0]
    if frames[starts[first]] - frames[starts[landed]] >= span(.125):
        first = landed
    return int(starts[first])


def _detect_arrays(frames, p, fps, throwing_hand):
    result = PitchEvents()
    if not len(frames):
        return result
    fps = clean_fps(fps)

    def span(seconds):
        return max(1, int(round(seconds * fps)))

    joints = pitch_joints(throwing_hand)
    valid = np.isfinite(p).all(axis=2) & (p[:, :, 2] >= .6)
    leg = leg_length(p, valid, joints)
    if leg is None:
        return result

    found = (_find_release(frames, p, valid, joints, leg, fps, span)
             or _find_release(frames, p, valid, joints, leg, fps, span, blurred=True))
    if found is not None:
        result.br, result.br_confirmed, mer, result.mer_confirmed = found
        result.mer = int(frames[mer])
        contact = _foot_contact(frames, p, valid, joints, leg, mer, span)
        result.fc = None if contact is None else int(frames[contact])

    # Preparation: highest knee lift before contact (or lay-back), not the
    # global maximum, which a later step or follow-through can win.
    limit = result.fc if result.fc is not None else result.mer
    reach = span(2.0) if result.fc is not None else span(2.5)
    result.preparation = _knee_lift_peak(frames, p, valid, joints, leg, limit, reach)
    return result
