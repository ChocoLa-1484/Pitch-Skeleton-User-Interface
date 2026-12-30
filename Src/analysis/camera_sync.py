"""How many frames the videos of the two cameras are apart (no Qt).

Until 2026-12 the program started the side camera after the front one had sent its first image
(see DualFlirSystem). In those recordings the side video is 30 to 120 ms ahead, by another amount
after every connection, and the same one through a whole recording. The offset has the meaning it
has everywhere: at the same moment the side video shows its own frame ``front frame - offset``.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np

from Src.analysis.pose_replay import PAIR_OFFSET, saved_skeletons
from Src.analysis.saved_pitch import results_3d

JOINTS = range(5, 17)       # shoulders to ankles
SEEN = .5                   # keypoint score of a joint that is in sight
SEARCH_S = .2
# Below this correlation of all joints together the offset can be frames off. Above it, 9 of 10
# pitches of Db were within 0.4 of a frame of the others of their session, and the 2026-12-10
# ones within 0.6 of what the wood-frame calibration says.
RELIABLE = .6
OWN_PEAK = .4               # correlation from which a joint has an offset of its own
# Cameras that were in step know it better than the skeletons, unless those say something else.
AGREES = 1.                 # frames


class SideOffset(NamedTuple):
    frames: int
    source: str             # 'hand', 'measured', 'recorded' or 'usual'
    exact: float = None     # as measured, in frames

    def text(self, fps):
        if self.source == 'hand':
            return '自己設定的偏移。'
        if self.source == 'recorded':
            return '錄影時兩台相機已同步。'
        if self.source == 'usual':
            return f'還沒有足夠的骨架可以算，先用一般的 {self.frames} 幀。'
        exact = self.frames if self.exact is None else self.exact
        apart = f'{abs(exact) / _rate(fps) * 1000:.0f} ms（{abs(exact):.1f} 幀）'
        if self.frames == 0:
            return f'兩部影片同步，相差 {apart}。'
        return f'側面影片比正面{"快" if exact > 0 else "慢"} {apart}，已自動對齊。'


def side_offset_of_pitch(folder, front, side, fps, context=None, by_hand=True):
    """The offset of a pitch's side video (names without extension).

    What the 3D page used, when it was set there by hand (unless not ``by_hand``) or measured;
    else what the recording says (see VideoCaptureThread.side_lag_s), if the saved skeletons do
    not contradict it; else measured from them; else the usual one. Every page finds the same.
    """
    folder, fps = Path(folder), _rate(fps)
    sources = ('hand', 'measured') if by_hand else ('measured',)
    for _, _, data in results_3d(folder, front):
        meta = data['Analysis']
        if (meta.get('offset_source') in sources and type(meta.get('frame_offset')) is int
                and _same_videos(folder, meta.get('sources'))):
            return SideOffset(meta['frame_offset'], meta['offset_source'], meta.get('offset_exact'))
    lag = (context or {}).get('side_lag_s')
    recorded = isinstance(lag, (int, float)) and np.isfinite(lag)
    known = SideOffset(round(lag * fps), 'recorded') if recorded else SideOffset(PAIR_OFFSET, 'usual')
    return measured_offset(*(_saved_tracks(folder, name, (front, side)) for name in (front, side)), fps, known) or known


def measured_offset(front, side, fps, known):
    """The offset the skeletons (joint_tracks) show, None when ``known`` is to be kept."""
    exact = measure_offset(front, side, fps)
    if exact is None or known.source == 'recorded' and abs(exact - known.frames) <= AGREES:
        return None
    return SideOffset(round(exact), 'measured', exact)


def _rate(fps):
    # A file that cannot be read has the rate 0, -1 or none, depending on who was asked.
    return float(fps) if fps and np.isfinite(fps) and fps > 0 else 60.


def _same_videos(folder, sources):
    try:
        return all((folder / Path(source['path']).name).stat().st_size == source['size'] for source in sources.values())
    except (OSError, KeyError, TypeError, AttributeError):
        return False


def _saved_tracks(folder, name, names):
    try:
        return joint_tracks(*saved_skeletons(folder, name, names))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return []


def joint_tracks(rows, shift=0):
    """[(frames, keypoints)] of the three people seen longest; ``shift`` frames are taken off."""
    people = {}
    for row in rows:
        frame = int(row['frame_number']) - shift
        if frame >= 0 and row.get('keypoints') is not None:     # before 0 a page showed the first frame again
            people.setdefault(row['person_id'], {})[frame] = row['keypoints']
    longest = sorted(people.values(), key=len, reverse=True)[:3]
    return [(np.array(sorted(seen), float), np.array([seen[frame] for frame in sorted(seen)], float)) for seen in longest]


def measure_offset(front, side, fps):
    """The offset at which the joints go up and down together in both views, in frames.

    A joint moves up and down alike in two level cameras, wherever they stand, so no calibration
    is needed. ``front`` and ``side`` are joint_tracks; None when the views do not agree well.
    """
    best, agreement = None, RELIABLE
    for one in front:
        for other in side:
            offset, correlation = _compare(one, other, fps)
            if correlation >= agreement:
                best, agreement = offset, correlation
    return best


def _compare(front, side, fps):
    """(offset, correlation) of two people; correlation 0 when they cannot be compared.

    Every joint gives its own offset and the middle one counts, so an arm that is guessed because
    the body hides it (left-handers, for the side camera) cannot pull the result away.
    """
    reach = max(2, round(SEARCH_S * fps))
    first = int(max(front[0][0], side[0][0])) if len(front[0]) and len(side[0]) else 0
    last = int(min(front[0][-1], side[0][-1])) if len(front[0]) and len(side[0]) else -1
    if last - first < fps * .3:
        return None, 0.
    offsets = np.arange(-reach, reach + 1)
    at = np.arange(first, last + 1)
    # Row of ``at``, column of ``offsets``: which side frame belongs to it.
    column = at[:, None] - offsets + reach - first
    both, own, others, samples, joints = np.zeros(len(offsets)), 0., np.zeros(len(offsets)), 0, []
    for joint in JOINTS:
        a = _vertical_speed(front, joint, at, fps)
        b = _vertical_speed(side, joint, np.arange(first - reach, last + reach + 1), fps)[column]
        usable = np.isfinite(a) & np.isfinite(b).all(axis=1)    # the same frames for every offset
        if usable.sum() < 10:
            continue
        a, b = _without_jumps(a[usable]), _without_jumps(b[usable])
        product, a, b = a @ b, a @ a, (b ** 2).sum(axis=0)
        joints.append(_peak(offsets, product / np.sqrt(a * b + 1e-12)))
        both, own, others, samples = both + product, own + a, others + b, samples + usable.sum()
    _, together = _peak(offsets, both / np.sqrt(own * others + 1e-12))
    joints = [(offset, top) for offset, top in joints if top > OWN_PEAK]
    if samples < 100 or not joints:
        return None, 0.
    found, agreement = np.array(sorted(joints)).T
    weight = agreement ** 2 / (1.01 - agreement ** 2)
    return float(np.interp(weight.sum() / 2, np.cumsum(weight) - weight / 2, found)), together


def _peak(offsets, correlation):
    """(offset, correlation) where it is highest; correlation 0 at the end of the search."""
    top = int(np.argmax(correlation))
    if not 0 < top < len(offsets) - 1:
        return 0., 0.
    before, highest, after = correlation[top - 1:top + 2]
    return float(offsets[top] + .5 * (before - after) / (before - 2 * highest + after)), float(highest)


def _vertical_speed(track, joint, at, fps):
    """Pixels per frame over 0.04 s around each frame, NaN where the joint was not seen."""
    frames, points = track
    seen = points[:, joint, 2] >= SEEN
    frames, heights = frames[seen], points[seen, joint, 1]
    half, gap = max(1., .02 * fps), max(4.5, .05 * fps)
    if len(frames) < 4:
        return np.full(len(at), np.nan)

    def height(moment):
        value = np.interp(moment, frames, heights, left=np.nan, right=np.nan)
        after = np.clip(np.searchsorted(frames, moment), 1, len(frames) - 1)
        value[frames[after] - frames[after - 1] > gap] = np.nan
        return value
    return (height(at + half) - height(at - half)) / (2 * half)


def _without_jumps(speed):
    """A keypoint that jumps to another place must not outweigh the movement."""
    limit = 3 * np.percentile(np.abs(speed), 90) + 1e-6
    return np.clip(speed, -limit, limit)
