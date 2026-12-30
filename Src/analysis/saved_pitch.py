"""What earlier analyses saved beside one pitch's videos (no Qt), for the 2D page and the comparison.

The 2D page names its event file after the first video it analysed: CF_…_BRandRapsodo.json
for a front + side replay (also what a live recording writes, with the Rapsodo picture),
CS_…_BRandRapsodo.json for the side video alone. A pitch can have both, of different ages.
"""
from functools import lru_cache
from pathlib import Path

from Src.analysis.analysis_io import read_optional_json
from Src.analysis.keyframe_labels import load_labels
from Src.analysis.pitch_events import EVENT_METHOD
from Src.analysis.pitch_hand import pitch_joints
from Src.analysis.pose_replay import PAIR_OFFSET, pose_timeline, saved_pose_offset
from Src.common.players import find_player, load_roster

EVENT_SUFFIX = '_BRandRapsodo.json'
# The 3D page saves one result per calibration method.
METHODS_3D = ('pnp', '8point', 'legacy')

# Saved with every 3D result as Analysis.value_rules. A result without it is from before
# 2026-12-24: with a chessboard calibration the separation angle had the wrong sign, and a
# left-hander's values were taken from the right arm and the left leg. Rules 2 divided every
# speed by a fixed 0.014 s per frame, dropped joints over 3 px of reprojection error, and took
# the two videos for simultaneous (see camera_sync).
VALUE_RULES = 3


def values_outdated(metadata):
    """Whether a saved 3D result holds values that today's rules would not give."""
    return metadata.get('value_rules') != VALUE_RULES


def camera_names(name):
    """(front video, side video) names of the pitch a CF_… or CS_… video belongs to."""
    if name[:3].upper() in ('CF_', 'CS_'):
        return 'CF_' + name[3:], 'CS_' + name[3:]
    return name, name


def event_files(folder, *names):
    """{video name: content} of the event files of these videos, in this order; unreadable ones are left out."""
    files = {}
    for name in dict.fromkeys(names):
        try:
            data = read_optional_json(Path(folder) / (name + EVENT_SUFFIX), None)
        except (OSError, ValueError) as exc:
            print(f'[Replay] Ignoring unreadable event file of {name}: {exc}')
            continue
        if isinstance(data, dict):
            files[name] = {'video_name': name, **data}
    return files


def folder_events(folder):
    """event_files of every video in a pitch's folder, the front camera's first."""
    return event_files(folder, *sorted(path.name[:-len(EVENT_SUFFIX)] for path in Path(folder).glob('*' + EVENT_SUFFIX)))


def results_3d(folder, front_name):
    """[(time saved, calibration method, content)] of a pitch's 3D results, newest first; unreadable ones are left out."""
    found = []
    for method in METHODS_3D:
        path = Path(folder) / f'{front_name}_{method}_keyframes.json'
        try:
            data = read_optional_json(path, None)
        except (OSError, ValueError) as exc:
            print(f'[Replay] Ignoring an unreadable 3D result of {front_name}: {exc}')
            continue
        if isinstance(data, dict) and isinstance(data.get('Analysis'), dict):
            found.append((path.stat().st_mtime_ns, method, data))
    return sorted(found, key=lambda item: item[0], reverse=True)


def analysis_of(data):
    analysis = data.get('Analysis')
    return analysis if isinstance(analysis, dict) else {}


def saved_keyframes(data):
    """{'preparation', 'fc', 'mer', 'br'} of an event file on its own timeline; None where not found."""
    keyframes = data.get('Keyframes')
    keyframes = keyframes if isinstance(keyframes, dict) else {}
    frames = {'preparation': keyframes.get('preparation_frame')}
    for key in ('fc', 'mer', 'br'):
        event = keyframes.get(key.upper())
        frames[key] = event.get('frame') if isinstance(event, dict) else None
    return {key: frame if type(frame) is int else None for key, frame in frames.items()}


def has_keyframes(data):
    frames = saved_keyframes(data)
    return any(frames[key] is not None for key in ('fc', 'mer', 'br'))


def hand_labels(folder, side_name):
    """{event: frame of the side video} labelled by hand in the 2D tab; {} without any."""
    try:
        labels = load_labels(folder, side_name) or {}
    except (OSError, ValueError) as exc:
        print(f'[Replay] Ignoring unreadable keyframe labels of {side_name}: {exc}')
        return {}
    return {key: frame for key, frame in labels.items() if frame is not None}


def best_events(files, folder):
    """Name of the event file to use: one that has the keyframes labelled by hand as they are now,
    else one with keyframes, and of those one of the current rules; the first on a tie. None
    without a file.

    Only the file of the open view is written when its labels change, so the pitch's other file
    can still have labels that were moved or cleared since. And a file of the current rules that
    found nothing does not hide an older one that did.
    """
    def rank(name):
        data, side = files[name], camera_names(name)[1]
        frames, found = saved_keyframes(data), has_keyframes(data)
        by_hand = {key: frames[key] - side_offset(data, side) for key in analysis_of(data).get('manual_events') or ()
                   if frames.get(key) is not None}
        return (found and by_hand == hand_labels(folder, side), found,
                analysis_of(data).get('event_detection') == EVENT_METHOD)
    return max(files, key=rank, default=None)       # max keeps the first of equals


def recorded_hand(folder, files, context=None, results=()):
    """'right' or 'left' as this pitch's files say it, None when they do not.

    The hand its keyframes were found with, else the one it was recorded with, else the
    pitcher's in the roster. Results from before left-handers have keyframes but name no hand.
    With the pitch's ``results_3d`` the newest of them counts when it was saved after the
    keyframes: a wrong hand can be corrected on the 2D and on the 3D page.
    """
    name = best_events(files, folder)
    data = files.get(name, {})
    found = has_keyframes(data)
    own = analysis_of(data).get('pitch_hand') if found else None
    for saved, _, result in results[:1]:
        hand = analysis_of(result).get('pitch_hand')
        if hand in ('right', 'left') and (
                own is None or saved > (Path(folder) / (name + EVENT_SUFFIX)).stat().st_mtime_ns):
            own = hand
    said = [own, (context or {}).get('pitch_hand')]
    try:
        said.append((find_player(load_roster(), Path(folder).parent.name) or {}).get('hand'))
    except (OSError, ValueError) as exc:
        print(f'[Replay] Ignoring the roster: {exc}')
    said.append('right' if found else None)
    return next((hand for hand in said if hand in ('right', 'left')), None)


def rapsodo_data(files):
    """The event file with the Rapsodo numbers, else one with its picture, else {}."""
    for field in ('metrics', 'roi_frame_1', 'ball_center'):
        for data in files.values():
            if data.get(field):
                return data
    return {}


def side_offset(data, side_name):
    """How far the file's timeline is ahead of the side video's own frames."""
    if data.get('video_name') == side_name or data.get('video_name_2', side_name) != side_name:
        return 0
    offset = analysis_of(data).get('frame_offset')
    return offset if type(offset) is int else PAIR_OFFSET       # not saved with it until 2026-10


def saved_release_point(folder, files):
    """(x, y) of the throwing hand at release in the side video's picture; None when it is not
    known or the hand was out of sight."""
    name = best_events(files, folder)
    if name is None:
        return None
    data = files[name]
    frame, event = saved_keyframes(data)['br'], (data.get('Keyframes') or {}).get('BR') or {}
    if frame is None or not event.get('confirmed', True):
        return None
    side = camera_names(name)[1]
    point = data.get('wrist_point_side') or (data.get('wrist_point') if data['video_name'] == side else None)
    if point:
        return tuple(point[:2])
    path = Path(folder) / (side + '.json')
    if not path.is_file():
        return None
    # The skeletons may have been saved on another timeline than these events.
    row = frame - side_offset(data, side) + saved_pose_offset(pose_timeline(folder, [side, name]), side)
    return _joint_in_poses(str(path), path.stat().st_mtime_ns, row,
                           pitch_joints(analysis_of(data).get('pitch_hand') or 'right').wrist)


@lru_cache(maxsize=512)
def _joint_in_poses(path, _changed, frame, joint):
    try:
        for row in read_optional_json(path, []):
            if row['frame_number'] == frame:
                x, y, confidence = row['keypoints'][joint][:3]
                return (x, y) if confidence >= .6 else None
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        pass
    return None
