"""Load the same saved 2D observations into either replay page's timeline."""
import hashlib
from pathlib import Path

import pandas as pd

from Src.analysis.analysis_io import atomic_json, read_optional_json

# The 2D page replays a front + side pair with the side video this many frames later.
PAIR_OFFSET = 2


def pose_timeline(folder, names):
    """{'video_name', 'video_name_2', 'frame_offset'} the skeletons of names[0] were saved with;
    the pitch's event files are those of ``names``."""
    # Explicit per-camera metadata wins when single- and paired-video analyses
    # have both been saved. Their event files can describe different timelines.
    asked = names[0]
    try:
        metadata = read_optional_json(Path(folder) / f'{asked}_pose_timeline.json', {})
        pose_path = Path(folder) / f'{asked}.json'
        if (metadata and pose_path.is_file()
                and metadata.get('pose_sha256') == hashlib.sha256(pose_path.read_bytes()).hexdigest()):
            return metadata
    except (OSError, ValueError, AttributeError):
        pass
    for name in dict.fromkeys(names):
        try:
            data = read_optional_json(Path(folder) / f'{name}_BRandRapsodo.json', {})
            meta = data.get('Analysis', {})
            # An analysis of the side video alone says nothing about the front skeletons.
            if (meta.get('pose_frame_number_space') == 'playback_timeline'
                    and asked in (data.get('video_name', name), data.get('video_name_2'))):
                return {**meta, 'video_name': data.get('video_name'),
                        'video_name_2': data.get('video_name_2')}
        except (OSError, ValueError, AttributeError):
            continue
    return _undocumented_timeline(folder, names)


def _undocumented_timeline(folder, names):
    """The timeline of skeletons saved before it was written beside them; {} for each video's own frames.

    Found by running the pose model again on the videos of all 214 such pitches (2024 - 2026-10):
    without this the skeleton is drawn, and the keyframes are found, 2 frames late.
    """
    for stem in dict.fromkeys(name[3:] for name in names if name[:3].upper() in ('CF_', 'CS_')):
        front, side = 'CF_' + stem, 'CS_' + stem
        # The first 3D page played the side video, with the front one 2 frames ahead of it.
        if (Path(folder) / f'{side}_keyframes.json').is_file():
            return {'video_name': side, 'video_name_2': front, 'frame_offset': -PAIR_OFFSET}
        try:
            data = read_optional_json(Path(folder) / f'{front}_BRandRapsodo.json', {})
            # A pair replayed on the 2D page; those recorded before 2026-04 had no offset yet.
            if (data.get('video_name') == front and data.get('video_name_2') == side
                    and stem[:6].isdigit() and stem >= '202604'):
                return {'video_name': front, 'video_name_2': side, 'frame_offset': PAIR_OFFSET}
        except (OSError, ValueError, AttributeError):
            continue
    return {}


def save_pose_timeline(folder, name, first_name, second_name, offset):
    path = Path(folder) / f'{name}.json'
    atomic_json(Path(folder) / f'{name}_pose_timeline.json', {
        'pose_frame_number_space': 'playback_timeline', 'video_name': first_name,
        'video_name_2': second_name, 'frame_offset': offset,
        'pose_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def pose_input_signature(folder, names):
    """Invalidate reconstructed results after the source 2D observations change."""
    signature = {}
    for name in dict.fromkeys(names):
        path = Path(folder) / f'{name}.json'
        meta = pose_timeline(folder, [name, *names])
        signature[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
                           'offset': saved_pose_offset(meta, name)}
    return signature


def saved_pose_offset(metadata, name):
    # A single-video recording uses one source for both views; its offset is 0.
    if (metadata and metadata.get('video_name_2') == name
            and metadata.get('video_name') != name):
        return int(metadata.get('frame_offset', 0))
    return 0


def saved_skeletons(folder, name, names=()):
    """(rows, shift) of one camera's saved skeletons; its own frame is ``frame_number`` - shift.

    The 2D page's file, else the newest one of the 3D page, which saves one per calibration
    method. ``names`` are the pitch's two videos.
    """
    folder = Path(folder)
    rows = read_optional_json(folder / f'{name}.json', [])
    if isinstance(rows, list) and rows:
        return rows, saved_pose_offset(pose_timeline(folder, [name, *names]), name)
    for path in sorted(folder.glob(f'{name}_*_poses.json'), key=lambda p: -p.stat().st_mtime):
        saved = read_optional_json(path, {})
        if isinstance(saved, dict) and saved.get('records'):
            return saved['records'], saved_pose_offset(saved.get('Analysis'), name)
    return [], 0


def remap_pose_rows(rows, metadata, name, offset, source_count, total_frames):
    if not isinstance(rows, list):
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty or not {'frame_number', 'person_id', 'keypoints'} <= set(df.columns):
        return pd.DataFrame()
    source_frame = df.frame_number - saved_pose_offset(metadata, name)
    df['frame_number'] = source_frame + offset
    # Boundary-clipped duplicates do not represent observations of that frame.
    return df[source_frame.between(0, source_count - 1)
              & df.frame_number.between(0, total_frames - 1)].reset_index(drop=True)
