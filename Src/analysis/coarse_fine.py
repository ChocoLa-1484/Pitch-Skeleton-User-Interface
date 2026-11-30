"""Coarse-to-fine pose scheduling for high-frame-rate videos.

Pose inference costs the same per frame whatever the frame rate, so a 179 fps
clip takes about three times longer than a 60 fps one. Only the stretch from
foot contact to release needs every frame:

1. coarse pass: infer every ``step``-th frame (about 60 fps) and run the event
   rules on that thinned sequence;
2. fine pass: infer every frame from shortly before the coarse FC to shortly
   after the coarse BR, then run the rules again on the full-rate stretch.
"""
import numpy as np

from Src.analysis.pitch_events import detect_pitch_events

COARSE_FPS = 60.
BEFORE_FC = .25    # s; covers coarse FC error and the still-foot walk-back
BEFORE_BR = .6     # s; used when the coarse pass found no FC (FC search limit)
AFTER_BR = .15     # s; release needs a few frames after it to be confirmed


def coarse_step(fps):
    """Frames to skip in the coarse pass; 1 means process every frame."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return 1
    if not np.isfinite(fps) or fps <= 0:
        return 1
    return max(1, int(round(fps / COARSE_FPS)))


def coarse_events(person_df, fps, step, throwing_hand='right', person_id=None):
    """Run the rules on frames that are multiples of ``step``; frames returned
    in the original numbering."""
    if person_df is None or person_df.empty or 'frame_number' not in person_df:
        return detect_pitch_events(None)
    rows = person_df[person_df.frame_number % step == 0].copy()
    rows['frame_number'] = rows.frame_number // step
    events = detect_pitch_events(rows, float(fps) / step, throwing_hand, person_id=person_id)
    for name in ('preparation', 'fc', 'mer', 'br'):
        value = getattr(events, name)
        if value is not None:
            setattr(events, name, int(value) * step)
    return events


def dense_window(events, fps, total_frames):
    """Inclusive (start, end) frames to infer densely, or None to infer all."""
    if events.br is None or not total_frames:
        return None
    fps = float(fps)
    if events.fc is not None:
        start = events.fc - int(round(BEFORE_FC * fps))
    else:
        start = (events.mer if events.mer is not None else events.br) - int(round(BEFORE_BR * fps))
    end = events.br + int(round(AFTER_BR * fps))
    return max(0, start), min(int(total_frames) - 1, end)
