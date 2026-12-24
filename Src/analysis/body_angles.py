"""Angles of a pitcher's 3D HALPE-26 skeleton; both 3D viewers use these formulas (no Qt).

A left-hander is a mirrored right-hander, and a mirror turns every cross product round.
Each formula takes the throwing side's joints and changes its sign once for 'left', so the
same motion gives the same value whichever arm throws.
"""
import numpy as np

from Src.analysis.pitch_hand import pitch_joints

LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, NECK, MID_HIP = 5, 6, 11, 12, 18, 19
TOO_SHORT = 1e-12  # a line or plane this small has no direction


def _mirror(hand):
    return -1. if hand == 'left' else 1.


def separation_angle(points, up, hand='right'):
    """Shoulder-hip separation in degrees (-180..180), NaN when it is undefined.

    Positive: the shoulders are still behind the hips, i.e. the hips opened first.
    Seen from above a right-hander's trunk turns counter-clockwise and a left-hander's
    clockwise. The value is therefore the turn from the shoulder line to the hip line
    about `up` (both lines left to right, projected perpendicular to `up`), and the
    opposite of that turn for a left-hander.
    """
    points, up = np.asarray(points, float), np.asarray(up, float)
    length = np.linalg.norm(up)
    if not length > TOO_SHORT:
        return float('nan')
    up = up / length
    shoulder = points[RIGHT_SHOULDER] - points[LEFT_SHOULDER]
    hip = points[RIGHT_HIP] - points[LEFT_HIP]
    shoulder, hip = (line - np.dot(line, up) * up for line in (shoulder, hip))
    if not min(np.linalg.norm(shoulder), np.linalg.norm(hip)) > TOO_SHORT:
        return float('nan')
    turn = np.arctan2(np.dot(up, np.cross(shoulder, hip)), np.dot(shoulder, hip))
    return float(_mirror(hand) * np.degrees(turn))


def arm_plane_angle(points, hand='right'):
    """Throwing-arm plane against the trunk in degrees (0..180), NaN when it is undefined.

    The angle between the normal of the upper-arm/forearm plane and the neck-to-hip axis;
    the pages call it 肩外旋角度. It is not the clinical external rotation.
    """
    points, joints = np.asarray(points, float), pitch_joints(hand)
    shoulder, elbow, wrist = (points[i] for i in (joints.shoulder, joints.elbow, joints.wrist))
    normal = _mirror(hand) * np.cross(shoulder - elbow, wrist - elbow)
    trunk = points[MID_HIP] - points[NECK]
    length = np.linalg.norm(normal) * np.linalg.norm(trunk)
    if not length > TOO_SHORT:
        return float('nan')
    return float(np.degrees(np.arccos(np.clip(np.dot(normal, trunk) / length, -1., 1.))))
