# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

DESCRIPTION = """Score the automatic FC/MER/BR rules against manual labels.

Finds every ``*_keyframe_labels.json`` (written by the 2D tab's 關鍵幀標註)
under the given folders, re-runs the current rules on that video's saved
skeleton (``<video>.json``) and reports the timing error per event.

    conda run -n Pitcher --no-capture-output python Src/tools/score_keyframes.py Db/Record
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Src.analysis.keyframe_labels import SUFFIX, EVENTS, load_labels
from Src.analysis.pitch_events import detect_pitch_events, EVENT_METHOD
from Src.analysis.pose_replay import pose_timeline, saved_pose_offset
from Src.analysis.analysis_io import read_optional_json


def score_folder(roots):
    rows = []
    for root in roots:
        for path in sorted(Path(root).rglob("*" + SUFFIX)):
            name = path.name[:-len(SUFFIX)]
            folder = path.parent
            meta = json.loads(path.read_text(encoding="utf-8"))
            labels = load_labels(folder, name)
            row = {"video": str(path.relative_to(root).parent / name), **{e: labels[e] for e in EVENTS}}
            poses = read_optional_json(folder / f"{name}.json", [])
            if not isinstance(poses, list) or not poses:
                row["note"] = "沒有骨架 JSON（請先在 2D 分頁分析這支影片）"
                rows.append(row)
                continue
            df = pd.DataFrame(poses)
            offset = saved_pose_offset(pose_timeline(folder, [name]), name)
            df["frame_number"] = df.frame_number - offset  # side-video frame index
            person = int(df.person_id.value_counts().idxmax())
            fps = meta.get("fps") or 60.
            events = detect_pitch_events(df, fps, meta.get("pitch_hand") or "right", person_id=person)
            for event in EVENTS:
                auto = getattr(events, event)
                row[f"auto_{event}"] = auto
                if auto is not None and labels[event] is not None:
                    row[f"err_{event}_ms"] = (auto - labels[event]) / fps * 1000
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION.splitlines()[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, help="也把每球結果存成 CSV")
    args = parser.parse_args()
    table = score_folder(args.folders)
    if table.empty:
        print("找不到任何 *_keyframe_labels.json")
        return
    print(f"規則：{EVENT_METHOD}；標註影片 {len(table)} 支")
    for event in EVENTS:
        column = f"err_{event}_ms"
        labelled = int(table[event].notna().sum())
        if column not in table or table[column].dropna().empty:
            print(f"  {event.upper()}: 已標註 {labelled}，可比較 0")
            continue
        err = table[column].dropna()
        missed = int((table[event].notna() & table[f"auto_{event}"].isna()).sum())
        print(f"  {event.upper()}: 已標註 {labelled}，規則沒找到 {missed}，"
              f"平均偏差 {err.mean():+.0f} ms，|誤差| 中位數 {np.median(np.abs(err)):.0f} ms，"
              f"±30 ms 內 {int((err.abs() <= 30).sum())}/{len(err)}")
    if args.csv:
        table.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print("每球結果：", args.csv)


if __name__ == "__main__":
    main()
