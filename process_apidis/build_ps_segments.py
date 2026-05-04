#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional


APIDIS_FPS = 25.0


def read_jsonl(path: Path) -> List[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_boxes(boxes_path: Path) -> Tuple[Dict[int, list], int]:
    frames: Dict[int, list] = {}
    max_frame = -1
    for record in read_jsonl(boxes_path):
        frame = int(record.get("frame"))
        players = record.get("players", [])
        objects = record.get("objects", [])
        frames[frame] = players + objects
        if frame > max_frame:
            max_frame = frame
    return frames, max_frame


def load_events(events_path: Path) -> Dict[int, dict]:
    events: Dict[int, dict] = {}
    for idx, record in enumerate(read_jsonl(events_path)):
        frame = record.get("frame")
        if frame is None:
            frame = idx
        events[int(frame)] = record
    return events


def parse_camera_id(name: str) -> Optional[int]:
    match = re.match(r"camera(\d+)-ps_", name)
    if not match:
        return None
    return int(match.group(1))


def build_frame_index(camera_dir: Path) -> Dict[int, str]:
    frame_map: Dict[int, str] = {}
    for path in camera_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        name = path.name
        prefix = name.split("_", 1)[0]
        if not prefix.isdigit():
            continue
        frame_map[int(prefix)] = str(path)
    return frame_map


def select_ps_one_keyframe_per_camera(
    camera_frames: Dict[int, Dict[int, str]],
    camera_ids: List[int],
    start: int,
    end: int,
) -> List[Tuple[int, int, str]]:
    if not camera_ids:
        return []

    mid = (start + end) // 2
    available_sets = []
    for cam_id in camera_ids:
        frame_map = camera_frames.get(cam_id, {})
        available = {f for f in frame_map.keys() if start <= f <= end}
        if not available:
            return []
        available_sets.append(available)

    common_frames = set.intersection(*available_sets) if available_sets else set()
    if not common_frames:
        return []

    synced_frame = min(common_frames, key=lambda f: (abs(f - mid), f))

    selected: List[Tuple[int, int, str]] = []
    for cam_id in camera_ids:
        path = camera_frames[cam_id][synced_frame]
        selected.append((cam_id, synced_frame, path))

    selected.sort(key=lambda x: x[1])
    return selected


def build_segment(
    start: int,
    end: int,
    boxes_by_frame: Dict[int, list],
    events_by_frame: Dict[int, dict],
) -> dict:
    def cm_to_m(value: float) -> float:
        return round(float(value) / 100.0, 2)

    players: Dict[str, dict] = {}
    frame_events: List[dict] = []

    for frame in range(start, end + 1):
        frame_players = boxes_by_frame.get(frame, [])
        for player in frame_players:
            player_id = player.get("id")
            if not player_id:
                continue
            obj = players.get(player_id)
            if obj is None:
                box = player.get("box", {})
                size = box.get("size")
                dimensions = None
                if isinstance(size, list) and len(size) == 3:
                    dimensions = {
                        "length": cm_to_m(size[0]),
                        "width": cm_to_m(size[1]),
                        "height": cm_to_m(size[2]),
                    }
                obj = {
                    "id": player_id,
                }
                if player.get("team"):
                    obj["team"] = player.get("team")
                else:
                    obj["type"] = player.get("type", "player")
                obj["dimensions"] = dimensions
                obj["trajectory"] = []
                players[player_id] = obj
            box = player.get("box", {})
            center = box.get("center")
            x_val = None
            y_val = None
            z_val = None
            if isinstance(center, list) and len(center) == 3:
                x_val = cm_to_m(center[0])
                y_val = cm_to_m(center[1])
                z_val = cm_to_m(center[2])
            obj["trajectory"].append(
                {
                    "time": round((frame - start) / APIDIS_FPS, 2),
                    "x": x_val,
                    "y": y_val,
                    "z": z_val,
                }
            )

        event_record = events_by_frame.get(frame)
        if not event_record:
            continue
        if event_record.get("event_count", 0) <= 0:
            continue
        event_text = event_record.get("event_text")
        if not event_text:
            continue
        frame_events.append(
            {
                "time": round((frame - start) / APIDIS_FPS, 3),
                "event_text": event_text,
            }
        )

    return {
        "world_coordinate_system": {
            "x": "court length direction (baseline to baseline, units: m)",
            "y": "court width direction (sideline to sideline, units: m)",
            "z": "upward (height, units: m)",
        },
        "start_frame": start,
        "end_frame": end,
        "frame_count": end - start + 1,
        "team_colors": {"team-A": "yellow", "team-B": "black"},
        "objects": [players[key] for key in sorted(players.keys())],
        "frame_events": frame_events,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build sliding-window segments with players and events for APIDIS ps."
    )
    parser.add_argument(
        "--boxes",
        type=Path,
        default=Path("/mnt/datasets/djy/APIDIS/apidis-metadata/estimated_3d_boxes_ps_all_objects.jsonl"),
        help="JSONL file with per-frame 3D boxes.",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("/mnt/datasets/djy/APIDIS/apidis-metadata/ps_events_by_timestamp.jsonl"),
        help="JSONL file produced by map_ps_events.py.",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=Path("/mnt/datasets/djy/APIDIS/apidis-metadata/ps/frames"),
        help="Root directory for extracted ps frames.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/datasets/djy/APIDIS/apidis-metadata/ps_segments"),
        help="Output directory for segments.",
    )
    parser.add_argument("--clip-len", type=int, default=32, help="Clip length.")
    parser.add_argument("--stride", type=int, default=24, help="Sliding window step.")
    parser.add_argument(
        "--camera-ids",
        type=str,
        default="1,2,4,6,7",
        help="Comma-separated camera IDs to sample keyframes from.",
    )
    parser.add_argument(
        "--num-keyframes",
        "--max-keyframes",
        dest="num_keyframes",
        type=int,
        default=4,
        help="Deprecated: ignored in multi-view mode (always one keyframe per selected camera).",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=0,
        help="Limit number of segments (0 = no limit).",
    )
    args = parser.parse_args()

    if not args.boxes.exists():
        raise FileNotFoundError(f"boxes not found: {args.boxes}")
    if not args.events.exists():
        raise FileNotFoundError(f"events not found: {args.events}")
    if not args.frames_root.exists():
        raise FileNotFoundError(f"frames root not found: {args.frames_root}")

    boxes_by_frame, max_frame = load_boxes(args.boxes)
    events_by_frame = load_events(args.events)

    camera_dirs: Dict[int, Path] = {}
    for path in args.frames_root.iterdir():
        if not path.is_dir():
            continue
        cam_id = parse_camera_id(path.name)
        if cam_id is None:
            continue
        camera_dirs[cam_id] = path

    if not camera_dirs:
        raise RuntimeError(f"No camera directories found in {args.frames_root}")

    camera_frames = {cam_id: build_frame_index(path) for cam_id, path in camera_dirs.items()}
    wanted_cameras = {int(x) for x in args.camera_ids.split(",") if x.strip().isdigit()}
    selected_camera_ids = sorted(
        cam_id
        for cam_id in camera_frames.keys()
        if not wanted_cameras or cam_id in wanted_cameras
    )

    if not selected_camera_ids:
        raise RuntimeError("No valid camera ids remain after applying --camera-ids.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for start in range(0, max_frame - args.clip_len + 2, args.stride):
        end = start + args.clip_len - 1
        segment = build_segment(start, end, boxes_by_frame, events_by_frame)
        
        selected = select_ps_one_keyframe_per_camera(
            camera_frames,
            selected_camera_ids,
            start,
            end,
        )

        # Require synchronized timestamp across selected cameras.
        if len(selected) != len(selected_camera_ids):
            continue

        keyframes_sorted = [{"frame": f_idx, "path": p, "camera_id": c_id} for c_id, f_idx, p in sorted(selected, key=lambda x: x[1])]
        
        out_path = args.out_dir / f"segment_{start:06d}-{end:06d}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(segment, f, ensure_ascii=True, indent=2)

        keyframes_path = args.out_dir / f"segment_{start:06d}-{end:06d}.keyframes.json"
        with keyframes_path.open("w", encoding="utf-8") as f:
            json.dump(keyframes_sorted, f, ensure_ascii=True, indent=2)

        written += 1
        if args.max_segments and written >= args.max_segments:
            break


if __name__ == "__main__":
    main()
